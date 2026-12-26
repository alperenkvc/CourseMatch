"""Fine-tuning distilbert-base-uncased as a bi-encoder for the project.

Trains with symmetric multiple negatives ranking loss (InfoNCE) using unique-course batches, tracks train/validation loss and validation retrieval metrics per epoch, saves the best checkpoint by validation MRR@10, plots the training curve, and evaluates the best model on the held-out coursera test split.

Usage:
    # local CPU sanity check:
        python src/train.py --smoke-test --epochs 1 --batch-size 16

    # full training run (recommended on GPU):
        python src/train.py --epochs 4 --batch-size 32 --lr 2e-5 --seed 42
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

# Ensure imports workwhether invoked as "python src/train.py" or "python -m src.train"
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.encoder import BASE_MODEL_NAME, COURSE_MAX_LEN, QUERY_MAX_LEN, encode_texts, get_device, mean_pooling
from src.metrics import compute_ranks, compute_retrieval_metrics

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "results"
MODELS_DIR = REPO_ROOT / "models"

TRAIN_PATH = PROCESSED_DIR / "coursera_train.csv"
VAL_PATH = PROCESSED_DIR / "coursera_val.csv"
TEST_PATH = PROCESSED_DIR / "coursera_test.csv"
BEST_MODEL_DIR = MODELS_DIR / "coursematch-distilbert"

DEFAULT_SEED = 42

def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class CoursePairDataset(Dataset):
    """Dataset of positive (student_query, course_text) pairs."""

    def __init__(self, df: pd.DataFrame) -> None:
        """Initialize the dataset with a DataFrame."""
        self.queries = df["student_query"].astype(str).tolist()
        self.courses = df["course_text"].astype(str).tolist()
        self.course_ids = df["course_id"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.queries)

    def __getitem__(self, idx: int) -> dict[str, str]:
        return {
            "query": self.queries[idx],
            "course": self.courses[idx],
            "course_id": self.course_ids[idx],
        }

class UniqueCourseBatchSampler(Sampler[list[int]]):
    """Yields small batches where every sample has a distinct course_id.
    
    Prevents two queries belonging to the same course from appearing in the same batch and acting as false negatives under the contrastive loss.
    """

    def __init__(
            self,
            course_ids: list[str],
            batch_size: int,
            seed: int = DEFAULT_SEED,
            drop_last: bool = True
    ) -> None:
        self.course_ids = course_ids
        self.batch_size = batch_size
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Change the deterministic RNG state for the next epoch."""
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.course_ids)))
        rng.shuffle(indices)

        batches: list[list[int]] = []
        current_batch: list[int]  = []
        seen_courses: set[str] = set()
        deferred: list[int] = []

        for idx in indices:
            cid = self.course_ids[idx]
            if cid in seen_courses:
                deferred.append(idx)
                continue
            current_batch.append(idx)
            seen_courses.add(cid)
            if len(current_batch) == self.batch_size:
                batches.append(current_batch)
                current_batch = []
                seen_courses = set()

        # Place deffered indices into remaining batches while also preserving uniqueness of course_ids within each batch
        for idx in deferred:
            cid = self.course_ids[idx]
            if cid not in seen_courses:
                current_batch.append(idx)
                seen_courses.add(cid)
                if len(current_batch) == self.batch_size:
                    batches.append(current_batch)
                    current_batch = []
                    seen_courses = set()

        if current_batch and not self.drop_last:
            batches.append(current_batch)

        for batch in batches:
            yield batch

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.course_ids) // self.batch_size
        else:
            return (len(self.course_ids) + self.batch_size - 1) // self.batch_size

def make_collate_fn(tokenizer: AutoTokenizer):
        """Build a dynamic collate function for (query, course) batches."""

        def collate_fn(batch: list[dict[str, str]]) -> dict:
            queries = [item["query"] for item in batch]
            courses = [item["course"] for item in batch]
            course_ids = [item["course_id"] for item in batch]

            query_enc = tokenizer(
                queries,
                padding=True,
                truncation=True,
                max_length=QUERY_MAX_LEN,
                return_tensors="pt",
            )
            course_enc = tokenizer(
                courses,
                padding=True,
                truncation=True,
                max_length=COURSE_MAX_LEN,
                return_tensors="pt",
            )
            return {
                "query_inputs": query_enc,
                "course_inputs": course_enc,
                "course_ids": course_ids
            }

        return collate_fn

def encode_batch(model: AutoModel, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    """Forward pass -> masked mean pooling -> L2 normalization"""
    outputs = model(**inputs)
    pooled = mean_pooling(outputs.last_hidden_state, inputs["attention_mask"])
    return F.normalize(pooled, p=2, dim=1)

def contrastive_loss(query_embs: torch.Tensor, course_embs: torch.Tensor, scale: float = 20.0) -> torch.Tensor:
    """Symmetric multiple negatiives ranking loss (InfoNCE) with in batch negatives"""
    logits = (query_embs @ course_embs.T) * scale
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_q2c = F.cross_entropy(logits, labels)
    loss_c2q = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_q2c + loss_c2q)

@torch.no_grad()
def compute_val_loss(model: AutoModel, val_loader: DataLoader, device: torch.device, scale: float = 20.0) -> float:
    """Computes average contrastive loss over the validation loader"""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    for batch in val_loader:
        q_in = {k: v.to(device) for k, v in batch["query_inputs"].items()}
        c_in = {k: v.to(device) for k, v in batch["course_inputs"].items()}
        q_embs = encode_batch(model, q_in)
        c_embs = encode_batch(model, c_in)
        loss = contrastive_loss(q_embs, c_embs, scale=scale)
        total_loss += float(loss.item())
        num_batches += 1
    return total_loss / max(num_batches, 1)

@torch.no_grad()
def evaluate_split(model: AutoModel, tokenizer: AutoTokenizer, device: torch.device, df: pd.DataFrame, desc: str, batch_size: int = 64) -> tuple[dict[str, float], np.ndarray]:
    """Evaluates retrieval metrics on a coursera split (validation or test)"""
    model.eval()
    corpus_df = (
        df[["course_id", "title", "level", "course_text"]]
        .drop_duplicates(subset=["course_id"])
        .sort_values("course_id")
        .reset_index(drop=True)
    )
    id_to_idx = {cid: idx for idx, cid in enumerate(corpus_df["course_id"])}
    targets = np.array([id_to_idx[cid] for cid in df["course_id"]], dtype=np.int64)

    q_embs = encode_texts(
        df["student_query"].tolist(),
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=QUERY_MAX_LEN,
        batch_size=batch_size,
        desc=f"Encoding {desc} queries"
    )
    c_embs = encode_texts(
        corpus_df["course_text"].tolist(),
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=COURSE_MAX_LEN,
        batch_size=batch_size,
        desc=f"Encoding {desc} courses"
    )
    sim_matrix = q_embs @ c_embs.T
    metrics = compute_retrieval_metrics(sim_matrix, targets)
    ranks = compute_ranks(sim_matrix, targets)
    return metrics, ranks

def plot_loss_curve(history: list[dict], out_path: Path) -> None:
    """Saves a 2-panel plot figure showing trai/val loss and validation retrieval metrics"""
    epochs = [h["epoch"] for h in history]
    train_losses = [h["train_loss"] for h in history]
    val_losses = [h["val_loss"] for h in history]
    val_mrr = [h["val_metrics"]["MRR@10"] for h in history]
    val_r5 = [h["val_metrics"]["Recall@5"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(epochs, train_losses, marker="o", label="Train Loss")
    ax1.plot(epochs, val_losses, marker="s", label="Validation Loss")
    ax1.set_title("Contrastive Loss per Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("InfoNCE Loss")
    ax1.set_xticks(epochs)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, val_mrr, marker="o", label="Val MRR@10")
    ax2.plot(epochs, val_r5, marker="s", label="Val Recall@5")
    ax2.set_title("Validation Retrieval Metrics")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_xticks(epochs)
    ax2.set_ylim(0, 1.0)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved training curve -> {out_path}")

def save_test_results(
        test_metrics: dict[str, float],
        test_ranks: np.ndarray,
        num_queries: int,
        num_corpus: int,
        config: dict
) -> None:
    """Saves fine-tuned model test-split metrics to results/first_model_metrics.{json, md}"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": config,
        "coursera_test": {
            "num_queries": int(num_queries),
            "num_corpus": int(num_corpus),
            **test_metrics,
            "median_rank": int(np.median(test_ranks)),
            "mean_rank": round(float(np.mean(test_ranks)), 2),
        },
    }
    json_path = RESULTS_DIR / "first_model_metrics.json"
    md_path = RESULTS_DIR / "first_model_metrics.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    t = payload["coursera_test"]
    md_lines = [
        "# Fine-Tuned DistilBERT — First Test-Split Results",
        "",
        "Generated automatically by `src/train.py`.",
        "",
        f"- **Base model:** `{config['base_model']}`",
        f"- **Seed:** `{config['seed']}` | **Epochs:** `{config['epochs']}` | **Batch size:** `{config['batch_size']}` | **LR:** `{config['lr']}`",
        f"- **Hardware:** `{config['device_name']}` | **Training time:** `{config['train_seconds']}s`",
        "",
        f"## Coursera Test Split ({num_queries:,} queries / {num_corpus:,} unique courses)",
        "",
        "| Model | Recall@1 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Median Rank | Mean Rank |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Fine-tuned `{config['base_model']}` | {t['Recall@1']:.4f} | {t['Recall@5']:.4f} | "
        f"{t['Recall@10']:.4f} | {t['MRR@10']:.4f} | {t['NDCG@10']:.4f} | "
        f"{t['median_rank']} | {t['mean_rank']:.1f} |",
        "",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Saved test metrics -> {json_path} and {md_path}")

def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = get_device()
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    use_amp = device.type == "cuda"

    print("=" * 64)
    print(f"TRAINING CourseMatch Bi-Encoder ({BASE_MODEL_NAME})")
    print(f"Device: {device_name} | AMP FP16: {use_amp} | Seed: {args.seed}")
    print("=" * 64)

    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)
    test_df = pd.read_csv(TEST_PATH)

    if args.smoke_test:
        print("[SMOKE TEST MODE] Using tiny subsets (64 train / 32 val / 32 test).")
        train_df = train_df.head(64).reset_index(drop=True)
        val_df = val_df.head(32).reset_index(drop=True)
        test_df = test_df.head(32).reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    model = AutoModel.from_pretrained(BASE_MODEL_NAME).to(device)
    collate_fn = make_collate_fn(tokenizer)

    train_dataset = CoursePairDataset(train_df)
    train_sampler = UniqueCourseBatchSampler(
        train_dataset.course_ids,
        batch_size=args.batch_size,
        seed=args.seed,
        drop_last=True
    )
    train_loader = DataLoader(
        train_dataset, batch_sampler=train_sampler, collate_fn=collate_fn
    )

    val_dataset = CoursePairDataset(val_df)
    val_sampler = UniqueCourseBatchSampler(
        val_dataset.course_ids,
        batch_size=args.batch_size,
        seed=args.seed,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset, batch_sampler=val_sampler, collate_fn=collate_fn
    )

    total_steps = max(len(train_loader) * args.epochs, 1)
    warmup_steps = int(0.10 * total_steps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_mrr = -1.0
    history: list[dict] = []
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_sampler.set_epoch(epoch)
        running_loss = 0.0
        steps = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", unit="batch")
        for batch in pbar:
            optimizer.zero_grad(set_to_none=True)
            q_in = {k: v.to(device) for k, v in batch["query_inputs"].items()}
            c_in = {k: v.to(device) for k, v in batch["course_inputs"].items()}

            with torch.amp.autocast("cuda", enabled=use_amp):
                q_embs = encode_batch(model, q_in)
                c_embs = encode_batch(model, c_in)
                loss = contrastive_loss(q_embs, c_embs, scale=args.scale)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += float(loss.item())
            steps += 1
            pbar.set_postfix(loss=f"{running_loss / steps:.4f}")

        avg_train_loss = running_loss / max(steps, 1)
        val_loss = compute_val_loss(model, val_loader, device, scale=args.scale)
        val_metrics, _ = evaluate_split(
            model, tokenizer, device, val_df, desc=f"val (ep {epoch})"
        )

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_metrics": val_metrics,
        }
        history.append(epoch_record)
        print(
            f"Epoch {epoch}/{args.epochs} | train_loss={avg_train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_MRR@10={val_metrics['MRR@10']:.4f} | "
            f"val_Recall@1={val_metrics['Recall@1']:.4f} | val_Recall@5={val_metrics['Recall@5']:.4f}"
        )

        if val_metrics["MRR@10"] > best_val_mrr:
            best_val_mrr = val_metrics["MRR@10"]
            if not args.smoke_test:
                BEST_MODEL_DIR.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(BEST_MODEL_DIR)
                tokenizer.save_pretrained(BEST_MODEL_DIR)
                print(
                    f"  -> New best checkpoint saved to {BEST_MODEL_DIR} "
                    f"(val_MRR@10={best_val_mrr:.4f})"
                )

    train_seconds = round(time.perf_counter() - t0, 1)
    print(f"\nTraining finished in {train_seconds}s on {device_name}.")

    if args.smoke_test:
        print("[SMOKE TEST PASSED] Skipping overwriting saved results/models.")
        return

    config = {
        "base_model": BASE_MODEL_NAME,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "scale": args.scale,
        "query_max_len": QUERY_MAX_LEN,
        "course_max_len": COURSE_MAX_LEN,
        "device_name": device_name,
        "train_seconds": train_seconds,
        "best_val_mrr10": best_val_mrr,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    history_path = RESULTS_DIR / "training_history.json"
    history_path.write_text(
        json.dumps({"config": config, "history": history}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved training history -> {history_path}")
    plot_loss_curve(history, RESULTS_DIR / "loss_curve.png")

    best_model = AutoModel.from_pretrained(BEST_MODEL_DIR).to(device)
    test_metrics, test_ranks = evaluate_split(
        best_model, tokenizer, device, test_df, desc="Coursera test"
    )
    print("\n[Fine-Tuned DistilBERT] — Coursera Test Split (In-Domain)")
    for k, v in test_metrics.items():
        print(f"  {k:10s}: {v:.4f}")
    print(
        f"  Median rank: {int(np.median(test_ranks))} | "
        f"Mean rank: {float(np.mean(test_ranks)):.1f}"
    )

    save_test_results(
        test_metrics,
        test_ranks,
        num_queries=len(test_df),
        num_corpus=test_df["course_id"].nunique(),
        config=config,
    )

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune CourseMatch DistilBERT bi-encoder."
    )
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--scale", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a tiny 1-epoch sanity check on CPU without overwriting saved results.",
    )
    return parser.parse_args()

if __name__ == "__main__":
    train(parse_args())