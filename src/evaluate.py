"""Full evaluation of CourseMatch across in-domain (coursera) and external (UIUC) benchmarks.

Compares three retrieval models side by side:
    1. TF-IDF (1-2 grams, sublinear TF) + cosine similarity
    2. Untuned distilbert-base-uncased
    3. Fine-tuned distilbert loaded from Hugging Face Hub (alperenkvc/coursematch-distilbert)

Usage: python src/evaluate.py
"""

import matplotlib
from torch import cat
matplotlib.use("Agg")  # Use non-interactive backend for matplotlib
import matplotlib.pyplot as plt

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Ensures imports work whether invoked as `python src/evaluate.py` or `python -m src.evaluate`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baseline import load_coursera_test, load_uiuc_external
from src.encoder import (
    BASE_MODEL_NAME,
    COURSE_MAX_LEN,
    QUERY_MAX_LEN,
    encode_texts,
    load_encoder,
)
from src.metrics import compute_ranks, compute_retrieval_metrics


RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_FINETUNED_MODEL = "alperenkvc/coursematch-distilbert"

EVAL_JSON = RESULTS_DIR / "evaluation_summary.json"
EVAL_MD = RESULTS_DIR / "evaluation_summary.md"

COMPARISON_PLOT = RESULTS_DIR / "model_comparison.png"
ERROR_ANALYSIS_MD = RESULTS_DIR / "error_analysis.md"

def score_tfidf(
        queries_df: pd.DataFrame,
        corpus_df: pd.DataFrame, # refwrs to courses dataframe
        target_indices: np.ndarray
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Computes TF-IDF similarity matrix, retrieval metrics, and per-query ranks"""
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=50_000
    )
    corpus_mat = vectorizer.fit_transform(corpus_df["course_text"])
    query_mat = vectorizer.transform(queries_df["student_query"])
    sim_matrix = cosine_similarity(query_mat, corpus_mat)
    metrics = compute_retrieval_metrics(sim_matrix, target_indices)
    ranks = compute_ranks(sim_matrix, target_indices)
    return metrics, ranks, sim_matrix

def score_dense(
        queries_df: pd.DataFrame,
        corpus_df: pd.DataFrame,
        target_indices: np.ndarray,
        model,
        tokenizer,
        device,
        label: str,
        batch_size: int = 64 # No stored gradients and queries/courses are encoded seperately, so it is safe to use a larger batch size than training (32), while producing the exact same embeddings and metrics 
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Computes dense bi-encoder similarity matrix, retrieval metrics, and ranks"""
    q_embs = encode_texts(
        queries_df["student_query"].tolist(),
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=QUERY_MAX_LEN,
        batch_size=batch_size,
        desc=f"[{label}] queries"
    )
    c_embs = encode_texts(
        corpus_df["course_text"].tolist(),
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=COURSE_MAX_LEN,
        batch_size=batch_size,
        desc=f"[{label}] courses"
    )
    sim_matrix = q_embs @ c_embs.T
    metrics = compute_retrieval_metrics(sim_matrix, target_indices)
    ranks = compute_ranks(sim_matrix, target_indices)
    return metrics, ranks, sim_matrix

def format_entry(
        metrics: dict[str, float],
        ranks: np.ndarray,
        num_queries: int,
        num_corpus: int,
) -> dict:
    return {
        "num_queries": int(num_queries),
        "num_corpus": int(num_corpus),
        **metrics,
        "median_rank": int(np.median(ranks)),
        "mean_rank": round(float(np.mean(ranks)), 2)
    }

def compute_uiuc_category_breakdown(
        uiuc_q: pd.DataFrame,
        sim_by_model: dict[str, np.ndarray],
        uiuc_targets: np.ndarray
) -> dict[str, dict]:
    """Computes Recall@1, Recall@6, and MRR@10 per UIUC subject category"""
    breakdown: dict[str, dict] = {}
    for category, group in uiuc_q.groupby("category", sort=True):
        idxs = group.index.to_numpy()
        cat_targets = uiuc_targets[idxs]
        cat_entry = {"num_queries": int(len(idxs)), "models": {}}
        for model_key, sim_mat in sim_by_model.items():
            m = compute_retrieval_metrics(sim_mat[idxs], cat_targets)
            cat_entry["models"][model_key] = {
                "Recall@1": m["Recall@1"],
                "Recall@5": m["Recall@5"],
                "MRR@10": m["MRR@10"]
            }
        breakdown[str(category)] = cat_entry
    return breakdown

def save_evaluation_summary(summary: dict) -> None:
    """Saves full 3 model comparison and UIUC category breakdown to results/"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    model_labels = [
        ("TF-IDF (1-2 grams)", "tfidf"),
        (f"Untuned `{BASE_MODEL_NAME}`", "untuned_distilbert"),
        (f"**Fine-tuned `{summary['config']['finetuned_model']}`**", "finetuned_distilbert"),
    ]

    def make_table(split_key: str) -> list[str]:
        rows = [
            "| Model | Recall@1 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Median Rank | Mean Rank |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for label, key in model_labels:
            m = summary["datasets"][split_key]["models"][key]
            rows.append(
                f"| {label} | {m['Recall@1']:.4f} | {m['Recall@5']:.4f} | "
                f"{m['Recall@10']:.4f} | {m['MRR@10']:.4f} | {m['NDCG@10']:.4f} | "
                f"{m['median_rank']} | {m['mean_rank']:.1f} |"
            )
        return rows

    c_info = summary["datasets"]["coursera_test"]
    u_info = summary["datasets"]["uiuc_external"]

    lines = [
        "# Full Evaluation Summary (In Domain & External)",
        "",
        "Generated automatically by `src/evaluate.py`",
        "",
        f"- **Fine-tuned model:** [`{summary['config']['finetuned_model']}`](https://huggingface.co/{summary['config']['finetuned_model']})",
        f"- **Device:** `{summary['config']['device']}` | **Total eval time:** `{summary['config']['eval_seconds']}s`",
        "",
        f"## 1. Coursera Test Split — In-Domain ({c_info['num_queries']:,} queries / {c_info['num_corpus']:,} unique courses)",
        "",
        *make_table("coursera_test"),
        "",
        f"## 2. UIUC Course Catalog — External ({u_info['num_queries']:,} queries / {u_info['num_corpus']:,} unique courses)",
        "",
        *make_table("uiuc_external"),
        "",
        "## 3. External UIUC Breakdown by Subject Category (MRR@10 / Recall@5)",
        "",
        "| Category | Queries | TF-IDF MRR@10 (R@5) | Untuned DistilBERT MRR@10 (R@5) | Fine-Tuned DistilBERT MRR@10 (R@5) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for cat, info in summary["uiuc_category_breakdown"].items():
        tm = info["models"]["tfidf"]
        um = info["models"]["untuned_distilbert"]
        fm = info["models"]["finetuned_distilbert"]
        lines.append(
            f"| {cat} | {info['num_queries']} | "
            f"{tm['MRR@10']:.3f} ({tm['Recall@5']:.2f}) | "
            f"{um['MRR@10']:.3f} ({um['Recall@5']:.2f}) | "
            f"**{fm['MRR@10']:.3f} ({fm['Recall@5']:.2f})** |"
        )
    lines.append("")

    EVAL_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved full evaluation summary -> {EVAL_JSON} and {EVAL_MD}")

def plot_model_comparison(summary: dict, out_path: Path) -> None:
    """Saves a bar chart comparing all models on coursera and UIUC datasets"""
    metric_names = ["Recall@1", "Recall@5", "Recall@10", "MRR@10", "NDCG@10"]
    models = [
        ("TF-IDF", "tfidf"),
        ("Untuned DistilBERT", "untuned_distilbert"),
        ("Fine-Tuned DistilBERT", "finetuned_distilbert"),
    ]
    panels = [
        ("coursera_test", "Coursera Test (In-Domain: 1,249 queries / 676 courses)"),
        ("uiuc_external", "UIUC Catalog (External: 50 queries / 3,577 courses)"),
    ]

    x = np.arange(len(metric_names))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (split_key, title) in zip(axes, panels):
        for i, (label, key) in enumerate(models):
            vals = [summary["datasets"][split_key]["models"][key][m] for m in metric_names]
            bars = ax.bar(x + (i - 1) * width, vals, width, label=label)
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.015,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        ax.set_title(title, fontsize=10.5)
        ax.set_xticks(x)
        ax.set_xticklabels(metric_names)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)

    axes[0].set_ylabel("Score")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved model comparison chart -> {out_path}")

def save_error_analysis(
    coursera_q: pd.DataFrame,
    coursera_corpus: pd.DataFrame,
    coursera_targets: np.ndarray,
    ft_c_ranks: np.ndarray,
    tfidf_c_ranks: np.ndarray,
    ft_c_sim: np.ndarray,
    uiuc_q: pd.DataFrame,
    uiuc_corpus: pd.DataFrame,
    uiuc_targets: np.ndarray,
    ft_u_ranks: np.ndarray,
    tfidf_u_ranks: np.ndarray,
    ft_u_sim: np.ndarray,
    out_path: Path
) -> None:
    """Exports error analysis (misses and semantic wins) to results/error_analysis.md"""
    lines: list[str] = [
        "# Error Analysis",
        "",
        "Generated automatically by `src/evaluate.py` to support error analysis in `report/report.md`.",
        "",
        "---",
        "",
        "## 1. Hardest Misses on Coursera Test (In-Domain)",
        "",
    ]

    # top 8 worst-ranked coursera queries for fine-tuned DistilBERT
    worst_c = np.argsort(-ft_c_ranks)[:8]
    for rank_i, q_idx in enumerate(worst_c, start=1):
        query = coursera_q.loc[q_idx, "student_query"]
        true_idx = coursera_targets[q_idx]
        true_title = coursera_corpus.loc[true_idx, "title"]
        predicted_idx = int(np.argmax(ft_c_sim[q_idx]))
        predicted_title = coursera_corpus.loc[predicted_idx, "title"]
        predicted_score = float(ft_c_sim[q_idx, predicted_idx])
        true_score = float(ft_c_sim[q_idx, true_idx])

        lines.extend([
            f"### Coursera Miss #{rank_i} (Fine-Tuned Rank: `{int(ft_c_ranks[q_idx])}` | TF-IDF Rank: `{int(tfidf_c_ranks[q_idx])}`)",
            f"- **Query:** `{query}`",
            f"- **Ground-truth course:** `{true_title}` (cosine sim: `{true_score:.3f}`)",
            f"- **Top-1 predicted course:** `{predicted_title}` (cosine sim: `{predicted_score:.3f}`)",
            "",
        ])

    lines.extend([
        "---",
        "",
        "## 2. Hardest Misses on External UIUC Catalog",
        "",
    ])

    worst_u = [int(i) for i in np.argsort(-ft_u_ranks) if ft_u_ranks[i] > 1][:8]
    for rank_i, q_idx in enumerate(worst_u, start=1):
        qid = uiuc_q.loc[q_idx, "query_id"]
        category = uiuc_q.loc[q_idx, "category"]
        query = uiuc_q.loc[q_idx, "student_query"]
        true_idx = uiuc_targets[q_idx]
        true_label = f"{uiuc_corpus.loc[true_idx, 'course_code']} - {uiuc_corpus.loc[true_idx, 'title']}"
        predicted_idx = int(np.argmax(ft_u_sim[q_idx]))
        predicted_label = f"{uiuc_corpus.loc[predicted_idx, 'course_code']} - {uiuc_corpus.loc[predicted_idx, 'title']}"
        predicted_score = float(ft_u_sim[q_idx, predicted_idx])
        true_score = float(ft_u_sim[q_idx, true_idx])

        lines.extend([
            f"### UIUC Miss #{rank_i} — `{qid}` ({category}) | Fine-Tuned Rank: `{int(ft_u_ranks[q_idx])}` | TF-IDF Rank: `{int(tfidf_u_ranks[q_idx])}`",
            f"- **Query:** `{query}`",
            f"- **Ground-truth course:** `{true_label}` (cosine sim: `{true_score:.3f}`)",
            f"- **Top-1 predicted course:** `{predicted_label}` (cosine sim: `{predicted_score:.3f}`)",
            "",
        ])

    lines.extend([
        "---",
        "",
        "## 3. Semantic Wins on External UIUC (Where Fine-Tuned DistilBERT Beat TF-IDF)",
        "",
    ])

    # sort by largest rank improvement of fine-tuned over TF-IDF
    rank_gain = tfidf_u_ranks - ft_u_ranks
    win_indices = [int(i) for i in np.argsort(-rank_gain) if rank_gain[i] > 0][:8]
    for win_i, q_idx in enumerate(win_indices, start=1):
        qid = uiuc_q.loc[q_idx, "query_id"]
        cat = uiuc_q.loc[q_idx, "category"]
        query = uiuc_q.loc[q_idx, "student_query"]
        true_idx = uiuc_targets[q_idx]
        true_label = f"{uiuc_corpus.loc[true_idx, 'course_code']} - {uiuc_corpus.loc[true_idx, 'title']}"

        lines.extend([
            f"### UIUC Semantic Win #{win_i} — `{qid}` ({cat}) | Fine-Tuned Rank: `{int(ft_u_ranks[q_idx])}` vs. TF-IDF Rank: `{int(tfidf_u_ranks[q_idx])}`",
            f"- **Query:** `{query}`",
            f"- **Ground-truth course:** `{true_label}`",
            "",
        ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved error analysis -> {out_path}")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CourseMatch models")
    parser.add_argument("--model-id", type=str, default=DEFAULT_FINETUNED_MODEL)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    coursera_q, coursera_corpus, coursera_targets = load_coursera_test()
    uiuc_q, uiuc_corpus, uiuc_targets = load_uiuc_external()

    print("=" * 64)
    print("1/3 EVALUATING TF-IDF LEXICAL BASELINE")
    print("=" * 64)
    tfidf_c_metrics, tfidf_c_ranks, tfidf_c_sim = score_tfidf(
        coursera_q, coursera_corpus, coursera_targets
    )
    tfidf_u_metrics, tfidf_u_ranks, tfidf_u_sim = score_tfidf(
        uiuc_q, uiuc_corpus, uiuc_targets
    )

    print("\n" + "=" * 64)
    print(f"2/3 EVALUATING UNTUNED {BASE_MODEL_NAME}")
    print("=" * 64)
    base_model, base_tokenizer, device = load_encoder(BASE_MODEL_NAME)
    untuned_c_metrics, untuned_c_ranks, untuned_c_sim = score_dense(
        coursera_q, coursera_corpus, coursera_targets, base_model, base_tokenizer, device, "Untuned coursera", args.batch_size
    )
    untuned_u_metrics, untuned_u_ranks, untuned_u_sim = score_dense(
        uiuc_q, uiuc_corpus, uiuc_targets, base_model, base_tokenizer, device, "Untuned UIUC", args.batch_size
    )
    del base_model

    print("\n" + "=" * 64)
    print(f"3/3 EVALUATING FINE-TUNED {args.model_id}")
    print("=" * 64)
    ft_model, ft_tokenizer, device = load_encoder(args.model_id)
    ft_c_metrics, ft_c_ranks, ft_c_sim = score_dense(
        coursera_q, coursera_corpus, coursera_targets, ft_model, ft_tokenizer, device, "Fine-tuned Coursera", args.batch_size
    )
    ft_u_metrics, ft_u_ranks, ft_u_sim = score_dense(
        uiuc_q, uiuc_corpus, uiuc_targets, ft_model, ft_tokenizer, device, "Fine-tuned UIUC", args.batch_size
    )

    elapsed = round(time.perf_counter() - t0, 1)

    category_breakdown = compute_uiuc_category_breakdown(
        uiuc_q,
        {
            "tfidf": tfidf_u_sim,
            "untuned_distilbert": untuned_u_sim,
            "finetuned_distilbert": ft_u_sim
        },
        uiuc_targets
    )

    summary = {
        "config": {
            "base_model": BASE_MODEL_NAME,
            "finetuned_model": args.model_id,
            "query_max_len": QUERY_MAX_LEN,
            "course_max_len": COURSE_MAX_LEN,
            "device": str(device),
            "eval_seconds": elapsed,
        },
        "datasets": {
            "coursera_test": {
                "num_queries": int(len(coursera_q)),
                "num_corpus": int(len(coursera_corpus)),
                "models": {
                    "tfidf": format_entry(tfidf_c_metrics, tfidf_c_ranks, len(coursera_q), len(coursera_corpus)),
                    "untuned_distilbert": format_entry(untuned_c_metrics, untuned_c_ranks, len(coursera_q), len(coursera_corpus)),
                    "finetuned_distilbert": format_entry(ft_c_metrics, ft_c_ranks, len(coursera_q), len(coursera_corpus)),
                },
            },
            "uiuc_external": {
                "num_queries": int(len(uiuc_q)),
                "num_corpus": int(len(uiuc_corpus)),
                "models": {
                    "tfidf": format_entry(tfidf_u_metrics, tfidf_u_ranks, len(uiuc_q), len(uiuc_corpus)),
                    "untuned_distilbert": format_entry(untuned_u_metrics, untuned_u_ranks, len(uiuc_q), len(uiuc_corpus)),
                    "finetuned_distilbert": format_entry(ft_u_metrics, ft_u_ranks, len(uiuc_q), len(uiuc_corpus)),
                },
            },
        },
        "uiuc_category_breakdown": category_breakdown
    }

    save_evaluation_summary(summary)
    plot_model_comparison(summary, COMPARISON_PLOT)
    save_error_analysis(
        coursera_q,
        coursera_corpus,
        coursera_targets,
        ft_c_ranks,
        tfidf_c_ranks,
        ft_c_sim,
        uiuc_q,
        uiuc_corpus,
        uiuc_targets,
        ft_u_ranks,
        tfidf_u_ranks,
        ft_u_sim,
        ERROR_ANALYSIS_MD,
    )
    print(f"\nDone in {elapsed}s on {device}")

if __name__ == "__main__":
    main()