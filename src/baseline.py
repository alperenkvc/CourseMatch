"""Baseline retrieval evaluation for CourseMatch.

Implements two baselines:
    1. Lexical baseline: TF-IDF (1-2 grams, sublinear TF) + Cosine Similarity
    2. Pretrained zero-shot baseline: untuned `distilbert-base-uncased` with
       masked mean pooling + Cosine Similarity

Evaluated on:
    1. In-domain Coursera test split (1,249 queries over 676 unique held-out courses)
    2. External UIUC university catalog (50 curated queries over 3,577 unique courses)

Usage:
    python src/baseline.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Ensure imports work whether invoked as `python src/baseline.py` or `python -m src.baseline`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.encoder import (
    BASE_MODEL_NAME,
    COURSE_MAX_LEN,
    QUERY_MAX_LEN,
    encode_texts,
    load_encoder,
)
from src.metrics import compute_ranks, compute_retrieval_metrics


PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "results"
COURSERA_TEST_PATH = PROCESSED_DIR / "coursera_test.csv"
UIUC_CATALOG_PATH = PROCESSED_DIR / "uiuc_clean.csv"
UIUC_EVAL_PATH = PROCESSED_DIR / "uiuc_eval.csv"
BASELINE_JSON = RESULTS_DIR / "baseline_metrics.json"
BASELINE_MD = RESULTS_DIR / "baseline_metrics.md"


def load_coursera_test() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Load Coursera test queries, unique candidate test courses, and target indices."""
    queries_df = pd.read_csv(COURSERA_TEST_PATH)
    corpus_df = (
        queries_df[["course_id", "title", "level", "course_text"]]
        .drop_duplicates(subset=["course_id"])
        .sort_values("course_id")
        .reset_index(drop=True)
    )
    id_to_idx = {cid: idx for idx, cid in enumerate(corpus_df["course_id"])}
    target_indices = np.array(
        [id_to_idx[cid] for cid in queries_df["course_id"]], dtype=np.int64
    )
    return queries_df, corpus_df, target_indices


def load_uiuc_external() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Load external UIUC evaluation queries, full UIUC catalog, and target indices."""
    corpus_df = pd.read_csv(UIUC_CATALOG_PATH).reset_index(drop=True)
    queries_df = pd.read_csv(UIUC_EVAL_PATH).reset_index(drop=True)
    id_to_idx = {cid: idx for idx, cid in enumerate(corpus_df["course_id"])}
    target_indices = np.array(
        [id_to_idx[cid] for cid in queries_df["course_id"]], dtype=np.int64
    )
    return queries_df, corpus_df, target_indices


def evaluate_tfidf_baseline(
    queries_df: pd.DataFrame,
    corpus_df: pd.DataFrame,
    target_indices: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
    """Fit an unsupervised TF-IDF index on the candidate catalog and score all queries."""
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=50_000,
    )
    corpus_matrix = vectorizer.fit_transform(corpus_df["course_text"])
    query_matrix = vectorizer.transform(queries_df["student_query"])

    sim_matrix = cosine_similarity(query_matrix, corpus_matrix)
    metrics = compute_retrieval_metrics(sim_matrix, target_indices)
    ranks = compute_ranks(sim_matrix, target_indices)
    return metrics, ranks


def evaluate_distilbert_baseline(
    queries_df: pd.DataFrame,
    corpus_df: pd.DataFrame,
    target_indices: np.ndarray,
    model,
    tokenizer,
    device,
    dataset_tag: str,
    batch_size: int = 64,
) -> tuple[dict[str, float], np.ndarray]:
    """Encode queries and courses with untuned DistilBERT and score via cosine similarity."""
    query_embs = encode_texts(
        queries_df["student_query"].tolist(),
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=QUERY_MAX_LEN,
        batch_size=batch_size,
        desc=f"Encoding {dataset_tag} queries",
    )
    corpus_embs = encode_texts(
        corpus_df["course_text"].tolist(),
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=COURSE_MAX_LEN,
        batch_size=batch_size,
        desc=f"Encoding {dataset_tag} courses",
    )
    # Embeddings are L2-normalized, so inner product == cosine similarity
    sim_matrix = query_embs @ corpus_embs.T
    metrics = compute_retrieval_metrics(sim_matrix, target_indices)
    ranks = compute_ranks(sim_matrix, target_indices)
    return metrics, ranks


def print_metrics_block(
    model_name: str,
    dataset_label: str,
    num_queries: int,
    num_corpus: int,
    metrics: dict[str, float],
    ranks: np.ndarray,
) -> None:
    print(f"\n[{model_name}] — {dataset_label}")
    print(f"  Queries: {num_queries:,} | Candidate courses: {num_corpus:,}")
    for key, val in metrics.items():
        print(f"  {key:10s}: {val:.4f}")
    print(f"  Median rank: {int(np.median(ranks))} | Mean rank: {float(np.mean(ranks)):.1f}")


def format_result_entry(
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
        "mean_rank": round(float(np.mean(ranks)), 2),
    }


def save_baseline_results(results: dict) -> None:
    """Save side-by-side baseline comparison to results/baseline_metrics.{json,md}."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    BASELINE_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    def build_table(split_key: str) -> list[str]:
        rows = [
            "| Model | Recall@1 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Median Rank | Mean Rank |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for label, model_key in [
            ("TF-IDF (1-2 grams, sublinear TF)", "tfidf"),
            (f"Untuned `{BASE_MODEL_NAME}` (mean pooling)", "untuned_distilbert"),
        ]:
            m = results["datasets"][split_key]["models"][model_key]
            rows.append(
                f"| {label} | {m['Recall@1']:.4f} | {m['Recall@5']:.4f} | "
                f"{m['Recall@10']:.4f} | {m['MRR@10']:.4f} | {m['NDCG@10']:.4f} | "
                f"{m['median_rank']} | {m['mean_rank']:.1f} |"
            )
        return rows

    c_info = results["datasets"]["coursera_test"]
    u_info = results["datasets"]["uiuc_external"]
    md_lines = [
        "# Baseline Retrieval Results",
        "",
        "Generated automatically by `src/baseline.py`.",
        "",
        f"- **Encoder config:** `{BASE_MODEL_NAME}`, masked mean pooling, L2-normalized embeddings (`query_max_len={QUERY_MAX_LEN}`, `course_max_len={COURSE_MAX_LEN}`, device=`{results['config']['device']}`)",
        "- **Lexical config:** `TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2), sublinear_tf=True, max_features=50000)`",
        "",
        f"## 1. Coursera Test Split — In-Domain ({c_info['num_queries']:,} queries / {c_info['num_corpus']:,} unique courses)",
        "",
        *build_table("coursera_test"),
        "",
        f"## 2. UIUC Course Catalog — External ({u_info['num_queries']:,} queries / {u_info['num_corpus']:,} unique courses)",
        "",
        *build_table("uiuc_external"),
        "",
    ]
    BASELINE_MD.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nSaved baseline metrics -> {BASELINE_JSON} and {BASELINE_MD}")


def main() -> None:
    coursera_q, coursera_corpus, coursera_targets = load_coursera_test()
    uiuc_q, uiuc_corpus, uiuc_targets = load_uiuc_external()

    print("=" * 64)
    print("BASELINE 1: TF-IDF (1-2 grams, sublinear TF) + Cosine Sim")
    print("=" * 64)

    tfidf_c_metrics, tfidf_c_ranks = evaluate_tfidf_baseline(
        coursera_q, coursera_corpus, coursera_targets
    )
    print_metrics_block(
        "TF-IDF",
        "Coursera Test Split (In-Domain)",
        len(coursera_q),
        len(coursera_corpus),
        tfidf_c_metrics,
        tfidf_c_ranks,
    )

    tfidf_u_metrics, tfidf_u_ranks = evaluate_tfidf_baseline(
        uiuc_q, uiuc_corpus, uiuc_targets
    )
    print_metrics_block(
        "TF-IDF",
        "UIUC Course Catalog (External)",
        len(uiuc_q),
        len(uiuc_corpus),
        tfidf_u_metrics,
        tfidf_u_ranks,
    )

    print("\n" + "=" * 64)
    print(f"BASELINE 2: Untuned {BASE_MODEL_NAME} (Mean Pooling)")
    print("=" * 64)

    t0 = time.perf_counter()
    model, tokenizer, device = load_encoder(BASE_MODEL_NAME)
    print(f"Loaded {BASE_MODEL_NAME} on device: {device}")

    db_c_metrics, db_c_ranks = evaluate_distilbert_baseline(
        coursera_q,
        coursera_corpus,
        coursera_targets,
        model=model,
        tokenizer=tokenizer,
        device=device,
        dataset_tag="Coursera test",
    )
    print_metrics_block(
        "Untuned DistilBERT",
        "Coursera Test Split (In-Domain)",
        len(coursera_q),
        len(coursera_corpus),
        db_c_metrics,
        db_c_ranks,
    )

    db_u_metrics, db_u_ranks = evaluate_distilbert_baseline(
        uiuc_q,
        uiuc_corpus,
        uiuc_targets,
        model=model,
        tokenizer=tokenizer,
        device=device,
        dataset_tag="UIUC external",
    )
    print_metrics_block(
        "Untuned DistilBERT",
        "UIUC Course Catalog (External)",
        len(uiuc_q),
        len(uiuc_corpus),
        db_u_metrics,
        db_u_ranks,
    )

    elapsed = time.perf_counter() - t0
    print(f"\nUntuned DistilBERT evaluation completed in {elapsed:.1f}s on {device}.")

    results = {
        "config": {
            "base_model": BASE_MODEL_NAME,
            "query_max_len": QUERY_MAX_LEN,
            "course_max_len": COURSE_MAX_LEN,
            "device": str(device),
            "distilbert_eval_seconds": round(elapsed, 2),
        },
        "datasets": {
            "coursera_test": {
                "num_queries": int(len(coursera_q)),
                "num_corpus": int(len(coursera_corpus)),
                "models": {
                    "tfidf": format_result_entry(
                        tfidf_c_metrics,
                        tfidf_c_ranks,
                        len(coursera_q),
                        len(coursera_corpus),
                    ),
                    "untuned_distilbert": format_result_entry(
                        db_c_metrics,
                        db_c_ranks,
                        len(coursera_q),
                        len(coursera_corpus),
                    ),
                },
            },
            "uiuc_external": {
                "num_queries": int(len(uiuc_q)),
                "num_corpus": int(len(uiuc_corpus)),
                "models": {
                    "tfidf": format_result_entry(
                        tfidf_u_metrics,
                        tfidf_u_ranks,
                        len(uiuc_q),
                        len(uiuc_corpus),
                    ),
                    "untuned_distilbert": format_result_entry(
                        db_u_metrics,
                        db_u_ranks,
                        len(uiuc_q),
                        len(uiuc_corpus),
                    ),
                },
            },
        },
    }
    save_baseline_results(results)


if __name__ == "__main__":
    main()
