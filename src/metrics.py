"""Reusable retrieval evaluation metrics for CourseMatch.

Computes standard ranking metrics for single-target query-to-course retrieval:
    - Recall@1, Recall@5, Recall@10
    - MRR@10 (Mean Reciprocal Rank at 10)
    - NDCG@10 (Normalized Discounted Cumulative Gain at 10)

Usage (self-test):
    python src/metrics.py
"""

import math
import numpy as np


def compute_ranks(sim_matrix: np.ndarray, target_indices: np.ndarray) -> np.ndarray:
    """Return 1-based rank of each query's ground-truth course in descending similarity order.

    Args:
        sim_matrix: Array of shape (num_queries, num_corpus) with similarity scores.
        target_indices: Integer array of shape (num_queries,) with each query's target
            column index in `sim_matrix`.

    Returns:
        Integer array of shape (num_queries,) containing 1-based ranks (1 = best).
    """
    sim_matrix = np.asarray(sim_matrix, dtype=np.float64)
    target_indices = np.asarray(target_indices, dtype=np.int64)

    if sim_matrix.ndim != 2:
        raise ValueError(f"Expected 2D sim_matrix, got shape {sim_matrix.shape}")
    if len(target_indices) != sim_matrix.shape[0]:
        raise ValueError(
            f"target_indices length ({len(target_indices)}) must match "
            f"number of queries ({sim_matrix.shape[0]})"
        )

    # Sort each row descending by similarity (stable sort for deterministic tie handling)
    sorted_indices = np.argsort(-sim_matrix, axis=1, kind="mergesort")
    matches = sorted_indices == target_indices[:, None]
    ranks = np.argmax(matches, axis=1) + 1  # 1-based rank
    return ranks.astype(np.int64)


def compute_retrieval_metrics(
    sim_matrix: np.ndarray,
    target_indices: np.ndarray,
    ks: tuple[int, ...] = (1, 5, 10),
    cutoff: int = 10,
) -> dict[str, float]:
    """Compute Recall@k, MRR@cutoff, and NDCG@cutoff from a query-corpus similarity matrix."""
    ranks = compute_ranks(sim_matrix, target_indices)
    metrics: dict[str, float] = {}

    for k in ks:
        metrics[f"Recall@{k}"] = round(float(np.mean(ranks <= k)), 4)

    mrr_scores = np.where(ranks <= cutoff, 1.0 / ranks, 0.0)
    metrics[f"MRR@{cutoff}"] = round(float(np.mean(mrr_scores)), 4)

    # With a single binary relevant course per query, IDCG = 1 / log2(2) = 1.0,
    # so NDCG@cutoff simplifies to 1 / log2(rank + 1) when rank <= cutoff else 0.
    ndcg_scores = np.where(ranks <= cutoff, 1.0 / np.log2(ranks + 1.0), 0.0)
    metrics[f"NDCG@{cutoff}"] = round(float(np.mean(ndcg_scores)), 4)

    return metrics


def _run_self_test() -> None:
    """Verify metric formulas against hand-calculated expected values."""
    # 3 queries over 4 courses:
    #   Query 0 -> target 1 -> rank 1 (score 0.9)
    #   Query 1 -> target 2 -> rank 2 (score 0.7 vs 0.8)
    #   Query 2 -> target 0 -> rank 4 (outside cutoff=3)
    sim = np.array(
        [
            [0.2, 0.9, 0.5, 0.1],
            [0.1, 0.8, 0.7, 0.3],
            [0.05, 0.4, 0.6, 0.9],
        ]
    )
    targets = np.array([1, 2, 0])

    ranks = compute_ranks(sim, targets)
    assert ranks.tolist() == [1, 2, 4], f"Unexpected ranks: {ranks}"

    metrics = compute_retrieval_metrics(sim, targets, ks=(1, 2, 3), cutoff=3)
    expected_mrr = round((1.0 + 0.5 + 0.0) / 3.0, 4)
    expected_ndcg = round((1.0 + 1.0 / math.log2(3) + 0.0) / 3.0, 4)

    assert metrics["Recall@1"] == round(1 / 3, 4)
    assert metrics["Recall@2"] == round(2 / 3, 4)
    assert metrics["Recall@3"] == round(2 / 3, 4)
    assert metrics["MRR@3"] == expected_mrr
    assert metrics["NDCG@3"] == expected_ndcg

    print("Self-test passed!")
    print(f"  Ranks:   {ranks.tolist()}")
    print(f"  Metrics: {metrics}")


if __name__ == "__main__":
    _run_self_test()
