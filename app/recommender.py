"""Semantic course retrieval backend for the CourseMatch web app.

Loads the fine-tuned DistilBERT bi-encoder from Hugging Face hub, caches catalog embeddings under data/processed/ for fast CPU search, and ranks courses by cosine similarity with optional difficulty-level filtering.

Usage (CLI test & warms up the UIUC embedding cache):
    python app/recommender.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure imports work whether invoked as `python app/recommender.py` or from repo root
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.encoder import COURSE_MAX_LEN, QUERY_MAX_LEN, encode_texts, load_encoder

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_MODEL_ID = "alperenkvc/coursematch-distilbert"

CATALOG_SPECS = {
        "UIUC University Catalog": {
        "csv_path": PROCESSED_DIR / "uiuc_clean.csv",
        "cache_path": PROCESSED_DIR / "uiuc_embeddings.npy",
        "kind": "uiuc",
    },
    "Coursera Catalog": {
        "csv_path": PROCESSED_DIR / "coursera_clean.csv",
        "cache_path": PROCESSED_DIR / "coursera_embeddings.npy",
        "kind": "coursera",
    },
}

def _build_course_text_column(df: pd.DataFrame, kind: str) -> pd.Series:
    """Ensures every catalog has the exact Title | Level | Description text format"""
    if "course_text" in df.columns:
        return df["course_text"].fillna("").astype(str)
    if kind == "coursera":
        return(
            "Title: "
            + df["title"].fillna("").astype(str)
            + " | Level: "
            + df["level"].fillna("Unspecified").astype(str)
            + " | Description: "
            + df["description"].fillna("").astype(str)
        )
    raise ValueError(f"Unsupported catalog kind: {kind}")

class CourseRecommender:
    """Semantic lecture recommender backed by fine-tuned DistilBERT"""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, batch_size: int = 64) -> None:
        self.model_id = model_id
        self.batch_size = batch_size
        self.model, self.tokenizer, self.device = load_encoder(model_id)
        self._catalogs: dict[str, pd.DataFrame] = {}
        self._embeddings: dict[str, np.ndarray] = {}

    def _ensure_catalog_loaded(self, catalog_name: str) -> tuple[pd.DataFrame, np.ndarray]:
        """Loads catalog CSV and its cached embeddings (computes & caches on the first use)"""
        if catalog_name not in CATALOG_SPECS:
            raise ValueError(f"Unknown catalog: {catalog_name}")

        if catalog_name in self._catalogs and catalog_name in self._embeddings:
            return self._catalogs[catalog_name], self._embeddings[catalog_name]

        spec = CATALOG_SPECS[catalog_name]
        csv_path: Path = spec["csv_path"]
        cache_path: Path = spec["cache_path"]

        if not csv_path.exists():
            raise FileNotFoundError(
                f"Prepared catalog not found at {csv_path}. "
                "Please run `python data/download_data.py` and `python src/prepare_data.py` first."
            )

        df = pd.read_csv(csv_path).reset_index(drop=True)
        df["course_text"] = _build_course_text_column(df, spec["kind"])

        embeddings: np.ndarray | None = None
        if cache_path.exists():
            cached = np.load(cache_path)
            if cached.ndim == 2 and cached.shape[0] == len(df):
                embeddings = cached.astype(np.float32, copy=False)

        if embeddings is None:
            print(f"Building embedding cache for {catalog_name} ({len(df):,} courses)...")
            embeddings = encode_texts(
                df["course_text"].tolist(),
                model=self.model,
                tokenizer=self.tokenizer,
                device=self.device,
                max_length=COURSE_MAX_LEN,
                batch_size=self.batch_size,
                desc=f"Indexing {catalog_name}",
            )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, embeddings)
            print(f"Saved embedding cache to {cache_path}")

        self._catalogs[catalog_name] = df
        self._embeddings[catalog_name] = embeddings
        return df, embeddings

    def recommend(
            self,
            query: str,
            catalog_name: str = "UIUC University Catalog",
            level_filter: str = "All",
            top_k: int = 5,
    ) -> tuple[list[dict], float]:
        """Returns Top-k semantically matching courses"""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return [], 0.0

        df, corpus_embs = self._ensure_catalog_loaded(catalog_name)
        t0 = time.perf_counter()

        query_emb = encode_texts(
            [cleaned_query],
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device,
            max_length=QUERY_MAX_LEN,
            batch_size=1,
            show_progress=False
        )[0]

        if level_filter and level_filter != "All":
            mask = df["level"].astype(str).str.lower() == level_filter.lower()
            candidate_indices = np.flatnonzero(mask.to_numpy())
        else:
            candidate_indices = np.arange(len(df))

        if len(candidate_indices) == 0:
            return [], round((time.perf_counter() - t0) * 1000.0, 1)

        scores = corpus_embs[candidate_indices] @ query_emb
        k = min(int(top_k), len(candidate_indices))
        top_local = np.argsort(-scores)[:k]

        kind = CATALOG_SPECS[catalog_name]["kind"]
        results: list[dict] = []
        for rank, local_idx in enumerate(top_local, start=1):
            row_idx = int(candidate_indices[local_idx])
            row = df.iloc[row_idx]
            score = float(scores[local_idx])

            if kind == "uiuc":
                header = f"{row['course_code']} — {row['title']}"
                meta = f"Department: {row['subject']} | Level: {row['level']} | Credits: {row.get('credit_hours', 'N/A')}"
            else:
                header = str(row["title"])
                org = row.get("organization", "Unknown")
                meta = f"Provider: {org} | Level: {row['level']}"

            desc = str(row["description"])
            if len(desc) > 360:
                desc = desc[:360].rsplit(" ", 1)[0] + "..."

            results.append(
                {
                    "rank": rank,
                    "header": header,
                    "meta": meta,
                    "score": round(score, 4),
                    "description": desc,
                }
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return results, elapsed_ms

def _run_cli_test() -> None:
    """Verifies live CPU recommendations and warms up the UIUC embedding cache"""
    rec = CourseRecommender()
    test_queries = [
        ("I am looking for a statistics lecutre focused on biological and life-sciences experiments.", "All"),
        ("Recommend a beginner class where i can practice persuasive oral presentations.", "Beginner")
    ]
    for query, lvl in test_queries:
        results, ms = rec.recommend(query, "UIUC University Catalog", level_filter=lvl, top_k=3)
        print(f"\nQuery ({lvl}) [{ms} ms]: {query}")
        for r in results:
            print(f"  #{r['rank']} ({r['score']:.3f}) {r['header']}  [{r['meta']}]")

if __name__ == "__main__":
    _run_cli_test()