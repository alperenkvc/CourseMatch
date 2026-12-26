# Baseline Retrieval Results

Generated automatically by `src/baseline.py`.

- **Encoder config:** `distilbert-base-uncased`, masked mean pooling, L2-normalized embeddings (`query_max_len=64`, `course_max_len=256`, device=`cpu`)
- **Lexical config:** `TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2), sublinear_tf=True, max_features=50000)`

## 1. Coursera Test Split — In-Domain (1,249 queries / 676 unique courses)

| Model | Recall@1 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Median Rank | Mean Rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF (1-2 grams, sublinear TF) | 0.4852 | 0.7382 | 0.8175 | 0.5946 | 0.6484 | 2 | 22.9 |
| Untuned `distilbert-base-uncased` (mean pooling) | 0.1233 | 0.3042 | 0.3971 | 0.2003 | 0.2468 | 20 | 70.7 |

## 2. UIUC Course Catalog — External (50 queries / 3,577 unique courses)

| Model | Recall@1 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Median Rank | Mean Rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF (1-2 grams, sublinear TF) | 0.5000 | 0.8200 | 0.8400 | 0.6400 | 0.6905 | 1 | 12.6 |
| Untuned `distilbert-base-uncased` (mean pooling) | 0.2600 | 0.5800 | 0.7000 | 0.3939 | 0.4675 | 4 | 56.3 |
