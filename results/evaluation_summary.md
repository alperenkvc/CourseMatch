# Full Evaluation Summary (In Domain & External)

Generated automatically by `src/evaluate.py`

- **Fine-tuned model:** [`alperenkvc/coursematch-distilbert`](https://huggingface.co/alperenkvc/coursematch-distilbert)
- **Device:** `cpu` | **Total eval time:** `328.0s`

## 1. Coursera Test Split — In-Domain (1,249 queries / 676 unique courses)

| Model | Recall@1 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Median Rank | Mean Rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF (1-2 grams) | 0.4852 | 0.7382 | 0.8175 | 0.5946 | 0.6484 | 2 | 22.9 |
| Untuned `distilbert-base-uncased` | 0.1233 | 0.3042 | 0.3971 | 0.2003 | 0.2468 | 20 | 70.7 |
| **Fine-tuned `alperenkvc/coursematch-distilbert`** | 0.4588 | 0.7454 | 0.8255 | 0.5795 | 0.6390 | 2 | 9.0 |

## 2. UIUC Course Catalog — External (50 queries / 3,577 unique courses)

| Model | Recall@1 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Median Rank | Mean Rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF (1-2 grams) | 0.5000 | 0.8200 | 0.8400 | 0.6400 | 0.6905 | 1 | 12.6 |
| Untuned `distilbert-base-uncased` | 0.2600 | 0.5800 | 0.7000 | 0.3939 | 0.4675 | 4 | 56.3 |
| **Fine-tuned `alperenkvc/coursematch-distilbert`** | 0.4800 | 0.7800 | 0.8600 | 0.6149 | 0.6748 | 2 | 5.2 |

## 3. External UIUC Breakdown by Subject Category (MRR@10 / Recall@5)

| Category | Queries | TF-IDF MRR@10 (R@5) | Untuned DistilBERT MRR@10 (R@5) | Fine-Tuned DistilBERT MRR@10 (R@5) |
| --- | ---: | ---: | ---: | ---: |
| Business & Finance | 12 | 0.653 (0.92) | 0.679 (0.75) | **0.607 (0.67)** |
| Computer Science | 21 | 0.734 (0.90) | 0.350 (0.57) | **0.561 (0.81)** |
| Data Science & Statistics | 4 | 0.333 (0.50) | 0.042 (0.00) | **0.336 (0.50)** |
| Humanities & Communication | 6 | 0.500 (0.50) | 0.297 (0.67) | **0.639 (0.83)** |
| Natural Sciences & Engineering | 4 | 0.604 (0.75) | 0.271 (0.75) | **1.000 (1.00)** |
| Social Sciences | 3 | 0.667 (1.00) | 0.389 (0.33) | **0.833 (1.00)** |
