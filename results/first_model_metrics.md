# Fine-Tuned DistilBERT — First Test-Split Results

Generated automatically by `src/train.py`.

- **Base model:** `distilbert-base-uncased`
- **Seed:** `42` | **Epochs:** `4` | **Batch size:** `32` | **LR:** `2e-05`
- **Hardware:** `Tesla T4` | **Training time:** `317.9s`

## Coursera Test Split (1,249 queries / 676 unique courses)

| Model | Recall@1 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Median Rank | Mean Rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fine-tuned `distilbert-base-uncased` | 0.4588 | 0.7454 | 0.8255 | 0.5795 | 0.6390 | 2 | 9.0 |
