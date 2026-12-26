# CourseMatch: Semantic Lecture & Course Recommender

CourseMatch is an English language model application that helps university students and academic advisors find relevant lectures before the semester begins. Instead of relying on exact keyword search, students describe what they want to learn in plain English and receive semantically matched course recommendations.

See [report/report.md](report/report.md) for the full technical write-up, evaluation results, and error analysis.

---

## Requirements

- **Python:** 3.13 (tested with Python 3.13.14)
- **Training hardware:** Google Colab NVIDIA Tesla T4 GPU (15GB VRAM, FP16 mixed precision)
- **App / Inference Runtime**: Standard laptop CPU (~1GB RAM, ~265MB disk for cached model weights)

## Installation

```bash
git clone https://github.com/alperenkvc/CourseMatch
cd CourseMatch
python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install the pinned dependencies:

```bash
pip install -r requirements.txt
```

## Data

- **Primary dataset:** [`azrai99/coursera-course-dataset`](https://huggingface.co/datasets/azrai99/coursera-course-dataset) (Apache-2.0)
- **External test dataset:** UIUC Course Catalog (`course-catalog.csv`) from [`wadefagen/datasets`](https://github.com/wadefagen/datasets/tree/main/course-catalog) (GPL-3.0)

Download and inspect both raw datasets (saved under `data/raw/`, excluded from Git):

```bash
python data/download_data.py
```

Clean, remove personal data, deduplicate, build `(student_query, course_text)` pairs, create leak-free 70/15/15 train/val/test splits, verify the external UIUC evaluation set, and export samples & statistics:

```bash
python src/prepare_data.py
```

Prepared samples are committed under `data/sample/`, and dataset statistics plus preprocessing before/after examples are saved in `results/data_stats.md`, `results/data_stats.json`, and `results/preprocessing_examples.md`.

## Training

Fine-tune `distilbert-base-uncased` as a bi-encoder with symmetric multiple negatives ranking loss (InfoNCE) and unique course batches:

```PowerShell
python src/train.py --epochs 4 --batch-size 32 --lr 2e-5 --seed 42
```

**IMPORTANT:** Full 4-epoch training is meant for a GPU, which has been completed on the Google Colab NVIDIA Tesla T4 GPU and saved in the Hugging Face Hub already. If you don't have the intention of re-training the model in your own GPU, it isn't necessary to run the command above. Only **downloading and preparing the data** are required before running the app for a user that didn't re-train. If you wish to run a quick CPU check, run this command below:

```PowerShell
python src/train.py --smoke-test --epochs 1 --batch-size 16
```

- **Reproducible Notebook:** [`notebooks/train_coursematch.ipynb`](notebooks/train_coursematch.ipynb)
- **Random Seed:** `42`
- **Observed Training Time:** `317.9s` (~5 minutes, 18 seconds) on the Google Colab Tesla T4 GPU that runs 4 epochs (best checkpoint recorded at epoch 3 by validation `MRR@10 = 0.5815`)
- **Outputs:** `results/training_history.json`, `results/loss_curve.png`, `results/first_model_metrics.{json,md}`

## Model Weights

- **Hugging Face Hub:** [`alperenkvc/coursematch-distilbert`](https://huggingface.co/alperenkvc/coursematch-distilbert)
- **Loading:** Loaded automatically at inference time via `transformers.AutoModel.from_pretrained("alperenkvc/coursematch-distilbert")` (wrapped in `src/encoder.py`). No manual download or login is required.

## Evaluation

Reproduce the full 3-model comparison (TF-IDF, untuned `distilbert-base-uncased`, fine-tuned `alperenkvc/coursematch-distilbert`) across both the Coursera test split and the external UIUC dataset, including the comparison chart and error analysis:

```PowerShell
python src/evaluate.py
```

Outputs are saved to `results/evaluation_summary.{json,md}`, `results/model_comparison.png`, and `results/error_analysis.md`. (To run only the two baselines (TF-IDF, untuned `distilbert-base-uncased`), use `src/baseline.py`.)

## Running the App

After making sure that you've downloaded and prepared the datasets, then launch the Gradio web interface on CPU with this command:

```PowerShell
python app/app.py
```

Open the local URL printed in the terminal (`http://127.0.0.1:7860`). **Only on the first query for a catalog**, the app builds and caches its embeddings under `data/processed`, which takes about 2.5 minutes for UIUC and 8-9 minutes for Coursera on CPU; every query afterwards runs in less than a second.

![CourseMatch Gradio App — UIUC](results/app_screenshot_uiuc.png)
![CourseMatch Gradio App — Coursera](results/app_screenshot_coursera.png)

## Results

Current retrieval metrics:

| Dataset | Model | Recall@1 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coursera Test (1249 queries / 676 courses) | TF-IDF (1-2 grams) | 0.4852 | 0.7382 | 0.8175 | 0.5946 | 0.6484 |
| Coursera Test (1249 queries / 676 courses) | Untuned `distilbert-base-uncased` | 0.1233 | 0.3042 | 0.3971 | 0.2003 | 0.2468 |
| Coursera Test (1249 queries / 676 courses) | **Fine-tuned `distilbert-base-uncased`** | **0.4588** | **0.7454** | **0.8255** | **0.5795** | **0.6390** |
| UIUC External (50 queries / 3577 courses) | TF-IDF (1-2 grams) | 0.5000 | 0.8200 | 0.8400 | 0.6400 | 0.6905 |
| UIUC External (50 queries / 3577 courses) | Untuned `distilbert-base-uncased` | 0.2600 | 0.5800 | 0.7000 | 0.3939 | 0.4675 |
| UIUC External (50 queries / 3,577 courses) | **Fine-tuned `alperenkvc/coursematch-distilbert`** | **0.4800** | **0.7800** | **0.8600** | **0.6149** | **0.6748** |

## Credits

- **Base model:** [`distilbert-base-uncased`](https://huggingface.co/distilbert/distilbert-base-uncased) (Apache-2.0)
- **Datasets:**
  - [`azrai99/coursera-course-dataset`](https://huggingface.co/datasets/azrai99/coursera-course-dataset) (Apache-2.0)
  - [`wadefagen/datasets` — UIUC Course Catalog](https://github.com/wadefagen/datasets/tree/main/course-catalog) (GPL-3.0)
- **AI tools:** Gemini 4 Hydrogen (research, explanation of researched documents, README initial structuring), GitHub Copilot (in-document code suggestion, typo fixing).
