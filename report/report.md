# CourseMatch: Semantic Lecture & Course Recommender Project Report

## 1. Problem and Motivation

Before each semester begins, university students face the challenge of selecting electives and technical lectures from large course catalogs. Since the descriptions and names of the lectures are often written in formal academic jargon, some students have difficulties understanding if the lecture is on par with their interests. For example, a student might want to take *"a class to practice persuasive oral presentations*" and not find anything fit for themselves using the traditional keyword search; while the class they are looking for could be called *"Public Speaking"*.

CourseMatch addresses this problem by formulating lecture recommendation as **semantic information retrieval** using an English encoder language model, which is called `distilbert-base-uncased`. Defining the problem as bi-encoder retrieval instead of an open-ended text generation solves these constraints:
- Every recommendation is ranked directly from real catalog entries by cosine similarity.
- A lightweight 66.4M parameter encoder runs a query locally on a standard laptop CPU in less than a second, once catalog embeddings are cached in the very first request on the device.
- Retrieval yields ranking metrics (`Recall@k, MRR@10, NDCG@10`) and a clean cross-domain external test on a real university catalog.

---

## 2. Data

Both of the datasets used in this project are openly licensed, publicly available English course catalogs downloaded via `python data/download_data.py`, downloaded raw dataset files are stored in `data/raw/`, and excluded from Git.

| Dataset | Role | Source | Licence | Raw Size | Clean Unique Courses | Evaluation / Retrieval Pairs |
| --- | --- | --- | --- | ---: | ---: | ---: |
| **Coursera Course Dataset** | Train / Val / In-Domain Test | [`azrai99/coursera-course-dataset`](https://huggingface.co/datasets/azrai99/coursera-course-dataset) (Hugging Face) | Apache-2.0 | 6,645 rows × 14 columns | 6,577 (`4,505` with ≥2 skills) | 8,296 |
| **UIUC Course Catalog** | External Out-of-Domain Test | [`wadefagen/datasets` (`course-catalog.csv`)](https://github.com/wadefagen/datasets/tree/main/course-catalog) (GitHub) | GPL-3.0 | 12,382 section rows × 27 columns | 3,577 (`179` departments) | 50 curated queries (`15` depts) |

- **Coursera Labels:** `title`, `Description`, `Skills` (stringified list), `Level (Beginner, Intermediate, Advanced, or missing)`, `Organization`, `URL`.
- **UIUC Labels:** `Subject`, `Number`, `Name`, `Description`, `Credit Hours`, and per-section scheduling columns. Difficulty levels were inferred from standard US university course numbering (`100-299 -> Beginner, 300-499 -> Intermediate, 500+ -> Advanced`).

Coursera descriptions average **483.4 words** with median 416, while UIUC university descriptions average only **65.1 words** with 61 median; making UIUC descriptions about 7 times shorter.

---

## 3. Data Preparation and Preprocessing

All preprocessing steps are implemented in `src/prepare_data.py` with the random seed being equal to 42. Every step of this implementation was verified on real records that are logged automatically in `results/preprocessing_examples.md` and `results/data_stats.md`.

### Step 1: Personal Data Removal

The raw version of Coursera dataset had a column called `Instructor`, while the UIUC dataset had one called `Instructors`. To follow personal data removal principles, these columns were dropped immediately, and any inline email addresses were redacted via regex to `[EMAIL]`. After these operations, Coursera dataset dropped from **14 to 13 columns**, while UIUC dropped from **27 to 26 columns**.

### Step 2: HTML Tag Cleaning & Unicode Normalization

Raw text in the datasets contained `<br>` tags, HTML entities (`&amp;`), curly Unicode quotes, and inconsistent space between words. I applied `html.unescape()`, regex HTML tag stripping, Unicode normalization, ASCII quote/dash normalization, and whitespace collapsing:

- **Coursera HTML & whitespace removal:**
    - *Before:* `Topics covered:<br>1. HUMAN MIGRATION AND MOBILITY:<br>      a) Migration flows, regions and types.<br>      b) Rights, regulations and migrants’ profiles...`
    - *After:* `Topics covered: 1. HUMAN MIGRATION AND MOBILITY: a) Migration flows, regions and types. b) Rights, regulations and migrants' profiles...`

- **Coursera curly quote normalization:**
    - *Before:* `In this course, we’re going to go over analytical solutions... and you’ll build out various data structures...`
    - *After:* `In this course, we're going to go over analytical solutions... and you'll build out various data structures...`

- **UIUC HTML entity decoding:**
    - *Before:* `US Racial &amp; Ethnic Politics`
    - *After:* `US Racial & Ethnic Politics`

### Step 3: Handling Noisy Metadata & Missing Labels

Raw Coursera `Skills` lists often stored duplicate entries, and `Level` column had 778 missing values (NaN). I parsed each list with `ast.literal_eval`, deduplicated without case sensitivity, preserved order, and standardized difficulty labels by replacing the NaN values with the string `Unspecified`:

- **Skill de-duplication:**
    - *Before:* `['web interactivty', 'Jquery', 'Data Manipulation', 'JavaScript', 'web interactivty', 'Jquery', 'Data Manipulation', 'JavaScript']`
    - *After:* `['web interactivty', 'Jquery', 'Data Manipulation', 'JavaScript']`

- **Difficulty Normalization:**
    - *Before:* `['Beginner level', 'Intermediate level', 'Advanced level', 'NaN']`
    - *After:* `['Beginner', 'Intermediate', 'Advanced', 'Unspecified']`

### Step 4: Filtering of Missing, Cross-list Stub, Short, and non-English Records

- Coursera:
    - Dropped missing titles and descriptions (-10 rows).
    - Applied an English filter (ASCII letter ratio + English vs non-English stop word balance) on the first 500 characters, removing 6 genuinely non-English courses while preserving 3 English courses that added a secondary language translation at the end of their names/descriptions.

- UIUC:
    - Collapsed individual class sections to unique pairs of `(Subject, Number)` courses (-7,889 rows).
    - Dropped missing descriptions (-1 row).
    - Removed 472 cross-list pointer stubs (e.g. `EURO 418`: *"Same as GER 418, FR 418... See FR 418"*) that didn't contain any actual syllabus text (-472 rows).
    - Dropped boilerplate descriptions shorter than 10 words (-59 rows).

This filtering operation dropped the Coursera dataset from `6,645` to `6,629` rows, and the UIUC external dataset from `12,382` to `3,961` rows.

### Step 5: Deduplication

- Coursera: Removed 52 duplicate courses, `6,577` clean unique courses left.
- UIUC: Removed 384 remaining duplicate descriptions and titles, 3,577 clean unique courses left across `179` departments.

### Step 6: `(student_query, course_text)` Pair Construction

To prevent lexical leakage, I excluded Coursera's raw `Skills` column from course_text and used it only to filter natural-language student queries:

- **Indexed `course_text` format across Coursera and UIUC:** `Title: <title> | Level: <level> | Description: <description>`

- **Query synthesis (4,505 courses with ≥2 unique skills):** Courses with more than or equal to 4 skills generated 2 distinct queries from disjoint skill subsets; courses with 2–3 skills generated 1 query (mean query length 12.2 words; mean course text 505.1 words).

- **Before / after example for `coursera_0000`:**
    - *Raw Data:* Title = `Online Learning Design for Educators Specialization`, Level = `Beginner`, Held-out skills = `Learning; Design-thinking; Instructional Design; Pedagogy; Podcast; Multimedia; Teaching; Virtual Class; ...`
    - *Generated `student_query` #1:* I am looking for a beginner course to learn Learning, Design-thinking, Instructional Design, and Pedagogy.
    - *Generated `student_query` #2:* Looking for a course focused on Podcast, Multimedia, Teaching, and Virtual Class.
    - *Indexed `course_text`:* Title: Online Learning Design for Educators Specialization | Level: Beginner | Description: This specialization is for educators seeking to improve and expand their repertoire of online teaching skills...

### Step 7: Tokenization

Inputs are tokenized with `distilbert-base-uncased`'s WordPiece tokenizer using dynamic per-batch padding and fixed maximum lengths:

- `QUERY_MAX_LEN = 64`: Covers 100% of Coursera queries (max 36 words) and UIUC queries (max 19 words).
- `COURSE_MAX_LEN = 256`: Covers >99% of UIUC university descriptions completely while keeping `Title` and `Level` at the front of every coursera document so key metadata is never truncated, and enabling fast CPU inference and batch size `32` on the 15 GB Tesla T4 GPU.

### Step 8: Train / Validation / Test Split

Since courses with >= 4 skills produce 2 queries, splitting randomly by pair would leak the same course description across train and test splits. Instead, I split by unique `course_id`, stratified by difficulty `Level`, and verified 0 overlapping ids and 0 overlapping `course_text` strings via assert checks.

| Split | Unique Courses | Course % | Retrieval Pairs | Beginner | Intermediate | Advanced | Unspecified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 3,153 | 69.99% | 5,814 | 1,788 | 1,027 | 115 | 223 |
| `val` | 676 | 15.01% | 1,233 | 383 | 220 | 25 | 48 |
| `test` | 676 | 15.01% | 1,249 | 383 | 220 | 25 | 48 |

For external testing, I curated 50 paraphrased plain English student queries (`data/external_uiuc_queries.json`, mean 14.8 words) spanning 15 UIUC departments and verified 50 / 50 target course codes against `uiuc_clean.csv`.

---

## 4. Model

- **Architecture:** Pretrained transformer encoder `distilbert-base-uncased`
    - Transformer Layers: 6
    - Parameters: 66.4M
    - Storage: ~265MB in float32
    - License: Apache-2.0

- **The Reason of Picking DistilBERT Encoder:** Semantic course matching requires mapping English text into a dense vector space, rather than generating free-form text like a decoder. DistilBERT retains most of BERT's language understanding while being ~40% smaller and ~60% faster, which makes it practical to fine-tune on a Colab T4 GPU and run smoothly on a laptop CPU.

- **Trained Items:** All weights of the shared bi-encoder are fine-tuned end-to-end and these shared weights encode both `student_query` and `course_text`. Token outputs from the final hidden layer are aggregated via masked **mean pooling** (averaging token vectors except padding tokens) and **L2-normalized** so that dot product equals cosine similarity.

---

## 5. Training

Training is implemented in `src/train.py`, and executed via `notebooks/train_coursematch.ipynb` (reproducible).

### Objective & Batch Construction

- **Loss function:** Symmetric **Multiple Negatives Ranking Loss (InfoNCE)** with cosine similarity scaled by `20.0` (temperature $\tau = 0.05$). For each mini-batch of $B = 32$ positive `(student_query, course_text)` pairs, each query treats its matched course as the positive and the other $31$ courses in the batch as in-batch negatives; query-to-course and course-to-query cross-entropy losses are averaged.
- **False-negative prevention (`UniqueCourseBatchSampler`):** Because courses with >=4 skills produce 2 queries (`q1` and `q2`), naive random batching could place both queries for the same `course_id` into one batch and falsely penalize the same course as a negative. Our custom batch sampler guarantees all $32$ rows in every mini-batch have strictly distinct `course_id`s (`181` full batches per epoch, `724` total optimizer steps).

### Hyperparameters & Hardware

| Setting | Value |
| --- | --- |
| Base model | `distilbert-base-uncased` (all weights fine-tuned) |
| Optimizer | `AdamW` (`lr = 2e-5`, `weight_decay = 0.01`) |
| LR schedule | Linear warmup (`10%` of steps) + linear decay |
| Gradient clipping | `max_norm = 1.0` |
| Batch size / Epochs | `32` / `4` (`181` steps/epoch) |
| Cosine scale ($\tau$) | `20.0` ($\tau = 0.05$) |
| Max token lengths | Query: `64`, Course: `256` |
| Random seed | `42` (Python, NumPy, PyTorch, CUDA) |
| Hardware & precision | Google Colab NVIDIA Tesla T4 (15 GB VRAM), FP16 mixed precision (`torch.amp`) |
| Observed training time | **`317.9s`** (~5 min 18 sec) |

### Per-epoch Progress and Loss Curve

| Epoch | Train Loss | Val Loss | Val Recall@1 | Val Recall@5 | Val MRR@10 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.0653 | 0.5919 | 0.4380 | 0.7251 | 0.5595 |
| 2 | 0.4848 | 0.5357 | 0.4461 | 0.7388 | 0.5725 |
| **3 (Best)** | **0.3265** | **0.5119** | **0.4574** | **0.7518** | **0.5815** |
| 4 | 0.2561 | 0.5044 | 0.4509 | 0.7518 | 0.5787 |

Both training and validation losses decreased smoothly and began leveling off by epochs 3–4 without overfitting collapse. The best checkpoint (Epoch 3, selected by validation `MRR@10 = 0.5815`) was uploaded publicly to Hugging Face Hub at [`alperenkvc/coursematch-distilbert`](https://huggingface.co/alperenkvc/coursematch-distilbert).

![Training and Validation Loss Curve](../results/loss_curve.png)

---

## 6. Evaluation with In-Domain Coursera Test Split

Because CourseMatch recommends a ranked Top-k list out of hundreds or thousands of candidate courses (random `Recall@1` is only `1/676 = 0.15%`), I evaluated with standard ranking metrics implemented in `src/metrics.py`: **`Recall@1`**, **`Recall@5`**, **`Recall@10`**, **`MRR@10`**, **`NDCG@10`**, plus **Median / Mean Rank**.

I compared my fine-tuned model against two complementary baselines reproduced by `python src/evaluate.py`:
1. **TF-IDF (1–2 grams, sublinear TF) + Cosine Similarity** *(simple lexical baseline)*: tests how far pure exact-keyword matching can go with zero training.
2. **Untuned `distilbert-base-uncased` (mean pooling)** *(zero-shot pretrained baseline)*: isolates the exact gain created by contrastive fine-tuning.

### Coursera Test Split Results

| Model | Recall@1 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Median Rank | Mean Rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF (1–2 grams) | **0.4852** | 0.7382 | 0.8175 | **0.5946** | **0.6484** | 2 | 22.9 |
| Untuned `distilbert-base-uncased` | 0.1233 | 0.3042 | 0.3971 | 0.2003 | 0.2468 | 20 | 70.7 |
| **Fine-tuned `alperenkvc/coursematch-distilbert`** | 0.4588 | **0.7454** | **0.8255** | 0.5795 | 0.6390 | **2** | **9.0** |

![Model Comparison Across Coursera Test and External UIUC](../results/model_comparison.png)

### Key Observations

- Contrastive training lifted `distilbert-base-uncased` by 3.7x on `Recall@1`, 2.5x on `Recall@5`, and cut mean rank nearly 8x.
- Test `MRR@10` closely matches validation `MRR@10`, and confirms the model isn't overfitting to the validation split.
- Fine-tuned DistilBERT outperforms TF-IDF on `Recall@5, Recall@10`, and cuts mean ranks by 2.5x. TF-IDF beats DistilBERT on `Recall@1` because TF-IDF indexes the full close to 500 word Coursera description and catches exact rare skill keywords, whereas DistilBERT truncates at 256 tokens.

### Error Analysis (Coursera Test Misses, from `results/error_analysis.md`)

Inspecting the worst-ranked coursera test queries revealed three error patterns:
1. **Noisy foreign language skill tags inside English courses:** Query *"Looking for a course focused on agua, primaria, and ensenanza"*. The course description was in English, so it passed the English description filter; but its raw `Skills` data contained Spanish tags. It ranked #257 by DistilBERT and #497 by TF-IDF.
2. **Generic soft-skill queries matching plausible alternatives:** Query *"I am interested in studying Project Planning, Innovation, and Critical Thinking next semester."* targeted *XR in Healthcare Education and Clinical Practice* (#341), while DistilBERT predicted *Strategic Technology Management Specialization* (`cosine = 0.592`); a relevant alternative for those broad skills.
3. **Multi-topic overlap ("soft misses"):** Query *"Looking for a course focused on Python Programming and R Programming."* targeted *Data Science at Scale Specialization* (#143), whereas DistilBERT predicted *Programming for Data Science* (`cosine = 0.548`).

---

## 7. Testing with External Data (UIUC University Catalog)

To test cross-domain generalization outside the Coursera dataset, I evaluated all three models unchanged on the **University of Illinois Urbana-Champaign (UIUC) Course Catalog** (`3,577` unique university courses across `179` departments) using **50 curated paraphrased student queries** across `15` departments (`data/external_uiuc_queries.json`).

### UIUC Results

| Model | Recall@1 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Median Rank | Mean Rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF (1–2 grams) | **0.5000** | **0.8200** | 0.8400 | **0.6400** | **0.6905** | **1** | 12.6 |
| Untuned `distilbert-base-uncased` | 0.2600 | 0.5800 | 0.7000 | 0.3939 | 0.4675 | 4 | 56.3 |
| **Fine-tuned `alperenkvc/coursematch-distilbert`** | 0.4800 | 0.7800 | **0.8600** | 0.6149 | 0.6748 | 2 | **5.2** |

### UIUC Per-Category Breakdown (`MRR@10, Recall@5`)

| Subject Category | Queries | TF-IDF | Untuned DistilBERT | Fine-Tuned DistilBERT |
| --- | ---: | ---: | ---: | ---: |
| Business & Finance | 12 | 0.653 (0.92) | 0.679 (0.75) | **0.607 (0.67)** |
| Computer Science | 21 | 0.734 (0.90) | 0.350 (0.57) | **0.561 (0.81)** |
| Data Science & Statistics | 4 | 0.333 (0.50) | 0.042 (0.00) | **0.336 (0.50)** |
| Humanities & Communication | 6 | 0.500 (0.50) | 0.297 (0.67) | **0.639 (0.83)** |
| Natural Sciences & Engineering | 4 | 0.604 (0.75) | 0.271 (0.75) | **1.000 (1.00)** |
| Social Sciences | 3 | 0.667 (1.00) | 0.389 (0.33) | **0.833 (1.00)** |

### Comparing In-Domain Coursera Against External UIUC Performance

- Even though UIUC has `3,577` candidate courses (over 5× larger than Coursera's `676`-course test catalog), fine-tuned DistilBERT **improved** on every metric (`Recall@1: 0.4588 -> 0.4800`, `Recall@5: 0.7454 -> 0.7800`, `Recall@10: 0.8255 -> 0.8600`, `MRR@10: 0.5795 -> 0.6149`, `Mean Rank: 9.0 -> 5.2`).
- UIUC course descriptions average only `65.1` words , so almost zero syllabus content is truncated at 256 tokens, and the curated queries are cleaner and less noisy than auto-extracted Coursera skill tags.
- **Fine-tuned DistilBERT beats TF-IDF in semantic paraphrasing:**
    - `uiuc_q24`: *"statistics lecture focused on biological and life-sciences experiments"* -> `STAT 212 - Biostatistics` ranked #1 by Fine-Tuned DistilBERT vs. #186 by TF-IDF.
    - `uiuc_q43`: *"beginner class where I can practice organizing and delivering persuasive oral presentations"* -> `CMN 101 - Public Speaking` ranked #1 vs. #26 by TF-IDF.
    - `uiuc_q33`: *"beginner economics class explaining how individual consumers and firms make pricing and purchasing decisions"* -> `ECON 102 - Microeconomic Principles` ranked #2 vs. #21 by TF-IDF.
- **Where TF-IDF remains strong:**  In specialized CS and Business queries containing technical jargon (e.g., `POSIX`, `OSI`, `dynamic programming`), TF-IDF gets a slight edge on `Recall@1/5`.
- **UIUC Misses:** Most UIUC "misses" by DistilBERT are closely related electives; such as predicting `SE 400 - Engineering Law` (`0.683`) instead of `BADM 300 - The Legal Environment of Bus` (`#16`), or `BADM 528 - Promotional Strategy` (`0.671`) instead of `BADM 320 - Principles of Marketing` (`#15`).

---

## 8. Application

CourseMatch's end-to-end web application is split cleanly into two modules and runs locally on a standard laptop CPU with a single command (`python app/app.py`):

### a. Backend (`app/recommender.py`):

- Loads [`alperenkvc/coursematch-distilbert`](https://huggingface.co/alperenkvc/coursematch-distilbert) directly from Hugging Face Hub via `src/encoder.py` (no authentication required).
- Supports both the **UIUC University Catalog** (`3,577` courses, default) and **Coursera Catalog** (`6,577` courses).
- Builds and caches L2-normalized catalog embeddings once under `data/processed/*.npy` (gitignored). Every live student query afterward is encoded in one forward pass and ranked via dot product in less than a second on CPU.
- Supports difficulty-level filtering (`All`, `Beginner`, `Intermediate`, `Advanced`) and configurable Top-k results.

### b. Gradio Frontend (`app/app.py`):

- Provides the browser interface with a plain English query box, catalog selector, difficulty filter, Top-k slider (1-15), example queries, latency readout, and recommendation cards showing rank, cosine score, department/provider, level, and description.

### Reproducibility Verification

Tested end-to-end from a fresh `git clone` on my older Windows PC by only following instructions on `README.md`, which confirmed clean dependency installation, data download and preparation, public Hugging Face weight loading, and working live recommendations.

This test device is equipped with an `Intel Core i5 7th Gen` CPU and 8 GBs of RAM. UIUC caching took 5 minutes 47 seconds, while Coursera caching took 22 minutes and 49 seconds.

The current PC that I used to develop this project is equipped with `Intel Core i7 11th Gen` CPU and 32 GBs of RAM. UIUC caching took 2 minutes and 26 seconds, while Coursera caching took 8 minutes and 50 seconds.

After caching, live query latency took less than a second for every query on both devices.

### Application Screenshots

**UIUC University Catalog Query:**
![CourseMatch Gradio App — UIUC Catalog](../results/app_screenshot_uiuc.png)

**Coursera Catalog Query:**
![CourseMatch Gradio App — Coursera Catalog](../results/app_screenshot_coursera.png)

---

## 9. Limitations, Future Work, Ethics

### Observed Model Limitations

All items listed below has been verified live in the app by myself.

1. **Negation blindness:** Querying *"i wanna take a lecture that has no amounts of math"* returned `MATH 595`, `MATH 234`, and `MATH 115` at the top (`score: 0.695`). Because bi-encoder training pairs only contained positive learning goals, the mean-pooled embedding treats `"math"` as the dominant topic signal rather than inverting it. Handling negation would require negative-constraint filtering or a cross-encoder reranker.
2. **Out-of-distribution preference queries:** Querying *"i want a lecture that is easy to pass"* returned courses with various difficulty levels because official course catalogs describe syllabus topics; not pass rates, GPA distributions, or grading.
3. **Typo sensitivity on short single-topic queries:** While typos in non-essential words barely affect long queries (*"statistics lecutre focused on biological..."* still hit `STAT 212` at `#1`), misspelling the only topic word in a short query (*"i wanna learn prpgramming"*) fragments it under WordPiece tokenization (`pr`, `##pg`, `##ram`, `##ming`) and drops match confidence to `0.31–0.38`. Adding a lightweight spellchecker or typo augmentation during training would address this.
4.  **English-only scope:** Both the pre-trained WordPiece vocabulary and filtered catalogs are English only; non-English queries degrade retrieval quality. Supporting multilingual students would require a multilingual backbone (e.g., switching to a different model, or adding a translator in the pipeline).
5. **256-token truncation & hybrid search trade-offs:** Extending `COURSE_MAX_LEN` from `256` to `512` would roughly 2–3× increase attention memory and latency (forcing smaller batches and fewer in-batch negatives on a 15 GB GPU) with little benefit on short university catalogs like UIUC. Combining TF-IDF with fine-tuned DistilBERT in a **hybrid ranker** (e.g., Reciprocal Rank Fusion) is a promising future direction for this project to get both exact technical acronyms and semantic paraphrases.

### Potential Biases

- The Coursera training set is skewed toward Beginner courses and technology/business topics, which may cause stronger embeddings in STEM/business fields than in niche humanities subjects.
- UIUC difficulty tags were inferred from course numbering (`100–299` Beginner, `300–499` Intermediate, `500+` Advanced), which is an approximation rather than an official exact difficulty rating.

### Data Ethics and Licences

- Primary data (`azrai99/coursera-course-dataset`, Apache-2.0), base model (`distilbert-base-uncased`, Apache-2.0), and external data (`wadefagen/datasets` UIUC catalog, GPL-3.0) are all openly licensed and credited in `README.md`.
- No student records, user IDs, phone numbers, or addresses are collected or stored. Personal instructor columns (`Instructor` / `Instructors`) are dropped programmatically in `src/prepare_data.py`, possible inline email addresses are redacted to `[EMAIL]`, and raw datasets remain excluded from the Git repository via `.gitignore`.

---

## Appendix: Glossary

- **Anisotropy:** A property of raw pretrained BERT/DistilBERT sentence embeddings where vectors cluster into a narrow cone, making cosine similarity high even between unrelated texts.
- **Bi-Encoder:** A Siamese encoder architecture that encodes queries and documents independently into fixed-size vectors so corpus embeddings can be precomputed and searched via cosine similarity in milliseconds.
- **Contrastive Loss (InfoNCE / Multiple Negatives Ranking Loss):** A training objective that pulls matching `(query, course)` embeddings closer together while pushing non-matching in-batch pairs apart.
- **L2 Normalization:** Scaling a vector by dividing it by its Euclidean length ($\|v\|_2 = \sqrt{\sum_i v_i^2}$) so its length becomes `1`. After L2 normalization, cosine similarity between two embeddings equals their simple dot product ($u \cdot v$).
- **Cosine Similarity:** The cosine of the angle between two vectors ($\frac{u \cdot v}{\|u\|\|v\|}$).
- **Lexical vs. Semantic Matching:** Lexical methods (TF-IDF) match exact surface words; semantic methods (fine-tuned DistilBERT) match underlying meaning and paraphrases.
- **Masked Mean Pooling:** Averaging the final hidden-state vectors of all non-padding tokens in a single text to produce one 768D representation.
- **MRR@10 / NDCG@10 / Recall@k:** Ranking metrics measuring whether the target course appears in the Top-k (`Recall@k`) and how close to Rank 1 it is placed (`MRR@10` uses $1/\text{rank}$; `NDCG@10` uses $1/\log_2(\text{rank}+1)$).
- **Negation Blindness:** A known limitation of dense bi-encoders where negative phrasing (*"no math"*) still activates the negated topic (*"math"*) in embedding space.
- **Zero-Shot Baseline:** Evaluating a pretrained model on a task directly with zero task-specific fine-tuning examples.