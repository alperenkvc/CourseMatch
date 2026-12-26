# Dataset Statistics

Generated automatically by `src/prepare_data.py` (`RANDOM_SEED = 42`).

## 1. Dataset Sizes

| Dataset | Raw Rows | Clean Unique Courses | Retrieval / Eval Pairs |
| --- | ---: | ---: | ---: |
| Coursera (Primary) | 6,645 | 6,577 (4,505 with ≥2 skills) | 8,296 |
| UIUC (External) | 12,382 (sections) | 3,577 (179 depts) | 50 (15 depts) |

## 2. Coursera Leak-Free Split Sizes & Difficulty Balance

| Split | Unique Courses | Pairs | Beginner | Intermediate | Advanced | Unspecified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 3,153 | 5,814 | 1,788 | 1,027 | 115 | 223 |
| `val` | 676 | 1,233 | 383 | 220 | 25 | 48 |
| `test` | 676 | 1,249 | 383 | 220 | 25 | 48 |

## 3. UIUC External Catalog Difficulty Balance

| Level (Inferred from Course Number) | Courses | Share |
| --- | ---: | ---: |
| Beginner | 909 | 25.4% |
| Intermediate | 1,584 | 44.3% |
| Advanced | 1,084 | 30.3% |

## 4. Text Lengths (Words)

| Field | Min | Median | Mean | 90th Pct | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coursera `student_query` | 6 | 12 | 12.2 | 16 | 36 |
| Coursera `course_description` | 17 | 416 | 483.4 | 857 | 5,347 |
| Coursera `course_text` | 25 | 440 | 505.1 | 867 | 2,837 |
| UIUC `eval_query` | 11 | 15 | 14.8 | 17 | 19 |
| UIUC `course_description` | 10 | 61 | 65.1 | 101 | 342 |
| UIUC `course_text` | 21 | 74 | 77.8 | 113 | 356 |
