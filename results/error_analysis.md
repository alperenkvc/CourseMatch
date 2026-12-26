# Error Analysis

Generated automatically by `src/evaluate.py` to support error analysis in `report/report.md`.

---

## 1. Hardest Misses on Coursera Test (In-Domain)

### Coursera Miss #1 (Fine-Tuned Rank: `341` | TF-IDF Rank: `37`)
- **Query:** `I am interested in studying Project Planning, Innovation, and Critical Thinking next semester.`
- **Ground-truth course:** `XR in Healthcare Education and Clinical Practice` (cosine sim: `0.132`)
- **Top-1 predicted course:** `Strategic Technology Management Specialization` (cosine sim: `0.592`)

### Coursera Miss #2 (Fine-Tuned Rank: `259` | TF-IDF Rank: `274`)
- **Query:** `I am looking for a beginner course to learn strategy and Migration.`
- **Ground-truth course:** `Skills for Working as an AWS Cloud Consultant` (cosine sim: `0.121`)
- **Top-1 predicted course:** `Strategic Management` (cosine sim: `0.430`)

### Coursera Miss #3 (Fine-Tuned Rank: `257` | TF-IDF Rank: `497`)
- **Query:** `Looking for a course focused on agua, primaria, and enseñanza.`
- **Ground-truth course:** `Education on climate change, energy and ecological footprint` (cosine sim: `0.101`)
- **Top-1 predicted course:** `International Marketing & Cross Industry Growth Specialization` (cosine sim: `0.352`)

### Coursera Miss #4 (Fine-Tuned Rank: `190` | TF-IDF Rank: `12`)
- **Query:** `Recommend a beginner-level lecture covering Use JSON and YAML documents and Modify and run Python scripts.`
- **Ground-truth course:** `Juniper Networks Automation Using Python and PyEZ` (cosine sim: `0.176`)
- **Top-1 predicted course:** `Python Data Structures` (cosine sim: `0.545`)

### Coursera Miss #5 (Fine-Tuned Rank: `155` | TF-IDF Rank: `221`)
- **Query:** `I am interested in studying Analytical Thinking, Effective Communication, and Research Proficiency next semester.`
- **Ground-truth course:** `Diplomatic Practice` (cosine sim: `0.239`)
- **Top-1 predicted course:** `Translating Research to Patients` (cosine sim: `0.579`)

### Coursera Miss #6 (Fine-Tuned Rank: `154` | TF-IDF Rank: `125`)
- **Query:** `I want a beginner elective focused on Cloud Hosting and Django (Web Framework).`
- **Ground-truth course:** `Programming in Python` (cosine sim: `0.134`)
- **Top-1 predicted course:** `Meta Back-End Developer Professional Certificate` (cosine sim: `0.481`)

### Coursera Miss #7 (Fine-Tuned Rank: `143` | TF-IDF Rank: `126`)
- **Query:** `Looking for a course focused on Python Programming and R Programming.`
- **Ground-truth course:** `Data Science at Scale Specialization` (cosine sim: `0.249`)
- **Top-1 predicted course:** `Programming for Data Science` (cosine sim: `0.548`)

### Coursera Miss #8 (Fine-Tuned Rank: `138` | TF-IDF Rank: `34`)
- **Query:** `I want to take a lecture to learn Analytics, Optimization, and risk.`
- **Ground-truth course:** `GenAI for Program Managers` (cosine sim: `0.247`)
- **Top-1 predicted course:** `Business Analytics for Decision Making` (cosine sim: `0.565`)

---

## 2. Hardest Misses on External UIUC Catalog

### UIUC Miss #1 — `uiuc_q41` (Humanities & Communication) | Fine-Tuned Rank: `44` | TF-IDF Rank: `22`
- **Query:** `I want a practical humanities class to sharpen critical thinking and learn how to evaluate the validity of arguments.`
- **Ground-truth course:** `PHIL 102 - Logic and Reasoning` (cosine sim: `0.559`)
- **Top-1 predicted course:** `TRST 500 - Translation and Interpreting: Reflective Practice` (cosine sim: `0.701`)

### UIUC Miss #2 — `uiuc_q21` (Computer Science) | Fine-Tuned Rank: `43` | TF-IDF Rank: `4`
- **Query:** `Looking for a broad introduction to intelligent agents, heuristic search, and knowledge representation.`
- **Ground-truth course:** `CS 440 - Artificial Intelligence` (cosine sim: `0.305`)
- **Top-1 predicted course:** `BDI 587 - AI in Business: Fundamentals, Applications, and the Future` (cosine sim: `0.483`)

### UIUC Miss #3 — `uiuc_q01` (Computer Science) | Fine-Tuned Rank: `25` | TF-IDF Rank: `44`
- **Query:** `I want a first-year coding class to learn basic programming and computational problem solving from scratch.`
- **Ground-truth course:** `CS 124 - Introduction to Computer Science I` (cosine sim: `0.463`)
- **Top-1 predicted course:** `FSHN 201 - Math for Food Science` (cosine sim: `0.645`)

### UIUC Miss #4 — `uiuc_q28` (Business & Finance) | Fine-Tuned Rank: `16` | TF-IDF Rank: `2`
- **Query:** `Which course introduces contracts, intellectual property, employment regulations, and corporate legal systems?`
- **Ground-truth course:** `BADM 300 - The Legal Environment of Bus` (cosine sim: `0.513`)
- **Top-1 predicted course:** `SE 400 - Engineering Law` (cosine sim: `0.683`)

### UIUC Miss #5 — `uiuc_q29` (Business & Finance) | Fine-Tuned Rank: `15` | TF-IDF Rank: `2`
- **Query:** `I want to learn the fundamentals of planning, managing, and executing marketing strategies for products.`
- **Ground-truth course:** `BADM 320 - Principles of Marketing` (cosine sim: `0.507`)
- **Top-1 predicted course:** `BADM 528 - Promotional Strategy` (cosine sim: `0.671`)

### UIUC Miss #6 — `uiuc_q07` (Computer Science) | Fine-Tuned Rank: `13` | TF-IDF Rank: `114`
- **Query:** `I need an applied probability and statistical modeling class designed specifically for computing students.`
- **Ground-truth course:** `CS 361 - Probability & Statistics for Computer Science` (cosine sim: `0.651`)
- **Top-1 predicted course:** `ECON 202 - Economic Statistics I` (cosine sim: `0.706`)

### UIUC Miss #7 — `uiuc_q25` (Data Science & Statistics) | Fine-Tuned Rank: `11` | TF-IDF Rank: `135`
- **Query:** `Recommend an elective on designing clear charts and effectively presenting analytical findings to an audience.`
- **Ground-truth course:** `BDI 367 - Data Visualization and Communication` (cosine sim: `0.445`)
- **Top-1 predicted course:** `GGIS 379 - Introduction to Geographic Information Systems` (cosine sim: `0.518`)

### UIUC Miss #8 — `uiuc_q23` (Data Science & Statistics) | Fine-Tuned Rank: `7` | TF-IDF Rank: `3`
- **Query:** `Which course walks through the full data workflow from forming hypotheses and cleaning data to analysis and reporting?`
- **Ground-truth course:** `STAT 207 - Data Science Exploration` (cosine sim: `0.539`)
- **Top-1 predicted course:** `BDI 513 - Data Storytelling` (cosine sim: `0.715`)

---

## 3. Semantic Wins on External UIUC (Where Fine-Tuned DistilBERT Beat TF-IDF)

### UIUC Semantic Win #1 — `uiuc_q24` (Data Science & Statistics) | Fine-Tuned Rank: `1` vs. TF-IDF Rank: `186`
- **Query:** `I am looking for a statistics lecture focused on biological and life-sciences experiments.`
- **Ground-truth course:** `STAT 212 - Biostatistics`

### UIUC Semantic Win #2 — `uiuc_q25` (Data Science & Statistics) | Fine-Tuned Rank: `11` vs. TF-IDF Rank: `135`
- **Query:** `Recommend an elective on designing clear charts and effectively presenting analytical findings to an audience.`
- **Ground-truth course:** `BDI 367 - Data Visualization and Communication`

### UIUC Semantic Win #3 — `uiuc_q07` (Computer Science) | Fine-Tuned Rank: `13` vs. TF-IDF Rank: `114`
- **Query:** `I need an applied probability and statistical modeling class designed specifically for computing students.`
- **Ground-truth course:** `CS 361 - Probability & Statistics for Computer Science`

### UIUC Semantic Win #4 — `uiuc_q43` (Humanities & Communication) | Fine-Tuned Rank: `1` vs. TF-IDF Rank: `26`
- **Query:** `Recommend a beginner class where I can practice organizing and delivering persuasive oral presentations.`
- **Ground-truth course:** `CMN 101 - Public Speaking`

### UIUC Semantic Win #5 — `uiuc_q33` (Business & Finance) | Fine-Tuned Rank: `2` vs. TF-IDF Rank: `21`
- **Query:** `I want a beginner economics class explaining how individual consumers and firms make pricing and purchasing decisions.`
- **Ground-truth course:** `ECON 102 - Microeconomic Principles`

### UIUC Semantic Win #6 — `uiuc_q01` (Computer Science) | Fine-Tuned Rank: `25` vs. TF-IDF Rank: `44`
- **Query:** `I want a first-year coding class to learn basic programming and computational problem solving from scratch.`
- **Ground-truth course:** `CS 124 - Introduction to Computer Science I`

### UIUC Semantic Win #7 — `uiuc_q42` (Humanities & Communication) | Fine-Tuned Rank: `3` vs. TF-IDF Rank: `12`
- **Query:** `Looking for an introductory philosophy course examining moral theories and everyday ethical dilemmas.`
- **Ground-truth course:** `PHIL 104 - Intro to Ethics-ACP`

### UIUC Semantic Win #8 — `uiuc_q49` (Natural Sciences & Engineering) | Fine-Tuned Rank: `1` vs. TF-IDF Rank: `6`
- **Query:** `Recommend a beginner science class about the night sky, planets in the solar system, stars, and space.`
- **Ground-truth course:** `ASTR 100 - Introduction to Astronomy`
