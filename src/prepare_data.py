"""Data preparation pipeline for CourseMatch.

Steps implemented:
    1. Personal data removal: drop personal data columns (Instructor / Instructors)
       and redact any inline email addresses.
    2. Text cleaning and normalization: HTML entity decoding, HTML tag removal,
       Unicode NFKC normalization, smart quote/dash normalization, whitespace
       collapsing, skill list deduplication, and difficulty level normalization.
    3. Filtering: drop missing titles/descriptions, UIUC cross-list pointer
       stubs, too-short descriptions (< 10 words), and non-English entries.
    4. Deduplication: collapse UIUC per-section rows into unique (Subject, Number)
       courses, and remove duplicate titles/descriptions in both catalogs.
    5. Retrieval pair construction: build (student_query, course_text) pairs
       from Coursera's held-out skills and level metadata paired against
       title + level + description (excluding raw skill lists from course_text
       to prevent trivial lexical leakage).
    6. Logging: save real before/after examples for every preprocessing step
       to results/preprocessing_examples.md for the project report.

Usage:
    python src/prepare_data.py
"""

import ast
import html
import json
import random
import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
SAMPLE_DIR = Path("data/sample")
RESULTS_DIR = Path("results")

COURSERA_RAW = RAW_DIR / "coursera_courses.csv"
UIUC_RAW = RAW_DIR / "uiuc_course_catalog.csv"
UIUC_QUERIES_JSON = Path("data/external_uiuc_queries.json")

COURSERA_CLEAN = PROCESSED_DIR / "coursera_clean.csv"
UIUC_CLEAN = PROCESSED_DIR / "uiuc_clean.csv"
COURSERA_PAIRS = PROCESSED_DIR / "coursera_pairs.csv"
TRAIN_SPLIT = PROCESSED_DIR / "coursera_train.csv"
VAL_SPLIT = PROCESSED_DIR / "coursera_val.csv"
TEST_SPLIT = PROCESSED_DIR / "coursera_test.csv"
UIUC_EVAL = PROCESSED_DIR / "uiuc_eval.csv"

SAMPLE_COURSERA_PAIRS = SAMPLE_DIR / "coursera_pairs_sample.csv"
SAMPLE_UIUC_CATALOG = SAMPLE_DIR / "uiuc_catalog_sample.csv"
SAMPLE_UIUC_EVAL = SAMPLE_DIR / "uiuc_eval_sample.csv"

EXAMPLES_LOG = RESULTS_DIR / "preprocessing_examples.md"
STATS_JSON = RESULTS_DIR / "data_stats.json"
STATS_MD = RESULTS_DIR / "data_stats.md"

COURSERA_PERSONAL_COLS = ["Instructor"]
UIUC_PERSONAL_COLS = ["Instructors"]

MIN_DESC_WORDS = 10
MIN_SKILLS_FOR_QUERY = 2
RANDOM_SEED = 42

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
HTML_TAG_RE = re.compile(r"<[^>]+>")
HTML_ENTITY_RE = re.compile(r"&[a-zA-Z#0-9]+;")
CROSSLIST_STUB_RE = re.compile(
    r"^same as .*\bsee\s+[a-z]+\s+\d+[a-z]?\.?$", re.IGNORECASE
)
WHITESPACE_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[a-zA-Z]+")

ENGLISH_STOPWORDS = {
    "the", "and", "to", "of", "in", "a", "for", "with", "this", "is",
    "you", "will", "course", "on", "that", "as", "are", "from", "by",
    "an", "be", "or", "how", "learn", "students", "study", "introduction",
}
NON_ENGLISH_STOPWORDS = {
    # Spanish / Portuguese
    "el", "la", "los", "las", "del", "para", "con", "una", "este", "esta",
    "curso", "que", "por", "como", "sobre", "aprender", "dos", "das", "uma",
    "com", "você", "voce", "seu", "sua",
    # French
    "le", "les", "des", "dans", "pour", "avec", "une", "cours", "sur",
    "vous", "est", "sont", "cette", "apprentissage",
    # German
    "der", "die", "und", "für", "mit", "eine", "einen", "kurs", "sie",
    "werden", "wird", "über", "lernen",
}

GENERAL_QUERY_TEMPLATES = [
    "I want to take a lecture to learn {skills}.",
    "Looking for a course focused on {skills}.",
    "Which course teaches {skills}?",
    "I am interested in studying {skills} next semester.",
    "Recommend a lecture covering {skills}.",
]

LEVEL_QUERY_TEMPLATES = [
    "I am looking for a {level} course to learn {skills}.",
    "Recommend a {level}-level lecture covering {skills}.",
    "Which {level} class teaches {skills}?",
    "I want a {level} elective focused on {skills}.",
]


def drop_personal_data(
    df: pd.DataFrame, personal_cols: list[str], dataset_name: str
) -> tuple[pd.DataFrame, list[str]]:
    """Remove columns containing personal data."""
    existing = [col for col in personal_cols if col in df.columns]
    cleaned = df.drop(columns=existing).copy()
    print(f"[{dataset_name}] Dropped personal columns: {existing}")
    return cleaned, existing


def clean_text(text: object) -> str:
    """Decode HTML, normalize Unicode/punctuation, redact emails, and collapse whitespace."""
    if pd.isna(text):
        return ""
    s = str(text)
    s = html.unescape(s)
    s = HTML_TAG_RE.sub(" ", s)
    s = EMAIL_RE.sub("[EMAIL]", s)
    s = unicodedata.normalize("NFKC", s)

    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
        "\u200b": "",
        "\ufeff": "",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)

    s = WHITESPACE_RE.sub(" ", s).strip()
    return s


def parse_and_clean_skills(raw_skills: object) -> list[str]:
    """Parse stringified skill list, clean entries, and remove case-insensitive duplicates."""
    if pd.isna(raw_skills):
        return []
    text = str(raw_skills).strip()
    if not text or text == "[]":
        return []
    try:
        parsed = ast.literal_eval(text)
        if not isinstance(parsed, list):
            parsed = [str(parsed)]
    except (ValueError, SyntaxError):
        parsed = [item.strip() for item in text.strip("[]").split(",")]

    seen: set[str] = set()
    unique_skills: list[str] = []
    for item in parsed:
        skill = clean_text(item)
        key = skill.lower()
        if skill and key not in seen:
            seen.add(key)
            unique_skills.append(skill)
    return unique_skills


def normalize_level(raw_level: object) -> str:
    """Standardize Coursera difficulty level labels."""
    if pd.isna(raw_level):
        return "Unspecified"
    val = clean_text(raw_level).lower()
    if "beginner" in val:
        return "Beginner"
    if "intermediate" in val:
        return "Intermediate"
    if "advanced" in val:
        return "Advanced"
    return "Unspecified"


def is_english(text: str) -> bool:
    """Deterministic English filter on the main overview (first 500 chars) to avoid rejecting
    English courses that append a secondary translation at the end of the description."""
    if not text:
        return False
    lead = text[:500]
    non_space = [ch for ch in lead if not ch.isspace()]
    if not non_space:
        return False

    non_ascii_ratio = sum(ord(ch) > 127 for ch in non_space) / len(non_space)
    if non_ascii_ratio > 0.10:
        return False

    tokens = [w.lower() for w in WORD_RE.findall(lead)]
    if len(tokens) < 5:
        return False

    en_hits = sum(1 for t in tokens if t in ENGLISH_STOPWORDS)
    non_en_hits = sum(1 for t in tokens if t in NON_ENGLISH_STOPWORDS)
    return en_hits >= 1 and en_hits >= non_en_hits


def clip_to_word_boundary(text: str, max_len: int = 180) -> str:
    """Truncate text cleanly at a word boundary with ellipsis."""
    if len(text) <= max_len:
        return text
    clipped = text[:max_len].rsplit(" ", 1)[0].rstrip(" ,;:")
    return clipped + "..."


def normalize_key(text: str) -> str:
    """Create a canonical lowercase alphanumeric key for deduplication."""
    return WHITESPACE_RE.sub(" ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def format_skill_phrase(skills: list[str]) -> str:
    """Join a list of skills into natural English prose."""
    cleaned = [s.strip() for s in skills if s.strip()]
    if len(cleaned) == 1:
        return cleaned[0]
    if len(cleaned) == 2:
        return f"{cleaned[0]} and {cleaned[1]}"
    return ", ".join(cleaned[:-1]) + f", and {cleaned[-1]}"


def infer_uiuc_level(course_number: str) -> str:
    """Infer standard university difficulty level from UIUC course numbering."""
    digits = re.findall(r"\d+", str(course_number))
    if not digits:
        return "Unspecified"
    num = int(digits[0])
    if num < 300:
        return "Beginner"
    if num < 500:
        return "Intermediate"
    return "Advanced"


def format_course_text(title: str, level: str, description: str) -> str:
    """Build the indexed course document text (excludes raw Skills to prevent lexical leakage)."""
    return f"Title: {title} | Level: {level} | Description: {description}"


def prepare_coursera(df: pd.DataFrame, examples: dict) -> pd.DataFrame:
    """Clean, filter, and deduplicate the primary Coursera course catalog."""
    print("=" * 64)
    print("PREPARING PRIMARY DATASET: Coursera Courses")
    print("=" * 64)
    n0 = len(df)
    print(f"Start rows: {n0:,}")

    examples["coursera_cols_before"] = list(df.columns)
    df, dropped_cols = drop_personal_data(df, COURSERA_PERSONAL_COLS, "Coursera")
    examples["coursera_dropped_cols"] = dropped_cols
    examples["coursera_cols_after"] = list(df.columns)

    # Capture real before/after examples for the report (snapped to clean sentence/word boundaries)
    html_mask = df["Description"].fillna("").str.contains(HTML_TAG_RE)
    if html_mask.any():
        idx = df[html_mask].index[0]
        raw_desc = str(df.loc[idx, "Description"])
        m = HTML_TAG_RE.search(raw_desc)
        if m:
            # Start at the beginning of the sentence containing the first HTML tag
            sent_start = raw_desc.rfind(".", 0, m.start())
            start = sent_start + 1 if sent_start != -1 else 0
            snippet_raw = clip_to_word_boundary(raw_desc[start:].strip(), max_len=190)
        else:
            snippet_raw = clip_to_word_boundary(raw_desc.strip(), max_len=190)
        examples["coursera_html_before"] = snippet_raw
        examples["coursera_html_after"] = clean_text(snippet_raw)

    smart_quote_mask = df["Description"].fillna("").str.contains("[\u2018\u2019\u201c\u201d]")
    if smart_quote_mask.any():
        raw_sq_full = str(df.loc[smart_quote_mask, "Description"].iloc[0]).strip()
        raw_sq = clip_to_word_boundary(raw_sq_full, max_len=180)
        examples["coursera_unicode_before"] = raw_sq
        examples["coursera_unicode_after"] = clean_text(raw_sq)

    for val in df["Skills"].dropna():
        s = str(val)
        if s != "[]":
            examples["coursera_skills_before"] = s
            examples["coursera_skills_after"] = parse_and_clean_skills(s)
            break

    examples["coursera_level_before"] = ["Beginner level", "Intermediate level", "Advanced level", "NaN"]
    examples["coursera_level_after"] = [
        normalize_level("Beginner level"),
        normalize_level("Intermediate level"),
        normalize_level("Advanced level"),
        normalize_level(float("nan")),
    ]

    # Clean text columns
    df["title"] = df["title"].apply(clean_text)
    df["description"] = df["Description"].apply(clean_text)
    df["organization"] = df["Organization"].apply(clean_text)
    df["level"] = df["Level"].apply(normalize_level)
    df["skills_list"] = df["Skills"].apply(parse_and_clean_skills)
    df["skills"] = df["skills_list"].apply(lambda items: "; ".join(items))
    df["num_skills"] = df["skills_list"].apply(len)
    df["url"] = df["URL"].apply(clean_text)

    # Filter missing title/description
    df = df[(df["title"] != "") & (df["description"] != "")].copy()
    print(f"After dropping missing title/description: {len(df):,} (removed {n0 - len(df):,})")

    # Filter too-short descriptions
    n_prev = len(df)
    df["desc_words"] = df["description"].str.split().str.len()
    df = df[df["desc_words"] >= MIN_DESC_WORDS].copy()
    print(f"After dropping descriptions < {MIN_DESC_WORDS} words: {len(df):,} (removed {n_prev - len(df):,})")

    # Filter non-English descriptions
    n_prev = len(df)
    eng_mask = df["description"].apply(is_english)
    examples["coursera_non_english_removed"] = df.loc[~eng_mask, ["title", "description"]].head(3).to_dict("records")
    df = df[eng_mask].copy()
    print(f"After English filter: {len(df):,} (removed {n_prev - len(df):,})")

    # Deduplicate by normalized description, then normalized title (keeping richest row)
    n_prev = len(df)
    df["title_key"] = df["title"].apply(normalize_key)
    df["desc_key"] = df["description"].apply(normalize_key)
    df = df.sort_values(by=["num_skills", "desc_words"], ascending=[False, False])
    df = df.drop_duplicates(subset=["desc_key"], keep="first")
    df = df.drop_duplicates(subset=["title_key"], keep="first")
    df = df.reset_index(drop=True)
    examples["coursera_dedup_removed"] = n_prev - len(df)
    print(f"After deduplication (description + title): {len(df):,} (removed {n_prev - len(df):,})")

    df["course_id"] = [f"coursera_{i:04d}" for i in range(len(df))]
    keep_cols = [
        "course_id",
        "title",
        "description",
        "skills",
        "num_skills",
        "level",
        "organization",
        "desc_words",
        "url",
    ]
    return df[keep_cols]


def prepare_uiuc(df: pd.DataFrame, examples: dict) -> pd.DataFrame:
    """Clean, collapse sections to unique courses, filter, and deduplicate UIUC catalog."""
    print("\n" + "=" * 64)
    print("PREPARING EXTERNAL DATASET: UIUC Course Catalog")
    print("=" * 64)
    n0 = len(df)
    print(f"Start rows (individual class sections): {n0:,}")

    examples["uiuc_cols_before"] = list(df.columns)
    df, dropped_cols = drop_personal_data(df, UIUC_PERSONAL_COLS, "UIUC")
    examples["uiuc_dropped_cols"] = dropped_cols
    examples["uiuc_cols_after"] = list(df.columns)

    entity_mask = df["Name"].fillna("").str.contains(HTML_ENTITY_RE)
    if entity_mask.any():
        raw_entity_title = str(df.loc[entity_mask, "Name"].iloc[0])
        examples["uiuc_entity_before"] = raw_entity_title
        examples["uiuc_entity_after"] = clean_text(raw_entity_title)

    # Clean key text fields
    df["subject"] = df["Subject"].apply(clean_text).str.upper()
    df["number"] = df["Number"].apply(clean_text)
    df["course_code"] = df["subject"] + " " + df["number"]
    df["title"] = df["Name"].apply(clean_text)
    df["description"] = df["Description"].apply(clean_text)
    df["credit_hours"] = df["Credit Hours"].apply(clean_text)
    df["degree_attributes"] = df["Degree Attributes"].apply(clean_text)
    df["desc_words"] = df["description"].str.split().str.len()

    # Collapse per-section rows into unique courses by (subject, number)
    n_prev = len(df)
    df = df.sort_values(
        by=["desc_words", "degree_attributes"], ascending=[False, False]
    )
    df = df.drop_duplicates(subset=["subject", "number"], keep="first").copy()
    examples["uiuc_sections_collapsed"] = n_prev - len(df)
    print(
        f"After collapsing sections to unique (Subject, Number): {len(df):,} "
        f"(collapsed {n_prev - len(df):,} section rows)"
    )

    # Filter missing title/description
    n_prev = len(df)
    df = df[(df["title"] != "") & (df["description"] != "")].copy()
    print(f"After dropping missing title/description: {len(df):,} (removed {n_prev - len(df):,})")

    # Filter cross-list pointer stubs
    n_prev = len(df)
    stub_mask = df["description"].str.match(CROSSLIST_STUB_RE)
    examples["uiuc_stubs_removed"] = df.loc[stub_mask, ["course_code", "description"]].head(2).to_dict("records")
    df = df[~stub_mask].copy()
    print(f"After dropping cross-list pointer stubs: {len(df):,} (removed {n_prev - len(df):,})")

    # Filter too-short descriptions
    n_prev = len(df)
    short_mask = df["desc_words"] < MIN_DESC_WORDS
    examples["uiuc_short_removed"] = df.loc[short_mask, ["course_code", "description"]].head(2).to_dict("records")
    df = df[~short_mask].copy()
    print(f"After dropping descriptions < {MIN_DESC_WORDS} words: {len(df):,} (removed {n_prev - len(df):,})")

    # Filter non-English descriptions
    n_prev = len(df)
    df = df[df["description"].apply(is_english)].copy()
    print(f"After English filter: {len(df):,} (removed {n_prev - len(df):,})")

    # Deduplicate by normalized description and title
    n_prev = len(df)
    df["desc_key"] = df["description"].apply(normalize_key)
    df["title_key"] = df["title"].apply(normalize_key)
    df = df.drop_duplicates(subset=["desc_key"], keep="first")
    df = df.drop_duplicates(subset=["title_key"], keep="first")
    df = df.sort_values(by=["subject", "number"]).reset_index(drop=True)
    examples["uiuc_dedup_removed"] = n_prev - len(df)
    print(f"After deduplication (description + title): {len(df):,} (removed {n_prev - len(df):,})")

    df["course_id"] = [f"uiuc_{i:04d}" for i in range(len(df))]
    df["level"] = df["number"].apply(infer_uiuc_level)
    df["course_text"] = [
        format_course_text(f"{code} - {title}", lvl, desc)
        for code, title, lvl, desc in zip(
            df["course_code"], df["title"], df["level"], df["description"]
        )
    ]
    df["course_text_words"] = df["course_text"].str.split().str.len()
    keep_cols = [
        "course_id",
        "course_code",
        "subject",
        "number",
        "title",
        "level",
        "description",
        "course_text",
        "credit_hours",
        "degree_attributes",
        "desc_words",
        "course_text_words",
    ]
    return df[keep_cols]


def build_coursera_pairs(
    coursera_clean: pd.DataFrame, examples: dict, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """Build (student_query, course_text) retrieval pairs from held-out Coursera skills.

    To avoid trivial lexical leakage, `course_text` contains ONLY title, difficulty level,
    and course description—never the raw `skills` column used to synthesize `student_query`.
    Courses with >= 4 unique skills yield 2 distinct queries built from disjoint skill subsets;
    courses with 2-3 unique skills yield 1 query.
    """
    print("\n" + "=" * 64)
    print("BUILDING RETRIEVAL PAIRS: (student_query, course_text)")
    print("=" * 64)
    rng = random.Random(seed)

    eligible = coursera_clean[coursera_clean["num_skills"] >= MIN_SKILLS_FOR_QUERY].copy()
    print(
        f"Eligible Coursera courses (>= {MIN_SKILLS_FOR_QUERY} unique skills): "
        f"{len(eligible):,} / {len(coursera_clean):,}"
    )

    records: list[dict] = []
    pair_examples: list[dict] = []

    for row in eligible.itertuples(index=False):
        skills = [s.strip() for s in str(row.skills).split(";") if s.strip()]
        shuffled = skills[:]
        rng.shuffle(shuffled)

        # Build 1 subset (2-3 skills) or 2 disjoint subsets (2-4 skills each)
        if len(shuffled) >= 4:
            subset1 = shuffled[: min(4, len(shuffled) // 2)]
            remaining = shuffled[len(subset1):]
            subset2 = remaining[: min(4, len(remaining))]
            subsets = [subset1, subset2]
        else:
            subsets = [shuffled[:3]]

        course_text = format_course_text(row.title, row.level, row.description)
        has_level = row.level != "Unspecified"

        course_queries = []
        for q_idx, skill_subset in enumerate(subsets):
            skills_phrase = format_skill_phrase(skill_subset)
            # Alternate between level-conditioned and general phrasing when level is known
            if has_level and (q_idx == 0 and rng.random() < 0.65):
                template = rng.choice(LEVEL_QUERY_TEMPLATES)
                query = template.format(level=row.level.lower(), skills=skills_phrase)
            else:
                template = rng.choice(GENERAL_QUERY_TEMPLATES)
                query = template.format(skills=skills_phrase)

            pair_id = f"{row.course_id}_q{q_idx + 1}"
            record = {
                "pair_id": pair_id,
                "course_id": row.course_id,
                "title": row.title,
                "level": row.level,
                "skills_used": "; ".join(skill_subset),
                "student_query": query,
                "course_text": course_text,
                "query_words": len(query.split()),
                "course_text_words": len(course_text.split()),
            }
            records.append(record)
            course_queries.append((skill_subset, query))

        if len(pair_examples) < 3 and len(subsets) == 2:
            pair_examples.append(
                {
                    "course_id": row.course_id,
                    "title": row.title,
                    "level": row.level,
                    "all_skills": row.skills,
                    "queries": course_queries,
                    "course_text": course_text,
                }
            )

    pairs_df = pd.DataFrame(records)
    examples["pair_examples"] = pair_examples
    print(f"Generated {len(pairs_df):,} retrieval pairs across {pairs_df['course_id'].nunique():,} unique courses.")
    print(
        f"Query word length: mean={pairs_df['query_words'].mean():.1f}, "
        f"median={pairs_df['query_words'].median():.0f}, "
        f"min={pairs_df['query_words'].min()}, max={pairs_df['query_words'].max()}"
    )
    print(
        f"Course text word length: mean={pairs_df['course_text_words'].mean():.1f}, "
        f"median={pairs_df['course_text_words'].median():.0f}, "
        f"min={pairs_df['course_text_words'].min()}, max={pairs_df['course_text_words'].max()}"
    )
    return pairs_df


def split_coursera_by_course(
    pairs_df: pd.DataFrame, examples: dict, seed: int = RANDOM_SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split Coursera pairs 70/15/15 grouped by unique course_id and stratified by level.

    All queries belonging to the same course_id are placed in the same split so no course
    title or description leaks across train, validation, and test sets.
    """
    print("\n" + "=" * 64)
    print("SPLITTING COURSERA DATA BY UNIQUE COURSE (70% / 15% / 15%)")
    print("=" * 64)

    unique_courses = (
        pairs_df[["course_id", "level"]]
        .drop_duplicates(subset=["course_id"])
        .sort_values("course_id")
        .reset_index(drop=True)
    )

    train_courses, temp_courses = train_test_split(
        unique_courses,
        test_size=0.30,
        stratify=unique_courses["level"],
        random_state=seed,
    )
    val_courses, test_courses = train_test_split(
        temp_courses,
        test_size=0.50,
        stratify=temp_courses["level"],
        random_state=seed,
    )

    train_ids = set(train_courses["course_id"])
    val_ids = set(val_courses["course_id"])
    test_ids = set(test_courses["course_id"])

    train_df = pairs_df[pairs_df["course_id"].isin(train_ids)].reset_index(drop=True)
    val_df = pairs_df[pairs_df["course_id"].isin(val_ids)].reset_index(drop=True)
    test_df = pairs_df[pairs_df["course_id"].isin(test_ids)].reset_index(drop=True)

    # Explicit zero-leakage checks on both course_id and course_text
    assert train_ids.isdisjoint(val_ids), "Leakage: train and val share course_id!"
    assert train_ids.isdisjoint(test_ids), "Leakage: train and test share course_id!"
    assert val_ids.isdisjoint(test_ids), "Leakage: val and test share course_id!"

    train_texts = set(train_df["course_text"])
    val_texts = set(val_df["course_text"])
    test_texts = set(test_df["course_text"])
    assert train_texts.isdisjoint(val_texts), "Leakage: train and val share course_text!"
    assert train_texts.isdisjoint(test_texts), "Leakage: train and test share course_text!"
    assert val_texts.isdisjoint(test_texts), "Leakage: val and test share course_text!"

    split_summary = []
    for name, df_split in [("train", train_df), ("val", val_df), ("test", test_df)]:
        n_courses = df_split["course_id"].nunique()
        n_pairs = len(df_split)
        level_counts = (
            df_split.drop_duplicates("course_id")["level"].value_counts().to_dict()
        )
        split_summary.append(
            {
                "split": name,
                "courses": n_courses,
                "course_pct": round(100.0 * n_courses / len(unique_courses), 2),
                "pairs": n_pairs,
                "pair_pct": round(100.0 * n_pairs / len(pairs_df), 2),
                "levels": level_counts,
            }
        )
        print(
            f"  {name:5s}: {n_courses:4,d} courses ({100.0 * n_courses / len(unique_courses):5.2f}%) | "
            f"{n_pairs:4,d} pairs ({100.0 * n_pairs / len(pairs_df):5.2f}%) | "
            f"levels={level_counts}"
        )

    print("  Leakage check passed: 0 overlapping course_ids and 0 overlapping course_texts.")
    examples["split_summary"] = split_summary
    return train_df, val_df, test_df


def build_uiuc_eval_set(uiuc_clean: pd.DataFrame, examples: dict) -> pd.DataFrame:
    """Join curated external student queries against the cleaned UIUC course catalog."""
    print("\n" + "=" * 64)
    print("PREPARING EXTERNAL EVALUATION SET: UIUC Queries")
    print("=" * 64)
    raw_queries = json.loads(UIUC_QUERIES_JSON.read_text(encoding="utf-8"))
    queries_df = pd.DataFrame(raw_queries)

    lookup = uiuc_clean.set_index("course_code")[
        ["course_id", "subject", "title", "level", "course_text"]
    ]
    missing = [
        code for code in queries_df["target_course_code"] if code not in lookup.index
    ]
    assert not missing, f"External UIUC query targets missing from catalog: {missing}"

    eval_df = queries_df.merge(
        lookup.reset_index(),
        left_on="target_course_code",
        right_on="course_code",
        how="left",
    ).drop(columns=["course_code"])
    eval_df["query_words"] = eval_df["student_query"].str.split().str.len()

    cat_counts = eval_df["category"].value_counts().to_dict()
    print(
        f"Verified {len(eval_df)} / {len(queries_df)} external UIUC queries against "
        f"{len(uiuc_clean):,} unique UIUC courses."
    )
    print(f"Unique UIUC departments covered: {eval_df['subject'].nunique()}")
    print(f"Category breakdown: {cat_counts}")
    print(
        f"External query word length: mean={eval_df['query_words'].mean():.1f}, "
        f"median={eval_df['query_words'].median():.0f}, "
        f"min={eval_df['query_words'].min()}, max={eval_df['query_words'].max()}"
    )

    examples["uiuc_eval_summary"] = {
        "num_queries": len(eval_df),
        "catalog_size": len(uiuc_clean),
        "num_departments": int(eval_df["subject"].nunique()),
        "categories": cat_counts,
        "samples": eval_df[
            ["query_id", "category", "student_query", "target_course_code", "title"]
        ]
        .head(3)
        .to_dict("records"),
    }
    return eval_df


def length_summary(series: pd.Series) -> dict[str, float | int]:
    """Compute descriptive statistics for a numeric word-count series."""
    return {
        "min": int(series.min()),
        "median": float(series.median()),
        "mean": round(float(series.mean()), 2),
        "p90": float(series.quantile(0.90)),
        "max": int(series.max()),
    }


def save_prepared_samples(
    train_df: pd.DataFrame, uiuc_clean: pd.DataFrame, uiuc_eval_df: pd.DataFrame
) -> None:
    """Save small, git-tracked samples of the prepared datasets under data/sample/."""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    train_df.head(20).to_csv(SAMPLE_COURSERA_PAIRS, index=False)
    uiuc_clean.head(20).to_csv(SAMPLE_UIUC_CATALOG, index=False)
    uiuc_eval_df.head(10).to_csv(SAMPLE_UIUC_EVAL, index=False)

    print(
        f"Saved prepared samples -> {SAMPLE_COURSERA_PAIRS} (20 rows), "
        f"{SAMPLE_UIUC_CATALOG} (20 rows), {SAMPLE_UIUC_EVAL} (10 rows)"
    )


def save_dataset_statistics(
    coursera_raw_count: int,
    uiuc_raw_count: int,
    coursera_clean: pd.DataFrame,
    coursera_pairs: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    uiuc_clean: pd.DataFrame,
    uiuc_eval_df: pd.DataFrame,
) -> None:
    """Save dataset counts, difficulty balance, and text-length statistics to results/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    stats = {
        "coursera_primary": {
            "raw_rows": coursera_raw_count,
            "clean_unique_courses": int(len(coursera_clean)),
            "courses_with_min_skills": int(coursera_pairs["course_id"].nunique()),
            "total_retrieval_pairs": int(len(coursera_pairs)),
            "clean_level_balance": {
                k: int(v) for k, v in coursera_clean["level"].value_counts().items()
            },
            "splits": {
                name: {
                    "unique_courses": int(df_s["course_id"].nunique()),
                    "pairs": int(len(df_s)),
                    "level_balance_courses": {
                        k: int(v)
                        for k, v in df_s.drop_duplicates("course_id")["level"]
                        .value_counts()
                        .items()
                    },
                }
                for name, df_s in [
                    ("train", train_df),
                    ("val", val_df),
                    ("test", test_df),
                ]
            },
            "text_lengths_words": {
                "student_query": length_summary(coursera_pairs["query_words"]),
                "course_description": length_summary(coursera_clean["desc_words"]),
                "course_text": length_summary(coursera_pairs["course_text_words"]),
            },
        },
        "uiuc_external": {
            "raw_section_rows": uiuc_raw_count,
            "clean_unique_courses": int(len(uiuc_clean)),
            "unique_departments": int(uiuc_clean["subject"].nunique()),
            "level_balance_courses": {
                k: int(v) for k, v in uiuc_clean["level"].value_counts().items()
            },
            "eval_queries": int(len(uiuc_eval_df)),
            "eval_departments_covered": int(uiuc_eval_df["subject"].nunique()),
            "eval_category_balance": {
                k: int(v) for k, v in uiuc_eval_df["category"].value_counts().items()
            },
            "text_lengths_words": {
                "eval_query": length_summary(uiuc_eval_df["query_words"]),
                "course_description": length_summary(uiuc_clean["desc_words"]),
                "course_text": length_summary(uiuc_clean["course_text_words"]),
            },
        },
    }

    STATS_JSON.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    c = stats["coursera_primary"]
    u = stats["uiuc_external"]
    md_lines = [
        "# Dataset Statistics",
        "",
        "Generated automatically by `src/prepare_data.py` (`RANDOM_SEED = 42`).",
        "",
        "## 1. Dataset Sizes",
        "",
        "| Dataset | Raw Rows | Clean Unique Courses | Retrieval / Eval Pairs |",
        "| --- | ---: | ---: | ---: |",
        f"| Coursera (Primary) | {c['raw_rows']:,} | {c['clean_unique_courses']:,} ({c['courses_with_min_skills']:,} with ≥2 skills) | {c['total_retrieval_pairs']:,} |",
        f"| UIUC (External) | {u['raw_section_rows']:,} (sections) | {u['clean_unique_courses']:,} ({u['unique_departments']} depts) | {u['eval_queries']:,} ({u['eval_departments_covered']} depts) |",
        "",
        "## 2. Coursera Leak-Free Split Sizes & Difficulty Balance",
        "",
        "| Split | Unique Courses | Pairs | Beginner | Intermediate | Advanced | Unspecified |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ["train", "val", "test"]:
        s = c["splits"][name]
        lb = s["level_balance_courses"]
        md_lines.append(
            f"| `{name}` | {s['unique_courses']:,} | {s['pairs']:,} | "
            f"{lb.get('Beginner', 0):,} | {lb.get('Intermediate', 0):,} | "
            f"{lb.get('Advanced', 0):,} | {lb.get('Unspecified', 0):,} |"
        )

    md_lines.extend([
        "",
        "## 3. UIUC External Catalog Difficulty Balance",
        "",
        "| Level (Inferred from Course Number) | Courses | Share |",
        "| --- | ---: | ---: |",
    ])
    for lvl in ["Beginner", "Intermediate", "Advanced", "Unspecified"]:
        cnt = u["level_balance_courses"].get(lvl, 0)
        if cnt:
            pct = 100.0 * cnt / u["clean_unique_courses"]
            md_lines.append(f"| {lvl} | {cnt:,} | {pct:.1f}% |")

    md_lines.extend([
        "",
        "## 4. Text Lengths (Words)",
        "",
        "| Field | Min | Median | Mean | 90th Pct | Max |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    length_rows = [
        ("Coursera `student_query`", c["text_lengths_words"]["student_query"]),
        ("Coursera `course_description`", c["text_lengths_words"]["course_description"]),
        ("Coursera `course_text`", c["text_lengths_words"]["course_text"]),
        ("UIUC `eval_query`", u["text_lengths_words"]["eval_query"]),
        ("UIUC `course_description`", u["text_lengths_words"]["course_description"]),
        ("UIUC `course_text`", u["text_lengths_words"]["course_text"]),
    ]
    for label, d in length_rows:
        md_lines.append(
            f"| {label} | {d['min']:,} | {d['median']:.0f} | {d['mean']:.1f} | {d['p90']:.0f} | {d['max']:,} |"
        )
    md_lines.append("")

    STATS_MD.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Saved dataset statistics -> {STATS_JSON} and {STATS_MD}")


def save_preprocessing_examples(examples: dict) -> None:
    """Write real before/after preprocessing examples to results/preprocessing_examples.md."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# Preprocessing Before & After Examples",
        "",
        "Automatically generated by `src/prepare_data.py` from real rows in the primary (Coursera) and external (UIUC) datasets for documentation in `report/report.md`.",
        "",
        "---",
        "",
        "## 1. Personal Data Removal",
        f"- **Coursera dropped column(s):** `{examples['coursera_dropped_cols']}` "
        f"({len(examples['coursera_cols_before'])} -> {len(examples['coursera_cols_after'])} columns)",
        f"- **UIUC dropped column(s):** `{examples['uiuc_dropped_cols']}` "
        f"({len(examples['uiuc_cols_before'])} -> {len(examples['uiuc_cols_after'])} columns)",
        "- Inline email addresses (if any) are redacted to `[EMAIL]` during text cleaning.",
        "",
        "## 2. HTML Tag & Entity Cleaning + Unicode Normalization",
        "### Coursera HTML tag & whitespace removal",
        f"- **Before:** `{examples.get('coursera_html_before', 'N/A')}`",
        f"- **After:**  `{examples.get('coursera_html_after', 'N/A')}`",
        "",
        "### Coursera Unicode smart-quote normalization",
        f"- **Before:** `{examples.get('coursera_unicode_before', 'N/A')}`",
        f"- **After:**  `{examples.get('coursera_unicode_after', 'N/A')}`",
        "",
        "### UIUC HTML entity decoding",
        f"- **Before:** `{examples.get('uiuc_entity_before', 'N/A')}`",
        f"- **After:**  `{examples.get('uiuc_entity_after', 'N/A')}`",
        "",
        "## 3. Skill List Deduplication & Difficulty Normalization (Coursera)",
        f"- **Skills Before:** `{examples.get('coursera_skills_before', 'N/A')}`",
        f"- **Skills After:**  `{examples.get('coursera_skills_after', 'N/A')}`",
        f"- **Levels Before:** `{examples.get('coursera_level_before', [])}`",
        f"- **Levels After:**  `{examples.get('coursera_level_after', [])}`",
        "",
        "## 4. Filtering Examples (Removed Records)",
        "### Non-English Coursera courses removed",
    ]
    for item in examples.get("coursera_non_english_removed", []):
        lines.append(f"- **{item['title']}:** `{item['description'][:120]}...`")

    lines.extend(["", "### UIUC cross-list pointer stubs removed"])
    for item in examples.get("uiuc_stubs_removed", []):
        lines.append(f"- **{item['course_code']}:** `{item['description']}`")

    lines.extend(["", "### UIUC short (<10 words) boilerplate descriptions removed"])
    for item in examples.get("uiuc_short_removed", []):
        lines.append(f"- **{item['course_code']}:** `{item['description']}`")

    lines.extend([
        "",
        "## 5. Deduplication Summary",
        f"- **Coursera:** removed `{examples['coursera_dedup_removed']}` duplicate courses (by normalized description/title).",
        f"- **UIUC:** collapsed `{examples['uiuc_sections_collapsed']:,}` per-section rows into unique `(Subject, Number)` courses, then removed `{examples['uiuc_dedup_removed']}` remaining duplicate descriptions/titles.",
        "",
        "## 6. `(student_query, course_text)` Pair Construction",
        "Held-out `Skills` metadata is used to synthesize natural student queries, while `course_text` contains only `Title`, `Level`, and `Description` (excluding raw skill lists to prevent trivial lexical leakage).",
        "",
    ])

    for i, ex in enumerate(examples.get("pair_examples", []), start=1):
        lines.extend([
            f"### Example {i} (`{ex['course_id']}`)",
            f"- **Source course:** `{ex['title']}` (Level: `{ex['level']}`)",
            f"- **Held-out skills:** `{ex['all_skills']}`",
        ])
        for q_i, (subset, query) in enumerate(ex["queries"], start=1):
            lines.append(f"- **Generated `student_query` #{q_i}** (from `{subset}`): `{query}`")
        lines.append(f"- **Indexed `course_text`:** `{ex['course_text'][:280]}...`")
        lines.append("")

    if "split_summary" in examples:
        lines.extend([
            "## 7. Leak-Free Train / Validation / Test Split (Grouped by Unique `course_id`)",
            "Stratified by difficulty `level` at the unique course level (`RANDOM_SEED = 42`). Verified **0** overlapping `course_id`s and **0** overlapping `course_text` strings across all splits.",
            "",
            "| Split | Unique Courses | Course % | Retrieval Pairs | Pair % | Difficulty Distribution (Courses) |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ])
        for row in examples["split_summary"]:
            lvl_str = ", ".join(f"{k}: {v}" for k, v in sorted(row["levels"].items()))
            lines.append(
                f"| `{row['split']}` | {row['courses']:,} | {row['course_pct']:.2f}% | "
                f"{row['pairs']:,} | {row['pair_pct']:.2f}% | {lvl_str} |"
            )
        lines.append("")

    if "uiuc_eval_summary" in examples:
        u = examples["uiuc_eval_summary"]
        lines.extend([
            "## 8. External Evaluation Benchmark (UIUC University Catalog)",
            f"- **Indexed external catalog:** `{u['catalog_size']:,}` unique cleaned UIUC courses formatted with the exact same `Title | Level | Description` template as Coursera.",
            f"- **Curated student queries:** `{u['num_queries']}` plain-English queries spanning `{u['num_departments']}` university departments (stored in `data/external_uiuc_queries.json`).",
            "- **Sample external queries:**",
        ])
        for s in u["samples"]:
            lines.append(
                f"  - `{s['query_id']}` ({s['category']}): \"{s['student_query']}\" -> **`{s['target_course_code']}` ({s['title']})**"
            )
        lines.append("")

    EXAMPLES_LOG.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved real before/after examples -> {EXAMPLES_LOG}")


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    examples: dict = {}

    coursera_raw = pd.read_csv(COURSERA_RAW)
    uiuc_raw = pd.read_csv(UIUC_RAW)

    coursera_clean = prepare_coursera(coursera_raw, examples)
    uiuc_clean = prepare_uiuc(uiuc_raw, examples)
    coursera_pairs = build_coursera_pairs(coursera_clean, examples, seed=RANDOM_SEED)
    train_df, val_df, test_df = split_coursera_by_course(
        coursera_pairs, examples, seed=RANDOM_SEED
    )
    uiuc_eval_df = build_uiuc_eval_set(uiuc_clean, examples)

    coursera_clean.to_csv(COURSERA_CLEAN, index=False)
    uiuc_clean.to_csv(UIUC_CLEAN, index=False)
    coursera_pairs.to_csv(COURSERA_PAIRS, index=False)
    train_df.to_csv(TRAIN_SPLIT, index=False)
    val_df.to_csv(VAL_SPLIT, index=False)
    test_df.to_csv(TEST_SPLIT, index=False)
    uiuc_eval_df.to_csv(UIUC_EVAL, index=False)
    save_prepared_samples(train_df, uiuc_clean, uiuc_eval_df)
    save_dataset_statistics(
        len(coursera_raw),
        len(uiuc_raw),
        coursera_clean,
        coursera_pairs,
        train_df,
        val_df,
        test_df,
        uiuc_clean,
        uiuc_eval_df,
    )
    save_preprocessing_examples(examples)

    print("\n" + "=" * 64)
    print("SUMMARY")
    print("=" * 64)
    print(f"Saved {len(coursera_clean):,} cleaned Coursera courses -> {COURSERA_CLEAN}")
    print(f"Saved {len(uiuc_clean):,} cleaned UIUC courses     -> {UIUC_CLEAN}")
    print(f"Saved {len(coursera_pairs):,} Coursera retrieval pairs -> {COURSERA_PAIRS}")
    print(f"Saved train/val/test splits -> {TRAIN_SPLIT}, {VAL_SPLIT}, {TEST_SPLIT}")
    print(f"Saved {len(uiuc_eval_df):,} external UIUC eval queries -> {UIUC_EVAL}")


if __name__ == "__main__":
    main()
