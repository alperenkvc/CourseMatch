"""Gradio web interface for semantic lecture recommendation.

Runs locally on CPU using the fine-tuned DistilBERT bi-encoder hosted on Hugging Face Hub (`alperenkvc/coursematch-distilbert`).

Usage:
    python app/app.py
"""

import sys
from pathlib import Path

import gradio as gr

# Ensure imports work when invoked as `python app/app.py` or from repo root
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recommender import CATALOG_SPECS, DEFAULT_MODEL_ID, CourseRecommender

recommender = CourseRecommender(model_id=DEFAULT_MODEL_ID)

def search_lectures(query: str, catalog_name: str, level_filter: str, top_k: int) -> str:
    """Formats top-k semantic recommendations as clean markdown cards"""
    if not query or not query.strip():
        return "Please enter your interests or learning goals above to get lecture recommendations."

    try:
        results, elapsed_ms = recommender.recommend(
            query=query,
            catalog_name=catalog_name,
            level_filter=level_filter,
            top_k=int(top_k)
        )
    except FileNotFoundError as exc:
        return f"**Catalog data not found:** {exc}"

    if not results:
        return f"No courses matched the `{level_filter}` in `{catalog_name}`"

    lines = [
        f"### Top {len(results)} Recommendations — {catalog_name}",
        f"*Model: `{DEFAULT_MODEL_ID}` on `{recommender.device}` | Filter: `{level_filter}` | Query time: `{elapsed_ms} ms`*",
        "",
        "---",
        "",
    ]
    for item in results:
        lines.extend([
            f"#### #{item['rank']} {item['header']}  (`score: {item['score']:.3f}`)",
            f"**{item['meta']}**",
            "",
            item["description"],
            "",
            "---",
            "",
        ])
    return "\n".join(lines)

EXAMPLE_QUERIES = [
    [
        "I am looking for a statistics lecture focused on biological and life-sciences experiments.",
        "UIUC University Catalog",
        "All",
        5,
    ],
    [
        "Recommend a beginner class where I can practice organizing and delivering persuasive oral presentations.",
        "UIUC University Catalog",
        "Beginner",
        5,
    ],
    [
        "I want to learn how search engines work, including vector space retrieval models and text analysis.",
        "UIUC University Catalog",
        "Intermediate",
        5,
    ],
    [
        "I want a beginner-friendly course on Python programming, SQL, and data visualization.",
        "Coursera Catalog",
        "Beginner",
        5,
    ],
]

def build_demo() -> gr.Blocks:
    """Builds the gradio demo interface"""
    with gr.Blocks(title="CourseMatch: Semantic Lecture Recommender") as demo:
        gr.Markdown(
            "# CourseMatch: Semantic Lecture Recommender\n"
            "Describe what you want to learn in plain English to find matching lectures "
            "powered by the fine-tuned DistilBERT model hosted on Hugging Face Hub (`alperenkvc/coursematch-distilbert`)."
        )

        query_box = gr.Textbox(
            label="What would you like to learn next semester?",
            placeholder="e.g. i want a hands-on beginner course on data visualization and Python",
            lines=2
        )

        with gr.Row():
            catalog_dropdown = gr.Dropdown(
                choices=list(CATALOG_SPECS.keys()),
                value="UIUC University Catalog",
                label="Course Catalog"
            )
            level_dropdown = gr.Dropdown(
                choices=["All", "Beginner", "Intermediate", "Advanced"],
                value="All",
                label="Difficulty Level"
            )
            topk_slider = gr.Slider(
                minimum=1,
                maximum=15,
                value=5,
                step=1,
                label="Number of Results (top-k)"
            )

        search_btn = gr.Button("Find Lectures", variant="primary")
        output_md = gr.Markdown(label="Recommended Lectures")

        gr.Examples(
            examples=EXAMPLE_QUERIES,
            inputs=[query_box, catalog_dropdown, level_dropdown, topk_slider],
            label="Try an example student query"
        )

        search_btn.click(
            fn=search_lectures,
            inputs=[query_box, catalog_dropdown, level_dropdown, topk_slider],
            outputs=[output_md]
        )
        query_box.submit(
            fn=search_lectures,
            inputs=[query_box, catalog_dropdown, level_dropdown, topk_slider],
            outputs=[output_md]
        )

    return demo

if __name__ == "__main__":
    app = build_demo()
    app.launch(theme=gr.themes.Soft())