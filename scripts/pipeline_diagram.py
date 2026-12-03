"""Draw the Pipeline 2 diagram shown in notebooks/02_pipeline.ipynb.

Run from the project root:  python scripts/pipeline_diagram.py
Saves images/pipeline2_diagram.png. Boxes marked (P1) are reused from Pipeline 1.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

NEW_COLOR, P1_COLOR = "#2a78d6", "#8a8984"  # border colour: new in Pipeline 2 / reused from Pipeline 1
OUT = Path(__file__).resolve().parent.parent / "images" / "pipeline2_diagram.png"

COLUMNS = [
    ("Data", ["34 shared prompts,\n68 PDFs (2 authors)", "Same PDF extraction\n(PyMuPDF) for\nboth authors"]),
    ("Cleaning\n(01_cleaning.ipynb)", ["Drop cover pages,\npage numbers, code,\ncaptions, equations",
                                       "Cut references,\nappendices,\nAI statements",
                                       "Drop shared prompt text\nand citations; names and\nlong quotes replaced",
                                       "clean_text (P1);\n≥ 400 words\nper author"]),
    ("Chunks", ["200-word chunks", "Balanced: same number\nper author and prompt\n(at most 10)",
                "312 chunks\nfrom 29 prompts"]),
    ("Representations", ["Handcrafted\nfeatures (P1)", "TF-IDF (P1)", "Function-word\nstylometry (NLTK)",
                         "BERT embeddings\n(frozen)"]),
    ("Models", ["Dummy\n(coin flip)", "Logistic regression\n(L2, C = 1) on every\nrepresentation"]),
    ("Evaluation", ["Leave-one-prompt-out\n(29 folds)", "Chunk level:\naccuracy, F1",
                    "Document level:\nmean chunk score →\naccuracy, ROC AUC"]),
]


def draw(columns=COLUMNS, out=OUT):
    fig, ax = plt.subplots(figsize=(17, 6.6))
    ax.set_xlim(0, len(columns))
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    for col, (title, boxes) in enumerate(columns):
        ax.text(col + 0.5, 4.9, title, ha="center", va="center", fontsize=12.5, fontweight="bold")
        for row, label in enumerate(boxes):
            y = 4.15 - row * 1.05
            reused = "(P1)" in label
            ax.add_patch(FancyBboxPatch((col + 0.07, y - 0.43), 0.86, 0.86, boxstyle="round,pad=0.02",
                                        facecolor="#f3f2ee" if reused else "#eef4fc",
                                        edgecolor=P1_COLOR if reused else NEW_COLOR, linewidth=1.2))
            ax.text(col + 0.5, y, label, ha="center", va="center", fontsize=9)
        if col < len(columns) - 1:  # arrow to the next column
            ax.annotate("", xy=(col + 1.06, 2.6), xytext=(col + 0.94, 2.6),
                        arrowprops=dict(arrowstyle="-|>", color="#52514e", lw=1.5))
    fig.suptitle("Pipeline 2 overview   (grey = reused from Pipeline 1, blue = new)", fontsize=13)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    draw()
