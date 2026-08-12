"""
Generates outputs/rag_pipeline_diagram.png - a plain-English explainer of how
retrieval-augmented generation actually works, end to end. Doesn't call the
API, so it can be regenerated any time independently of the other scripts.
"""

from pathlib import Path

import matplotlib.pyplot as plt

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"

TEAL = "#087c7f"
CORAL = "#ff6f61"
TEAL_DARK = "#05363d"
LEMON = "#f4c95d"

STEPS = [
    ("Question", "\"What must a firm do\nbefore appointing an\nMSB agent?\"", TEAL_DARK,
     "The user's question, in\nplain English - not the\nsource document."),
    ("Embed", "Question -> a single\n3072-number vector", CORAL,
     "Turns the question into the\nsame kind of numeric\nrepresentation every chunk\nwas already converted to."),
    ("Search", "Compare against 119\nchunk vectors,\nkeep the closest 5", TEAL,
     "Plain cosine similarity -\nno vector database needed\nat this size, just numpy."),
    ("Ground", "Only the retrieved\ntext is placed in\nthe prompt", LEMON,
     "The model is told: answer\nONLY from this text, or say\nso if it isn't covered."),
    ("Answer", "Cited response, e.g.\n\"...(Regulation 19(4))\"", TEAL_DARK,
     "Every claim traces back to\na specific regulation - not\nthe model's general\ntraining knowledge."),
]


def main() -> None:
    fig, ax = plt.subplots(figsize=(15, 4.8))
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    box_w, box_h = 2.5, 1.3
    y_box = 2.7
    xs = [0.25 + i * 2.9 for i in range(len(STEPS))]

    ax.text(7.6, 4.5, "How the RAG system answers a question", fontsize=15, fontweight="bold", color=TEAL_DARK, ha="center")

    for x, (label, example, color, note) in zip(xs, STEPS):
        ax.add_patch(plt.Rectangle((x, y_box), box_w, box_h, facecolor=color, edgecolor="white", linewidth=1.5, zorder=2))
        ax.text(x + box_w / 2, y_box + box_h - 0.28, label, ha="center", va="center", fontsize=12, fontweight="bold", color="white", zorder=3)
        ax.text(x + box_w / 2, y_box + 0.45, example, ha="center", va="center", fontsize=7.5, color="white", zorder=3)
        ax.text(x + box_w / 2, y_box - 0.15, note, ha="center", va="top", fontsize=7.3, color="#5a6c70", zorder=3)

    for x1 in xs[:-1]:
        ax.annotate(
            "", xy=(x1 + box_w + 0.4, y_box + box_h / 2), xytext=(x1 + box_w, y_box + box_h / 2),
            arrowprops=dict(arrowstyle="-|>", color=TEAL_DARK, linewidth=1.6), zorder=1,
        )

    ax.text(
        7.6, 0.35,
        "\"Retrieval-augmented\" = look things up first (Search), THEN generate an answer (Ground + Answer) -\n"
        "instead of relying on what the model already happens to know.",
        ha="center", va="center", fontsize=9.5, color="#5a6c70", style="italic",
    )

    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "rag_pipeline_diagram.png", dpi=150)
    plt.close(fig)
    print(f"Wrote {OUTPUTS_DIR / 'rag_pipeline_diagram.png'}")


if __name__ == "__main__":
    main()
