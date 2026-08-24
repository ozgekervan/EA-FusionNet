from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common import FIGURES, startup

plt.rcParams["figure.dpi"] = 150


def box(ax, xy, w, h, text, facecolor="#e8eef7", edgecolor="#4c72b0", fontsize=9, weight="normal"):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=1.3,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, weight=weight, wrap=True)
    return (x + w / 2, y), (x + w / 2, y + h), (x, y + h / 2), (x + w, y + h / 2)


def arrow(ax, start, end, color="#333333"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, color=color, linewidth=1.2, shrinkA=0, shrinkB=0))


def main() -> None:
    startup("Architecture diagram", gpu=False)
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    input_w, input_h = 2.1, 0.8
    branch_w, branch_h = 2.1, 1.0
    inputs_x = 0.3
    branches_x = 2.9
    input_ys = [8.4, 6.4, 4.4, 2.2]
    labels_in = [
        "Numeric fields\n(NumberOfEngines, Latitude,\nLongitude, event_year, ...)",
        "Low-cardinality\ncategorical fields\n(AirCraftCategory, Scheduled, ...)",
        "Entity fields\n(Make, Model, FAR,\nPurposeOfFlight, State)",
        "ProbableCause\n(narrative text)",
    ]
    labels_branch = [
        "Numeric branch\n(standardized)",
        "Low-cardinality branch\n(one-hot)",
        "Entity-embedding branch\n(learned, per-field)",
        "Text branch\n(frozen sentence encoder\n+ trainable head, A2a)",
    ]

    branch_anchors = []
    for y, lin, lbr in zip(input_ys, labels_in, labels_branch):
        _, _, _, right_in = box(ax, (inputs_x, y), input_w, input_h, lin, facecolor="#f5f5f5", edgecolor="#888888", fontsize=7.8)
        bottom_br, top_br, left_br, right_br = box(ax, (branches_x, y - 0.1), branch_w, branch_h, lbr, facecolor="#e8eef7", edgecolor="#4c72b0", fontsize=8)
        arrow(ax, (inputs_x + input_w, y + input_h / 2), left_br)
        branch_anchors.append(right_br)

    fusion_x, fusion_y, fusion_w, fusion_h = 6.0, 3.6, 2.0, 3.2
    fusion_center = box(
        ax, (fusion_x, fusion_y), fusion_w, fusion_h,
        "Fusion head\n\nConcatenation (A4)\nor\nlearned gate (A5)",
        facecolor="#fdebd3", edgecolor="#c78a3a", fontsize=8.3, weight="bold",
    )
    for anchor in branch_anchors:
        arrow(ax, anchor, (fusion_x, fusion_y + fusion_h / 2))

    mlp_x, mlp_y, mlp_w, mlp_h = 8.5, 4.3, 1.4, 1.4
    box(ax, (mlp_x, mlp_y), mlp_w, mlp_h, "MLP head\n+ sigmoid", facecolor="#e3f0e3", edgecolor="#55813f", fontsize=8)
    arrow(ax, (fusion_x + fusion_w, fusion_y + fusion_h / 2), (mlp_x, mlp_y + mlp_h / 2))

    ax.text(9.85, 5.0, "P(Fatal)", ha="left", va="center", fontsize=9, weight="bold", rotation=90)
    arrow(ax, (mlp_x + mlp_w, mlp_y + mlp_h / 2), (9.8, 5.0))

    ax.text(
        5.0, 0.6,
        "A1: numeric + low-cardinality + entity-embedding branches, no text   A2: text branch only\n"
        "A3: numeric + low-cardinality branches only, frequency-encoded entities (B1 feature set)\n"
        "A4: all branches, concatenation fusion (promoted final model)   A5: all branches, gated fusion",
        ha="center", va="center", fontsize=7.5, style="italic",
    )

    ax.set_title("EA-FusionNet: branch structure and fusion head", fontsize=12, pad=14)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "architecture_diagram.png", bbox_inches="tight")
    plt.close(fig)
    print("Wrote", FIGURES / "architecture_diagram.png")


if __name__ == "__main__":
    main()
