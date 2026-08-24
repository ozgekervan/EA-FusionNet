from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE

from common import FIGURES, MODELS, ENTITY_FIELDS, selected_final_model, startup

TOP_N_LABELS = 12
SEED = 1729


def _load_ea_fusionnet_module():
    path = Path(__file__).parent / "06_ea_fusionnet.py"
    spec = importlib.util.spec_from_file_location("ea_fusionnet_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def field_categories(maps: dict[str, dict[str, int]], field: str, vocab_size: int) -> list[str]:
    """Index 0 is reserved for UNK (see 06_ea_fusionnet.py's entity_vocab_maps); every other
    index maps back to the training-vocabulary category at that position."""
    inverse = {idx: cat for cat, idx in maps[field].items()}
    return ["UNK"] + [inverse.get(i, f"<idx {i}>") for i in range(1, vocab_size)]


def main() -> None:
    startup("Entity embedding qualitative inspection", gpu=False)
    ea = _load_ea_fusionnet_module()
    maps = ea.entity_vocab_maps()
    final = selected_final_model()

    checkpoint = torch.load(MODELS / final["checkpoint_file"], map_location="cpu")
    state = checkpoint["state_dict"]

    n_fields = len(ENTITY_FIELDS)
    n_cols = 3
    n_rows = -(-n_fields // n_cols)  # ceiling division
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5.5 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax in axes_flat[n_fields:]:
        ax.axis("off")
    for ax, field in zip(axes_flat, ENTITY_FIELDS):
        idx = ENTITY_FIELDS.index(field)
        weight = state[f"entity_branch.embeddings.{idx}.weight"].numpy()
        vocab_size = weight.shape[0]
        categories = field_categories(maps, field, vocab_size)

        n_components = min(2, vocab_size - 1) if vocab_size > 2 else 1
        perplexity = min(30.0, max(5.0, (vocab_size - 1) / 3))
        if vocab_size <= 3:
            coords = np.pad(weight[:, :1], ((0, 0), (0, 1))) if weight.shape[1] > 0 else np.zeros((vocab_size, 2))
        else:
            coords = TSNE(n_components=2, perplexity=perplexity, random_state=SEED, init="pca").fit_transform(weight)

        is_unk = np.array([c == "UNK" for c in categories])
        ax.scatter(coords[~is_unk, 0], coords[~is_unk, 1], s=18, alpha=0.6, color="#4c72b0", label="known category")
        ax.scatter(coords[is_unk, 0], coords[is_unk, 1], s=90, marker="x", color="#d62728", label="UNK")

        # Label only the most frequent categories (by training vocab rank, since vocabs are
        # stored count-sorted only implicitly; use insertion order from the alphabeticaly
        # sorted vocab as a stable, reproducible subset rather than re-deriving frequency here).
        label_idx = list(range(1, min(1 + TOP_N_LABELS, vocab_size)))
        for i in label_idx:
            ax.annotate(categories[i], (coords[i, 0], coords[i, 1]), fontsize=6, alpha=0.8)

        ax.set_title(f"{field} (vocab size {vocab_size}, incl. UNK)", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(fontsize=7, loc="best")

    fig.suptitle(
        f"Qualitative inspection of learned entity embeddings (EA-FusionNet {final['mode'].upper()}, seed 1729), t-SNE projection.\n"
        "This is a 2D projection of a higher-dimensional space; apparent clusters are a visual aid, not an\n"
        "established finding, unless corroborated by a quantitative check.",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "entity_embedding_projection.png")
    plt.close(fig)
    print("Wrote", FIGURES / "entity_embedding_projection.png")


if __name__ == "__main__":
    main()
