from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE

from common import CONFIG, ENTITY_FIELDS, FIGURES, MODELS, read_yaml, require_cuda, selected_final_model, startup

SEED = 1729
MAX_POINTS = 4000  # subsample for tractable t-SNE runtime; test partition has 5742 rows


def _load_ea_fusionnet_module():
    path = Path(__file__).parent / "06_ea_fusionnet.py"
    spec = importlib.util.spec_from_file_location("ea_fusionnet_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    startup("Fused representation qualitative inspection", gpu=True)
    ea = _load_ea_fusionnet_module()
    final = selected_final_model()
    device = torch.device("cuda")

    df = ea.load_modeling_set()
    train, val, test = ea.split_frames(df)
    xs_train, xs_val, xs_test = ea.dense_features(train, val, test, include_entity_frequency=False)
    maps = ea.entity_vocab_maps()
    vocab_sizes = ea.entity_vocab_sizes(maps)
    ent_test = ea.entity_index_array(test, maps)
    xt_train, xt_val, xt_test = ea.cached_text_embeddings(train, val, test)

    arch = read_yaml(CONFIG / "ea_fusionnet_arch.yaml", {})
    embedding_dim = int(arch.get("embedding_dim", 16))
    model = ea.FusionNet(
        xs_train.shape[1], ENTITY_FIELDS, vocab_sizes, embedding_dim, xt_train.shape[1],
        final["mode"], int(arch.get("hidden_width", 128)), float(arch.get("dropout", 0.25)), gated=final["gated"],
    ).to(device)
    checkpoint = torch.load(MODELS / final["checkpoint_file"], map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    y_test = test["is_fatal"].to_numpy()
    rng = np.random.default_rng(SEED)
    n = len(y_test)
    idx = rng.choice(n, size=min(MAX_POINTS, n), replace=False) if n > MAX_POINTS else np.arange(n)

    with torch.no_grad():
        reps = []
        for i in range(0, len(idx), 2048):
            batch = idx[i : i + 2048]
            xs_b = torch.tensor(xs_test[batch]).to(device)
            ent_b = torch.tensor(ent_test[batch]).to(device)
            xt_b = torch.tensor(xt_test[batch]).to(device)
            reps.append(model.fused_representation(xs_b, ent_b, xt_b).cpu().numpy())
        representation = np.concatenate(reps, axis=0)

    coords = TSNE(n_components=2, perplexity=30.0, random_state=SEED, init="pca").fit_transform(representation)
    labels = y_test[idx]

    fig, ax = plt.subplots(figsize=(8, 7))
    for value, color, name in [(0, "#4c72b0", "Serious/Minor"), (1, "#c44e52", "Fatal")]:
        mask = labels == value
        ax.scatter(coords[mask, 0], coords[mask, 1], s=8, alpha=0.5, color=color, label=name)
    ax.legend(fontsize=9, loc="best")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(
        f"t-SNE of EA-FusionNet {final['mode'].upper()}'s fused penultimate-layer representation\n"
        f"(test partition, n={len(idx)} of {n}), colored by true label",
        fontsize=10,
    )
    fig.text(
        0.5, 0.01,
        "Qualitative inspection of a 2D projection; visual separation is not a quantitative\n"
        "claim about class discriminability, that is measured directly by Macro F1/ROC-AUC.",
        ha="center", fontsize=7,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "fused_representation_projection.png")
    plt.close(fig)
    print("Wrote", FIGURES / "fused_representation_projection.png")


if __name__ == "__main__":
    main()
