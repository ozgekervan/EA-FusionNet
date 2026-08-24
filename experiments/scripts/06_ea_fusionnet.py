from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import CONFIG, ENTITY_FIELDS, LOGS, MODELS, RESULTS, fixed_seeds, load_modeling_set, read_json, read_yaml, require_cuda, split_frames, startup, write_json
from model_utils import evaluate_and_record, feature_list, sentence_embeddings


def entity_vocab_maps() -> dict[str, dict[str, int]]:
    """Category -> embedding index, fit train-only (per D7/D9). Index 0 is reserved for
    any value not present in the training vocabulary (the pipeline already collapses such
    values to the literal string "UNK" in 02_data_prep.py, but the fallback is kept here too
    as a defensive default rather than raising on an unexpected value)."""
    data = read_json(CONFIG / "entity_vocab.json")
    maps: dict[str, dict[str, int]] = {}
    for field in ENTITY_FIELDS:
        vocab = data["vocabs"].get(field, {})
        categories = sorted(vocab.keys())
        maps[field] = {cat: i + 1 for i, cat in enumerate(categories)}
    return maps


def entity_vocab_sizes(maps: dict[str, dict[str, int]]) -> dict[str, int]:
    return {field: len(mapping) + 1 for field, mapping in maps.items()}


def entity_index_array(df: pd.DataFrame, maps: dict[str, dict[str, int]]) -> np.ndarray:
    columns = []
    for field in ENTITY_FIELDS:
        mapping = maps[field]
        columns.append(df[field].astype(str).map(lambda v: mapping.get(v, 0)).to_numpy().astype("int64"))
    return np.stack(columns, axis=1)


class EntityEmbeddingBranch(nn.Module):
    """Learned entity embeddings for high-cardinality fields (Make, Model, FAR,
    PurposeOfFlight, State). This is the architectural mechanism this study's contribution is
    built around: it replaces frequency encoding (used by the baselines and by A3) with a
    trainable, fixed-dimensionality representation for the proposed model's a1/a4/a5
    variants."""

    def __init__(self, fields: list[str], vocab_sizes: dict[str, int], embedding_dim: int):
        super().__init__()
        self.fields = fields
        self.embeddings = nn.ModuleList([nn.Embedding(vocab_sizes[f], embedding_dim) for f in fields])

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        parts = [emb(idx[:, i]) for i, emb in enumerate(self.embeddings)]
        return torch.cat(parts, dim=1)


class FusionNet(nn.Module):
    def __init__(
        self,
        structured_dim: int,
        entity_fields: list[str],
        entity_vocab_sizes: dict[str, int],
        embedding_dim: int,
        text_dim: int,
        mode: str,
        hidden: int,
        dropout: float,
        gated: bool,
    ):
        super().__init__()
        self.mode = mode
        self.gated = gated
        # A2 has no structured branch. A3 is the architecture-only condition and uses the
        # frequency-encoded structured feature set (same as B1), with no entity embeddings.
        # A1/A4/A5 use the learned entity-embedding branch instead of frequency encoding.
        self.has_structured = mode in {"a1", "a3", "a4", "a5"}
        self.has_entity = mode in {"a1", "a4", "a5"}
        self.has_text = mode in {"a2", "a4", "a5"}
        self.entity_branch = EntityEmbeddingBranch(entity_fields, entity_vocab_sizes, embedding_dim) if self.has_entity else None
        in_dim = 0
        if self.has_structured:
            in_dim += structured_dim
        if self.has_entity:
            in_dim += embedding_dim * len(entity_fields)
        if self.has_text:
            in_dim += text_dim
        self.gate = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, in_dim), nn.Sigmoid()) if gated else None
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, xs: torch.Tensor, entity_idx: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
        parts = []
        if self.has_structured:
            parts.append(xs)
        if self.has_entity:
            parts.append(self.entity_branch(entity_idx))
        if self.has_text:
            parts.append(xt)
        x = torch.cat(parts, dim=1)
        if self.gate is not None:
            x = x * self.gate(x)
        return self.net(x).squeeze(1)

    def fused_representation(self, xs: torch.Tensor, entity_idx: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
        """Returns the fusion head's penultimate-layer activation (post-gate, pre-final
        linear projection to a single logit), for qualitative inspection of what the fused,
        jointly trained representation looks like, as distinct from the raw entity-embedding
        inspection in 20_entity_embedding_projection.py."""
        parts = []
        if self.has_structured:
            parts.append(xs)
        if self.has_entity:
            parts.append(self.entity_branch(entity_idx))
        if self.has_text:
            parts.append(xt)
        x = torch.cat(parts, dim=1)
        if self.gate is not None:
            x = x * self.gate(x)
        return self.net[:-1](x)


def dense_features(train, val, test, include_entity_frequency: bool):
    fl = feature_list()
    numeric = list(fl["numeric"])
    if include_entity_frequency:
        # A3 only: matches B1's structured feature set exactly (D4), so A3 vs. B1 isolates
        # the architecture effect while holding the feature set fixed.
        numeric = numeric + list(fl["entity_frequency"])
    categorical = list(fl["low_cardinality"])
    all_cols = numeric + categorical
    combined = pd.concat([train[all_cols], val[all_cols], test[all_cols]], axis=0)
    combined = pd.get_dummies(combined, columns=categorical, dummy_na=False)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(combined.iloc[: len(train)])
    x_val = scaler.transform(combined.iloc[len(train) : len(train) + len(val)])
    x_test = scaler.transform(combined.iloc[len(train) + len(val) :])
    return x_train.astype("float32"), x_val.astype("float32"), x_test.astype("float32")


def cached_text_embeddings(train, val, test):
    path = RESULTS / "sentence_embeddings_allminilm.npz"
    if path.exists():
        data = np.load(path)
        return data["train"], data["val"], data["test"]
    x_train = sentence_embeddings(train["ProbableCause"].astype(str).tolist())
    x_val = sentence_embeddings(val["ProbableCause"].astype(str).tolist())
    x_test = sentence_embeddings(test["ProbableCause"].astype(str).tolist())
    np.savez_compressed(path, train=x_train, val=x_val, test=x_test)
    return x_train.astype("float32"), x_val.astype("float32"), x_test.astype("float32")


def train_one(mode: str, seed: int, text_regime: str = "a2a") -> dict:
    require_cuda()
    torch.manual_seed(seed)
    np.random.seed(seed)
    arch = read_yaml(CONFIG / "ea_fusionnet_arch.yaml", {})
    df = load_modeling_set()
    train, val, test = split_frames(df)

    include_freq = mode == "a3"
    xs_train, xs_val, xs_test = dense_features(train, val, test, include_entity_frequency=include_freq)

    maps = entity_vocab_maps()
    vocab_sizes = entity_vocab_sizes(maps)
    ent_train = entity_index_array(train, maps)
    ent_val = entity_index_array(val, maps)
    ent_test = entity_index_array(test, maps)

    xt_train, xt_val, xt_test = cached_text_embeddings(train, val, test)
    device = torch.device("cuda")
    embedding_dim = int(arch.get("embedding_dim", 16))
    model = FusionNet(
        xs_train.shape[1],
        ENTITY_FIELDS,
        vocab_sizes,
        embedding_dim,
        xt_train.shape[1],
        mode,
        int(arch.get("hidden_width", 128)),
        float(arch.get("dropout", 0.25)),
        gated=(mode == "a5"),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(arch.get("learning_rate", 0.001)))
    y_train = train["is_fatal"].to_numpy().astype("float32")
    pos_weight = torch.tensor([(len(y_train) - y_train.sum()) / max(y_train.sum(), 1)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    ds = TensorDataset(
        torch.tensor(xs_train),
        torch.tensor(ent_train),
        torch.tensor(xt_train),
        torch.tensor(y_train),
    )
    loader = DataLoader(ds, batch_size=int(arch.get("batch_size", 256)), shuffle=True)
    best_state = None
    best_val = -1.0
    bad = 0
    history = []
    for epoch in range(int(arch.get("max_epochs", 80))):
        model.train()
        losses = []
        for xb_s, xb_e, xb_t, yb in loader:
            xb_s, xb_e, xb_t, yb = xb_s.to(device), xb_e.to(device), xb_t.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb_s, xb_e, xb_t), yb)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        val_prob = predict(model, xs_val, ent_val, xt_val)
        result = evaluate_and_record(f"ea_{mode}_seed{seed}", val, test, val_prob, predict(model, xs_test, ent_test, xt_test))
        macro = result["validation"]["macro_f1"]
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_macro_f1": macro})
        if macro > best_val:
            best_val = macro
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= int(arch.get("early_stopping_patience", 10)):
            break
    if best_state:
        model.load_state_dict(best_state)
    test_prob = predict(model, xs_test, ent_test, xt_test)
    val_prob = predict(model, xs_val, ent_val, xt_val)
    result = evaluate_and_record(f"ea_{mode}_seed{seed}", val, test, val_prob, test_prob)
    LOGS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(LOGS / f"ea_{mode}_seed{seed}_history.csv", index=False)
    MODELS.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "mode": mode, "seed": seed}, MODELS / f"ea_{mode}_seed{seed}.pt")
    return result


def predict(model, xs, entity_idx, xt) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(xs), 2048):
            logits = model(
                torch.tensor(xs[i : i + 2048]).to(device),
                torch.tensor(entity_idx[i : i + 2048]).to(device),
                torch.tensor(xt[i : i + 2048]).to(device),
            )
            probs.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.concatenate(probs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["a1", "a2", "a3", "a4", "a5"], required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--text-regime", choices=["a2a", "a2b"], default="a2a")
    args = parser.parse_args()
    startup("EA-FusionNet", gpu=True)
    seeds = [args.seed] if args.seed is not None else fixed_seeds()[:3]
    rows = [train_one(args.mode, seed, args.text_regime) for seed in seeds]
    path = RESULTS / "ea_fusionnet_ablations.csv"
    flat = []
    for row in rows:
        flat.append({"model": row["model"], **{f"validation_{k}": v for k, v in row["validation"].items()}, **{f"test_{k}": v for k, v in row["test"].items()}})
    out = pd.DataFrame(flat)
    if path.exists():
        out = pd.concat([pd.read_csv(path), out], ignore_index=True)
    out = out.drop_duplicates("model", keep="last")
    out.to_csv(path, index=False)
    print("Wrote", path)
    update_promotion_decision(out)


SCREENING_SEEDS = (1729, 2718, 3141)
PROMOTION_TOLERANCE = 0.005


def update_promotion_decision(ablations: pd.DataFrame) -> None:
    """D13: promote A5 over A4 only if A5's 3-seed screening validation Macro F1 mean exceeds
    A4's by more than PROMOTION_TOLERANCE; otherwise A4 (the simpler model) wins. Writes an
    explicit decision artifact rather than letting downstream scripts infer the winner from
    which seed-5772/8119 rows happen to be present in ea_fusionnet_ablations.csv — that
    row-presence heuristic broke once when stale rows from an earlier architecture/feature-set
    revision were left in the CSV after a partial re-run. Recomputed every time this script
    runs with mode a4 or a5, so it self-corrects as soon as both modes have full screening
    coverage under the current run."""
    a4 = ablations[ablations["model"].isin([f"ea_a4_seed{s}" for s in SCREENING_SEEDS])]
    a5 = ablations[ablations["model"].isin([f"ea_a5_seed{s}" for s in SCREENING_SEEDS])]
    if len(a4) < len(SCREENING_SEEDS) or len(a5) < len(SCREENING_SEEDS):
        return
    a4_mean = float(a4["validation_macro_f1"].mean())
    a5_mean = float(a5["validation_macro_f1"].mean())
    delta = a5_mean - a4_mean
    promoted = "a5" if delta > PROMOTION_TOLERANCE else "a4"
    write_json(
        RESULTS / "promotion_decision.json",
        {
            "promoted_mode": promoted,
            "gated": promoted == "a5",
            "a4_screening_validation_macro_f1_mean": a4_mean,
            "a5_screening_validation_macro_f1_mean": a5_mean,
            "delta_a5_minus_a4": delta,
            "tolerance": PROMOTION_TOLERANCE,
            "rule": "D13: promote A5 only if screening validation Macro F1 mean exceeds A4's by more than tolerance",
        },
    )


if __name__ == "__main__":
    main()
