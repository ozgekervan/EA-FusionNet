from __future__ import annotations

import numpy as np
import torch
from torch import nn

from common import CONFIG, RESULTS, load_modeling_set, read_yaml, require_cuda, split_frames, startup, write_json
from model_utils import evaluate_and_record

SEED = 1729
MAX_EPOCHS = 15
PATIENCE = 4


class PartiallyTrainableEncoder(nn.Module):
    """A2b (D6): the sentence-transformers all-MiniLM-L6-v2 encoder with only its final
    transformer block left trainable; every earlier layer is frozen. Run once as a
    supplementary sensitivity check against A2a's fully frozen encoder, never promoted into
    the primary architecture (D6)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = "cuda"):
        super().__init__()
        from sentence_transformers import SentenceTransformer

        self.st_model = SentenceTransformer(model_name, device=device)
        transformer = self.st_model[0].auto_model
        for param in transformer.parameters():
            param.requires_grad = False
        last_layer = transformer.encoder.layer[-1]
        for param in last_layer.parameters():
            param.requires_grad = True

    def forward(self, texts: list[str]) -> torch.Tensor:
        features = self.st_model.tokenize(texts)
        features = {k: (v.to(self.st_model.device) if torch.is_tensor(v) else v) for k, v in features.items()}
        out = self.st_model.forward(features)
        return out["sentence_embedding"]


def main() -> None:
    startup("A2b partial fine-tuning sensitivity", gpu=True)
    require_cuda()
    device = torch.device("cuda")
    arch = read_yaml(CONFIG / "ea_fusionnet_arch.yaml", {})
    df = load_modeling_set()
    train, val, test = split_frames(df)

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    encoder = PartiallyTrainableEncoder(device="cuda")
    text_dim = encoder.st_model.get_sentence_embedding_dimension()
    hidden = int(arch.get("hidden_width", 128))
    dropout = float(arch.get("dropout", 0.1))
    head = nn.Sequential(
        nn.Linear(text_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden // 2, 1),
    ).to(device)

    trainable_params = [p for p in encoder.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(trainable_params, lr=float(arch.get("learning_rate", 0.0003)))
    y_train = train["is_fatal"].to_numpy().astype("float32")
    pos_weight = torch.tensor([(len(y_train) - y_train.sum()) / max(y_train.sum(), 1)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    train_texts = train["ProbableCause"].astype(str).tolist()
    val_texts = val["ProbableCause"].astype(str).tolist()
    test_texts = test["ProbableCause"].astype(str).tolist()
    batch_size = int(arch.get("batch_size", 256))
    n = len(train_texts)

    def forward_batch(texts: list[str]) -> torch.Tensor:
        return head(encoder(texts)).squeeze(1)

    def predict(texts_list: list[str], bs: int = 64) -> np.ndarray:
        encoder.eval()
        head.eval()
        probs = []
        with torch.no_grad():
            for i in range(0, len(texts_list), bs):
                logits = forward_batch(texts_list[i : i + bs])
                probs.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(probs)

    rng = np.random.default_rng(SEED)
    best_state_encoder, best_state_head, best_val, bad = None, None, -1.0, 0
    for epoch in range(MAX_EPOCHS):
        encoder.train()
        head.train()
        idx = rng.permutation(n)
        for start in range(0, n, batch_size):
            batch_idx = idx[start : start + batch_size]
            batch_texts = [train_texts[i] for i in batch_idx]
            batch_labels = torch.tensor(y_train[batch_idx], device=device)
            opt.zero_grad()
            loss = loss_fn(forward_batch(batch_texts), batch_labels)
            loss.backward()
            opt.step()

        val_prob = predict(val_texts)
        result = evaluate_and_record(f"ea_a2b_seed{SEED}", val, test, val_prob, predict(test_texts))
        macro = result["validation"]["macro_f1"]
        print(f"  epoch {epoch}: val_macro_f1={macro:.4f}")
        if macro > best_val:
            best_val = macro
            best_state_encoder = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
            best_state_head = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= PATIENCE:
            break

    if best_state_encoder:
        encoder.load_state_dict(best_state_encoder)
        head.load_state_dict(best_state_head)

    val_prob = predict(val_texts)
    test_prob = predict(test_texts)
    a2b_result = evaluate_and_record(f"ea_a2b_seed{SEED}", val, test, val_prob, test_prob)

    a2a_path = RESULTS / "ea_fusionnet_ablations.csv"
    a2a_test_macro_f1 = None
    if a2a_path.exists():
        import pandas as pd

        a2a = pd.read_csv(a2a_path)
        match = a2a.loc[a2a["model"] == f"ea_a2_seed{SEED}", "test_macro_f1"]
        if len(match):
            a2a_test_macro_f1 = float(match.iloc[0])

    write_json(
        RESULTS / "a2b_sensitivity.json",
        {
            "a2b": a2b_result,
            "a2a_test_macro_f1": a2a_test_macro_f1,
            "macro_f1_delta_a2b_minus_a2a": (a2b_result["test"]["macro_f1"] - a2a_test_macro_f1) if a2a_test_macro_f1 is not None else None,
            "note": "Supplementary sensitivity check only (D6); A2b is never promoted into the primary architecture regardless of outcome.",
        },
    )
    print("Wrote", RESULTS / "a2b_sensitivity.json")


if __name__ == "__main__":
    main()
