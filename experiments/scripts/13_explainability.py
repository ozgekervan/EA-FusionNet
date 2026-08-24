from __future__ import annotations

import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from common import CONFIG, ENTITY_FIELDS, MODELS, RESULTS, load_modeling_set, read_json, read_yaml, require_cuda, selected_final_model, split_frames, startup, write_json


def _load_ea_fusionnet_module():
    path = Path(__file__).parent / "06_ea_fusionnet.py"
    spec = importlib.util.spec_from_file_location("ea_fusionnet_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, average="macro", zero_division=0))


def load_final_model(ea):
    require_cuda()
    device = torch.device("cuda")
    final = selected_final_model()
    df = load_modeling_set()
    train, val, test = ea.split_frames(df)
    xs_train, xs_val, xs_test = ea.dense_features(train, val, test, include_entity_frequency=False)
    maps = ea.entity_vocab_maps()
    vocab_sizes = ea.entity_vocab_sizes(maps)
    ent_val = ea.entity_index_array(val, maps)
    xt_train, xt_val, xt_test = ea.cached_text_embeddings(train, val, test)

    arch = read_yaml(CONFIG / "ea_fusionnet_arch.yaml", {})
    embedding_dim = int(arch.get("embedding_dim", 16))
    model = ea.FusionNet(
        xs_train.shape[1], ENTITY_FIELDS, vocab_sizes, embedding_dim, xt_train.shape[1],
        final["mode"], int(arch.get("hidden_width", 128)), float(arch.get("dropout", 0.25)), gated=final["gated"],
    ).to(device)
    checkpoint = torch.load(MODELS / final["checkpoint_file"], map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    ablations = pd.read_csv(RESULTS / "ea_fusionnet_ablations.csv")
    threshold = float(ablations.loc[ablations["model"] == final["model_name"], "validation_threshold"].iloc[0])
    return model, val, xs_val, ent_val, xt_val, threshold, device, final


def grouped_permutation_importance(ea, model, val, xs_val, ent_val, xt_val, threshold, device, seed: int = 1729) -> dict:
    y = val["is_fatal"].to_numpy()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(val))

    def macro_f1_for(xs, ent, xt):
        prob = ea.predict(model, xs, ent, xt)
        pred = (prob >= threshold).astype(int)
        return macro_f1(y, pred)

    baseline = macro_f1_for(xs_val, ent_val, xt_val)

    field_idx = {f: i for i, f in enumerate(ENTITY_FIELDS)}
    groups = {f: [field_idx[f]] for f in ENTITY_FIELDS}
    if "Make" in field_idx and "Model" in field_idx:
        groups["Make+Model"] = [field_idx["Make"], field_idx["Model"]]
    results = {"baseline_macro_f1": baseline}
    for name, cols in groups.items():
        ent_perm = ent_val.copy()
        ent_perm[:, cols] = ent_val[perm][:, cols]
        permuted = macro_f1_for(xs_val, ent_perm, xt_val)
        results[name] = {"permuted_macro_f1": permuted, "macro_f1_drop": baseline - permuted}

    xt_perm = xt_val[perm]
    permuted_text = macro_f1_for(xs_val, ent_val, xt_perm)
    results["text"] = {"permuted_macro_f1": permuted_text, "macro_f1_drop": baseline - permuted_text}
    return results


def shap_or_coefficients_for_b1():
    """D12: SHAP only if the winning B1 classifier is tree-based (LightGBM/CatBoost);
    otherwise standardized coefficients. Feature list is confirmed to match what the
    explained model actually trained on, since it is read directly from the fitted
    pipeline's own preprocessor rather than reconstructed independently."""
    baseline = read_json(RESULTS / "baseline_b1.json")
    winner = baseline["winner"]
    pipe = joblib.load(MODELS / "b1_winner.joblib")
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]

    df = load_modeling_set()
    _, val, _ = split_frames(df)
    x_val = prep.transform(val)
    feature_names = list(prep.get_feature_names_out())
    if hasattr(x_val, "toarray"):
        x_val = x_val.toarray()

    is_tree_based = winner in {"b1_lightgbm", "b1_catboost"}
    if is_tree_based:
        import shap

        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(x_val)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        mean_abs = np.abs(shap_values).mean(axis=0)
        ranked = sorted(zip(feature_names, mean_abs.tolist()), key=lambda t: t[1], reverse=True)
        return {
            "method": "SHAP_TreeExplainer",
            "model": winner,
            "top_features": [{"feature": f, "mean_abs_shap": v} for f, v in ranked[:15]],
        }
    else:
        coefs = clf.coef_.ravel()
        ranked = sorted(zip(feature_names, np.abs(coefs).tolist()), key=lambda t: t[1], reverse=True)
        return {
            "method": "standardized_coefficients",
            "model": winner,
            "top_features": [{"feature": f, "abs_standardized_coefficient": v} for f, v in ranked[:15]],
        }


def main() -> None:
    startup("Explainability report", gpu=True)
    ea = _load_ea_fusionnet_module()
    model, val, xs_val, ent_val, xt_val, threshold, device, final = load_final_model(ea)
    permutation = grouped_permutation_importance(ea, model, val, xs_val, ent_val, xt_val, threshold, device)
    baseline_explanation = shap_or_coefficients_for_b1()
    write_json(
        RESULTS / "explainability.json",
        {
            "status": "computed",
            "proposed_model": {
                "model": final["model_name"],
                "threshold": threshold,
                "method": "grouped_permutation_importance",
                "groups": permutation,
            },
            "baseline_explanation": baseline_explanation,
            "causal_caveat": "Associations only; not causal mechanisms.",
        },
    )
    print("Wrote", RESULTS / "explainability.json")


if __name__ == "__main__":
    main()
