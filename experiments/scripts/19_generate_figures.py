from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from common import ENTITY_FIELDS, FIGURES, MODELS, PREDICTIONS, RESULTS, load_modeling_set, read_json, selected_final_model, split_frames, startup
from model_utils import prediction_event_ids

plt.rcParams["figure.dpi"] = 150


def model_comparison_chart() -> None:
    rows = []
    b1 = read_json(RESULTS / "baseline_b1.json")
    for c in b1["candidates"]:
        rows.append({"model": c["model"], "group": "B1 (structured)", "test_macro_f1": c["test"]["macro_f1"], "sd": 0.0, "winner": c["model"] == b1["winner"]})
    b2 = read_json(RESULTS / "baseline_b2.json")
    for c in b2["candidates"]:
        rows.append({"model": c["model"], "group": "B2 (text)", "test_macro_f1": c["test"]["macro_f1"], "sd": 0.0, "winner": c["model"] == b2["winner"]})
    b3 = read_json(RESULTS / "baseline_b3.json")
    for c in b3["candidates"]:
        rows.append({"model": c["model"], "group": "B3 (hybrid, conventional)", "test_macro_f1": c["test"]["macro_f1"], "sd": 0.0, "winner": c["model"] == b3["winner"]})

    selected = selected_final_model()["mode"]
    ablations = pd.read_csv(RESULTS / "ea_fusionnet_ablations.csv")
    ablations = ablations[ablations["model"].str.startswith("ea_a")]
    ablations["mode"] = ablations["model"].str.extract(r"ea_(a\d)_seed")
    for mode, sub in ablations.groupby("mode"):
        rows.append(
            {
                "model": f"EA-FusionNet {mode.upper()}",
                "group": "EA-FusionNet ablation",
                "test_macro_f1": float(sub["test_macro_f1"].mean()),
                "sd": float(sub["test_macro_f1"].std(ddof=0)) if len(sub) > 1 else 0.0,
                "winner": mode == selected,
            }
        )

    df = pd.DataFrame(rows).sort_values("test_macro_f1", ascending=True)
    colors = ["#d62728" if w else "#4c72b0" for w in df["winner"]]
    fig, ax = plt.subplots(figsize=(9, 0.4 * len(df) + 1.5))
    ax.barh(df["model"], df["test_macro_f1"], xerr=df["sd"], color=colors, capsize=3)
    ax.set_xlabel("Test Macro F1")
    ax.set_title("Model comparison: baselines (B1-B3) vs. EA-FusionNet ablations (A1-A5)", fontsize=11)
    ax.set_xlim(0.5, 1.0)
    fig.text(0.5, 0.005, "Red = each family's winner / primary candidate. Error bars = SD across screening seeds where multiple seeds exist.", ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(FIGURES / "model_comparison.png")
    plt.close(fig)


READABLE_MODEL_NAMES = {
    "b1_logistic_regression": "B1: Logistic Regression",
    "b1_lightgbm": "B1: LightGBM",
    "b1_catboost": "B1: CatBoost",
    "b2_tfidf_logistic": "B2: TF-IDF + Logistic Regression",
    "b2_sentence_lightgbm": "B2: Sentence embeddings + LightGBM",
    "b3_structured_tfidf_logistic": "B3: Structured + TF-IDF",
    "b3_structured_sentence_lightgbm": "B3: Structured + sentence embeddings",
}


def roc_pr_curves() -> None:
    b1_winner = read_json(RESULTS / "baseline_b1.json")["winner"]
    b2_winner = read_json(RESULTS / "baseline_b2.json")["winner"]
    b3_winner = read_json(RESULTS / "baseline_b3.json")["winner"]
    final = selected_final_model()
    models = {
        READABLE_MODEL_NAMES.get(b1_winner, b1_winner): f"{b1_winner}_test.parquet",
        READABLE_MODEL_NAMES.get(b2_winner, b2_winner): f"{b2_winner}_test.parquet",
        READABLE_MODEL_NAMES.get(b3_winner, b3_winner): f"{b3_winner}_test.parquet",
        f"EA-FusionNet {final['mode'].upper()} (proposed)": final["prediction_file"],
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for label, filename in models.items():
        path = PREDICTIONS / filename
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        y = df["true_label"].to_numpy()
        p = df["predicted_probability"].to_numpy()
        fpr, tpr, _ = roc_curve(y, p)
        roc_auc = auc(fpr, tpr)
        axes[0].plot(fpr, tpr, label=f"{label} (ROC-AUC={roc_auc:.3f})")
        prec, rec, _ = precision_recall_curve(y, p)
        pr_auc = auc(rec, prec)
        axes[1].plot(rec, prec, label=f"{label} (PR-AUC={pr_auc:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Chance")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curves (test partition)")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].set_xlabel("Recall (Fatal class)")
    axes[1].set_ylabel("Precision (Fatal class)")
    axes[1].set_title("Precision-Recall curves (test partition)")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURES / "roc_pr_curves.png")
    plt.close(fig)


def confusion_matrix_figure() -> None:
    matrices = read_json(RESULTS / "confusion_matrices.json")
    b3_winner = read_json(RESULTS / "baseline_b3.json")["winner"]
    final = selected_final_model()
    pairs = [(f"B3 winner ({b3_winner})", f"{b3_winner}_test"), (f"EA-FusionNet {final['mode'].upper()} (seed 1729)", final["model_name"] + "_test")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, (title, key) in zip(axes, pairs):
        cm = np.array(matrices[key])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Serious/Minor", "Fatal"])
        ax.set_yticklabels(["Serious/Minor", "Fatal"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title, fontsize=9)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Confusion matrices (test partition), primary comparison pair")
    fig.tight_layout()
    fig.savefig(FIGURES / "confusion_matrices.png")
    plt.close(fig)


def permutation_importance_chart() -> None:
    data = read_json(RESULTS / "explainability.json")
    if data.get("status") != "computed":
        print("Skipping permutation importance chart: explainability.json not computed.")
        return
    groups = data["proposed_model"]["groups"]
    names = [n for n in groups if n != "baseline_macro_f1"]
    drops = [groups[n]["macro_f1_drop"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 4))
    order = np.argsort(drops)
    ax.barh([names[i] for i in order], [drops[i] for i in order], color="#4c72b0")
    ax.set_xlabel("Validation Macro F1 drop when group is permuted")
    mode = data["proposed_model"]["model"].split("_seed")[0].replace("ea_", "").upper()
    ax.set_title(f"Grouped permutation importance for EA-FusionNet {mode}\n(baseline Macro F1 = {groups['baseline_macro_f1']:.4f})")
    fig.tight_layout()
    fig.savefig(FIGURES / "permutation_importance.png")
    plt.close(fig)


def shap_bar_chart() -> None:
    data = read_json(RESULTS / "explainability.json")
    if data.get("status") != "computed":
        print("Skipping SHAP chart: explainability.json not computed.")
        return
    be = data["baseline_explanation"]
    top = be["top_features"][:15]
    if be["method"] == "SHAP_TreeExplainer":
        values = [t["mean_abs_shap"] for t in top]
        xlabel = "Mean |SHAP value|"
    else:
        values = [t["abs_standardized_coefficient"] for t in top]
        xlabel = "|Standardized coefficient|"
    labels = [t["feature"] for t in top]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    order = np.argsort(values)
    ax.barh([labels[i] for i in order], [values[i] for i in order], color="#c44e52")
    ax.set_xlabel(xlabel)
    ax.set_title(f"{be['method']} feature ranking, B1 winner ({be['model']})")
    fig.tight_layout()
    fig.savefig(FIGURES / "shap_b1_winner.png")
    plt.close(fig)


READABLE_B1_WINNER_NAMES = {"b1_lightgbm": "LightGBM", "b1_catboost": "CatBoost"}

NUMERIC_FEATURE_LABELS = {
    "NumberOfEngines": "Number of engines",
    "Latitude": "Latitude",
    "Longitude": "Longitude",
    "event_year": "Event year",
    "event_month": "Event month",
    "event_dayofweek": "Event day of week",
    "event_hour": "Event hour",
}

ENTITY_FIELD_LABELS = {
    "Make": "Make",
    "Model": "Model",
    "FAR": "FAR",
    "PurposeOfFlight": "Purpose of flight",
    "State": "State",
}

LOW_CARD_FIELD_LABELS = {
    "AirCraftCategory": "Aircraft category",
    "AmateurBuilt": "Amateur built",
    "Scheduled": "Scheduled operation",
    "WeatherCondition": "Weather condition",
    "AirCraftDamage": "Aircraft damage",
}


def clean_feature_name(raw: str) -> str:
    """Maps a ColumnTransformer feature name (e.g. "cat__AirCraftDamage_Destroyed",
    "num__State_freq", "num__event_year") to a manuscript-ready label, using the
    exact field lists in config/feature_list.json rather than a generic regex."""
    name = raw.split("__", 1)[-1]

    if name in NUMERIC_FEATURE_LABELS:
        return NUMERIC_FEATURE_LABELS[name]
    if name.endswith("_missing") and name[: -len("_missing")] in NUMERIC_FEATURE_LABELS:
        return f"{NUMERIC_FEATURE_LABELS[name[: -len('_missing')]]} (missing indicator)"
    if name.endswith("_freq"):
        field = name[: -len("_freq")]
        if field in ENTITY_FIELD_LABELS:
            return f"{ENTITY_FIELD_LABELS[field]} frequency"

    field, _, value = name.partition("_")
    if field in LOW_CARD_FIELD_LABELS and value:
        return f"{LOW_CARD_FIELD_LABELS[field]}: {value}"

    return name


def shap_beeswarm_chart(max_display: int = 15) -> None:
    """Beeswarm SHAP summary plot for B1's winning classifier (only meaningful when that
    winner is tree-based, D12). Recomputes SHAP values directly rather than reading
    explainability.json, since that file only persists the top-N mean-|SHAP| ranking used for
    shap_bar_chart(), not the full per-observation value distribution a beeswarm needs."""
    baseline = read_json(RESULTS / "baseline_b1.json")
    winner = baseline["winner"]
    if winner not in {"b1_lightgbm", "b1_catboost"}:
        print(f"Skipping SHAP beeswarm: B1 winner ({winner}) is not tree-based (D12); no SHAP explanation is computed for it.")
        return

    import joblib
    import shap

    pipe = joblib.load(MODELS / "b1_winner.joblib")
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]

    df = load_modeling_set()
    _, val, _ = split_frames(df)
    x_val = prep.transform(val)
    feature_names = [clean_feature_name(n) for n in prep.get_feature_names_out()]
    if hasattr(x_val, "toarray"):
        x_val = x_val.toarray()

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(x_val)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_values, x_val, feature_names=feature_names, max_display=max_display, show=False)
    fig = plt.gcf()
    winner_label = READABLE_B1_WINNER_NAMES.get(winner, winner)
    fig.suptitle(f"SHAP beeswarm, B1 winner ({winner_label}), validation partition (n={len(val)})", fontsize=10, y=1.02)
    fig.savefig(FIGURES / "shap_beeswarm_b1_winner.png", bbox_inches="tight")
    plt.close(fig)


def forest_plot() -> None:
    """Visualizes the D11/D24 statistical comparisons (currently only in JSON/CSV) as a
    single forest plot: point estimate plus 95% CI for the primary comparison and the three
    Holm-corrected secondary comparisons, with a zero-effect reference line."""
    primary = read_json(RESULTS / "primary_comparison.json")
    final = selected_final_model()
    rows = [
        {
            "label": f"PRIMARY: EA-FusionNet {final['mode'].upper()} vs. B3",
            "delta": primary["macro_f1_delta"],
            "ci_low": primary["ci_low"],
            "ci_high": primary["ci_high"],
            "significant": not (primary["ci_low"] <= 0 <= primary["ci_high"]),
        }
    ]
    secondary_path = RESULTS / "secondary_comparisons.csv"
    if secondary_path.exists():
        sec = pd.read_csv(secondary_path)
        sec = sec[sec["status"] == "computed"]
        rename = {"A1_vs_A3": "A1 vs. A3 (entity-embedding effect)", "A4_vs_A1": "A4 vs. A1 (text-branch effect)", "A5_vs_A4": "A5 vs. A4 (gating effect)"}
        for _, r in sec.iterrows():
            rows.append(
                {
                    "label": rename.get(r["comparison"], r["comparison"]),
                    "delta": r["macro_f1_delta"],
                    "ci_low": r["ci_low"],
                    "ci_high": r["ci_high"],
                    "significant": bool(r.get("significant_at_0.05_holm", False)),
                }
            )

    df = pd.DataFrame(rows).iloc[::-1].reset_index(drop=True)
    colors = ["#c44e52" if s else "#8c8c8c" for s in df["significant"]]
    fig, ax = plt.subplots(figsize=(8, 0.7 * len(df) + 1.5))
    y = np.arange(len(df))
    for i in range(len(df)):
        lo = df["delta"][i] - df["ci_low"][i]
        hi = df["ci_high"][i] - df["delta"][i]
        ax.errorbar([df["delta"][i]], [y[i]], xerr=[[lo], [hi]], fmt="o", color=colors[i], ecolor=colors[i], elinewidth=2.5, capsize=4, markersize=8, zorder=3)
    ax.axvline(0, linestyle="--", color="gray", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"])
    ax.set_xlabel("Δ Macro F1 (95% bootstrap CI)")
    ax.set_title("Statistical comparisons: primary (uncorrected) and\nHolm-corrected secondary comparisons")
    fig.text(
        0.5, 0.005,
        "Red = significant (unadjusted alpha=0.05 for primary, Holm-corrected alpha=0.05 for secondary).\n"
        "Gray = not significant (CI crosses zero).",
        ha="center", fontsize=7.5,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(FIGURES / "forest_plot_comparisons.png")
    plt.close(fig)


def threshold_sensitivity_plot() -> None:
    path = RESULTS / "threshold_sensitivity.csv"
    if not path.exists():
        print("Skipping threshold sensitivity plot: file not found.")
        return
    df = pd.read_csv(path).sort_values("threshold")
    if "status" in df.columns and (df["status"] == "descriptive_only_not_run").all():
        print("Skipping threshold sensitivity plot: not computed.")
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(df["threshold"], df["validation_macro_f1"], "o-", label="Validation", color="#4c72b0")
    ax.plot(df["threshold"], df["test_macro_f1"], "s-", label="Test", color="#c44e52")
    locked = df[df.get("status") == "locked_default"]
    if len(locked):
        ax.axvline(float(locked["threshold"].iloc[0]), linestyle="--", color="gray", linewidth=1, label="Locked default (D7)")
    ax.set_xlabel("Rare-category bucketing threshold")
    ax.set_ylabel("Macro F1")
    ax.set_title("Rare-category threshold sensitivity (D7)\ndescriptive only; the locked default is never changed by this result")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "threshold_sensitivity.png")
    plt.close(fig)


def far_subgroup_chart() -> None:
    path = RESULTS / "far_subgroup.csv"
    if not path.exists():
        print("Skipping FAR subgroup chart: file not found.")
        return
    df = pd.read_csv(path)
    if "status" in df.columns or len(df) == 0:
        print("Skipping FAR subgroup chart: not computed.")
        return
    df = df.sort_values("macro_f1", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(df) + 1.9))
    ax.barh(df["FAR"].astype(str), df["macro_f1"], color="#55a868")
    for i, (n, mf1) in enumerate(zip(df["n"], df["macro_f1"])):
        ax.text(mf1 + 0.005, i, f"n={n}", va="center", fontsize=8)
    ax.set_xlabel("Macro F1 (test partition)")
    ax.set_ylabel("FAR-field category")
    ax.set_title(f"Performance across FAR-field categories\nEA-FusionNet {selected_final_model()['mode'].upper()}, categories with ≥10 Fatal and ≥10 Serious/Minor test records")
    ax.set_xlim(0, min(1.05, df["macro_f1"].max() + 0.12))
    fig.text(
        0.5, 0.01,
        "Labels are raw FAR-field values (e.g., 091 = 14 CFR Part 91; NUSN, NUSC, PUBU are non-numbered operational codes).\n"
        "UNK is predominantly a genuine NTSB \"unknown FAR\" code, with a small number of unrelated rare codes\n"
        "merged into the same label under the rare-category threshold rule.",
        ha="center", fontsize=7,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(FIGURES / "far_subgroup.png")
    plt.close(fig)


def ablation_waterfall() -> None:
    """Decomposes the primary result into its contributing stages (RQ1-RQ4): B1 baseline ->
    +entity embeddings (A1) -> +text (A4) -> +gating (A5, the promoted final model)."""
    b1 = read_json(RESULTS / "baseline_b1.json")
    b1_test = next(c["test"]["macro_f1"] for c in b1["candidates"] if c["model"] == b1["winner"])

    ablations = pd.read_csv(RESULTS / "ea_fusionnet_ablations.csv")

    def stage_mean(mode: str) -> float:
        sub = ablations[ablations["model"].str.match(f"ea_{mode}_seed")]
        return float(sub["test_macro_f1"].mean())

    stages = [
        ("B1 (structured baseline)", b1_test),
        ("A1: + entity embeddings", stage_mean("a1")),
        ("A4: + text branch", stage_mean("a4")),
        ("A5: + gating (final)", stage_mean("a5")),
    ]
    labels = [s[0] for s in stages]
    values = [s[1] for s in stages]
    deltas = [values[0]] + [values[i] - values[i - 1] for i in range(1, len(values))]

    fig, ax = plt.subplots(figsize=(9, 5))
    running = 0.0
    for i, (label, delta) in enumerate(zip(labels, deltas)):
        bottom = running if i > 0 else 0
        color = "#4c72b0" if i == 0 else ("#55a868" if delta >= 0 else "#c44e52")
        ax.bar(i, delta, bottom=bottom, color=color, width=0.6)
        top = bottom + delta
        ax.text(i, max(top, bottom) + 0.003, f"{values[i]:.4f}" if i == 0 else f"{'+' if delta >= 0 else ''}{delta:.4f}", ha="center", fontsize=9)
        running = top
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Test Macro F1")
    ax.set_title("Ablation decomposition: cumulative contribution of each\narchitectural component (RQ1-RQ4)")
    ax.set_ylim(0, max(values) + 0.03)
    fig.tight_layout()
    fig.savefig(FIGURES / "ablation_waterfall.png")
    plt.close(fig)


def temporal_drift_plot(n_boot: int = 2000, seed: int = 1729) -> None:
    final = selected_final_model()
    pred_path = PREDICTIONS / final["prediction_file"]
    if not pred_path.exists():
        print("Skipping temporal drift plot: final model predictions not found.")
        return
    _, _, test = split_frames(load_modeling_set())
    event = prediction_event_ids(test)
    year_by_event = pd.Series(test["event_year"].to_numpy(), index=event.to_numpy())

    preds = pd.read_parquet(pred_path).drop_duplicates("event_id").set_index("event_id")
    joined = preds.join(year_by_event.rename("event_year"), how="inner")

    rng = np.random.default_rng(seed)
    rows = []
    for year, part in joined.groupby("event_year"):
        y = part["true_label"].to_numpy()
        p = part["predicted_class"].to_numpy()
        from sklearn.metrics import f1_score

        point = f1_score(y, p, average="macro", zero_division=0)
        n = len(y)
        if n < 10:
            rows.append({"year": year, "macro_f1": point, "ci_low": np.nan, "ci_high": np.nan, "n": n})
            continue
        boots = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            boots.append(f1_score(y[idx], p[idx], average="macro", zero_division=0))
        rows.append({"year": year, "macro_f1": point, "ci_low": np.quantile(boots, 0.025), "ci_high": np.quantile(boots, 0.975), "n": n})

    df = pd.DataFrame(rows).sort_values("year")
    fig, ax = plt.subplots(figsize=(8, 5))
    yerr = np.vstack([df["macro_f1"] - df["ci_low"], df["ci_high"] - df["macro_f1"]])
    ax.errorbar(df["year"], df["macro_f1"], yerr=yerr, fmt="o-", color="#4c72b0", capsize=4, ecolor="#4c72b0", alpha=0.85)
    for _, r in df.iterrows():
        ax.annotate(f"n={int(r['n'])}", (r["year"], r["macro_f1"]), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=7)
    ax.set_xlabel("Calendar year (test partition)")
    ax.set_ylabel("Macro F1 (95% bootstrap CI)")
    ax.set_title(f"Year-specific performance within the temporal test partition\nEA-FusionNet {final['mode'].upper()} (per-year sample sizes vary)")
    fig.tight_layout()
    fig.savefig(FIGURES / "temporal_drift.png")
    plt.close(fig)


def main() -> None:
    startup("Figure generation", gpu=False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    model_comparison_chart()
    roc_pr_curves()
    confusion_matrix_figure()
    permutation_importance_chart()
    shap_bar_chart()
    shap_beeswarm_chart()
    forest_plot()
    threshold_sensitivity_plot()
    far_subgroup_chart()
    ablation_waterfall()
    temporal_drift_plot()
    print("Wrote figures to", FIGURES)


if __name__ == "__main__":
    main()
