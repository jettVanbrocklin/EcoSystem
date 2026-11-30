"""Post-fit interpretation on development validation only; no model selection."""

import json
from unittest.mock import patch

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, make_scorer
from threadpoolctl import threadpool_limits

from src.config import PROJECT_ROOT
from src.data import sha256
from src.pipeline import preprocessing_state
from src.predict import load_model
from src.schema import CATEGORICAL_FEATURES, CLASSES, FEATURES, NUMERIC_FEATURES, features_target_ids
from src.splits import load_development_split


def aggregate_importance(pipeline):
    """Sum one-hot impurity importances back to their original context field."""
    names = pipeline[:-1].get_feature_names_out().tolist()
    values = pipeline.named_steps["classifier"].feature_importances_
    grouped = {name: 0.0 for name in FEATURES}
    for name, value in zip(names, values):
        raw = next((feature for feature in NUMERIC_FEATURES if name == f"numeric__{feature}"), None)
        if raw is None:
            raw = next((feature for feature in CATEGORICAL_FEATURES if name.startswith(f"categorical__{feature}_")), None)
        if raw is None:
            raise ValueError(f"Unrecognized transformed feature: {name}")
        grouped[raw] += float(value)
    return grouped


def run_interpretation():
    reports = PROJECT_ROOT / "reports"
    selection = json.loads((reports / "model_selection.json").read_text(encoding="utf-8"))
    artifact = PROJECT_ROOT / selection["artifact"]
    if sha256(artifact) != selection["artifact_sha256"]:
        raise ValueError("Development artifact disagrees with selected configuration.")
    with patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")), patch("socket.create_connection", side_effect=AssertionError("Network forbidden")):
        model = load_model()
        development_model = joblib.load(artifact)
        X, y, _ = features_target_ids(load_development_split("validation"))
        before = joblib.hash(development_model), preprocessing_state(model)
        with threadpool_limits(limits=1):
            permutation = permutation_importance(development_model, X, y,
                scoring=make_scorer(f1_score, labels=list(CLASSES), average="macro", zero_division=0),
                n_repeats=10, random_state=42, n_jobs=1)
        if before != (joblib.hash(development_model), preprocessing_state(model)):
            raise AssertionError("Importance calculation changed fitted state.")
    impurity = aggregate_importance(model)
    table = pd.DataFrame({"feature": list(FEATURES),
        "final_tree_impurity_importance": [impurity[name] for name in FEATURES],
        "development_permutation_macro_f1_drop_mean": permutation.importances_mean,
        "development_permutation_drop_sample_sd": permutation.importances.std(axis=1, ddof=1)})
    table.to_csv(reports / "feature_importance.csv", index=False)
    summary = {"status": "post-fit descriptive interpretation; no model changes", "seed": 42, "permutation_repeats": 10,
        "permutation_scope": "400 original validation rows; selected development model fitted on disjoint 1600 rows",
        "impurity_scope": "frozen final tree fitted on 2000 rows; no evaluation data loaded",
        "test_table_loaded": False, "dataset_revision": selection["dataset_revision"],
        "development_artifact_sha256": sha256(artifact), "final_artifact_sha256": sha256(PROJECT_ROOT / "models/final_selected_pipeline.joblib"),
        "membership_sha256": selection["membership_sha256"], "importance": table.to_dict("records"),
        "permutation_drops_by_repeat": permutation.importances.tolist()}
    (reports / "interpretation.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    ordered = table.sort_values("development_permutation_macro_f1_drop_mean")
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    axes[0].barh(ordered.feature, ordered.development_permutation_macro_f1_drop_mean,
                 xerr=ordered.development_permutation_drop_sample_sd, capsize=3)
    axes[0].axvline(0, color="black", linewidth=1)
    axes[0].set(xlabel="Development macro-F1 decrease (mean +/- shuffle SD)", ylabel="Raw predictor", title="Development validation permutation importance")
    axes[1].barh(ordered.feature, ordered.final_tree_impurity_importance)
    axes[1].set(xlabel="Fraction of final-tree Gini reduction", ylabel="Raw predictor", title="Final-tree impurity importance (context aggregated)")
    fig.tight_layout()
    (reports / "figures").mkdir(exist_ok=True)
    fig.savefig(reports / "figures/feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    leaders = table.nlargest(3, "development_permutation_macro_f1_drop_mean")
    lines = ["# Interpretation and limitations - Step 13", "",
        "The selected tree is interpreted using two complementary measures: raw-column permutation on the original development validation partition, using the saved development model that never fitted those rows; and training-derived Gini importance from the frozen final tree, aggregating one-hot columns back to their context field. Test rows, test labels, and test predictions are not used. This post-fit analysis does not select features or revise the model.", "",
        "![Feature importance](./figures/feature_importance.png)", "",
        "Permutation points show average macro-F1 decreases over ten seed-42 shuffles, with sample SD across shuffles. The bars are variability across random permutations, not confidence intervals or independent replications. The two panels use different models and data scopes: agreement is descriptive, while differences can reflect refitting and training-versus-validation effects.", "",
        "| Predictor | Development permutation F1 decrease | Shuffle SD | Final-tree Gini fraction |", "| --- | ---: | ---: | ---: |"]
    for row in table.sort_values("development_permutation_macro_f1_drop_mean", ascending=False).to_dict("records"):
        lines.append(f"| {row['feature']} | {row['development_permutation_macro_f1_drop_mean']:.4f} | {row['development_permutation_drop_sample_sd']:.4f} | {row['final_tree_impurity_importance']:.4f} |")
    lines += ["", "The largest development permutation decreases belong to " + ", ".join(leaders.feature) + ". A small or negative decrease means the feature contributes little marginal skill for this fitted model under these shuffles; it does not prove biological irrelevance. Removing a feature and refitting is a different experiment (the existing numeric-only robustness comparison covers one such ablation).", "",
        "Gini importance measures how much training impurity reduction the fitted splits allocate to a field. It can favor continuous/high-cardinality variables and is not a held-out effect estimate. Correlated or redundant predictors can share predictive information, reducing marginal permutation effects and changing which tree splits receive credit. One-hot context contributions are summed rather than treated as separate biological variables.", "",
        "For the logistic reference, a coefficient describes a class logit change with other transformed predictors fixed, relative to other class logits. Numeric coefficients refer to standardized inputs, and one-hot coefficients depend on the redundant encoding and L2 convention. Correlated predictors can exchange coefficient magnitude/sign across samples while preserving similar predictions; regularization stabilizes fitting without making individual coefficients causal. The earlier small Pearson correlations do not rule out nonlinear dependence or redundancy.", "",
        "## Limits of the conclusions", "",
        "- The source is synthetic and deterministic. Learning its label-generation patterns is not evidence of biological causation or validated real-plant diagnosis.",
        "- health_score is a separate label whose observed ranges determine the class. It and health_class/record_id are excluded from every model input. Good score-derived predictions would be leakage rather than a sensor classifier.",
        "- Only 2,000 training and 500 test records are provided. Healthy test support is 53, many development subgroups have very few healthy cases, and detailed reliability estimates are unstable. Bootstrap intervals condition on fixed predictions and omit model-selection/fitting uncertainty.",
        "- No persistent individual-plant ID or measurement timestamp establishes independent plants, temporal generalization, or repeated-measure separation. Random splits do not validate new farms, sensor hardware, future seasons, or unseen species.",
        "- Units/calibration of some simulated gas readings are uncertain; preserving values avoids inventing a physical conversion. Real sensor drift, missingness, measurement errors, and distribution changes require separate study.",
        "- Environmental/context fields omit pests, diseases, root damage, visual symptoms, and other potential causes of poor health. Labels are not independent field diagnoses.",
        "- The tree gives overconfident/zero probabilities on some mistakes. Neither the inference example nor normalized probabilities establishes calibrated agronomic risk or a validated intervention policy.",
        "- Independent, realistically sampled and independently labeled plant observations, sensor validation, and external prospective evaluation are required before real-world diagnostic claims. Any revised model needs a newly justified evaluation protocol; the final test set must not become a tuning set.", "",
        "[Complete importance values](./interpretation.json), [CSV](./feature_importance.csv), [final evaluation](./FINAL_EVALUATION.md), and [development robustness](./ROBUSTNESS.md) retain the numerical evidence. Reproduce with `python -m src.interpret_model`. The frozen models/settings and final evidence remain unchanged.", ""]
    (reports / "INTERPRETATION.md").write_text("\n".join(lines), encoding="utf-8")
    print(leaders.to_string(index=False))
    return summary


if __name__ == "__main__":
    run_interpretation()
