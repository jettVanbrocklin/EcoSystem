"""Fixed-configuration robustness diagnostics on provided training data only."""

import importlib.metadata
import json
import warnings
from datetime import datetime, timezone

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from src.config import PROJECT_ROOT
from src.data import sha256
from src.evaluate import classification_metrics
from src.pipeline import build_model_pipeline, predict_class_probabilities
from src.schema import CLASSES, FEATURES, NUMERIC_FEATURES, features_target_ids
from src.splits import PROCESSED_DIR, load_development_split

REPORTS = PROJECT_ROOT / "reports"
PROTOCOL_PATH = REPORTS / "ROBUSTNESS_PROTOCOL.json"


def build_robustness_pipeline(parameters, feature_set):
    """Ablate context before fitting, keeping the existing numeric transforms."""
    if feature_set not in ("full", "numeric_only"):
        raise ValueError("Choose full or numeric_only.")
    pipeline = build_model_pipeline(DecisionTreeClassifier(**parameters))
    if feature_set == "numeric_only":
        pipeline.named_steps["preprocess"].set_params(categorical="drop")
    return pipeline


def subgroup_metrics(X, y, predicted, probabilities, protocol):
    """Use positional masks so nonconsecutive source indices cannot misalign."""
    rows = []
    for column in protocol["subgroups"]:
        for value in sorted(X[column].dropna().unique()):
            mask = X[column].eq(value).to_numpy(dtype=bool)
            metrics = classification_metrics(np.asarray(y)[mask], np.asarray(predicted)[mask],
                                             probabilities.iloc[np.flatnonzero(mask)])
            supports = {label: metrics["per_class"][label]["support"] for label in CLASSES}
            flags = []
            if int(mask.sum()) < protocol["small_group_below"]:
                flags.append("small_group")
            if min(supports.values()) < protocol["small_class_support_below"]:
                flags.append("small_class_support")
            if min(supports.values()) == 0:
                flags.append("absent_class")
            rows.append({"column": column, "group": str(value), "rows": int(mask.sum()),
                         "supports": supports, "flags": flags, "metrics": metrics})
    return rows


def error_counts(metrics):
    """Directed errors retain their true-class denominators."""
    matrix = np.asarray(metrics["confusion_matrix"])
    healthy, moderate, high = (CLASSES.index(label) for label in CLASSES)
    return {
        "high_as_moderate": int(matrix[high, moderate]),
        "moderate_as_high": int(matrix[moderate, high]),
        "high_as_healthy": int(matrix[high, healthy]),
        "moderate_as_healthy": int(matrix[moderate, healthy]),
        "healthy_as_stressed": int(matrix[healthy, moderate] + matrix[healthy, high]),
        "true_high": int(matrix[high].sum()), "true_moderate": int(matrix[moderate].sum()),
        "true_healthy": int(matrix[healthy].sum()),
        "all_errors": int(matrix.sum() - np.trace(matrix)),
    }


def aggregate_results(results):
    aggregate = {}
    for feature_set in ("full", "numeric_only"):
        rows = [row for row in results if row["feature_set"] == feature_set]
        aggregate[feature_set] = {}
        for metric in ("macro_f1", "accuracy", "balanced_accuracy", "log_loss"):
            values = np.asarray([row["validation"][metric] for row in rows])
            aggregate[feature_set][metric] = {
                "mean": float(values.mean()), "sample_sd": float(values.std(ddof=1)),
                "min": float(values.min()), "max": float(values.max()),
            }
    return aggregate


def run_robustness():
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    selection_path = REPORTS / "model_selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if protocol["split_seeds"] != [42, 43, 44] or protocol["fit_count"] != 6:
        raise ValueError("Unexpected robustness protocol; declare changes explicitly.")
    artifact = PROJECT_ROOT / selection["artifact"]
    if sha256(artifact) != selection["artifact_sha256"]:
        raise ValueError("Selected artifact no longer matches Step 9 metadata.")
    if sha256(REPORTS / "SELECTION_PROTOCOL.json") != selection["protocol_sha256"]:
        raise ValueError("Step 9 selection protocol changed.")
    protected = [PROTOCOL_PATH, selection_path, REPORTS / "SELECTION_PROTOCOL.json",
                 REPORTS / "model_selection.csv", REPORTS / "MODEL_SELECTION.md",
                 PROCESSED_DIR / "split_membership.csv", PROCESSED_DIR / "split_metadata.json"]
    decision_path = REPORTS / "ROBUSTNESS_DECISION.md"
    if decision_path.is_file():
        protected.append(decision_path)
    protected += sorted((PROJECT_ROOT / "data/raw").glob("*"))
    protected += sorted((PROJECT_ROOT / "models").glob("*.joblib"))
    before = {path.relative_to(PROJECT_ROOT).as_posix(): sha256(path) for path in protected if path.is_file()}
    development = load_development_split("development_train")
    validation = load_development_split("validation")
    source = pd.concat([development, validation]).sort_index()
    if source.index.tolist() != list(range(2000)) or source.record_id.duplicated().any():
        raise ValueError("Development partitions do not reconstruct the provided training rows.")
    X, y, ids = features_target_ids(source)
    frozen = joblib.load(artifact)
    parameters = selection["selected_parameters"]
    if frozen.named_steps["classifier"].get_params() != parameters:
        raise ValueError("Selected classifier and recorded parameters disagree.")
    results, subgroup_rows, predictions, memberships = [], [], [], []
    with threadpool_limits(limits=1):
        for seed in protocol["split_seeds"]:
            fit, check = train_test_split(np.arange(len(source)), test_size=0.2,
                                         random_state=seed, stratify=y)
            fit, check = np.sort(fit), np.sort(check)
            if set(fit) & set(check) or len(fit) != 1600 or len(check) != 400:
                raise AssertionError("Invalid development partition.")
            if seed == 42:
                if source.iloc[fit].record_id.tolist() != development.record_id.tolist() or source.iloc[check].record_id.tolist() != validation.record_id.tolist():
                    raise AssertionError("Seed 42 failed to reproduce saved memberships/order.")
            memberships.append({"seed": seed, "fit_record_ids": ids.iloc[fit].tolist(),
                                "validation_record_ids": ids.iloc[check].tolist()})
            for feature_set in protocol["feature_sets"]:
                pipeline = build_robustness_pipeline(parameters, feature_set)
                with warnings.catch_warnings(record=True) as recorded:
                    warnings.simplefilter("always")
                    pipeline.fit(X.iloc[fit], y.iloc[fit])
                state = joblib.hash(pipeline[:-1])
                p = predict_class_probabilities(pipeline, X.iloc[check])
                predicted = pipeline.predict(X.iloc[check])
                metrics = classification_metrics(y.iloc[check], predicted, p)
                train_metrics = classification_metrics(y.iloc[fit], pipeline.predict(X.iloc[fit]),
                                                       predict_class_probabilities(pipeline, X.iloc[fit]))
                if state != joblib.hash(pipeline[:-1]):
                    raise AssertionError("Evaluation changed fitted preprocessing.")
                names = pipeline[:-1].get_feature_names_out().tolist()
                if feature_set == "numeric_only" and names != [f"numeric__{name}" for name in NUMERIC_FEATURES]:
                    raise AssertionError("Context entered numeric-only classifier.")
                if seed == 42 and feature_set == "full":
                    np.testing.assert_allclose(p, predict_class_probabilities(frozen, X.iloc[check]), rtol=0, atol=0)
                    expected = next(row for row in selection["candidates"] if row["candidate"] == selection["selected_candidate"])
                    if metrics != expected["validation"]:
                        raise AssertionError("Original validation metrics differ from Step 9.")
                result = {"seed": seed, "feature_set": feature_set, "fit_rows": len(fit), "validation_rows": len(check),
                          "parameters": parameters, "features": list(FEATURES if feature_set == "full" else NUMERIC_FEATURES),
                          "transformed_features": names, "fit_warnings": [str(w.message) for w in recorded],
                          "preprocessing_hash": state, "numeric_training_mean": pipeline.named_steps["preprocess"].named_transformers_["numeric"].named_steps["scale"].mean_.tolist(),
                          "train": train_metrics, "validation": metrics, "errors": error_counts(metrics)}
                results.append(result)
                if seed == 42:
                    for row in subgroup_metrics(X.iloc[check], y.iloc[check], predicted, p, protocol):
                        subgroup_rows.append({"seed": seed, "feature_set": feature_set, **row})
                output = pd.DataFrame({"seed": seed, "feature_set": feature_set,
                                       "record_id": ids.iloc[check].to_numpy(),
                                       "true_class": y.iloc[check].to_numpy(), "predicted_class": predicted})
                for label in CLASSES:
                    output[f"probability_{label}"] = p[label].to_numpy()
                predictions.append(output)
    if len(results) != protocol["fit_count"]:
        raise AssertionError("Unexpected fit count.")
    paired = []
    for seed in protocol["split_seeds"]:
        full = next(row for row in results if row["seed"] == seed and row["feature_set"] == "full")
        numeric = next(row for row in results if row["seed"] == seed and row["feature_set"] == "numeric_only")
        paired.append({"seed": seed, "full_minus_numeric_macro_f1": full["validation"]["macro_f1"] - numeric["validation"]["macro_f1"]})
    after = {path.relative_to(PROJECT_ROOT).as_posix(): sha256(path) for path in protected if path.is_file()}
    if before != after:
        raise AssertionError("Robustness changed protected source, memberships, selection results, or models.")
    summary = {"status": "development robustness evaluated; final refit/test pending",
               "captured_at_utc": datetime.now(timezone.utc).isoformat(), "protocol": protocol,
               "protocol_sha256": sha256(PROTOCOL_PATH), "selection_sha256": sha256(selection_path),
               "selected_candidate": selection["selected_candidate"], "selected_parameters": parameters,
               "dataset_revision": selection["dataset_revision"], "source_sha256": selection["source_sha256"],
               "membership_sha256": selection["membership_sha256"], "class_order": list(CLASSES),
               "package_versions": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scikit-learn", "joblib")},
               "fit_count": len(results), "test_table_loaded": False, "original_validation_reproduced": True,
               "protected_artifacts_unchanged": before, "memberships": memberships,
               "results": results, "aggregate": aggregate_results(results), "paired_differences": paired,
               "subgroups": subgroup_rows,
               "predictions": "data/processed/robustness_validation_predictions.csv"}
    if decision_path.is_file():
        summary["decision"] = decision_path.read_text(encoding="utf-8").strip()
        summary["decision_sha256"] = sha256(decision_path)
    all_predictions = pd.concat(predictions, ignore_index=True)
    all_predictions.to_csv(PROCESSED_DIR / "robustness_validation_predictions.csv", index=False)
    original = all_predictions.loc[(all_predictions.seed == 42) & (all_predictions.feature_set == "full")]
    errors = original.loc[original.true_class != original.predicted_class]
    errors.merge(source.loc[:, ["record_id", *FEATURES]], on="record_id", validate="one_to_one").to_csv(
        PROCESSED_DIR / "robustness_original_validation_errors.csv", index=False)
    table = pd.DataFrame([{"seed": row["seed"], "feature_set": row["feature_set"],
                           **{f"validation_{metric}": row["validation"][metric] for metric in ("macro_f1", "accuracy", "balanced_accuracy", "log_loss")},
                           **{f"recall_{label}": row["validation"]["per_class"][label]["recall"] for label in CLASSES},
                           **row["errors"]} for row in results])
    table.to_csv(REPORTS / "robustness.csv", index=False)
    pd.DataFrame([{"feature_set": row["feature_set"], "column": row["column"], "group": row["group"], "rows": row["rows"],
                   "flags": ";".join(row["flags"]), **{f"support_{label}": row["supports"][label] for label in CLASSES},
                   **{metric: row["metrics"][metric] for metric in ("macro_f1", "accuracy", "balanced_accuracy", "log_loss")}}
                  for row in subgroup_rows]).to_csv(REPORTS / "robustness_subgroups.csv", index=False)
    make_figure(table)
    (REPORTS / "robustness.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_report(summary)
    return summary


def make_figure(table):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for feature_set in ("full", "numeric_only"):
        rows = table.loc[table.feature_set == feature_set]
        for ax, metric, label in zip(axes, ("macro_f1", "log_loss"), ("Macro F1", "Log loss")):
            ax.plot(rows.seed, rows[f"validation_{metric}"], marker="o", label=feature_set)
            ax.set(xlabel="Split seed (model seed fixed at 42)", ylabel=f"Validation {label}", xticks=rows.seed)
            ax.legend()
    axes[0].set_ylim(0, 1)
    fig.suptitle("Fixed selected configuration: paired development robustness checks")
    fig.tight_layout()
    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORTS / "figures/robustness.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_report(summary):
    lines = ["# Development robustness - Step 10", "",
             "The [protocol](./ROBUSTNESS_PROTOCOL.json) was saved before execution. Six fresh pipeline fits evaluate the fixed Step 9 classifier on stratified 80/20 splits of the provided training data, using seeds 42, 43, and 44. The model seed remains 42. Full and numeric-only pipelines share each split; context is dropped before fitting the numeric-only transformer. Imputation, scaling, and encoding are learned from each fit partition only. No hyperparameters, thresholds, calibration, or class weights are tuned.", "",
             "Seed 42 exactly reproduces saved membership, fit order, selected-model probabilities, and validation metrics. Seeds 43/44 reuse the same 2,000 source training rows in new development partitions. They can therefore include previous validation rows in fitting and are exploratory robustness evidence, not fresh independent holdouts. Saved original memberships and artifacts remain unchanged.", "",
             "## Split and feature sensitivity", "",
             "| Seed | Features | Validation macro F1 | Accuracy | Log loss | Healthy recall | High-stress recall |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary["results"]:
        m = row["validation"]
        lines.append(f"| {row['seed']} | {row['feature_set']} | {m['macro_f1']:.4f} | {m['accuracy']:.4f} | {m['log_loss']:.4f} | {m['per_class']['healthy']['recall']:.4f} | {m['per_class']['high_stress']['recall']:.4f} |")
    lines += ["", "All seeds are reported. Means, sample SDs, and ranges describe three overlapping splits; they are not confidence intervals and do not identify a best seed.", ""]
    for feature_set, metrics in summary["aggregate"].items():
        m = metrics["macro_f1"]
        lines.append(f"- {feature_set}: macro F1 mean {m['mean']:.4f}, sample SD {m['sample_sd']:.4f}, range {m['min']:.4f}-{m['max']:.4f}.")
    differences = [row["full_minus_numeric_macro_f1"] for row in summary["paired_differences"]]
    lines += ["", "Paired full-minus-numeric macro-F1 differences by seed: " + ", ".join(
        f"{row['seed']}: {row['full_minus_numeric_macro_f1']:+.4f}" for row in summary["paired_differences"]) + ".",
        f"Mean paired difference is {np.mean(differences):+.4f}. This ablation compares two refitted trees; it is not a causal effect or a permutation-importance estimate. Numeric-only performance shows how much of this fixed model's skill survives removal of context. Similar performance supports a sensor-driven explanation; a large full-model gain would suggest important context contribution. Three splits cannot establish a universal dominance claim.", "",
        "![Paired split robustness](./figures/robustness.png)", "",
        "Macro F1 varies with split membership while log loss can remain poor because tree leaves assign overconfident or zero probabilities. Comparing the two panels prevents aggregate class performance from hiding probability-quality limitations.", "",
        "## Original-validation subgroups", "",
        "Only the original 400-record seed-42 validation partition is used for subgroup reporting. Metrics always include all three classes; absent classes receive zero F1 under the established convention. A flag is raised for group size below 30, any class support below 10, or an absent class. These are descriptive caution thresholds, not significance tests. Each grouping separately partitions the validation rows; plant-type and habitat rows must not be added together.", "",
        "| Features | Grouping | Group | n | Healthy / moderate / high support | Macro F1 | High recall | Flags |",
        "| --- | --- | --- | ---: | --- | ---: | ---: | --- |"]
    for row in summary["subgroups"]:
        supports = " / ".join(str(row["supports"][label]) for label in CLASSES)
        lines.append(f"| {row['feature_set']} | {row['column']} | {row['group']} | {row['rows']} | {supports} | {row['metrics']['macro_f1']:.4f} | {row['metrics']['per_class']['high_stress']['recall']:.4f} | {', '.join(row['flags']) or 'none'} |")
    lines += ["", "Subgroup precision and recall depend on class prevalence and small denominators. These random-split results do not test unseen species/habitats or independent plants; group differences are associations in synthetic data. Full precision/recall/F1, confusion matrices, and supports are retained in [the JSON](./robustness.json).", "",
              "## Stress errors and practical meaning", "",
              "| Seed | Features | High as moderate / true high | Moderate as high / true moderate | High as healthy | Moderate as healthy | Healthy as stressed / true healthy |",
              "| --- | --- | --- | --- | ---: | ---: | --- |"]
    for row in summary["results"]:
        e = row["errors"]
        lines.append(f"| {row['seed']} | {row['feature_set']} | {e['high_as_moderate']} / {e['true_high']} | {e['moderate_as_high']} / {e['true_moderate']} | {e['high_as_healthy']} | {e['moderate_as_healthy']} | {e['healthy_as_stressed']} / {e['true_healthy']} |")
    original = next(row for row in summary["results"] if row["seed"] == 42 and row["feature_set"] == "full")
    e = original["errors"]
    lines += ["", f"For the original selected model, {e['high_as_moderate']} high-stress records are downgraded to moderate and {e['moderate_as_high']} moderate records are escalated to high. Another {e['high_as_healthy']} high and {e['moderate_as_healthy']} moderate records are called healthy; {e['healthy_as_stressed']} healthy records receive a stress alert. Downgrading could delay a response; escalation could trigger unnecessary intervention. These interpretations illustrate error costs without defining an agronomic policy or asserting real-plant validity.", "",
              "[Original validation errors](../data/processed/robustness_original_validation_errors.csv) retain IDs, allowed predictors, true/predicted classes, and probabilities for inspection, excluding the score label. [All validation predictions](../data/processed/robustness_validation_predictions.csv) retain seed and feature-set identity; repeated source records across seeds must not be treated as independent samples.", "",
              "## Decision before final test evaluation", "",
              summary.get("decision", "Diagnostic run complete; reviewed conclusion has not yet been recorded."), "",
              "The source snapshot, saved memberships, selected artifact, and Step 9 results are hash-verified unchanged. Only development tables were loaded. [The full summary](./robustness.json), [aggregate CSV](./robustness.csv), and [subgroup CSV](./robustness_subgroups.csv) retain all six evaluations, memberships, settings, versions, hashes, and warnings. Reproduce with `python -m src.robustness`; [the notebook](../notebooks/02d_robustness.ipynb) executes with network/test-table guards.", "",
              "Course connections: lecture Example 8.4.2 motivates class-specific errors and recall; Assignment 2 Q5 explains why precision changes with base rates. Macro F1 keeps equal class weighting, but it does not define the relative cost of downgrading high stress and raising a false alarm.", ""]
    (REPORTS / "ROBUSTNESS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    result = run_robustness()
    print(json.dumps({"aggregate": result["aggregate"], "paired": result["paired_differences"]}, indent=2))
