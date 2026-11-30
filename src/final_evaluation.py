"""Freeze on all training rows, evaluate test once, then replay saved evidence."""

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
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from src.config import PROJECT_ROOT
from src.data import load_split, sha256, verify_snapshot
from src.evaluate import classification_metrics
from src.final_diagnostics import bootstrap_intervals, distribution_diagnostics, reliability_diagnostics
from src.pipeline import build_model_pipeline, predict_class_probabilities, preprocessing_state
from src.schema import CLASSES, EXCLUDED_COLUMNS, FEATURES, features_target_ids

REPORTS = PROJECT_ROOT / "reports"
PROTOCOL = REPORTS / "FINAL_EVALUATION_PROTOCOL.json"
MANIFEST = REPORTS / "final_model_manifest.json"
START = REPORTS / "final_evaluation_started.json"
CHECKPOINT = REPORTS / "final_evaluation_observations.json"
PREDICTIONS = REPORTS / "final_test_predictions.csv"
SUMMARY = REPORTS / "final_evaluation.json"


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value, exclusive=False):
    """Refuse to replace one-time boundary records; reports remain regenerable."""
    with path.open("x" if exclusive else "w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def verify_frozen(manifest):
    """Check bytes without loading train/test tables or performing inference."""
    verify_snapshot()
    if sha256(PROTOCOL) != manifest["protocol_sha256"]:
        raise ValueError("Final evaluation protocol differs from frozen manifest.")
    for relative, expected in manifest["dependency_sha256"].items():
        if sha256(PROJECT_ROOT / relative) != expected:
            raise ValueError(f"Frozen development dependency changed: {relative}")
    for name, record in manifest["models"].items():
        if sha256(PROJECT_ROOT / record["artifact"]) != record["artifact_sha256"]:
            raise ValueError(f"Frozen artifact changed: {name}")


def freeze_models():
    """Fit four declared complete pipelines before any final-test table access."""
    if MANIFEST.exists():
        manifest = read_json(MANIFEST)
        verify_frozen(manifest)
        return manifest
    if START.exists() or CHECKPOINT.exists():
        raise RuntimeError("Evaluation evidence exists without its frozen manifest; investigate before proceeding.")
    protocol = read_json(PROTOCOL)
    selection = read_json(REPORTS / "model_selection.json")
    robustness = read_json(REPORTS / "robustness.json")
    decision = REPORTS / "ROBUSTNESS_DECISION.md"
    if not robustness.get("decision") or sha256(decision) != robustness["decision_sha256"]:
        raise ValueError("Step 10 reviewed decision is missing or changed.")
    if robustness["selection_sha256"] != sha256(REPORTS / "model_selection.json") or robustness["selected_parameters"] != selection["selected_parameters"]:
        raise ValueError("Step 9 and Step 10 do not describe the same selected configuration.")
    if sha256(PROJECT_ROOT / selection["artifact"]) != selection["artifact_sha256"]:
        raise ValueError("Selected development artifact changed before final refit.")
    if sha256(REPORTS / "SELECTION_PROTOCOL.json") != selection["protocol_sha256"]:
        raise ValueError("Selection protocol changed before final refit.")
    if protocol["model_order"] != ["selected", "majority", "prior_probability", "logistic_reference"] or protocol["probability_class_order"] != list(CLASSES):
        raise ValueError("Unexpected final model or class order.")
    classifiers = {
        "selected": DecisionTreeClassifier(**selection["selected_parameters"]),
        "majority": DummyClassifier(**protocol["baselines"]["majority"]),
        "prior_probability": DummyClassifier(**protocol["baselines"]["prior_probability"]),
        "logistic_reference": LogisticRegression(**protocol["baselines"]["logistic_reference"]),
    }
    dependencies = ["reports/model_selection.json", "reports/SELECTION_PROTOCOL.json", "reports/robustness.json",
                    "reports/ROBUSTNESS_PROTOCOL.json", "reports/ROBUSTNESS_DECISION.md",
                    "data/processed/split_membership.csv", "data/processed/split_metadata.json"]
    dependencies += [path.relative_to(PROJECT_ROOT).as_posix() for path in sorted((PROJECT_ROOT / "models").glob("*.joblib"))]
    hashes = {relative.replace("\\", "/"): sha256(PROJECT_ROOT / relative) for relative in dependencies}
    manifest_snapshot = verify_snapshot()
    source_hashes = {name: manifest_snapshot["files"][name]["sha256"] for name in ("train.csv", "test.csv")}
    if source_hashes != selection["source_sha256"] or sha256(PROJECT_ROOT / "data/processed/split_membership.csv") != selection["membership_sha256"]:
        raise ValueError("Final source or membership differs from selected data.")
    train = load_split("train")
    X, y, _ = features_target_ids(train)
    if len(train) != 2000 or set(y.unique()) != set(CLASSES):
        raise ValueError("Final fitting requires all 2,000 expected training rows/classes.")
    models_dir = PROJECT_ROOT / "models"
    artifacts = {name: models_dir / f"final_{name}_pipeline.joblib" for name in classifiers}
    if any(path.exists() for path in artifacts.values()):
        raise FileExistsError("Partial final model artifacts already exist; investigate rather than overwrite.")
    records = {}
    with threadpool_limits(limits=1):
        for name in protocol["model_order"]:
            classifier = classifiers[name]
            pipeline = build_model_pipeline(classifier)
            with warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter("always")
                pipeline.fit(X, y)
            if any(issubclass(w.category, ConvergenceWarning) for w in recorded):
                raise RuntimeError("Final fitting did not converge; test has not been opened.")
            artifact = artifacts[name]
            joblib.dump(pipeline, artifact)
            restored = joblib.load(artifact)
            np.testing.assert_allclose(predict_class_probabilities(restored, X.iloc[:10]),
                                       predict_class_probabilities(pipeline, X.iloc[:10]), rtol=0, atol=0)
            records[name] = {"estimator": type(classifier).__name__, "parameters": classifier.get_params(),
                             "artifact": artifact.relative_to(PROJECT_ROOT).as_posix(), "artifact_sha256": sha256(artifact),
                             "fit_rows": len(X), "fit_warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in recorded],
                             "estimator_class_order": pipeline.classes_.tolist(),
                             "transformed_features": pipeline[:-1].get_feature_names_out().tolist(),
                             "preprocessing_state": preprocessing_state(pipeline), "serialization_verified": True}
    manifest = {"status": "frozen before final test-table loading", "frozen_at_utc": now(),
                "protocol_sha256": sha256(PROTOCOL), "protocol": protocol,
                "dataset_revision": selection["dataset_revision"], "source_sha256": source_hashes,
                "membership_sha256": selection["membership_sha256"], "dependency_sha256": hashes,
                "source_code_sha256": {path.relative_to(PROJECT_ROOT).as_posix(): sha256(path) for path in sorted((PROJECT_ROOT / "src").glob("*.py"))},
                "selected_candidate": selection["selected_candidate"], "features": list(FEATURES),
                "excluded_columns": list(EXCLUDED_COLUMNS), "class_order": list(CLASSES),
                "class_to_probability_column": {label: i for i, label in enumerate(CLASSES)},
                "package_versions": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scikit-learn", "joblib", "matplotlib")},
                "models": records}
    verify_frozen(manifest)
    write_json(MANIFEST, manifest, exclusive=True)
    return manifest


def collect_observations(manifest):
    """The only function that opens the final test table and performs inference."""
    if START.exists() or CHECKPOINT.exists() or PREDICTIONS.exists():
        raise RuntimeError("Final evaluation already started; replay saved observations or investigate an incomplete run.")
    verify_frozen(manifest)
    train = load_split("train")
    write_json(START, {"started_at_utc": now(), "manifest_sha256": sha256(MANIFEST),
                       "protocol_sha256": sha256(PROTOCOL), "purpose": "one-time final test observation"}, exclusive=True)
    test = load_split("test")
    X, y, ids = features_target_ids(test)
    if len(test) != 500 or ids.duplicated().any():
        raise ValueError("Final evaluation requires 500 unique test records.")
    outputs = []
    with threadpool_limits(limits=1):
        for name in manifest["protocol"]["model_order"]:
            pipeline = joblib.load(PROJECT_ROOT / manifest["models"][name]["artifact"])
            state = preprocessing_state(pipeline)
            probabilities = predict_class_probabilities(pipeline, X)
            output = pd.DataFrame({"model": name, "record_id": ids.to_numpy(), "true_class": y.to_numpy(),
                                   "predicted_class": pipeline.predict(X)})
            for label in CLASSES:
                output[f"probability_{label}"] = probabilities[label].to_numpy()
            if state != preprocessing_state(pipeline):
                raise AssertionError("Test evaluation changed preprocessing.")
            outputs.append(output)
    distributions = distribution_diagnostics(train, test)
    verify_frozen(manifest)
    pd.concat(outputs, ignore_index=True).to_csv(PREDICTIONS, index=False)
    checkpoint = {"observed_at_utc": now(), "test_table_loads_in_final_stage": 1,
                  "manifest_sha256": sha256(MANIFEST), "start_marker_sha256": sha256(START),
                  "predictions_sha256": sha256(PREDICTIONS), "test_rows": len(test),
                  "distributions": distributions, "no_refitting_or_calibration_on_test": True}
    write_json(CHECKPOINT, checkpoint, exclusive=True)


def load_saved_evidence():
    manifest, checkpoint = read_json(MANIFEST), read_json(CHECKPOINT)
    verify_frozen(manifest)
    if sha256(MANIFEST) != checkpoint["manifest_sha256"] or sha256(START) != checkpoint["start_marker_sha256"] or sha256(PREDICTIONS) != checkpoint["predictions_sha256"]:
        raise ValueError("Saved final evaluation evidence changed.")
    predictions = pd.read_csv(PREDICTIONS, converters={f"probability_{label}": float for label in CLASSES})
    if set(predictions.model.unique()) != set(manifest["protocol"]["model_order"]):
        raise ValueError("Saved prediction model set differs from frozen protocol.")
    reference = None
    for name in manifest["protocol"]["model_order"]:
        rows = predictions.loc[predictions.model == name]
        if len(rows) != checkpoint["test_rows"] or rows.record_id.duplicated().any():
            raise ValueError("Saved prediction counts or record IDs are invalid.")
        identity = rows.loc[:, ["record_id", "true_class"]].reset_index(drop=True)
        if reference is None:
            reference = identity
        elif not identity.equals(reference):
            raise ValueError("Model prediction rows do not share test IDs/labels/order.")
    return manifest, checkpoint, predictions


def report_saved_evidence():
    """Regenerate metrics/figures solely from saved predictions and diagnostics."""
    manifest, checkpoint, predictions = load_saved_evidence()
    models, labels, predicted_by_model = {}, None, {}
    calibration = manifest["protocol"]["calibration"]
    for name in manifest["protocol"]["model_order"]:
        rows = predictions.loc[predictions.model == name]
        labels = rows.true_class.to_numpy()
        predicted_by_model[name] = rows.predicted_class.to_numpy()
        p = rows.loc[:, [f"probability_{label}" for label in CLASSES]].to_numpy()
        models[name] = {"metrics": classification_metrics(labels, predicted_by_model[name], p),
                        "reliability": reliability_diagnostics(labels, p, calibration["bins"], calibration["small_bin_below"])}
    bootstrap = manifest["protocol"]["bootstrap"]
    intervals = bootstrap_intervals(labels, predicted_by_model, bootstrap["resamples"], bootstrap["seed"])
    for name in models:
        models[name]["bootstrap_95_percentile"] = intervals[name]
    summary = {"status": "frozen final evaluation complete; no test-based retuning",
               "observed_at_utc": checkpoint["observed_at_utc"], "report_generated_at_utc": now(),
               "manifest": "reports/final_model_manifest.json", "manifest_sha256": sha256(MANIFEST),
               "checkpoint_sha256": sha256(CHECKPOINT), "predictions": "reports/final_test_predictions.csv",
               "predictions_sha256": sha256(PREDICTIONS), "protocol_sha256": sha256(PROTOCOL),
               "test_rows": checkpoint["test_rows"], "test_table_loads_in_final_stage": checkpoint["test_table_loads_in_final_stage"],
               "reporting_uses_saved_evidence_only": True, "class_order": list(CLASSES),
               "selected_candidate": manifest["selected_candidate"], "protocol": manifest["protocol"],
               "dataset_revision": manifest["dataset_revision"], "source_sha256": manifest["source_sha256"],
               "package_versions_at_fit": manifest["package_versions"], "models": models,
               "distributions": checkpoint["distributions"]}
    make_figures(summary)
    write_json(SUMMARY, summary)
    pd.DataFrame([{"model": name, **{metric: record["metrics"][metric] for metric in ("macro_f1", "accuracy", "balanced_accuracy", "log_loss")},
                   **{f"{metric}_95_{side}": record["bootstrap_95_percentile"][metric][side] for metric in ("macro_f1", "accuracy") for side in ("lower", "upper")}}
                  for name, record in models.items()]).to_csv(REPORTS / "final_evaluation.csv", index=False)
    write_report(summary)
    return summary


def make_figures(summary):
    figures = REPORTS / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for ax, (name, record) in zip(axes, summary["models"].items()):
        ConfusionMatrixDisplay(np.asarray(record["metrics"]["confusion_matrix"]), display_labels=CLASSES).plot(
            ax=ax, colorbar=False, cmap="Blues", values_format="d", xticks_rotation=35,
            im_kw={"vmin": 0, "vmax": summary["test_rows"]})
        ax.set_title(name)
    fig.suptitle("Frozen final-test confusion matrices: rows true, columns predicted")
    fig.tight_layout()
    fig.savefig(figures / "final_confusions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    names = summary["protocol"]["calibration"]["plot_models"]
    fig, axes = plt.subplots(len(names), 3, figsize=(14, 5 * len(names)), squeeze=False)
    for row, name in enumerate(names):
        for col, label in enumerate(CLASSES):
            ax = axes[row, col]
            bins = [b for b in summary["models"][name]["reliability"][label]["bins"] if b["count"]]
            p = np.asarray([b["mean_probability"] for b in bins])
            observed = np.asarray([b["observed_frequency"] for b in bins])
            lower, upper = np.asarray([b["wilson_lower"] for b in bins]), np.asarray([b["wilson_upper"] for b in bins])
            ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect reliability")
            ax.errorbar(p, observed, yerr=np.maximum(0, np.stack([observed - lower, upper - observed])), fmt="o-", capsize=3, label="95% Wilson bars")
            for x, y, b in zip(p, observed, bins):
                ax.annotate(f"n={b['count']}", (x, y), xytext=(3, 5), textcoords="offset points", fontsize=8)
            ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.08), xlabel="Mean predicted probability",
                   ylabel="Observed one-vs-rest frequency", title=f"{name}: {label}")
            ax.legend(fontsize=8)
    fig.suptitle("Final-test reliability: fixed bins, no calibrator fitted")
    fig.tight_layout()
    fig.savefig(figures / "final_reliability.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    numeric = summary["distributions"]["numeric"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(list(numeric), [row["mean_shift_in_train_sd"] or 0 for row in numeric.values()])
    ax.axvline(0, color="black", linewidth=1)
    ax.set(xlabel="(Test mean - training mean) / training sample SD", ylabel="Numeric predictor",
           title="Train/test mean differences: post-freeze reporting only")
    fig.tight_layout()
    fig.savefig(figures / "final_distribution_shift.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_report(summary):
    selected = summary["models"]["selected"]["metrics"]
    lines = ["# Frozen final evaluation - Step 11", "",
             "The [final protocol](./FINAL_EVALUATION_PROTOCOL.json) was saved before test evaluation. Four fresh complete pipelines were fitted on all 2,000 provided training records and frozen before loading the 500-record test table: the selected full-feature unweighted depth-6 Gini tree with minimum five rows per leaf (seed 42), hard-majority and prior-probability references, and the original unweighted C=1 logistic reference. The logistic reference is a declared comparison, not a new selection candidate. No settings, thresholds, features, weights, or calibration were changed from test observations.", "",
             "[The frozen manifest](./final_model_manifest.json) records complete parameters, transformed names, preprocessing state, class/probability mapping, package versions, source/code/development hashes, freeze time, artifact hashes, and reload verification. Numeric imputation/scaling and categorical imputation/encoding were learned from training only. Existing development models and memberships are preserved.", "",
             "## Final test metrics", "",
             "| Frozen model | Macro F1 (95% bootstrap interval) | Accuracy (95% bootstrap interval) | Balanced accuracy | Log loss |",
             "| --- | --- | --- | ---: | ---: |"]
    for name, record in summary["models"].items():
        m, ci = record["metrics"], record["bootstrap_95_percentile"]
        lines.append(f"| {name} | {m['macro_f1']:.4f} [{ci['macro_f1']['lower']:.4f}, {ci['macro_f1']['upper']:.4f}] | {m['accuracy']:.4f} [{ci['accuracy']['lower']:.4f}, {ci['accuracy']['upper']:.4f}] | {m['balanced_accuracy']:.4f} | {m['log_loss']:.4f} |")
    lines += ["", "Intervals use 2,000 ordinary row-bootstrap resamples of the fixed test predictions with seed 42; the same sampled row indices are used for every model. They are 95% percentile intervals conditional on these fitted pipelines and this synthetic sample. They omit training/model-selection uncertainty, do not establish real-plant performance, and are not a model-selection rule. Overlapping intervals alone are not a formal test of a paired difference.", "",
              "## Per-class performance", "",
              "| Model | Class | Precision | Recall | F1 | Support |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for name, record in summary["models"].items():
        for label, m in record["metrics"]["per_class"].items():
            lines.append(f"| {name} | {label} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['support']} |")
    matrix = np.asarray(selected["confusion_matrix"])
    lines += ["", f"The selected model calls {int(matrix[2, 1])} high-stress records moderate and {int(matrix[1, 2])} moderate records high; {int(matrix[2, 0])} high and {int(matrix[1, 0])} moderate records are called healthy. It flags {int(matrix[0, 1:].sum())} healthy records as stressed. These errors illustrate missed severity and false alarms; no agronomic cost policy is inferred. Undefined precision/F1 uses zero_division=0, and macro F1 includes all three classes.", "",
              "![Final confusion matrices](./figures/final_confusions.png)", "",
              "Rows are true labels and columns predictions in the fixed healthy/moderate/high order. Constant baselines expose class-imbalance effects; aggregate accuracy must be read with minority recall.", "",
              "## Probability reliability", "",
              "![Per-class reliability](./figures/final_reliability.png)", "",
              "Each panel uses one-vs-rest outcomes and ten predeclared equal-width bins on [0,1]. The final bin includes 1; empty bins are omitted. Counts annotate plotted points. Wilson 95% bars describe uncertainty in observed bin frequencies, conditional on bin membership; they are not simultaneous bands or intervals on the mean predicted probability. Small bins and rare healthy outcomes make estimates unstable. No calibrator was fitted on test labels.", "",
              "| Model | Class | One-vs-rest Brier score | Binned ECE | Nonempty bins below 20 records |", "| --- | --- | ---: | ---: | ---: |"]
    for name, record in summary["models"].items():
        for label, r in record["reliability"].items():
            small = sum(b["count"] > 0 and b["small_bin"] for b in r["bins"])
            lines.append(f"| {name} | {label} | {r['brier_score_one_vs_rest']:.4f} | {r['binned_ece']:.4f} | {small} |")
    lines += ["", "Brier scores and ECE are descriptive supporting diagnostics, not selection criteria. ECE depends on the chosen bins. Reliability departures must be read with their counts and uncertainty.", ""]
    for name, record in summary["models"].items():
        m = record["metrics"]
        lines.append(f"- {name}: {m['zero_probability_true_labels']} test rows have zero probability on their true class; log loss clips probabilities at float64 epsilon ({m['log_loss_clip_epsilon']:.3g}).")
    lines += ["", "The hard-majority log loss is dominated by its impossible-label predictions. The prior reference supplies more useful constant probabilities. Tree leaf probabilities can also be overconfident; classification scores do not imply calibrated risks.", "",
              "## Class balance and distribution diagnostics", "",
              "These observations were computed after freezing and predicting; they did not inform any model changes. Numeric summaries (missingness, mean, sample SD, range), categorical counts/proportions and unseen categories are saved in [the complete results](./final_evaluation.json).", "",
              "| Class | Training n / proportion | Test n / proportion |", "| --- | --- | --- |"]
    distributions = summary["distributions"]
    for label in CLASSES:
        a, b = distributions["class_balance"]["train"][label], distributions["class_balance"]["test"][label]
        lines.append(f"| {label} | {a['count']} / {a['proportion']:.2%} | {b['count']} / {b['proportion']:.2%} |")
    lines += ["", "![Numeric distribution shifts](./figures/final_distribution_shift.png)", "",
              "Mean differences are scaled by the training sample SD, not by an uncertainty standard error. They are descriptive and do not establish distribution equivalence or future representativeness. Matching means can conceal shape or conditional-label differences.", "",
              "| Context predictor | Total variation in category proportions | Unseen test categories |", "| --- | ---: | --- |"]
    for name, record in distributions["categorical"].items():
        lines.append(f"| {name} | {record['total_variation']:.4f} | {', '.join(record['unseen_test_categories']) or 'none'} |")
    lines += ["", "## One-time evaluation and reproduction", "",
              "[The start marker](./final_evaluation_started.json) binds the first test access to the frozen manifest. [The observation checkpoint](./final_evaluation_observations.json) binds fixed predictions and distribution summaries to that run. [Saved per-record predictions](./final_test_predictions.csv) are sufficient for metrics, calibration summaries, bootstrap intervals, and confusion matrices. [The CSV](./final_evaluation.csv) summarizes aggregate metrics. Later runs regenerate reports from this saved evidence without refitting, test loading, or new inference; an incomplete marked evaluation without a checkpoint refuses to restart silently.", "",
              "Run `python -m src.final_evaluation` from the documented environment. [The final notebook](../notebooks/03_final_evaluation.ipynb) replays saved evidence in a fresh kernel with data loading, fitting, network connections, and inference blocked. Frozen artifacts remain under [models/](../models/). Step 12 will add the local inference entry point; Step 13 will finish interpretation and reproducibility.", "",
              "This is an educational experiment on deterministic synthetic data. Held-out performance measures this synthetic task; no causal biological claims, real-plant diagnosis, or deployment validity follow. Reusing this test set to tune a revised model would invalidate its independence. Lecture Section 6.8.1 governs this boundary.", ""]
    (REPORTS / "FINAL_EVALUATION.md").write_text("\n".join(lines), encoding="utf-8")


def run_final_evaluation():
    if CHECKPOINT.exists():
        return report_saved_evidence()
    if START.exists() or PREDICTIONS.exists():
        raise RuntimeError("A final evaluation started without a complete checkpoint; investigate instead of reopening test.")
    manifest = freeze_models()
    collect_observations(manifest)
    return report_saved_evidence()


if __name__ == "__main__":
    result = run_final_evaluation()
    print(json.dumps({name: record["metrics"] for name, record in result["models"].items()}, indent=2))
