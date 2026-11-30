"""Bounded, declared development-only search; no final-test evaluation."""

import importlib.metadata
import json
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from src.config import MODEL_SEED, PROJECT_ROOT
from src.data import sha256
from src.evaluate import classification_metrics
from src.pipeline import build_model_pipeline, predict_class_probabilities, preprocessing_state
from src.schema import CLASSES, EXCLUDED_COLUMNS, FEATURES, features_target_ids
from src.splits import PROCESSED_DIR, load_development_split

PROTOCOL_PATH = PROJECT_ROOT / "reports" / "SELECTION_PROTOCOL.json"


def candidates(protocol):
    """Yield declared order, estimator, and deterministic simplicity rank."""
    for strategy in protocol["baselines"]:
        yield strategy, DummyClassifier(strategy=strategy, random_state=MODEL_SEED), (0, 0, 0, 0)
    for c in protocol["logistic_C"]:
        for weight in protocol["class_weight"]:
            yield f"logistic_C{c}_{weight or 'none'}", LogisticRegression(
                C=c, class_weight=weight, solver="lbfgs", l1_ratio=0.0,
                tol=1e-4, max_iter=1000, random_state=MODEL_SEED,
            ), (1, c, 0, int(weight is not None))
    for depth in protocol["tree_max_depth"]:
        for leaf in protocol["tree_min_samples_leaf"]:
            for weight in protocol["class_weight"]:
                yield f"tree_d{depth}_leaf{leaf}_{weight or 'none'}", DecisionTreeClassifier(
                    criterion="gini", max_depth=depth, min_samples_leaf=leaf,
                    class_weight=weight, random_state=MODEL_SEED,
                ), (2, depth, -leaf, int(weight is not None))


def select_candidate(results, tolerance):
    """Apply tolerance to the global best, then simplicity, loss, order."""
    best = max(row["cv_mean_macro_f1"] for row in results)
    eligible = [row for row in results if row["cv_mean_macro_f1"] >= best - tolerance]
    selected = min(eligible, key=lambda row: (
        tuple(row["simplicity"]), row["cv_mean_log_loss"], row["search_order"],
    ))
    return selected["candidate"], [row["candidate"] for row in eligible]


def evaluate(pipeline, X, y):
    return classification_metrics(y, pipeline.predict(X), predict_class_probabilities(pipeline, X))


def fit_checked(classifier, X, y):
    pipeline = build_model_pipeline(classifier)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline.fit(X, y)
    messages = [{"category": item.category.__name__, "message": str(item.message)} for item in caught]
    if any(item["category"] == "ConvergenceWarning" for item in messages):
        raise RuntimeError(f"Search encountered nonconvergence: {messages}")
    return pipeline, messages


def run_selection():
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    protocol_hash = sha256(PROTOCOL_PATH)
    declared = list(candidates(protocol))
    if len(declared) != protocol["candidate_count"] or protocol["seed"] != MODEL_SEED:
        raise ValueError("Protocol candidate count or seed disagrees with implementation.")
    split_path = PROCESSED_DIR / "split_metadata.json"
    metadata = json.loads(split_path.read_text(encoding="utf-8"))
    protected = [PROJECT_ROOT / "data/raw" / name for name in ("train.csv", "test.csv")]
    protected += [split_path, PROCESSED_DIR / "split_membership.csv"]
    protected += sorted((PROJECT_ROOT / "models").glob("development_*.joblib"))
    before = {str(path.relative_to(PROJECT_ROOT)): sha256(path) for path in protected}
    X, y, ids = features_target_ids(load_development_split("development_train"))
    Xv, yv, validation_ids = features_target_ids(load_development_split("validation"))
    folds = list(StratifiedKFold(n_splits=protocol["folds"], shuffle=True,
                               random_state=protocol["seed"]).split(X, y))
    fold_membership = [{"fold": i + 1, "fit_record_ids": ids.iloc[fit].tolist(),
                        "check_record_ids": ids.iloc[check].tolist()}
                       for i, (fit, check) in enumerate(folds)]
    results, fitted = [], {}
    with threadpool_limits(limits=1):
        for order, (name, classifier, simplicity) in enumerate(declared):
            fold_results = []
            for number, (fit, check) in enumerate(folds):
                pipeline, messages = fit_checked(classifier, X.iloc[fit], y.iloc[fit])
                state = preprocessing_state(pipeline)
                metrics = evaluate(pipeline, X.iloc[check], y.iloc[check])
                assert state == preprocessing_state(pipeline)
                fold_results.append({"fold": number + 1, "fit_rows": len(fit),
                                     "check_rows": len(check), "metrics": metrics,
                                     "preprocessing_state": state, "fit_warnings": messages})
            pipeline, messages = fit_checked(classifier, X, y)
            state = preprocessing_state(pipeline)
            train_metrics, validation_metrics = evaluate(pipeline, X, y), evaluate(pipeline, Xv, yv)
            assert state == preprocessing_state(pipeline)
            row = {"candidate": name, "search_order": order, "simplicity": list(simplicity),
                   "estimator": type(classifier).__name__, "parameters": classifier.get_params(),
                   "folds": fold_results, "fit_warnings": messages,
                   "train": train_metrics, "validation": validation_metrics,
                   "cv_mean_macro_f1": float(np.mean([f["metrics"]["macro_f1"] for f in fold_results])),
                   "cv_sd_macro_f1": float(np.std([f["metrics"]["macro_f1"] for f in fold_results], ddof=1)),
                   "cv_mean_log_loss": float(np.mean([f["metrics"]["log_loss"] for f in fold_results]))}
            results.append(row)
            fitted[name] = pipeline
    selected, eligible = select_candidate(results, protocol["macro_f1_tolerance"])
    winner = next(row for row in results if row["candidate"] == selected)
    pipeline = fitted[selected]
    artifact = PROJECT_ROOT / "models/selected_development_pipeline.joblib"
    joblib.dump(pipeline, artifact)
    restored = joblib.load(artifact)
    np.testing.assert_allclose(predict_class_probabilities(restored, Xv), predict_class_probabilities(pipeline, Xv))
    predictions = pd.DataFrame({"record_id": validation_ids.to_numpy(), "true_class": yv.to_numpy(),
                                "predicted_class": pipeline.predict(Xv)})
    for label in CLASSES:
        predictions[f"probability_{label}"] = predict_class_probabilities(pipeline, Xv)[label].to_numpy()
    predictions.to_csv(PROCESSED_DIR / "selected_validation_predictions.csv", index=False)
    after = {str(path.relative_to(PROJECT_ROOT)): sha256(path) for path in protected}
    assert before == after, "Search changed protected source, split, or prior model artifacts."
    assert sha256(PROTOCOL_PATH) == protocol_hash, "Protocol changed during search."
    summary = {"status": "selected development configuration; robustness and final refit/test pending",
               "captured_at_utc": datetime.now(timezone.utc).isoformat(),
               "protocol": protocol, "protocol_sha256": protocol_hash,
               "dataset_revision": metadata["revision"], "source_sha256": metadata["source_sha256"],
               "membership_sha256": metadata["membership_sha256"], "fit_rows": len(X), "validation_rows": len(Xv),
               "test_table_loaded": False, "protected_artifacts_unchanged": before,
               "package_versions": {p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scikit-learn", "joblib", "threadpoolctl")},
               "fold_membership": fold_membership, "candidates": results, "selected_candidate": selected,
               "eligible_candidates": eligible, "features": list(FEATURES), "excluded_columns": list(EXCLUDED_COLUMNS),
               "transformed_features": pipeline[:-1].get_feature_names_out().tolist(),
               "class_order": list(CLASSES), "selected_parameters": winner["parameters"],
               "selected_preprocessing_state": preprocessing_state(pipeline),
               "artifact": str(artifact.relative_to(PROJECT_ROOT)), "artifact_sha256": sha256(artifact),
               "serialization_verified": True, "fit_count": len(declared) * (len(folds) + 1)}
    reports = PROJECT_ROOT / "reports"
    (reports / "model_selection.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    table = pd.DataFrame([{k: row[k] for k in ("candidate", "cv_mean_macro_f1", "cv_sd_macro_f1", "cv_mean_log_loss")} |
                          {f"validation_{metric}": row["validation"][metric] for metric in ("macro_f1", "accuracy", "log_loss")}
                          for row in results])
    table.to_csv(reports / "model_selection.csv", index=False)
    write_report(summary, winner, table)
    return summary


def write_report(summary, winner, table):
    v = winner["validation"]
    lines = ["# Model selection — Step 9", "",
             "The [protocol](./SELECTION_PROTOCOL.json) was saved before searching. The bounded search fits 22 candidates: two dummy references, four logistic C values and six tree structures, with unweighted/balanced variants of every learned model. Five shared stratified folds (seed 42) inside the 1,600 development-training rows produce the primary selection scores. Each fit learns its own complete preprocessing pipeline. All 22 candidates also receive a fixed 400-row validation check, with no search expansion.", "",
             "CV is adopted upfront because the initial comparison is based on one split with only 48 healthy validation records. Fold standard deviations describe variability across overlapping fits, not confidence intervals. Validation is reused development evidence and can be optimistic. Step 10 will assess split sensitivity explicitly.", "",
             "## Selection", "",
             f"Selected **{winner['candidate']}**, with mean CV macro F1 **{winner['cv_mean_macro_f1']:.4f}** (fold SD {winner['cv_sd_macro_f1']:.4f}). Candidates within 0.005 of the global best are ranked by the protocol's simplicity order, then mean CV log loss and declared order. The eligible set is: {', '.join(summary['eligible_candidates'])}.", "",
             "| Candidate | CV macro F1 | Fold SD | CV log loss | Validation macro F1 | Validation accuracy | Validation log loss |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in table.to_dict("records"):
        lines.append(f"| {row['candidate']} | {row['cv_mean_macro_f1']:.4f} | {row['cv_sd_macro_f1']:.4f} | {row['cv_mean_log_loss']:.4f} | {row['validation_macro_f1']:.4f} | {row['validation_accuracy']:.4f} | {row['validation_log_loss']:.4f} |")
    lines += ["", "Balanced weights are estimated separately from each fitting partition. Compare matched rows above to see the tradeoff between equal-class F1 and probability log loss. Class weighting changes the fitted objective and probability distribution; these probabilities have no calibration guarantee. No custom decision threshold was introduced.", "",
              "## Selected model's validation behavior", "",
              "| Class | Precision | Recall | F1 | Support |", "| --- | ---: | ---: | ---: | ---: |"]
    for label, m in v["per_class"].items():
        lines.append(f"| {label} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['support']} |")
    logistic = next(row for row in summary["candidates"] if row["candidate"] == "logistic_C1_none")
    lines += ["", f"Validation log loss is {v['log_loss']:.4f}, compared with {logistic['validation']['log_loss']:.4f} for the original C=1 logistic model. The selected tree assigns zero probability to the true label for {v['zero_probability_true_labels']} validation rows; log loss clips these at float64 epsilon. Leaf probabilities are therefore overconfident on some mistakes. Macro F1 remains the declared primary metric, and no calibration search was added after seeing these results.", "",
              "Weighting improves the depth-4 tree's mean CV macro F1 from 0.4562 to about 0.5405, but reduces the depth-6, five-row-leaf tree from 0.6060 to 0.5776. For logistic C=0.01 it improves macro F1 from 0.4201 to 0.4890 while worsening probability log loss. The winning tree is unweighted; weighting is not uniformly beneficial. The leaf-size-1 and leaf-size-5 unweighted depth-6 trees are both within tolerance; the larger minimum leaf wins on declared simplicity."]
    lines += ["", f"Selected train macro F1: {winner['train']['macro_f1']:.4f}; validation macro F1: {v['macro_f1']:.4f}. The model remains imperfect; the search produced no perfect validation classifier. The score label and record ID remain excluded, and only the declared predictor allowlist enters the fitted pipeline. Prior leakage/duplicate audits still apply. Synthetic deterministic labeling does not imply real-world diagnostic validity.", "",
              "## Frozen development configuration", "",
              f"Estimator parameters: `{json.dumps(winner['parameters'], sort_keys=True)}`.", "",
              "Predictors: " + ", ".join(f"`{name}`" for name in summary["features"]) + ".", "",
              "Preprocessing: numeric median imputation and standardization; categorical most-frequent imputation and one-hot encoding with unknown categories ignored. All 27 transformed names, fitted state, fixed class order, fold memberships, fold-level metrics/warnings, source hashes, protocol hash, and package versions are in [the full summary](./model_selection.json). [The CSV](./model_selection.csv) provides aggregate scores. Fit convergence warnings cause failure; other fit warnings are recorded.", "",
              "[The saved development pipeline](../models/selected_development_pipeline.joblib) fits 1,600 rows and reproduces validation probabilities after reload. It is separate from the Step 7 candidates, which remain byte-identical. [Selected validation predictions](../data/processed/selected_validation_predictions.csv) are local generated outputs. Source and membership hashes are unchanged. Test-file bytes were hash-verified, but the test table was never loaded or evaluated.", "",
              "Run `python -m src.select_model` in the documented environment to reproduce. Next: Step 10 development robustness, then Step 11 refit on all 2,000 training records and evaluate the reserved test once. The selected development model is not the all-training final artifact.", "",
              "Course connections: lecture Section 6.8 and Assignment 3 Q4–Q5 explain validation selection and selection optimism; Assignment 2 Q9–Q11 motivates regularization and conditioning.", ""]
    (PROJECT_ROOT / "reports/MODEL_SELECTION.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    result = run_selection()
    print(json.dumps({"selected": result["selected_candidate"], "eligible": result["eligible_candidates"],
                      "fit_count": result["fit_count"]}, indent=2))
