"""Reporting diagnostics computed from fixed predictions; no fitting or tuning."""

import numpy as np

from src.schema import CATEGORICAL_FEATURES, CLASSES, NUMERIC_FEATURES, TARGET


def bootstrap_intervals(truth, predictions_by_model, resamples=2000, seed=42):
    """Paired ordinary row bootstrap, always retaining the full class list."""
    truth = np.asarray(truth)
    if truth.ndim != 1 or not len(truth) or not np.isin(truth, CLASSES).all():
        raise ValueError("Bootstrap needs nonempty expected class labels.")
    if resamples < 2:
        raise ValueError("At least two bootstrap resamples are required.")
    codes = np.asarray([CLASSES.index(label) for label in truth])
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(truth), size=(resamples, len(truth)))
    output = {}
    for name, predicted in predictions_by_model.items():
        predicted = np.asarray(predicted)
        if predicted.shape != truth.shape or not np.isin(predicted, CLASSES).all():
            raise ValueError("Bootstrap predictions must match truth and expected classes.")
        encoded = np.asarray([CLASSES.index(label) for label in predicted])
        pairs = codes * len(CLASSES) + encoded
        matrices = np.asarray([np.bincount(pairs[indices], minlength=9).reshape(3, 3) for indices in sampled])
        tp = np.diagonal(matrices, axis1=1, axis2=2)
        denominator = matrices.sum(axis=1) + matrices.sum(axis=2)
        f1 = np.divide(2.0 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator != 0).mean(axis=1)
        accuracy = tp.sum(axis=1) / len(truth)
        output[name] = {metric: {"lower": float(np.percentile(values, 2.5)),
                                "upper": float(np.percentile(values, 97.5))}
                        for metric, values in (("accuracy", accuracy), ("macro_f1", f1))}
    return output


def reliability_diagnostics(truth, probabilities, bins=10, small_bin_below=20):
    """One-vs-rest reliability with explicit endpoint handling and Wilson bars."""
    truth, probabilities = np.asarray(truth), np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(truth), 3) or not len(truth) or bins < 1:
        raise ValueError("Reliability needs nonempty aligned probabilities and positive bins.")
    if not np.isin(truth, CLASSES).all() or not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any() or not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError("Invalid reliability labels or probabilities.")
    output, z = {}, 1.959963984540054
    edges = np.linspace(0, 1, bins + 1)
    for column, label in enumerate(CLASSES):
        p, observed = probabilities[:, column], (truth == label).astype(float)
        membership = np.minimum(np.searchsorted(edges, p, side="right") - 1, bins - 1)
        records, ece = [], 0.0
        for index in range(bins):
            mask = membership == index
            count = int(mask.sum())
            record = {"bin": index, "lower_edge": float(edges[index]), "upper_edge": float(edges[index + 1]),
                      "count": count, "small_bin": count < small_bin_below,
                      "mean_probability": None, "observed_frequency": None, "wilson_lower": None, "wilson_upper": None}
            if count:
                mean, frequency = float(p[mask].mean()), float(observed[mask].mean())
                center = (frequency + z * z / (2 * count)) / (1 + z * z / count)
                half = z * np.sqrt(frequency * (1 - frequency) / count + z * z / (4 * count * count)) / (1 + z * z / count)
                record.update(mean_probability=mean, observed_frequency=frequency,
                              wilson_lower=0.0 if frequency == 0 else float(max(0, center - half)),
                              wilson_upper=1.0 if frequency == 1 else float(min(1, center + half)))
                ece += count / len(truth) * abs(mean - frequency)
            records.append(record)
        output[label] = {"support": int(observed.sum()), "brier_score_one_vs_rest": float(np.mean((p - observed) ** 2)),
                         "binned_ece": float(ece), "bins": records}
    return output


def distribution_diagnostics(train, test):
    """Describe train/test differences only after the final model is frozen."""
    def balance(frame):
        return {label: {"count": int((frame[TARGET] == label).sum()),
                        "proportion": float((frame[TARGET] == label).mean())} for label in CLASSES}

    def numeric(values):
        finite = values.dropna()
        return {"missing": int(values.isna().sum()), "missing_rate": float(values.isna().mean()),
                "mean": float(finite.mean()) if len(finite) else None,
                "sample_sd": float(finite.std(ddof=1)) if len(finite) > 1 else None,
                "min": float(finite.min()) if len(finite) else None,
                "max": float(finite.max()) if len(finite) else None}

    result = {"train_rows": len(train), "test_rows": len(test),
              "class_balance": {"train": balance(train), "test": balance(test)}, "numeric": {}, "categorical": {}}
    for name in NUMERIC_FEATURES:
        a, b = numeric(train[name]), numeric(test[name])
        sd = a["sample_sd"]
        shift = (b["mean"] - a["mean"]) / sd if sd and sd > 0 and b["mean"] is not None else None
        result["numeric"][name] = {"train": a, "test": b, "mean_shift_in_train_sd": shift}
    for name in CATEGORICAL_FEATURES:
        a, b = train[name].fillna("<missing>"), test[name].fillna("<missing>")
        labels = sorted(set(a) | set(b))
        counts = [{"category": str(label), "train_count": int((a == label).sum()), "test_count": int((b == label).sum()),
                   "train_proportion": float((a == label).mean()), "test_proportion": float((b == label).mean())} for label in labels]
        result["categorical"][name] = {"categories": counts,
                                      "unseen_test_categories": sorted(set(b) - set(a)),
                                      "total_variation": float(sum(abs(row["test_proportion"] - row["train_proportion"]) for row in counts) / 2)}
    return result
