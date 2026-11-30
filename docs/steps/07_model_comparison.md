# Step 7 Compare fixed baseline models

[All step guides](./README.md)

## 1 Goal

Establish whether a learned classifier improves on simple references, and compare a linear probability model with a nonlinear model before hyperparameter tuning. This step is an initial comparison, not final model selection.

## 2 How the goal was reached

Four fixed candidates each received a fresh complete preprocessing/classifier pipeline. They fitted the same 1,600 development-training rows and were evaluated on the same 400 validation rows:

| Candidate | Method | Validation accuracy | Validation macro F1 |
| --- | --- | ---: | ---: |
| Hard majority | Always predict the most frequent fitting label. | 0.4650 | 0.2116 |
| Prior probabilities | Return the fitting class proportions; the most likely class is still the majority label. | 0.4650 | 0.2116 |
| Logistic regression | L2 multinomial cross-entropy, C=1, fitted by L-BFGS. | 0.6000 | 0.5327 |
| Shallow tree | Greedy Gini splits, depth 4, minimum five rows per leaf. | 0.6350 | 0.4496 |

The prior reference is useful because probability quality differs from classification accuracy. The hard-majority model assigns zero probability to every nonmajority class; log loss penalizes those errors heavily after numerical clipping. The prior model makes the same class predictions but distributes probability over all observed classes.

Logistic regression converged in 42 iterations without fitting warnings. The tree used a different fitting objective: it greedily reduced Gini impurity rather than optimizing logistic cross-entropy. The comparison saved training/validation metrics, per-class precision/recall/F1, labeled confusion matrices, settings, warnings, fit diagnostics, artifacts, and validation predictions.

The tree's higher accuracy concealed zero healthy-class recall. Logistic regression recovered some healthy records and therefore led macro F1. No search was added or final configuration declared in this step.

## 3 Why this step is needed in the pipeline

A model is useful only relative to a meaningful reference. A majority classifier shows how much accuracy can be obtained without using any predictor. The probability-prior reference adds a simple benchmark for probability forecasts.

Comparing linear and nonlinear models also reveals whether different decision structures are promising. The disagreement between accuracy and macro F1 demonstrates why the metric chosen in Step 1 matters. These initial results motivate the bounded tuning in Step 9 while preserving the distinction between exploration, selection, and final testing.

## 4 Repository resources

| Resource | What to look for |
| --- | --- |
| [Comparison implementation](../../src/compare_models.py) | Fixed model settings, common fitting/evaluation, artifacts, and plots. |
| [Comparison report](../../reports/MODEL_COMPARISON.md) | Model classes/objectives, per-class behavior, probability quality, and generalization gaps. |
| [Comparison CSV](../../reports/model_comparison.csv) and [full JSON](../../reports/model_comparison.json) | Aggregate scores and complete metrics/settings/provenance. |
| [Comparison notebook](../../notebooks/02_model_comparison.ipynb) | Embedded plots and interpreted results. |
| [Metric implementation](../../src/evaluate.py) and [metric tests](../../tests/test_evaluate.py) | Explicit class ordering, zero-division conventions, and log-loss alignment. |

[Assignment 3](../../Assigments/assignment_3_3.py), Q1 and Q10–Q12, supplies the generalization and classification background.
