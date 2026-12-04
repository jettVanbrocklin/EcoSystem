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

## 5 Glossary

- **Baseline or reference model:** A simple, clearly specified model used to judge whether a more elaborate model adds value.
- **CSV and JSON:** CSV stores tabular rows and columns; JSON stores named fields, lists, and nested records. They hold the compact comparison table and detailed results, respectively.
- **Hard-majority classifier:** A model that always predicts the most common fitting class and gives it probability one.
- **Prior-probability classifier:** Here, a model that returns the fitting-set class proportions for every input. These are empirical frequencies, not a separately specified Bayesian prior distribution.
- **Logistic regression:** A model that converts weighted input scores into class probabilities; its class boundaries are linear in the transformed predictors.
- **Multinomial:** Modeling several mutually exclusive classes together, as in this three-class version of logistic regression.
- **L2 regularization:** Adding a penalty proportional to the sum of squared model weights, discouraging unnecessarily large weights.
- **C:** The logistic model's inverse regularization-strength setting. Smaller C means stronger regularization; C=1 is the fixed initial reference here.
- **Cross-entropy or log loss:** Average negative log probability assigned to the true class. Lower is better, with large penalties for confident mistakes.
- **L-BFGS:** Limited-memory Broyden–Fletcher–Goldfarb–Shanno, an iterative optimizer that approximates objective curvature using recent parameter and slope information.
- **Convergence and iteration:** An iteration is one optimizer update; convergence means a specified stopping condition has been met, not proof of predictive usefulness.
- **Decision tree, depth, and leaf:** A tree routes inputs through questions about features. Depth limits the number of splits along a route; a leaf is a final region that supplies a prediction.
- **Gini impurity:** A measure of class mixture, `1 - sum_k p_k^2`, where p_k is a class fraction in a node. A node containing one class has impurity zero.
- **Greedy fitting:** Choosing the best available split at the current stage without searching all possible complete trees.
- **Accuracy:** The fraction of all predictions that are correct.
- **Precision and recall:** For one class, precision is the fraction of its predictions that are correct; recall is the fraction of its true records that are found.
- **F1 and macro F1:** F1 is `2 * precision * recall / (precision + recall)` for one class. Macro F1 is the unweighted average of the three class F1 scores, with undefined scores set to zero here.
- **Confusion matrix:** A table counting true-class versus predicted-class combinations. This project uses true classes on rows and predictions on columns.
- **Numerical clipping:** Replacing extreme probabilities with small finite bounds for a calculation. It makes log loss finite for zero true-class probabilities; it does not fix the forecast.
- **Hyperparameter tuning:** Comparing settings chosen before fitting, such as C or tree depth, using development results.
- **Generalization gap:** The difference between fitting-set and held-out performance, used as a diagnostic of how well learned behavior transfers beyond fitting rows.
