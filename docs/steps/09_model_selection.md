# Step 9 Tune and select a model

[All step guides](./README.md)

## 1 Goal

Choose one model configuration through a small, declared search using development data only. The goal is a defensible choice with bounded computation, rather than an expanding search driven by a desired score.

## 2 How the goal was reached

The search protocol was saved before execution. It contained two dummy references, four logistic C values (`0.01`, `0.1`, `1`, `10`), and six tree structures formed from depths `2`, `4`, `6` and minimum leaf sizes `1`, `5`. Every learned configuration had unweighted and balanced-class-weight variants. This produced 22 candidates in total.

Five shared seed-42 stratified folds inside the 1,600 development-training records supplied the selection score. Cross-validation was adopted upfront because one validation split with only 48 healthy records could not establish stable superiority. In each fold, a fresh complete pipeline learned preprocessing and the classifier from that fold's fitting records only.

Each candidate also received a fit on all 1,600 development-training records and a check on the fixed 400-row validation split. The total was 22 × (5 fold fits + 1 development fit) = 132 fits. The fixed validation results explained the choice but did not revise the grid or replace the CV selection criterion.

Selection applied the predeclared rule to **mean CV macro F1**: identify the global best, retain candidates within 0.005, then prefer the declared simpler structure before log loss and recorded order. For trees, lower depth and then larger minimum leaf size are simpler. The two eligible configurations were the unweighted depth-6 trees; the five-row minimum leaf won that comparison.

The selected tree had mean CV macro F1 0.6060, fold SD 0.0132, and fixed-validation macro F1 0.6369. Validation accuracy was 0.6625, while log loss was poor at 2.0644. Balanced weighting helped some candidates but did not win overall. No custom threshold, calibration search, or grid expansion was added.

## 3 Why this step is needed in the pipeline

Fixed initial settings do not necessarily represent either model family's useful behavior. A bounded search explores regularization and tree complexity while keeping the comparison transparent and affordable.

Cross-validation checks candidates on multiple fitting/check partitions, but it remains development evidence. The declared metric and simplicity tolerance reduce opportunistic choices, while the reserved test set remains available for Step 11 after the settings are frozen. Supporting probability metrics expose tradeoffs without silently changing the primary objective.

## 4 Repository resources

| Resource | What to look for |
| --- | --- |
| [Selection protocol](../../reports/SELECTION_PROTOCOL.json) | Grid, count, folds, weighting, simplicity ordering, and test-access rules. |
| [Selection implementation](../../src/select_model.py) | Candidate construction, fresh fold fitting, selection, and saved development artifact. |
| [Selection report](../../reports/MODEL_SELECTION.md) | Chosen configuration, rationale, per-class behavior, and log-loss limitations. |
| [Search CSV](../../reports/model_selection.csv) and [full JSON](../../reports/model_selection.json) | All candidates, fold metrics/memberships, settings, warnings, and hashes. |
| [Selection notebook](../../notebooks/02c_model_selection.ipynb) and [tests](../../tests/test_selection.py) | Executed search and checks of boundedness and tie-rule behavior. |
| [Selected development pipeline](../../models/selected_development_pipeline.joblib) | Local model fitted on 1,600 rows; distinct from the later all-training final model. |

## 5 Glossary

- **Hyperparameter:** A setting fixed before a fit, such as logistic C, tree depth, or minimum leaf size. Learned weights and split thresholds are fitted parameters instead.
- **Candidate or configuration:** One specific combination of model family and hyperparameter settings being compared.
- **Search grid:** The declared set of setting combinations to evaluate, rather than an open-ended sequence of experiments.
- **CSV and JSON:** Formats for a tabular text summary and structured named/nested records, respectively; the detailed JSON preserves fold-level results as well as aggregate scores.
- **C and L2 regularization:** C controls the inverse strength of the logistic penalty on squared weights. Smaller C means stronger regularization.
- **Tree depth and minimum leaf size:** Limits on the number of successive splits and the minimum fitting records allowed in each final region of the tree.
- **Class weighting:** Changing how much different classes contribute to fitting. Balanced weighting uses weights inversely related to each class's frequency in that fit's data.
- **Stratified cross-validation or CV:** Repeated fitting/checking on folds whose class proportions approximately match the development data. Five-fold CV holds out a different fifth each time.
- **Fold:** One pairing of fitting rows with rows held out for checking during cross-validation.
- **Macro F1:** The unweighted mean of per-class F1 scores. Each F1 is the harmonic mean of precision and recall: correct predictions among a class's predictions and among its true records, respectively.
- **Mean and fold SD:** The mean averages the five fold scores; the standard deviation describes their spread. Because fold fits overlap, this SD is not a confidence interval.
- **Tolerance and simplicity rule:** A predeclared allowance of 0.005 below the best mean CV macro F1, followed by the fixed preference for simpler eligible configurations.
- **Log loss:** Average negative log probability of the true class. It assesses probability forecasts rather than only the winning label; lower is better.
- **Development validation versus test:** Validation helps inspect development choices. The separate test set remains reserved until settings are frozen.
- **Argmax:** Selecting the class with the largest predicted probability, using the estimator's existing tie behavior.
- **Calibration:** Agreement between predicted probabilities and observed frequencies. A calibration method would adjust probability forecasts; none was added here.
- **Bounded computation:** A fixed limit on candidates and fits. Here the declared search requires 132 fits and is not expanded after scores are seen.
- **Provenance:** Recorded data, split, software, setting, and artifact information that ties results to a particular experiment.
