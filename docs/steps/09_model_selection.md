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
