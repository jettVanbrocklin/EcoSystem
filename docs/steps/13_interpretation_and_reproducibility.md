# Step 13 Interpret and reproduce the finished project

[All step guides](./README.md)

## 1 Goal

Explain what the chosen model uses, state the limits of its conclusions, make the completed workflow understandable, and verify that its results can be reproduced without compromising the frozen test evaluation.

## 2 How the goal was reached

Interpretation used two complementary measures. Ten seed-42 raw-column permutation shuffles measured macro-F1 decreases on the original 400-row validation partition using the development model, which had fitted the disjoint 1,600 rows. Separately, the analysis aggregated the final tree's training-derived Gini importance from encoded columns back to the eleven original predictors.

The largest development permutation decreases belonged to ethylene (0.1072), oxygen (0.0957), and soil humidity (0.0888). The final tree assigned its largest Gini fractions to leaf color and soil humidity. These are different fitted models and different importance definitions, so different rankings are not a contradiction. The report explains permutation variability, cardinality bias, correlated/redundant predictors, and logistic coefficient instability. Importance represents predictive association, not biological causation.

The limitations cover synthetic deterministic labels, excluded score leakage, small minority/subgroup samples, uncertain sensor units/calibration, missing plant problems, lack of persistent plant/time IDs, and poor probability quality. Independent field labels and external prospective evaluation would be needed for real-plant claims.

The README template was replaced with the actual dataset, features, design, results, commands, notebook order, and limitations. Optional optimizer, generative, PCA, and neural-network extensions were explicitly deferred.

Reproduction used disposable local copies because rerunning development in place would change dependencies referenced by the final manifest. All six notebooks ran from top to bottom in fresh offline kernels. One copy regenerated development exploration, preprocessing, comparison, mathematics, selection, and robustness; another replayed saved final evidence without fitting or new inference. A separate clean process rebuilt the selected tree on all 2,000 training rows and matched preprocessing, tree structure, and training probabilities exactly, without reopening test.

All 47 tests and dependency checks passed. Git attributes preserved checksummed file bytes against newline conversion, and the reviewed core project was saved in local checkpoint `8a5a353`. Raw/processed data, fitted models, figures, caches, and environments remained ignored.

## 3 Why this step is needed in the pipeline

Metrics alone do not explain a model or show that its conclusions are justified. Interpretation connects predictions to the measured fields while identifying what those associations cannot establish.

Reproduction tests whether results depend on hidden kernel state, accidental file changes, or uncontrolled fitting. Preserving frozen evidence during that check avoids turning reproducibility into another test-based development round. Documentation and a checkpoint make the completed experiment inspectable and maintainable rather than leaving it as a collection of unexplained outputs.

## 4 Repository resources

| Resource | What to look for |
| --- | --- |
| [Interpretation implementation](../../src/interpret_model.py), [report](../../reports/INTERPRETATION.md), and [importance CSV](../../reports/feature_importance.csv) | Methods, feature rankings, correlation discussion, and full limitations. |
| [Interpretation summary](../../reports/interpretation.json) and [test](../../tests/test_interpretation.py) | Shuffle values/provenance and raw-field aggregation verification. |
| [Reproduction implementation](../../src/reproduce_project.py) and [guide](../../reports/REPRODUCIBILITY.md) | Disposable copies, notebook order, fresh kernels, final replay, and refit checks. |
| [Reproduction evidence](../../reports/reproducibility.json) | Executed notebook hashes/audits, exact-match results, and protected original hashes. |
| [README](../../README.md), [local setup](../../LOCAL_SETUP.md), and [project report](../../reports/PROJECT_REPORT.md) | Completed overview, commands, and full stage history. |
| [Git attributes](../../.gitattributes) and [ignore rules](../../.gitignore) | Byte preservation and exclusions for local/generated resources. |

Lecture Appendix C.6–C.8 in [the course notes](../../documents/COE379L_lecture_notes%20%281%29.pdf) provides the reproducibility and interpreted-output background.
