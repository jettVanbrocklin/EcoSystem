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

## 5 Glossary

- **Feature importance:** A measure of how much a fitted model uses or benefits from a predictor according to a specified method. It is not a universal property of that measurement.
- **CSV and JSON:** Text formats for a table of rows/columns and for structured named/nested records, respectively; they store the importance table and detailed reproduction evidence.
- **Permutation importance:** Randomly rearranging one input column across evaluation rows and measuring the decrease in a chosen score while keeping the model fixed. A larger decrease suggests greater predictive reliance under that shuffle experiment.
- **Raw-column permutation:** Shuffling an original field, such as plant type, rather than independently shuffling its encoded indicator columns.
- **Macro F1:** The unweighted average of class F1 scores. Class F1 is the harmonic mean of precision and recall, measuring correctness among a class's predictions and recovery among its true records.
- **Gini impurity and Gini importance:** Impurity is `1 - sum_k p_k^2`, measuring class mixture in a tree node. Gini importance allocates the fitted tree's weighted training-impurity reductions to the features used in its splits.
- **Aggregation:** Combining contributions from multiple encoded columns back into the original field's contribution, such as summing plant-type indicators.
- **Permutation variability or shuffle SD:** The spread of score decreases across different random rearrangements. It is not a confidence interval for population importance.
- **Cardinality bias:** A tendency for an importance method to favor fields with many distinct values or candidate split points, even when that does not reflect stronger held-out usefulness.
- **Correlated or redundant predictors:** Inputs that vary together or carry overlapping predictive information. They can share importance or substitute for one another.
- **Logistic coefficient and instability:** A fitted weight affecting a class score; instability means individual weights can change substantially across fitting samples even when predictions remain similar.
- **Predictive association versus causation:** A predictor helps describe or predict an outcome; that does not show that intervening on the predictor would cause the outcome to change.
- **External prospective evaluation:** Testing on independently collected observations, with the model fixed before the future evaluation outcomes become available.
- **Calibration:** Agreement between predicted probabilities and observed class frequencies. Poor calibration limits their interpretation as numerical risk estimates.
- **Reproducibility and fresh kernel:** Reproduction repeats the documented computation; a fresh notebook kernel starts without remembered variables from previous execution.
- **Frozen evidence replay:** Recalculating reports from preserved predictions and summaries without fitting the model or making another test inference pass.
- **Refit:** Training a new instance of the same configured model. The reproduction refit uses training rows only to check agreement, not to choose new settings.
- **Checksum and newline conversion:** A checksum fingerprints file bytes. Changing line endings can change that fingerprint even when the displayed words or parsed data look the same.
- **Git checkpoint and attributes:** A checkpoint is a saved file-version commit; attributes control file handling, including preservation of checksummed bytes across platforms.
- **Generative model:** A model of how features and class labels could be jointly distributed, from which classification can be derived; this optional family was deferred.
- **PCA:** Principal component analysis, a transformation that builds new directions summarizing input variation. High retained variation does not itself guarantee useful classification information.
- **Neural network:** A model composed of learned weighted transformations and usually nonlinear functions. This optional comparison was deferred rather than added after final testing.
