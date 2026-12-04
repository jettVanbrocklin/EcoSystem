# Step 11 Freeze and evaluate the final models

[All step guides](./README.md)

## 1 Goal

Measure the frozen model's performance on the provided test set after development decisions are complete. The goal is a final held-out assessment, with class-level results, probability diagnostics, and uncertainty, without using those observations to revise the model.

## 2 How the goal was reached

A protocol declared the selected tree and three references before test evaluation: hard majority, prior probabilities, and the original C=1 logistic model. All four received fresh complete pipelines fitted on all 2,000 training records. The tree retained depth 6, minimum five rows per leaf, no class weighting, and model seed 42.

Before loading the test table, a manifest froze artifact hashes, parameters, preprocessing state, feature names, class/probability mapping, software versions, and source/development provenance. Reload checks verified serialization. A start marker then recorded the final observation boundary.

The stage loaded the 500-row test table once and predicted using the frozen pipelines. Saved per-record predictions and a hash-bound observation checkpoint allow later reporting without another fit, test-table load, or inference pass.

| Model | Test macro F1 | Accuracy | Log loss |
| --- | ---: | ---: | ---: |
| Selected tree | 0.5853 | 0.6180 | 1.7668 |
| Hard majority | 0.2138 | 0.4720 | 19.0310 |
| Prior probabilities | 0.2138 | 0.4720 | 0.9573 |
| Logistic reference | 0.4634 | 0.5600 | 0.8223 |

The selected model's balanced accuracy was 0.5845. A seed-42 ordinary row bootstrap used 2,000 resamples of fixed predictions, sharing sampled indices across models. Its 95% percentile intervals were 0.5333–0.6342 for macro F1 and 0.5760–0.6600 for accuracy. These intervals condition on the fitted models and synthetic test sample; they omit fitting and selection uncertainty.

Per-class reliability plots used ten fixed bins, counts, and Wilson uncertainty bars. The tree assigned zero true-label probability on fourteen records; its high-stress bin with mean prediction about 0.983 contained only 77.5% high-stress cases. No calibrator was fitted. Test class balance and feature-distribution summaries were reported after freezing, without retuning.

## 3 Why this step is needed in the pipeline

Development scores guide choices and can be optimistic because those choices respond to development evidence. A reserved test set supplies a final check after selection.

The class/probability diagnostics show a substantive tradeoff: the tree wins the declared class metric but gives poorer log loss than logistic and prior probabilities. Reporting this honestly is part of evaluation. Saving predictions preserves the one-time decision boundary while allowing reproducible tables, plots, and bootstrap calculations.

## 4 Repository resources

| Resource | What to look for |
| --- | --- |
| [Final protocol](../../reports/FINAL_EVALUATION_PROTOCOL.json) | Frozen comparison, bootstrap, reliability, and one-time-access design. |
| [Final-stage implementation](../../src/final_evaluation.py) and [diagnostics](../../src/final_diagnostics.py) | Training/freeze, observation, cached reporting, calibration, bootstrap, and distribution methods. |
| [Final report](../../reports/FINAL_EVALUATION.md) and [full results](../../reports/final_evaluation.json) | Per-class metrics, intervals, figures, interpretations, and limitations. |
| [Manifest](../../reports/final_model_manifest.json) | Exact artifact identities and settings frozen before test access. |
| [Start marker](../../reports/final_evaluation_started.json), [checkpoint](../../reports/final_evaluation_observations.json), and [predictions](../../reports/final_test_predictions.csv) | Preserved final observation and reusable evidence. |
| [Final notebook](../../notebooks/03_final_evaluation.ipynb) and [tests](../../tests/test_final_evaluation.py) | Guarded evidence replay and synthetic tests of diagnostics/access boundaries. |

## 5 Glossary

- **Frozen model:** A fitted model whose preprocessing, settings, and saved identity are fixed before viewing final test results.
- **Held-out test set:** Records reserved from development choices and used to assess the frozen model at the end of the experiment.
- **Manifest and provenance:** The manifest inventories saved artifacts and settings; provenance records their origins and connection to data, software, and development decisions.
- **CSV and JSON:** Text formats for tabular data and structured named/nested data, respectively; they preserve predictions, metadata, and detailed results for reuse.
- **Artifact hash or SHA-256:** A fingerprint of saved file bytes used to check that the evaluated model is the same saved model. It is not a measure of predictive validity.
- **Serialization and reload check:** Saving a fitted object and loading it again, then verifying that it retains its learned behavior.
- **Checkpoint and cached reporting:** A checkpoint preserves the original observation and its fixed predictions; cached reporting recomputes tables and plots from those saved results instead of evaluating again.
- **Precision and recall:** For a class, precision measures correctness among its predicted records; recall measures recovery among its true records.
- **F1 and macro F1:** Class F1 is `2 * precision * recall / (precision + recall)`. Macro F1 averages the three class scores equally, with undefined scores set to zero here.
- **Accuracy and balanced accuracy:** Accuracy is the overall fraction correct; balanced accuracy averages class recall, giving each class equal weight regardless of its size.
- **Log loss:** Mean negative log probability assigned to the true class. Lower is better; zero probabilities require numerical clipping to avoid infinite computed loss.
- **Bootstrap:** Repeatedly drawing records with replacement from the observed test predictions and recalculating a metric to describe its sampling variability.
- **Paired bootstrap:** Using the same resampled record indices for each model, preserving the fact that all models predicted the same test records.
- **95% percentile bootstrap interval:** The interval between the 2.5th and 97.5th percentiles of resampled metric values. It is an approximate uncertainty interval under the resampling assumptions, not a guarantee that the unknown population score has a 95% probability of lying inside this particular interval.
- **Conditional uncertainty:** Uncertainty assessed while treating fitted models and the observed sample as fixed inputs to the analysis. This bootstrap does not repeat model fitting or selection.
- **Calibration or reliability:** Agreement between probabilities and observed frequencies; for example, predictions near 0.8 should be correct for that class about 80% of the time in an appropriately sampled group.
- **Bin:** A predefined probability range used to group forecasts, such as 0.8 to less than 0.9.
- **Wilson interval:** An approximate confidence interval for the observed class proportion within a bin. It describes uncertainty in that frequency, not in the bin's average predicted probability.
- **Calibrator:** A separately fitted adjustment of probability forecasts. Fitting one on these final test labels would use test information for model development.
- **Class balance and distribution diagnostics:** Descriptions of class proportions and input-value differences between training and test. Similar summaries do not prove that the two underlying data distributions are identical.
