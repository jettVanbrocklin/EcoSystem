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
