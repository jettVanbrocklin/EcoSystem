# Step 5 Explore development training data

[All step guides](./README.md)

## 1 Goal

Understand the fitting data's class balance, measurement distributions, context categories, and possible quality or leakage issues before training classifiers. Exploration is restricted to the 1,600 development-training rows so it does not turn the final test set into design input.

## 2 How the goal was reached

The analysis produced nine interpreted figures covering class counts, numeric distributions, missingness, category frequencies, distributions by class, selected sensor pairs, and correlations. Development-training counts were 192 healthy, 743 moderate-stress, and 665 high-stress records. Healthy records represented only 12%, making accuracy alone an inadequate summary.

Numeric checks covered finite values, documented bounds, and overall 1.5-interquartile-range outlier fences. No documented-bound violations or overall-fence flags required correction. The project retained all 1,600 rows without conversion, removal, or imputation at this stage. Within-class boxplot flags use different reference groups and should not be confused with the overall-fence check.

The largest absolute off-diagonal Pearson correlation between sensors was about 0.044. This indicates weak observed linear correlation, not proof that the measurements are independent or free of nonlinear relationships.

The excluded score was audited separately. Observed score ranges were 0–54 for high stress, 55–79 for moderate stress, and 80–100 for healthy. Post-hoc thresholds reproduced all development-training labels. This is evidence of the synthetic label construction and potential leakage; it was not used as an input feature or a new prediction rule.

Each plot received an interpretation rather than being left as an unexplained visual. The summary recorded the checks and the decision to leave the original measurements unchanged.

## 3 Why this step is needed in the pipeline

Exploration identifies practical concerns that aggregate model scores cannot explain later. Here it establishes why minority-class recall and macro F1 matter, why the score must remain excluded, and why apparent sensor/class associations should not be presented as biological causes.

It also provides a reasoned basis for preserving the data instead of applying arbitrary corrections. The next step implements reusable preprocessing; exploratory statistics are descriptions of fitting data, not a license to fit transformations on validation or test rows.

## 4 Repository resources

| Resource | What to look for |
| --- | --- |
| [EDA implementation](../../src/eda.py) | Development-training-only summaries, checks, plots, and report generation. |
| [EDA report](../../reports/EDA_REPORT.md) | Interpretations of imbalance, distributions, correlations, quality checks, and score leakage. |
| [EDA summary](../../reports/eda_summary.json) | Machine-readable counts, checks, score ranges, and figure descriptions. |
| [Executed audit notebook](../../notebooks/01_data_audit.ipynb) | Embedded figures and their accompanying interpretations. |
| [Generated figures](../../reports/figures/) | Local plot files; the notebook preserves embedded copies. |

[Assignment 2](../../Assigments/assignment_2_1.py), Q6 and Q11, connects the analysis to dependence, covariance, and coefficient stability.
