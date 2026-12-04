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

## 5 Glossary

- **EDA:** Exploratory data analysis, the use of summaries and plots to understand data before modeling.
- **Class balance or imbalance:** The proportions of records in each target class. Imbalance means some classes are much more common than others.
- **Distribution:** How a variable's values are spread across its possible range or categories.
- **Missingness:** Which values are absent and how frequently that occurs.
- **Finite value:** A numerical value that is neither positive/negative infinity nor an undefined numerical value.
- **Quartiles and interquartile range or IQR:** The first and third quartiles mark the 25th and 75th percentiles. IQR is their difference and describes the spread of the middle half of the values.
- **1.5-IQR outlier fences:** Cutoffs at `Q1 - 1.5 * IQR` and `Q3 + 1.5 * IQR`. Falling outside is a statistical flag, not proof of a measurement error.
- **Boxplot:** A plot showing a median, quartiles, and spread, often with separately marked points outside its fences.
- **Pearson correlation:** A number from -1 to 1 measuring linear association between two variables. Near zero means little measured linear association, not necessarily independence.
- **Covariance:** A measure of how two variables vary together around their means. Unlike correlation, its magnitude depends on their measurement units and scales.
- **Off-diagonal correlation:** A correlation between two different variables; the diagonal compares each variable with itself.
- **Independence and nonlinear dependence:** Independent variables provide no probabilistic information about one another. Variables can still depend on each other through a curved or other nonlinear relationship even when Pearson correlation is small.
- **Post-hoc threshold:** A cutoff identified after inspecting the observed values. Here score cutoffs explain label construction; they are not adopted as sensor-based predictions.
- **Target leakage:** Answer-related information entering model inputs or development, potentially inflating apparent predictive performance.
- **Imputation:** Replacing a missing value using a defined rule, such as a median learned from fitting data.
- **Macro F1:** The unweighted mean of the three class F1 scores; each class F1 combines precision and recall through their harmonic mean.
- **Association versus causation:** An association is an observed relationship. Causation means changing one factor produces a change in another; these plots do not establish that stronger claim.
- **Coefficient stability:** How much a model's fitted weights change when the fitting data changes. Predictive relationships can remain similar even when individual weights move substantially.
