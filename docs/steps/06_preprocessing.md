# Step 6 Build reusable preprocessing

[All step guides](./README.md)

## 1 Goal

Convert a raw predictor row into a consistent numeric representation that every classifier can use, while learning all transformation settings from the permitted fitting rows only.

## 2 How the goal was reached

A scikit-learn pipeline first selects the explicit eleven-column predictor allowlist. This drops extra fields, including labels and IDs. It then applies separate numeric and categorical transformations through a `ColumnTransformer`:

- Numeric fields receive median imputation followed by standardization. A standardized value expresses the reading relative to the fitting-set mean and scale, helping the logistic optimizer handle differently scaled inputs.
- Categorical fields receive most-frequent-value imputation followed by one-hot encoding. The encoder represents each learned category as a binary indicator and ignores unseen categories at transformation time.

Fitting on the 1,600 development-training rows produced 27 transformed columns: eight numeric fields plus nineteen category indicators. The feature names were saved. Although the audited data had no missing values, the fitted imputers provide a defined behavior for missing values in later inputs.

The 400 validation rows were transformed without refitting. Checks confirmed that imputer values, scaler statistics, and learned categories remained unchanged. The model-pipeline builder appends a cloned classifier to fresh preprocessing, allowing cross-validation to learn its own transformations independently inside every fold.

Tests also covered missing values, unknown categories, excluded fields, invalid numeric inputs, empty training columns, stable output width, and save/reload agreement. A separate probability helper aligned estimator outputs to the project's healthy/moderate/high class order, preventing class-column mistakes in log loss and inference.

## 3 Why this step is needed in the pipeline

Classifiers require consistent numeric inputs, but preprocessing itself learns from data. Computing medians, means, or category vocabularies using validation rows would allow those rows to influence model construction before evaluation.

Bundling preprocessing with each classifier makes fair comparisons and fold-specific fitting easier to enforce. The same fitted transformations later travel with the saved model, so inference uses the training definitions instead of reconstructing them independently.

Standardization is particularly useful for logistic regression's conditioning and regularization. Keeping a common pipeline also makes model comparisons consistent even though tree split ordering does not require numeric standardization.

## 4 Repository resources

| Resource | What to look for |
| --- | --- |
| [Pipeline implementation](../../src/pipeline.py) | Feature selection, preprocessing builders, model composition, state capture, and probability alignment. |
| [Preprocessing report](../../reports/PREPROCESSING.md) | Input/output contract and explanation of validation checks. |
| [Verification summary](../../reports/preprocessing_summary.json) | Fitted statistics, 27 feature names, class mapping, and test outcomes. |
| [Pipeline tests](../../tests/test_pipeline.py) | Leakage boundaries, fold refitting, input handling, and serialization checks. |
| [Audit notebook](../../notebooks/01_data_audit.ipynb) | Executed preprocessing verification. |
| [Intermediate preprocessor](../../models/development_preprocessor.joblib) | Local preprocessing-only artifact; it must not be reused as a prefitted transformer across CV folds. |

## 5 Glossary

- **Preprocessing:** Operations that turn raw predictor fields into the numeric representation passed to a classifier.
- **Pipeline:** A single ordered object that applies transformations and then, when included, the classifier. Fitting it learns the stages together on the permitted rows.
- **ColumnTransformer:** A scikit-learn component that applies different transformations to specified column groups and combines their outputs.
- **Allowlist:** The explicit set of predictor columns that may pass through the pipeline; labels, IDs, and other extras are dropped.
- **Imputation:** Filling missing entries according to a rule learned from fitting data.
- **Median and mode:** The median is the middle value in sorted numeric data; the mode is the most frequent value or category.
- **Standardization:** Subtracting a fitting-set mean and dividing by a fitting-set scale. This puts differently measured numeric inputs on more comparable scales.
- **One-hot encoding:** Representing a categorical value using separate zero/one columns for the categories learned during fitting.
- **Unknown category:** A value not seen when the encoder was fitted. With the chosen encoder setting, it produces zeros across that field's learned category columns.
- **Fit versus transform:** Fitting learns settings such as means, medians, and categories. Transforming applies those saved settings without learning them again.
- **Classifier clone:** A fresh estimator with the same configured settings but without the original estimator's fitted state.
- **Cross-validation or CV:** Repeatedly fitting and checking a candidate on different partitions of development data. Each fold is one fitting/check partition pair.
- **Preprocessing leakage:** Using validation/test rows to learn transformation settings, letting evaluation data influence model construction.
- **Conditioning:** How sensitive an optimization problem is to parameter changes and numerical scale. Poorly scaled inputs can make optimization harder.
- **Regularization:** A penalty or constraint intended to control the fitted solution's complexity, such as discouraging large logistic weights.
- **Probability-column alignment:** Reordering probability outputs so each column consistently refers to the same named class across estimators and metrics.
- **Log loss:** The mean negative logarithm of true-class probabilities; assigning probabilities to the wrong class columns would make this measure incorrect.
- **Serialization:** Saving a fitted object to a file so it can be loaded with its learned settings intact.
