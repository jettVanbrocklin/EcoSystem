# Step 1 Define the classification problem

[All step guides](./README.md)

## 1 Goal

Specify the prediction task and the rules for judging a model before inspecting model results. The project predicts one of three `health_class` labels: `healthy`, `moderate_stress`, or `high_stress`, using environmental readings and plant context for one record.

The intended outcome is a reproducible educational classification experiment on synthetic data. A good score would demonstrate learning this dataset's patterns; it would not establish real-plant diagnostic validity.

## 2 How the goal was reached

The problem statement identified eight planned numeric predictors and three categorical context fields. It excluded the target itself, the separate `health_score` label, and the record ID from model inputs. These definitions were subsequently verified against the acquired data in Step 4.

The project adopted the course's three-part description of a learning algorithm:

- **Model class:** initially L2-regularized multiclass logistic regression, with a nonlinear tree comparison.
- **Objective:** cross-entropy plus an L2 penalty for logistic regression.
- **Fitting procedure:** numerical optimization, initially the library's L-BFGS solver.

Macro F1 became the primary selection measure. F1 combines precision and recall for a class; macro F1 averages the three class scores equally, giving the small healthy class the same weight as either stress class. Accuracy, per-class recall, and log loss provide supporting views rather than replacing the primary criterion.

A difference of at most 0.005 macro F1 was declared practically negligible. Among eligible candidates, the selection rule prefers a simpler model or stronger regularization before considering log loss and recorded search order. Ordinary maximum-probability classification was retained instead of introducing an unvalidated custom stress threshold.

## 3 Why this step is needed in the pipeline

A model cannot be evaluated fairly without a precise target, permitted inputs, and a definition of success. Otherwise, a high accuracy might hide minority-class failure, or a convenient label-derived column might make prediction artificially easy.

Fixing the metric and selection rule early also prevents choosing whichever measure makes a preferred model look best. This step gives later exploration, model comparison, tuning, and final evaluation a shared objective. It defines the experiment's scope before performance creates pressure to change it.

## 4 Repository resources

| Resource | What to look for |
| --- | --- |
| [Project report](../../reports/PROJECT_REPORT.md#problem-definition--step-1) | Original problem statement, planned inputs, model/objective/optimizer framing, metric and tie rules. |
| [Original plan](../../PLAN.md) | Task scope, proposed models, evaluation design, and intended deliverables. |
| [Working checklist](../../ATTACK_PLAN.md) | Step 1 decisions and how later steps implemented them. |
| [Feature and class definitions](../../src/schema.py) | The final programmatic predictor, target, exclusion, and class lists. |
| [Lecture notes](../../documents/COE379L_lecture_notes%20%281%29.pdf) | Chapter 1 and Sections 7.5–7.6 and 8.5 for the learning-problem and classification connections. |
