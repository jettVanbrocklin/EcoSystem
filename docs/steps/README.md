# Explanations of the thirteen project steps

Each guide explains the goal, the methods actually used, why the step matters to the full pipeline, and where to find its code, results, and supporting material. Read them in order for the full workflow, or open an individual step for a focused explanation.

| Step | Guide | Main question |
| --- | --- | --- |
| 1 | [Define the classification problem](./01_problem_definition.md) | What are we predicting and how will success be judged? |
| 2 | [Prepare the local environment](./02_environment.md) | What software and project structure make the experiment reproducible? |
| 3 | [Acquire an immutable dataset snapshot](./03_dataset_snapshot.md) | Which exact data did the experiment use? |
| 4 | [Establish data and leakage boundaries](./04_data_boundaries.md) | Which columns and rows may each stage use? |
| 5 | [Explore development training data](./05_exploration.md) | What patterns and data-quality issues should modeling account for? |
| 6 | [Build reusable preprocessing](./06_preprocessing.md) | How do raw rows become consistent model inputs without leakage? |
| 7 | [Compare fixed baseline models](./07_model_comparison.md) | Do learned models improve on simple references? |
| 8 | [Connect the classifier to the mathematics](./08_softmax_mathematics.md) | What objective and gradients train the logistic classifier? |
| 9 | [Tune and select a model](./09_model_selection.md) | Which declared configuration wins under the fixed selection rule? |
| 10 | [Check development robustness](./10_robustness.md) | Does the selected configuration depend heavily on a split or feature group? |
| 11 | [Freeze and evaluate the final models](./11_final_evaluation.md) | How well does the frozen model perform on the reserved test set? |
| 12 | [Run local inference](./12_local_inference.md) | How can new predictor rows be scored reliably? |
| 13 | [Interpret and reproduce the finished project](./13_interpretation_and_reproducibility.md) | What does the model use, what are its limits, and can the results be reproduced? |

These guides follow the completed implementation in [the working checklist](../../ATTACK_PLAN.md), including its stricter test-data boundary. [The original plan](../../PLAN.md) describes the initial design; [the project report](../../reports/PROJECT_REPORT.md) records the actual stage results. Logistic regression is the primary mathematical teaching example, while the selected final classifier is a decision tree.

The full pipeline uses 2,000 provided training records and 500 provided test records. Development divides the training records into 1,600 fitting and 400 validation rows. The final refit uses all 2,000 training records, and Step 11 observes the test results once. Later reporting reuses saved predictions. Each guide describes what was permitted at its stage; statements about reserving test data refer to the period before Step 11.

Resource links are relative to the repository. Raw data, processed memberships, fitted models, figures, environments, and kernel files are local generated resources and are ignored by Git; links to those resources work in the completed local workspace but require the preserved bundle on another computer. Source code, reports, saved final predictions, and executed notebooks are tracked.

These are explanations of the completed experiment, not instructions to rerun development in place over frozen evidence. Use [the disposable-copy reproduction workflow](../../reports/REPRODUCIBILITY.md) when checking the finished project. The synthetic-data and real-plant validity limits apply throughout.
