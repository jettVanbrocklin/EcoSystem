# Step 2 Prepare the local workspace and environment

[All step guides](./README.md)

## 1 Goal

Create a local CPU environment and project structure that can run the analysis consistently. The goal is to make the interpreter, dependencies, file locations, and random settings explicit before modeling begins.

## 2 How the goal was reached

The project reused the existing parent-directory Python 3.11.5 virtual environment rather than creating a competing environment. It verified imports of the scientific and notebook packages, checked dependency compatibility with `pip check`, and registered an **EcoSystem (local CPU)** Jupyter kernel using that environment.

Direct package versions were pinned, while a full installed-package snapshot and environment metadata recorded the actual interpreter, platform, and software versions. The full snapshot includes unrelated packages already present in the environment; it is an audit record rather than a portable lockfile.

The directory structure separated raw data, processed memberships, notebooks, reusable code, saved models, reports, and figures. Ignore rules kept environments, caches, generated data, fitted artifacts, and kernel registrations out of Git.

Shared configuration defined split, model, and bootstrap seeds, initially all 42. A seeded NumPy example checked reproducibility. The later algorithms still receive their seeds explicitly: defining a constant alone does not automatically seed every library.

The optional JAX/Optax path was deferred. NumPy and scikit-learn were sufficient for the core workflow and the later mathematical verification, avoiding an unnecessary second numerical stack.

## 3 Why this step is needed in the pipeline

The same source code can behave differently under another interpreter, package version, or random split. Recording the environment makes numerical results explainable and gives another run a concrete starting point.

A consistent folder structure also prevents accidental confusion between original data, derived outputs, and code. The kernel registration connects notebook execution to the intended environment, while explicit seeds support comparisons in which changes come from model choices rather than uncontrolled randomness.

This is the foundation for the fresh-process and fresh-kernel checks in Step 13. It makes the project runnable locally after one-time installation and data acquisition.

## 4 Repository resources

| Resource | What to look for |
| --- | --- |
| [Local setup](../../LOCAL_SETUP.md) | Interpreter paths, installation commands, kernel registration, and CPU workflow. |
| [Pinned dependencies](../../requirements.txt) | Direct runtime and notebook package versions. |
| [Environment metadata](../../reports/environment.json) | Recorded interpreter, platform, versions, and seeds. |
| [Installed-package snapshot](../../reports/environment.freeze.txt) | Complete package state of the existing environment. |
| [Shared configuration](../../src/config.py) | Project-root and random-seed constants. |
| [Audit notebook](../../notebooks/01_data_audit.ipynb) | Executed environment banner and seeded example. |
| [Ignore rules](../../.gitignore) | Which local/generated files are excluded from checkpoints. |

Lecture Appendix C.3 and C.6–C.7 in [the course notes](../../documents/COE379L_lecture_notes%20%281%29.pdf) provide the precision, reproducibility, and local-execution background.

## 5 Glossary

- **CPU:** Central processing unit, the computer's general-purpose processor. This workflow does not require a dedicated graphics processor for training.
- **Interpreter:** The program that executes Python code. Selecting a different interpreter can also select a different set of installed packages.
- **Virtual environment:** A separate Python installation context with its own packages, helping keep one project's dependencies apart from other software.
- **Package or library:** Reusable software imported by the project. A dependency is a package the project needs to run.
- **Pinned version:** An explicitly fixed package version, rather than an instruction to install whichever version is newest.
- **Dependency compatibility and pip check:** Compatibility means installed package requirements agree. `pip check` checks those declared requirements; it does not prove the project itself is correct.
- **Jupyter notebook:** A document containing executable code cells, explanatory text, and saved outputs.
- **Kernel:** The running process that executes notebook cells and holds their variables. A fresh kernel starts without variables left over from an earlier run.
- **Metadata:** Descriptive information about an experiment, such as its interpreter, package versions, seeds, and capture time.
- **Package snapshot and lockfile:** A snapshot lists what was installed in an environment. A lockfile is intended to specify a resolved dependency installation; this project's full snapshot is an audit record, not a cross-platform lockfile.
- **Random seed:** A starting value for a pseudorandom generator. Passing the same seed helps repeat random choices under the same software and execution conditions.
- **Bootstrap seed:** The seed controlling the later resampling procedure used to estimate metric uncertainty.
- **NumPy and scikit-learn:** NumPy provides numerical arrays and operations; scikit-learn provides modeling, preprocessing, and evaluation tools.
- **JAX and Optax:** An alternative numerical/automatic-differentiation system and an optimization library commonly used with it. They were optional and deferred here.
- **Artifact:** A saved product of the workflow, such as a fitted model or generated result file.
- **Cache:** Temporary or reusable intermediate files that speed work but are not the authoritative project inputs or results.
- **Git and ignore rules:** Git records file-version checkpoints. Ignore rules keep selected local/generated files from being added through ordinary Git staging.
- **Reproducibility:** The ability to repeat the documented computation and recover the expected results under the recorded conditions.
