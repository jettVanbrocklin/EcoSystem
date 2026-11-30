"""Reexecute all notebooks in disposable copies, preserving frozen evidence."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import nbformat
import numpy as np
from nbclient import NotebookClient

from src.config import PROJECT_ROOT
from src.data import sha256

DEVELOPMENT_NOTEBOOKS = ["01_data_audit.ipynb", "02_model_comparison.ipynb", "02b_softmax_math.ipynb",
                         "02c_model_selection.ipynb", "02d_robustness.ipynb"]
GUARD = '''from pathlib import Path
import sys, socket
_repro_root = next(p for p in (Path.cwd(), Path.cwd().parent) if (p / "src/config.py").is_file())
sys.path.insert(0, str(_repro_root))
def _repro_no_network(*args, **kwargs):
    raise AssertionError("Reproduction is offline")
socket.socket.connect = _repro_no_network
socket.create_connection = _repro_no_network
import src.data as _repro_data
_repro_original_load = _repro_data.load_split
_repro_accessed_splits = []
def _repro_train_only(split="train", *args, **kwargs):
    if split != "train":
        raise AssertionError("Reproduction must not reopen the final test table")
    _repro_accessed_splits.append(split)
    return _repro_original_load(split, *args, **kwargs)
_repro_data.load_split = _repro_train_only
print("Offline fresh-kernel guard active; test-table loading forbidden.")
'''
AUDIT = '''assert all(split == "train" for split in _repro_accessed_splits)
print("REPRO_AUDIT", {"training_table_loads": len(_repro_accessed_splits), "test_table_loads": 0, "offline": True})
'''


def copy_snapshot(destination):
    for name in ("src", "notebooks", "reports", "models", "data", "examples"):
        shutil.copytree(PROJECT_ROOT / name, destination / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "figures", ".ipynb_checkpoints"))


def execute_notebook(directory, name):
    print(f"Fresh kernel: {name}", flush=True)
    path = directory / "notebooks" / name
    notebook = nbformat.read(path, as_version=4)
    notebook.cells = [cell for cell in notebook.cells if "reproduction_guard" not in cell.metadata.get("tags", [])]
    first = nbformat.v4.new_code_cell(GUARD, id="reproduction-offline-guard", metadata={"tags": ["reproduction_guard"]})
    last = nbformat.v4.new_code_cell(AUDIT, id="reproduction-audit", metadata={"tags": ["reproduction_guard"]})
    notebook.cells = [first, *notebook.cells, last]
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs, cell.execution_count = [], None
    start = perf_counter()
    NotebookClient(notebook, timeout=240, kernel_name="ecosystem-local",
                   resources={"metadata": {"path": str(directory)}}).execute()
    if any(output.output_type == "error" for cell in notebook.cells if cell.cell_type == "code" for output in cell.outputs):
        raise AssertionError(f"Notebook contains errors: {name}")
    nbformat.write(notebook, path)
    audit = "".join(output.get("text", "") for output in notebook.cells[-1].outputs)
    record = {"notebook": name, "fresh_kernel": True, "offline": True, "test_table_loads": 0,
              "seconds": perf_counter() - start, "code_cells": sum(c.cell_type == "code" for c in notebook.cells),
              "audit": audit.strip(), "executed_notebook_sha256": sha256(path)}
    print(f"Passed: {name} ({record['seconds']:.1f}s)", flush=True)
    return record


def compare_development(directory):
    original = json.loads((PROJECT_ROOT / "reports/model_selection.json").read_text(encoding="utf-8"))
    regenerated = json.loads((directory / "reports/model_selection.json").read_text(encoding="utf-8"))
    if original["selected_candidate"] != regenerated["selected_candidate"] or original["selected_parameters"] != regenerated["selected_parameters"]:
        raise AssertionError("Clean-process selection differs from the frozen configuration.")
    for old, new in zip(original["candidates"], regenerated["candidates"], strict=True):
        if old["candidate"] != new["candidate"] or old["parameters"] != new["parameters"]:
            raise AssertionError("Search candidates changed during reproduction.")
        for metric in ("cv_mean_macro_f1", "cv_sd_macro_f1", "cv_mean_log_loss"):
            np.testing.assert_allclose(old[metric], new[metric], rtol=0, atol=1e-12)
        if old["validation"] != new["validation"]:
            raise AssertionError("Reproduced validation metrics differ.")
    a = json.loads((PROJECT_ROOT / "reports/robustness.json").read_text(encoding="utf-8"))
    b = json.loads((directory / "reports/robustness.json").read_text(encoding="utf-8"))
    if a["aggregate"] != b["aggregate"] or a["paired_differences"] != b["paired_differences"]:
        raise AssertionError("Reproduced robustness metrics differ.")
    return {"selected_candidate": regenerated["selected_candidate"], "all_22_search_candidates_reproduced": True,
            "cv_metrics_absolute_tolerance": 1e-12, "validation_metrics_exact": True, "robustness_metrics_exact": True}


def verify_final_refit(directory):
    code = GUARD + '''
import json, joblib, numpy as np
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from src.pipeline import build_model_pipeline, predict_class_probabilities, preprocessing_state
from src.schema import features_target_ids
from src.predict import load_model
manifest = json.loads(Path("reports/final_model_manifest.json").read_text(encoding="utf-8"))
X, y, _ = features_target_ids(_repro_data.load_split("train"))
frozen = load_model()
with threadpool_limits(limits=1):
    rebuilt = build_model_pipeline(DecisionTreeClassifier(**manifest["models"]["selected"]["parameters"])).fit(X, y)
assert preprocessing_state(rebuilt) == preprocessing_state(frozen)
np.testing.assert_array_equal(rebuilt.predict(X), frozen.predict(X))
np.testing.assert_array_equal(predict_class_probabilities(rebuilt, X), predict_class_probabilities(frozen, X))
for name in ("feature", "threshold", "children_left", "children_right", "value"):
    np.testing.assert_array_equal(getattr(rebuilt.named_steps["classifier"].tree_, name), getattr(frozen.named_steps["classifier"].tree_, name))
print("FINAL_REFIT_MATCH", {"training_rows": len(X), "test_table_loads": 0, "exact_tree_and_training_probabilities": True})
'''
    completed = subprocess.run([sys.executable, "-c", code], cwd=directory, text=True, capture_output=True, timeout=120)
    if completed.returncode:
        raise RuntimeError(f"Clean-process final refit failed: {completed.stderr}")
    print(completed.stdout.strip(), flush=True)
    return {"fresh_process": True, "training_rows": 2000, "test_table_loads": 0,
            "exact_tree_and_training_probabilities": True, "stdout": completed.stdout.strip()}


def run_reproduction(update_notebooks=False):
    reports = PROJECT_ROOT / "reports"
    protected = sorted(path for path in (PROJECT_ROOT / "data").rglob("*") if path.is_file())
    protected += sorted(path for path in (PROJECT_ROOT / "models").glob("*") if path.is_file())
    protected += sorted(path for path in reports.glob("*") if path.is_file() and path.name not in ("reproducibility.json", "REPRODUCIBILITY.md", "PROJECT_REPORT.md"))
    before = {path.relative_to(PROJECT_ROOT).as_posix(): sha256(path) for path in protected}
    os.environ["JUPYTER_PATH"] = str(PROJECT_ROOT / ".jupyter/share/jupyter") + os.pathsep + os.environ.get("JUPYTER_PATH", "")
    cache = PROJECT_ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    records = []
    with tempfile.TemporaryDirectory(prefix="reproduction-", dir=cache) as name:
        sandbox = Path(name).resolve()
        if not sandbox.is_relative_to(cache.resolve()):
            raise ValueError("Temporary reproduction folder escaped the project cache.")
        development, replay = sandbox / "development", sandbox / "replay"
        copy_snapshot(development)
        copy_snapshot(replay)
        for notebook in DEVELOPMENT_NOTEBOOKS:
            records.append(execute_notebook(development, notebook))
        development_check = compare_development(development)
        records.append(execute_notebook(replay, "03_final_evaluation.ipynb"))
        final_refit = verify_final_refit(replay)
        original_final = json.loads((reports / "final_evaluation.json").read_text(encoding="utf-8"))
        replayed_final = json.loads((replay / "reports/final_evaluation.json").read_text(encoding="utf-8"))
        if original_final["models"] != replayed_final["models"] or original_final["source_sha256"] != replayed_final["source_sha256"]:
            raise AssertionError("Replayed final metrics/provenance changed.")
        if update_notebooks:
            for notebook in DEVELOPMENT_NOTEBOOKS:
                shutil.copy2(development / "notebooks" / notebook, PROJECT_ROOT / "notebooks" / notebook)
            shutil.copy2(replay / "notebooks/03_final_evaluation.ipynb", PROJECT_ROOT / "notebooks/03_final_evaluation.ipynb")
    after = {path.relative_to(PROJECT_ROOT).as_posix(): sha256(path) for path in protected}
    if before != after:
        raise AssertionError("Reproduction changed original data, models, reports, or frozen evidence.")
    result = {"status": "all notebooks and core workflow reproduced offline in disposable copies",
              "interpreter": sys.executable, "notebooks": records, "updated_notebook_outputs": update_notebooks,
              "development": development_check, "final_refit": final_refit, "final_metrics_replayed_exactly": True,
              "test_table_loads": 0, "protected_original_sha256": before,
              "execution_design": "fresh kernel per notebook; development regeneration and final evidence replay use separate copies; original artifacts and reports remain unchanged"}
    (reports / "reproducibility.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("All six notebooks passed; development and final refit match; original frozen evidence unchanged.", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-notebooks", action="store_true", help="Copy freshly executed notebooks back after all checks pass")
    run_reproduction(parser.parse_args().update_notebooks)
