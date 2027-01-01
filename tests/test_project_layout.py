"""Check the entry points that must survive a package/folder reorganization."""

import ast
import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

from brain_mri.data.classification import BrainTumorDataset, get_val_transforms
from brain_mri.models.classification import build_resnet50
from brain_mri.utils import load_config, metric_input, project_root

ROOT = Path(__file__).resolve().parents[1]


def test_paths_still_resolve_from_the_core_package():
    assert project_root() == ROOT
    assert (project_root() / "configs/pipeline_config.yaml").is_file()


def test_archived_metric_is_only_used_when_local_result_is_missing(tmp_path):
    local = tmp_path / "unet_metrics.json"
    archive = ROOT / "docs/results" / local.name
    assert archive.is_file()
    assert metric_input(local) == archive
    local.write_text("{}")
    assert metric_input(local) == local


@pytest.mark.parametrize("script", [
    "download_checkpoints.py", "eval_classification.py", "eval_segmentation.py",
    "prepare_classification_split.py", "run_frontend.py", "stop_frontend.py",
    "train_classification.py", "train_segmentation.py",
])
def test_cli_help_works_outside_the_project(tmp_path, script):
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), "--help"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


@pytest.mark.parametrize("notebook", sorted((ROOT / "notebooks").glob("*.ipynb")), ids=lambda p: p.stem)
def test_notebook_core_imports_resolve(notebook):
    cells = json.loads(notebook.read_text())["cells"]
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        source = "".join(
            "\n" if line.lstrip().startswith(("%", "!")) else line
            for line in cell["source"]
        )
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("brain_mri"):
                module = importlib.import_module(node.module)
                for name in node.names:
                    assert hasattr(module, name.name), (notebook.name, node.module, name.name)
            elif isinstance(node, ast.Import):
                for name in node.names:
                    if name.name.startswith("brain_mri"):
                        importlib.import_module(name.name)


def test_main_notebook_builds_loaders_with_selected_batch_size(tmp_path, monkeypatch):
    import brain_mri.training.classification as training

    cells = json.loads((ROOT / "notebooks/main_pipeline.ipynb").read_text())["cells"]
    cfg = load_config()
    cfg["classification"].update(
        batch_size=32, num_workers=0, pretrained=False,
        grid_search={"learning_rates": [0.001], "batch_sizes": [16]},
    )
    image = tmp_path / "scan.png"
    Image.new("RGB", (16, 16)).save(image)
    scope = {
        "cfg": cfg, "CHECKPOINT_DIR": tmp_path, "DEVICE": torch.device("cpu"),
        "DataLoader": torch.utils.data.DataLoader, "CLASS_NAMES": cfg["dataset"]["classes"],
    }
    for split in ("train", "val", "test"):
        scope[f"{split}_samples"] = scope[f"{split}_patches"] = [(str(image), 0)]
    monkeypatch.setattr(training, "build_resnet50_dual_input", lambda *args: torch.nn.Sequential(
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(6, 4),
    ))
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or not any(f"# Cell 2.{i} " in source for i in (1, 2, 3)):
            continue
        source = source.replace("RUN_GRID_SEARCH = False", "RUN_GRID_SEARCH = True")
        exec(source, scope)
    assert cfg["classification"]["learning_rate"] == 0.001
    for name in ("train_loader", "val_loader", "test_loader"):
        assert scope[name].batch_size == 16
        assert scope[name].dataset[0][0].shape == (6, 224, 224)


def test_baseline_notebook_reports_prediction_when_label_disagrees(tmp_path):
    notebook = ROOT / "notebooks/pure_classification_baseline.ipynb"
    cells = json.loads(notebook.read_text())["cells"]
    stage = next("".join(c["source"]) for c in cells if "gradcam_pure_" in "".join(c["source"]))
    (tmp_path / "figures").mkdir()
    (tmp_path / "reports").mkdir()
    image = tmp_path / "sample.png"
    Image.new("RGB", (48, 32)).save(image)
    dataset = BrainTumorDataset([(str(image), 0)], transform=get_val_transforms(32))
    model = build_resnet50(pretrained=False)
    with torch.no_grad():
        model.fc.weight.zero_()
        model.fc.bias.copy_(torch.tensor([0.0, 0.0, 2.0, 0.0]))

    exec(stage, {
        "model": model, "torch": torch, "DEVICE": torch.device("cpu"),
        "test_dataset": dataset, "OUTPUT_DIR": tmp_path,
    })

    report = (tmp_path / "reports/report_pure_01.txt").read_text()
    assert "Classifier predicted class: pituitary." in report
    assert "71.1% (uncalibrated softmax score)" in report
    with Image.open(tmp_path / "figures/gradcam_pure_01.png") as overlay:
        assert overlay.size == (48, 32)
        assert overlay.mode == "RGB"
