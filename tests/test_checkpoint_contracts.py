import threading
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import brain_mri.pipeline as inference
from brain_mri.checkpoints import load_metadata, save_metadata, sha256_file
from brain_mri.constants import CLASS_NAMES
from brain_mri.calibration import save_temperature_artifact
from brain_mri.data.splits import ClassificationSplit
from brain_mri.training.classification import classifier_metadata
from brain_mri.utils import load_config


@pytest.mark.parametrize("mode", ["full", "cropped", "dual"])
def test_training_metadata_matches_serving_contract(tmp_path, mode):
    cfg = load_config()
    split = ClassificationSplit(tmp_path, {}, "split", "dataset", 42)
    seg = tmp_path / "segmenter.pth"
    seg.write_bytes(b"segmenter")
    weights = tmp_path / "classifier.pth"
    weights.write_bytes(b"classifier")
    metadata = classifier_metadata(cfg, split, mode, seg_model="ResUNet", seg_checkpoint=seg)
    save_metadata(weights, metadata)
    saved = load_metadata(weights, mode, required=True)
    assert saved["split_fingerprint"] == split.fingerprint
    assert saved["dataset_fingerprint"] == split.dataset_fingerprint
    if mode == "full":
        assert "segmentation" not in saved
    else:
        assert saved["segmentation"] == {"model": "resunet", "sha256": sha256_file(seg)}
        assert saved["crop_contract"] == "roi_v1"


def test_metadata_is_bound_to_weights_and_class_order(tmp_path):
    path = tmp_path / "model.pth"
    path.write_bytes(b"test weights")
    metadata = dict(mode="full", architecture="resnet50", class_names=CLASS_NAMES,
                    input_size=224, normalization="grayscale_imagenet_v1", crop_contract="full_image",
                    split_fingerprint="a" * 64)
    save_metadata(path, metadata)
    assert load_metadata(path, "full")["crop_contract"] == "full_image"
    path.write_bytes(b"different weights")
    with pytest.raises(ValueError, match="checksum"):
        load_metadata(path, "full")
    save_metadata(path, dict(metadata, class_names=list(reversed(CLASS_NAMES))))
    with pytest.raises(ValueError, match="metadata"):
        load_metadata(path, "full")


@pytest.mark.parametrize("contract,first_view", [("legacy_gate_v1", 0), ("roi_v1", 150)])
def test_new_dual_contract_does_not_use_legacy_gate(monkeypatch, contract, first_view):
    runtime = object.__new__(inference.PipelineRuntime)
    runtime.device = torch.device("cpu")
    runtime._lock = threading.Lock()
    runtime.input_size = 8
    runtime.val_tf = lambda image: torch.full((3, 8, 8), float(np.array(image)[0, 0, 0]))
    runtime._cls_metadata = {"dual": {"crop_contract": contract}}
    runtime._resolve_cls_path = lambda mode: Path(f"{mode}.pth")
    runtime._resolve_seg_path = lambda name: Path("seg.pth")
    runtime._resolve_full_cls = lambda: Path("full.pth")
    runtime._load_seg = lambda name: torch.nn.Identity()

    class Full(torch.nn.Module):
        layer4 = torch.nn.Identity()

        def forward(self, batch):
            return torch.tensor([[0., 0., 0., 10.]])

    class Dual(Full):
        def forward(self, batch):
            assert batch.shape == (1, 6, 8, 8)
            assert torch.all(batch[:, :3] == first_view)
            return super().forward(batch)

    runtime._load_cls = lambda mode: Dual() if mode == "dual" else Full()
    monkeypatch.setattr(inference, "predict_mask", lambda *args: np.ones((8, 8), dtype=np.uint8))
    monkeypatch.setattr(inference, "crop_tumor_region", lambda *args, **kwargs: (np.full((8, 8), 150, dtype=np.uint8), None))

    def unexpected_image_export(*args, **kwargs):
        pytest.fail("Batch prediction must skip image rendering and encoding")

    monkeypatch.setattr(inference, "_encode_image", unexpected_image_export)
    monkeypatch.setattr(inference, "_overlay_mask", unexpected_image_export)
    result = runtime.predict(Image.new("RGB", (8, 8)), "unet", "dual")
    assert result["preprocessing_contract"] == contract
    assert result["crop_source"] == ("full_image_gate" if contract == "legacy_gate_v1" else "segmentation_roi")
    assert result["report"] is None
    assert result["images"] == dict.fromkeys(("original", "segmentation", "crop", "gradcam"))


def test_runtime_applies_only_matching_validation_calibration(monkeypatch, tmp_path):
    runtime = object.__new__(inference.PipelineRuntime)
    runtime.device = torch.device("cpu")
    runtime._lock = threading.Lock()
    runtime.input_size = 8
    runtime.val_tf = lambda image: torch.zeros(3, 8, 8)
    runtime._cls_metadata = {"full": {"split_fingerprint": "a" * 64}}
    runtime._calibration_cache = {}
    weights = tmp_path / "full.pth"
    weights.write_bytes(b"weights")
    runtime._resolve_cls_path = lambda mode: weights
    runtime._resolve_full_cls = lambda: weights
    runtime._resolve_seg_path = lambda name: Path("seg.pth")
    runtime._load_seg = lambda name: torch.nn.Identity()

    class Classifier(torch.nn.Module):
        layer4 = torch.nn.Identity()

        def forward(self, batch):
            return torch.tensor([[3., 0., 0., 0.]])

    runtime._load_cls = lambda mode: Classifier()
    monkeypatch.setattr(inference, "predict_mask", lambda *args: np.zeros((8, 8), dtype=np.uint8))
    image = Image.new("RGB", (8, 8))
    raw = runtime.predict(image)
    runtime.calibration_path = tmp_path / "temperature.json"
    save_temperature_artifact(
        runtime.calibration_path, temperature=2, checkpoint_sha256=inference.sha256_file(weights),
        split_fingerprint="a" * 64, mode="full",
    )
    calibrated = runtime.predict(image)
    assert calibrated["confidence"] < raw["confidence"]
    assert calibrated["prediction"] == raw["prediction"]
    assert calibrated["score_type"] == "temperature_scaled_softmax"
    runtime._calibration_cache.clear()
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        runtime.predict(image)


@pytest.mark.parametrize("mode,contract", [
    ("full", "full_image"), ("dual", "legacy_gate_v1"),
    ("dual", "roi_v1"), ("cropped", "roi_v1"),
])
def test_reference_prediction_runs_only_for_full_mode_or_legacy_gate(monkeypatch, mode, contract):
    runtime = object.__new__(inference.PipelineRuntime)
    runtime.device = torch.device("cpu")
    runtime._lock = threading.Lock()
    runtime.input_size = 8
    runtime.val_tf = lambda image: torch.zeros(3, 8, 8)
    runtime._cls_metadata = {mode: {"crop_contract": contract}}
    runtime._resolve_cls_path = lambda name: Path(f"{name}.pth")
    runtime._resolve_seg_path = lambda name: Path("seg.pth")
    runtime._resolve_full_cls = lambda: Path("full.pth")
    runtime._load_seg = lambda name: torch.nn.Identity()
    calls = {"reference_prediction": 0, "attention": 0, "roi_prediction": 0}

    class Reference(torch.nn.Module):
        layer4 = torch.nn.Identity()

        def forward(self, batch):
            key = "attention" if torch.is_grad_enabled() else "reference_prediction"
            calls[key] += 1
            return torch.tensor([[0., 0., 0., 10.]])

    class ROI(torch.nn.Module):
        def forward(self, batch):
            calls["roi_prediction"] += 1
            return torch.tensor([[10., 0., 0., 0.]])

    reference = Reference()
    runtime._load_cls = lambda name: reference if name == "full" else ROI()
    monkeypatch.setattr(inference, "predict_mask", lambda *args: np.ones((8, 8), dtype=np.uint8))

    def attention(model, batch, *args, **kwargs):
        assert model is reference
        with torch.enable_grad():
            model(batch)
        return np.arange(64, dtype=np.float32).reshape(8, 8) / 63

    monkeypatch.setattr(inference, "generate_gradcam", attention)
    result = runtime.analyze(Image.new("RGB", (8, 8)), "scan.png", "unet", mode, False)
    assert calls == {
        "reference_prediction": int(mode == "full" or contract == "legacy_gate_v1"),
        "attention": 1,
        "roi_prediction": int(mode != "full"),
    }
    assert result["images"]["gradcam"]
    if contract == "roi_v1":
        assert result["prediction"] == "glioma"
        assert result["classifier_gate"] is None
        assert not any("gate" in note for note in result["notes"])
