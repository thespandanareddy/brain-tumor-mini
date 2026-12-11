"""Automated test suite for Trustworthy Brain Tumor Analysis.

Covers:
1. Patient-wise split integrity & zero patient overlap (plus negative overlap detection test).
2. Real Figshare .mat dataset loading and verified field extraction.
3. Image preprocessing & synchronized image/mask augmentation.
4. Model output dimensions (CustomCNN, MobileNetV2, LightUNet, Grad-CAM).
5. Flask /predict response structure.
6. Invalid image and file-size error handling.
7. Optional U-Net model availability handling (graceful null outputs when absent).
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import ModelRegistry, create_app
from data_prep import (
    BrainTumorClassificationDataset,
    augment_pair,
    create_patient_wise_splits,
    load_config,
    normalize_image,
    prepare_classifier_tensor,
    preprocess_raw_image,
    resolve_path,
    verify_patient_split,
)
from explain import GradCAM
from models import CustomCNN, LightUNet, MobileNetV2Classifier
from scripts.download_data import read_mat_slice


# ---------------------------------------------------------------------------
# 1 & 2. Patient-wise split integrity and overlap detection
# ---------------------------------------------------------------------------

def test_patient_wise_split_no_overlap(capsys: pytest.CaptureFixture[str]) -> None:
    rng = np.random.default_rng(123)
    pids_list = []
    labels_list = []
    for p_idx in range(60):
        pid = f"P{p_idx:03d}"
        cls = p_idx % 3
        n_slices = int(rng.integers(5, 15))
        pids_list.extend([pid] * n_slices)
        labels_list.extend([cls] * n_slices)

    pids = np.asarray(pids_list, dtype=str)
    labels = np.asarray(labels_list, dtype=np.int64)

    splits = create_patient_wise_splits(
        pids=pids,
        labels=labels,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        random_seed=42,
        class_names=["meningioma", "glioma", "pituitary"],
    )
    captured = capsys.readouterr().out
    assert "SPLIT CHECK PASSED: no patient appears in more than one split." in captured

    train_idx = np.asarray(splits["train_idx"], dtype=np.int64)
    val_idx = np.asarray(splits["val_idx"], dtype=np.int64)
    test_idx = np.asarray(splits["test_idx"], dtype=np.int64)

    assert len(train_idx) + len(val_idx) + len(test_idx) == len(pids)
    assert verify_patient_split(pids, train_idx, val_idx, test_idx, verbose=False)

    train_pids = set(pids[train_idx])
    val_pids = set(pids[val_idx])
    test_pids = set(pids[test_idx])
    assert train_pids.isdisjoint(val_pids)
    assert train_pids.isdisjoint(test_pids)
    assert val_pids.isdisjoint(test_pids)


def test_verify_patient_split_detects_leakage() -> None:
    pids = np.asarray(["P1", "P1", "P2", "P3", "P4", "P1"], dtype=str)
    train_idx = np.asarray([0, 1, 2], dtype=np.int64)
    val_idx = np.asarray([3], dtype=np.int64)
    test_idx = np.asarray([4, 5], dtype=np.int64)  # P1 overlaps with train!

    with pytest.raises(ValueError, match="SPLIT CHECK FAILED"):
        verify_patient_split(pids, train_idx, val_idx, test_idx, verbose=False)


def test_saved_patient_splits_file_integrity() -> None:
    cfg = load_config()
    split_file = resolve_path(cfg["paths"]["metrics_dir"]) / "patient_splits.json"
    if not split_file.exists():
        pytest.skip("patient_splits.json not yet generated")

    with open(split_file, "r", encoding="utf-8") as f:
        sp = json.load(f)

    train_pids = set(sp["summary"]["train"]["patient_ids"])
    val_pids = set(sp["summary"]["val"]["patient_ids"])
    test_pids = set(sp["summary"]["test"]["patient_ids"])
    assert train_pids.isdisjoint(val_pids)
    assert train_pids.isdisjoint(test_pids)
    assert val_pids.isdisjoint(test_pids)


# ---------------------------------------------------------------------------
# 3. Dataset loading
# ---------------------------------------------------------------------------

def test_real_mat_dataset_loading() -> None:
    cfg = load_config()
    mat_dir = resolve_path(cfg["dataset"]["extracted_dir"])
    mat_files = sorted(mat_dir.glob("*.mat"))
    if not mat_files:
        pytest.skip("Extracted .mat dataset files not present yet")

    sample, fields = read_mat_slice(mat_files[0])
    assert {"PID", "image", "label", "tumorMask"}.issubset(set(fields))
    assert sample["label"] in (1, 2, 3)
    assert isinstance(sample["pid"], str) and len(sample["pid"]) > 0
    assert sample["image"].ndim == 2
    assert sample["mask"] is not None
    assert sample["mask"].shape == sample["image"].shape


# ---------------------------------------------------------------------------
# 4. Image preprocessing & synchronized augmentation
# ---------------------------------------------------------------------------

def test_preprocessing_and_synchronized_augmentation() -> None:
    raw = np.linspace(100.0, 2500.0, 512 * 512, dtype=np.float32).reshape(512, 512)
    norm = normalize_image(raw)
    assert norm.min() >= 0.0 and norm.max() <= 1.0
    assert np.isclose(norm.min(), 0.0, atol=1e-5)
    assert np.isclose(norm.max(), 1.0, atol=1e-5)

    img_128 = preprocess_raw_image(raw, image_size=128)
    assert img_128.shape == (128, 128)
    assert img_128.dtype == np.float32

    t1 = prepare_classifier_tensor(img_128, in_channels=1)
    t3 = prepare_classifier_tensor(img_128, in_channels=3)
    assert tuple(t1.shape) == (1, 128, 128)
    assert tuple(t3.shape) == (3, 128, 128)

    # Synchronized horizontal flip check on asymmetric synthetic image + mask
    asym_img = np.zeros((128, 128), dtype=np.float32)
    asym_mask = np.zeros((128, 128), dtype=np.uint8)
    asym_img[40:60, 10:30] = 1.0
    asym_mask[40:60, 10:30] = 1

    aug_img, aug_mask = augment_pair(
        asym_img,
        asym_mask,
        max_rotation_deg=0.0,
        horizontal_flip_prob=1.0,
        brightness_range=0.0,
        rng=np.random.default_rng(7),
    )
    assert aug_mask is not None
    # Tumor patch originally at cols 10:30 must move together to cols 98:118
    assert aug_img[40:60, 98:118].mean() > 0.99
    assert aug_mask[40:60, 98:118].mean() > 0.99
    assert set(np.unique(aug_mask).tolist()).issubset({0, 1})


def test_train_only_augmentation_for_custom_cnn_and_mobilenet() -> None:
    """Verify rich augmentation applies ONLY to training images (both 1-ch and 3-ch) and NEVER val/test."""
    cfg = load_config()
    aug_cfg = cfg["augmentation"]
    assert aug_cfg.get("enabled") is True

    rng = np.random.default_rng(7)
    imgs_u8 = rng.integers(30, 220, size=(6, 128, 128), dtype=np.uint8)
    labels = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    pids = np.array(["P1", "P2", "P3", "P4", "P5", "P6"], dtype=str)

    for in_ch in (1, 3):  # 1 = Custom CNN, 3 = MobileNetV2
        train_ds = BrainTumorClassificationDataset(
            imgs_u8, labels, pids, indices=[0, 1, 2], in_channels=in_ch, is_train=True, aug_cfg=aug_cfg, seed=42
        )
        val_ds = BrainTumorClassificationDataset(
            imgs_u8, labels, pids, indices=[3, 4], in_channels=in_ch, is_train=False, aug_cfg=aug_cfg, seed=42
        )
        test_ds = BrainTumorClassificationDataset(
            imgs_u8, labels, pids, indices=[5], in_channels=in_ch, is_train=False, aug_cfg={"enabled": False}, seed=42
        )

        # Training images must be stochastically augmented and differ from raw unaugmented tensor
        raw_t0 = prepare_classifier_tensor(imgs_u8[0].astype(np.float32) / 255.0, in_channels=in_ch)
        tr_a, _, _, _ = train_ds[0]
        tr_b, _, _, _ = train_ds[0]
        assert tuple(tr_a.shape) == (in_ch, 128, 128)
        assert not torch.allclose(tr_a, raw_t0)
        assert not torch.allclose(tr_a, tr_b)

        # Validation and test images must NEVER be augmented (exact byte identity even if aug_cfg passed)
        raw_v0 = prepare_classifier_tensor(imgs_u8[3].astype(np.float32) / 255.0, in_channels=in_ch)
        val_a, _, _, _ = val_ds[0]
        val_b, _, _, _ = val_ds[0]
        assert torch.equal(val_a, raw_v0)
        assert torch.equal(val_a, val_b)

        raw_te = prepare_classifier_tensor(imgs_u8[5].astype(np.float32) / 255.0, in_channels=in_ch)
        te_a, _, _, _ = test_ds[0]
        assert torch.equal(te_a, raw_te)


# ---------------------------------------------------------------------------
# 5. Model output dimensions & Grad-CAM
# ---------------------------------------------------------------------------

def test_model_output_dimensions_and_gradcam() -> None:
    cnn = CustomCNN(num_classes=3, in_channels=1)
    x1 = torch.randn(2, 1, 128, 128)
    out1 = cnn(x1)
    assert tuple(out1.shape) == (2, 3)

    mnv2 = MobileNetV2Classifier(num_classes=3, pretrained=False)
    x3 = torch.randn(2, 3, 128, 128)
    out3 = mnv2(x3)
    assert tuple(out3.shape) == (2, 3)

    unet = LightUNet(in_channels=1, out_channels=1, base_channels=16)
    seg_out = unet(x1)
    assert tuple(seg_out.shape) == (2, 1, 128, 128)

    cam = GradCAM(cnn, cnn.get_gradcam_target_layer())
    try:
        hm, pred_cls, probs = cam.generate(x1[:1], out_size=(128, 128))
        assert hm.shape == (128, 128)
        assert float(hm.min()) >= 0.0 and float(hm.max()) <= 1.0
        assert pred_cls in (0, 1, 2)
        assert np.isclose(float(probs.sum()), 1.0, atol=1e-4)
    finally:
        cam.remove_hooks()


# ---------------------------------------------------------------------------
# 6, 7 & 8. Flask API prediction structure, error handling & optional U-Net
# ---------------------------------------------------------------------------

def _make_png_bytes(size: tuple[int, int] = (128, 128)) -> bytes:
    arr = np.random.default_rng(42).integers(0, 256, size=size, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _make_registry(with_unet: bool) -> ModelRegistry:
    cfg = load_config()
    reg = ModelRegistry(cfg, load_models=False)
    reg.classifier = CustomCNN(num_classes=3, in_channels=1).eval()
    reg.classifier_name = "custom_cnn"
    reg.in_channels = 1
    reg.gradcam = GradCAM(reg.classifier, reg.classifier.get_gradcam_target_layer())
    reg.confidence_threshold = 0.70
    if with_unet:
        reg.unet = LightUNet(in_channels=1, out_channels=1, base_channels=16).eval()
        reg.agreement_threshold = 0.10
    else:
        reg.unet = None
        reg.agreement_threshold = None
    return reg


def test_flask_predict_without_optional_unet() -> None:
    reg = _make_registry(with_unet=False)
    app = create_app(load_models=False, registry=reg)
    client = app.test_client()

    png_bytes = _make_png_bytes()
    resp = client.post(
        "/predict",
        data={"image": (io.BytesIO(png_bytes), "sample_mri.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["label"] in ("meningioma", "glioma", "pituitary")
    assert 0.0 <= data["confidence"] <= 1.0
    assert isinstance(data["unsure"], bool)
    assert set(data["probabilities"].keys()) == {"meningioma", "glioma", "pituitary"}
    assert np.isclose(sum(data["probabilities"].values()), 1.0, atol=1e-2)
    assert data["heatmap_image"].startswith("data:image/png;base64,")
    assert data["outline_image"] is None
    assert data["agreement"] is None


def test_flask_predict_with_optional_unet() -> None:
    reg = _make_registry(with_unet=True)
    app = create_app(load_models=False, registry=reg)
    client = app.test_client()

    png_bytes = _make_png_bytes()
    resp = client.post(
        "/predict",
        data={"image": (io.BytesIO(png_bytes), "sample_mri.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["outline_image"].startswith("data:image/png;base64,")
    assert isinstance(data["agreement"], dict)
    assert "iou" in data["agreement"] and "disagree" in data["agreement"]


def test_flask_invalid_uploads_and_size_limit() -> None:
    reg = _make_registry(with_unet=False)
    app = create_app(load_models=False, registry=reg)
    client = app.test_client()

    # 1. Missing 'image' form field
    r1 = client.post("/predict", data={}, content_type="multipart/form-data")
    assert r1.status_code == 400

    # 2. Unsupported file extension
    r2 = client.post(
        "/predict",
        data={"image": (io.BytesIO(b"hello world"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert r2.status_code == 400

    # 3. Corrupted PNG bytes
    r3 = client.post(
        "/predict",
        data={"image": (io.BytesIO(b"not a real png image"), "broken.png")},
        content_type="multipart/form-data",
    )
    assert r3.status_code == 400

    # 4. File exceeding 5 MB limit
    oversized = b"\x00" * (5 * 1024 * 1024 + 1024)
    r4 = client.post(
        "/predict",
        data={"image": (io.BytesIO(oversized), "huge.png")},
        content_type="multipart/form-data",
    )
    assert r4.status_code == 413


def test_flask_downloadable_pdf_report() -> None:
    reg = _make_registry(with_unet=True)
    app = create_app(load_models=False, registry=reg)
    client = app.test_client()

    png_bytes = _make_png_bytes()
    resp = client.post(
        "/predict",
        data={"image": (io.BytesIO(png_bytes), "sample_mri.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    data = resp.get_json()
    analysis_id = data["analysis_id"]
    assert isinstance(analysis_id, str) and len(analysis_id) > 8

    # Valid report download returns real PDF bytes (%PDF-)
    pdf_resp = client.get(f"/report/{analysis_id}")
    assert pdf_resp.status_code == 200
    assert pdf_resp.mimetype == "application/pdf"
    assert pdf_resp.data.startswith(b"%PDF-")
    assert len(pdf_resp.data) > 5000

    # Unknown analysis_id returns 404 JSON
    missing = client.get("/report/0000000000000000")
    assert missing.status_code == 404


def test_flask_api_info_and_result_charts() -> None:
    reg = _make_registry(with_unet=False)
    app = create_app(load_models=False, registry=reg)
    client = app.test_client()

    info_resp = client.get("/api/info")
    assert info_resp.status_code == 200
    info = info_resp.get_json()
    assert info["project_name"] == "Trustworthy Brain Tumor Analysis"
    assert "available_charts" in info

    # Disallowed category or traversal must fail with 404
    assert client.get("/results/models/best_classifier.pt").status_code == 404
    assert client.get("/results/charts/../../config.yaml").status_code == 404

    # Real saved chart serves cleanly if present
    chart_url = info["available_charts"].get("model_comparison")
    if chart_url:
        c_resp = client.get(chart_url)
        assert c_resp.status_code == 200
        assert c_resp.mimetype == "image/png"
        assert c_resp.data.startswith(b"\x89PNG")


def test_flask_curated_samples_and_ground_truth_separation() -> None:
    reg = _make_registry(with_unet=True)
    app = create_app(load_models=False, registry=reg)
    client = app.test_client()

    # Unknown sample ID must return 404 (never expose arbitrary paths)
    assert client.post("/api/samples/../../etc/passwd/analyze").status_code == 404
    assert client.post("/api/samples/nonexistent_sample/analyze").status_code == 404

    s_resp = client.get("/api/samples")
    assert s_resp.status_code == 200
    samples = s_resp.get_json()["samples"]
    if not samples:
        pytest.skip("Preprocessed dataset cache not present for curated samples")

    assert len(samples) == 6
    first_id = samples[0]["sample_id"]
    a_resp = client.post(f"/api/samples/{first_id}/analyze")
    assert a_resp.status_code == 200
    adata = a_resp.get_json()
    assert adata["is_sample"] is True
    assert adata["ground_truth_image"].startswith("data:image/png;base64,")
    assert adata["heatmap_image"].startswith("data:image/png;base64,")
    assert adata["outline_image"].startswith("data:image/png;base64,")

    # Arbitrary upload must NEVER include fabricated ground_truth_image
    png_bytes = _make_png_bytes()
    u_resp = client.post(
        "/predict",
        data={"image": (io.BytesIO(png_bytes), "custom_upload.png")},
        content_type="multipart/form-data",
    )
    assert u_resp.status_code == 200
    udata = u_resp.get_json()
    assert udata.get("ground_truth_image") is None


