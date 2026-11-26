"""Phase 8 tests: Backend v2 endpoints, patient-case batching, curated cases, magic bytes, and multi-page PDF."""

from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import ModelRegistry, create_app, validate_magic_bytes
from data_prep import load_config
from explain import create_cam
from models import CustomCNN, LightUNet


def _make_png(seed: int = 1, size: tuple[int, int] = (128, 128)) -> bytes:
    arr = np.random.default_rng(seed).integers(0, 256, size=size, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _make_test_registry(with_unet: bool = True) -> ModelRegistry:
    cfg = load_config()
    reg = ModelRegistry(cfg, load_models=False)
    reg.classifier = CustomCNN(num_classes=3, in_channels=1).eval()
    reg.classifier_name = "custom_cnn"
    reg.in_channels = 1
    reg.explanation_method = "hirescam"
    reg.gradcam = create_cam("hirescam", reg.classifier)
    reg.confidence_threshold = 0.70
    reg.temperature = 1.4
    if with_unet:
        reg.unet = LightUNet(in_channels=1, out_channels=1, base_channels=12).eval()
        reg.unet_name = "light_unet"
        reg.agreement_threshold = 0.002
        reg.agreement_energy_threshold = 0.02
    return reg


def test_all_readonly_api_v2_endpoints_return_200() -> None:
    app = create_app(load_models=False, registry=_make_test_registry())
    client = app.test_client()

    routes_and_keys = [
        ("/api/health", "status"),
        ("/api/summary", "config_hash"),
        ("/api/cv", "cv_summary"),
        ("/api/calibration", "calibration"),
        ("/api/explainability", "explainability_comparison"),
        ("/api/robustness", "robustness"),
        ("/api/failures", "failure_cases"),
        ("/api/model-card", "model_card"),
        ("/api/edge-benchmark", "edge_benchmark"),
        ("/api/patient-cases", "cases"),
    ]
    for route, key in routes_and_keys:
        resp = client.get(route)
        assert resp.status_code == 200, f"{route} returned {resp.status_code}"
        data = resp.get_json()
        assert key in data, f"{route} missing key {key}"


def test_predict_v2_fields_and_json_export() -> None:
    app = create_app(load_models=False, registry=_make_test_registry())
    client = app.test_client()

    resp = client.post(
        "/predict",
        data={"image": (io.BytesIO(_make_png(42)), "slice.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    d = resp.get_json()
    for key in (
        "gate",
        "calibrated_probabilities",
        "uncertainty",
        "status",
        "quantification",
        "explanation_method",
        "model_versions",
        "config_hash",
    ):
        assert key in d
    assert d["status"] in ("confident", "unsure", "rejected")
    assert d.get("ground_truth_image") is None

    # JSON export
    aid = d["analysis_id"]
    j_resp = client.get(f"/report/{aid}.json")
    assert j_resp.status_code == 200
    j_data = json.loads(j_resp.data.decode("utf-8"))
    assert "disclaimer" in j_data
    assert j_data["config_hash"] == d["config_hash"]


def test_patient_case_validation_mixed_files_and_multipage_pdf() -> None:
    app = create_app(load_models=False, registry=_make_test_registry())
    client = app.test_client()

    # Fewer than 2 files -> 400
    r_one = client.post(
        "/api/patient-case",
        data={"files": [(io.BytesIO(_make_png(1)), "only_one.png")]},
        content_type="multipart/form-data",
    )
    assert r_one.status_code == 400

    # Mixed batch: 2 valid PNGs + 1 corrupted file -> 200 with per-file error message!
    r_mix = client.post(
        "/api/patient-case",
        data={
            "files": [
                (io.BytesIO(_make_png(1)), "s1.png"),
                (io.BytesIO(b"corrupt_not_png_bytes"), "bad.png"),
                (io.BytesIO(_make_png(2)), "s2.png"),
            ]
        },
        content_type="multipart/form-data",
    )
    assert r_mix.status_code == 200
    pdata = r_mix.get_json()
    assert pdata["is_patient_case"] is True
    assert pdata["accepted_count"] == 2
    assert pdata["error_count"] == 1
    assert pdata["total_slices"] == 3
    assert pdata.get("ground_truth_image") is None
    assert all(s.get("ground_truth_image") is None for s in pdata["slices"])
    err_slice = [s for s in pdata["slices"] if s["status"] == "error"][0]
    assert "magic bytes" in err_slice["error"].lower() or "unable" in err_slice["error"].lower()

    # Multi-page PDF check (must start with %PDF and have >1 page)
    aid = pdata["analysis_id"]
    pdf_resp = client.get(f"/report/{aid}")
    assert pdf_resp.status_code == 200
    assert pdf_resp.data.startswith(b"%PDF-")
    page_count = len(re.findall(rb"/Type\s*/Page\b", pdf_resp.data))
    assert page_count >= 2, f"Expected multi-page patient PDF, got {page_count} page(s)"


def test_unknown_ids_path_traversal_and_magic_bytes() -> None:
    app = create_app(load_models=False, registry=_make_test_registry())
    client = app.test_client()

    assert client.post("/api/patient-cases/does_not_exist/analyze").status_code == 404
    assert client.get("/api/failures/does_not_exist/figure").status_code == 404
    assert client.get("/api/failures/../../config.yaml/figure").status_code == 404
    assert client.get("/report/0000000000000000.json").status_code == 404

    # Magic bytes spoofed extension test: text file renamed to .png
    ok, err = validate_magic_bytes(b"hello world plain text", "png")
    assert ok is False and err is not None

    ok_mat, _ = validate_magic_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 16, "mat")
    assert ok_mat is True


def test_curated_patient_cases_and_failure_figures_exist() -> None:
    app = create_app(load_models=False, registry=_make_test_registry())
    client = app.test_client()

    cases = client.get("/api/patient-cases").get_json()["cases"]
    if cases:
        assert len(cases) >= 6
        first_id = cases[0]["case_id"]
        resp = client.post(f"/api/patient-cases/{first_id}/analyze")
        assert resp.status_code == 200
        cdata = resp.get_json()
        assert cdata["is_sample"] is True
        assert cdata["slices"][0]["ground_truth_image"].startswith("data:image/png;base64,")

    fails = client.get("/api/failures").get_json()["failure_cases"]
    if fails and fails.get("misclassified_patients"):
        cid = fails["misclassified_patients"][0]["case_id"]
        f_resp = client.get(f"/api/failures/{cid}/figure")
        assert f_resp.status_code == 200
        assert f_resp.data.startswith(b"\x89PNG")
