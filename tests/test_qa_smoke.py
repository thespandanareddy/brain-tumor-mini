"""Phase 14: End-to-end QA smoke, security, offline, OOD rejection, and API-vs-JSON consistency tests."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app import create_app

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "app" / "static"
METRICS_DIR = ROOT / "results" / "metrics"


@pytest.fixture(scope="module")
def light_client():
    """Fast Flask test client without loading PyTorch weights (for routes & read-only APIs)."""
    flask_app = create_app(load_models=False)
    flask_app.config["TESTING"] = True
    return flask_app.test_client()


@pytest.fixture(scope="module")
def full_client():
    """Full Flask test client with real trained classifier, U-Net, temperature, and OOD gate."""
    flask_app = create_app(load_models=True)
    flask_app.config["TESTING"] = True
    return flask_app.test_client()


def test_all_page_and_api_routes_return_200(light_client):
    """Smoke test requesting every HTML page route, JS asset, and read-only API route."""
    routes = [
        "/",
        "/design-system.html",
        "/static/css/tokens.css",
        "/static/css/base.css",
        "/static/css/components.css",
        "/static/css/viewer.css",
        "/static/css/print.css",
        "/static/icons/sprite.svg",
        "/static/js/main.js",
        "/static/js/api.js",
        "/static/js/store.js",
        "/static/js/router.js",
        "/static/js/ui.js",
        "/static/js/viewer.js",
        "/static/js/charts.js",
        "/static/js/views/home.js",
        "/static/js/views/analysis.js",
        "/static/js/views/how_it_works.js",
        "/api/health",
        "/api/hero-sample",
        "/api/info",
        "/api/summary",
        "/api/cv",
        "/api/calibration",
        "/api/explainability",
        "/api/robustness",
        "/api/failures",
        "/api/model-card",
        "/api/edge-benchmark",
        "/api/samples",
        "/api/patient-cases",
    ]
    for r in routes:
        resp = light_client.get(r)
        assert resp.status_code == 200, f"Route {r} returned {resp.status_code}"


def test_api_values_match_saved_metrics_json_exactly(light_client):
    """Compare 12+ values returned by API routes directly against results/metrics/*.json files."""
    eval_sum = json.loads((METRICS_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
    eval_ci = json.loads((METRICS_DIR / "evaluation_ci.json").read_text(encoding="utf-8"))
    cv_json = json.loads((METRICS_DIR / "cv_summary.json").read_text(encoding="utf-8"))
    cal_json = json.loads((METRICS_DIR / "calibration.json").read_text(encoding="utf-8"))
    seg_json = json.loads((METRICS_DIR / "segmentation_comparison.json").read_text(encoding="utf-8"))
    exp_json = json.loads((METRICS_DIR / "explainability_comparison.json").read_text(encoding="utf-8"))
    agree_json = json.loads((METRICS_DIR / "agreement_v2.json").read_text(encoding="utf-8"))
    ood_json = json.loads((METRICS_DIR / "ood_gate.json").read_text(encoding="utf-8"))
    fail_json = json.loads((METRICS_DIR / "failure_cases.json").read_text(encoding="utf-8"))
    edge_json = json.loads((METRICS_DIR / "edge_benchmark.json").read_text(encoding="utf-8"))

    api_sum = light_client.get("/api/summary").get_json()
    api_cv = light_client.get("/api/cv").get_json()["cv_summary"]
    api_cal = light_client.get("/api/calibration").get_json()["calibration"]
    api_exp = light_client.get("/api/explainability").get_json()
    api_rob = light_client.get("/api/robustness").get_json()
    api_fail = light_client.get("/api/failures").get_json()["failure_cases"]
    api_edge = light_client.get("/api/edge-benchmark").get_json()["edge_benchmark"]

    # 1-4. Holdout slice & patient accuracy + bootstrap CI bounds
    assert api_sum["evaluation_summary"]["patient_wise"]["custom_cnn"]["slice_level"]["accuracy"] == eval_sum["patient_wise"]["custom_cnn"]["slice_level"]["accuracy"]
    assert api_sum["evaluation_summary"]["patient_wise"]["custom_cnn"]["patient_level"]["accuracy"] == eval_sum["patient_wise"]["custom_cnn"]["patient_level"]["accuracy"]
    assert api_sum["evaluation_ci"]["models"]["custom_cnn"]["patient_level"]["accuracy"]["lower"] == eval_ci["models"]["custom_cnn"]["patient_level"]["accuracy"]["lower"]
    assert api_sum["evaluation_ci"]["models"]["mobilenet_v2"]["slice_level"]["macro_f1"]["point"] == eval_ci["models"]["mobilenet_v2"]["slice_level"]["macro_f1"]["point"]
    # 5-6. 5-fold CV means
    assert api_cv["models"]["custom_cnn"]["summary"]["slice_accuracy_mean"] == cv_json["models"]["custom_cnn"]["summary"]["slice_accuracy_mean"]
    assert api_cv["models"]["custom_cnn"]["summary"]["patient_accuracy_mean"] == cv_json["models"]["custom_cnn"]["summary"]["patient_accuracy_mean"]
    # 7-8. Calibration temperature & ECE
    assert api_cal["temperature_fit"]["temperature"] == cal_json["temperature_fit"]["temperature"]
    assert api_cal["test_after"]["ece"] == cal_json["test_after"]["ece"]
    # 9. Segmentation promoted test Dice
    assert api_sum["segmentation_comparison"]["selected_test_dice"] == seg_json["selected_test_dice"]
    # 10-11. Explainability faithfulness & Agreement v2 error-rate ratio
    assert api_exp["explainability_comparison"]["test_metrics"]["custom_cnn"]["hirescam"]["faithfulness_score"] == exp_json["test_metrics"]["custom_cnn"]["hirescam"]["faithfulness_score"]
    assert api_exp["agreement_v2"]["test_energy_summary"]["error_rate_ratio"] == agree_json["test_energy_summary"]["error_rate_ratio"]
    # 12. OOD gate test ID acceptance
    assert api_rob["ood_gate"]["test_id"]["acceptance_rate_percent"] == ood_json["test_id"]["acceptance_rate_percent"]
    # 13. Failures patient & slice counts
    assert api_fail["summary"]["misclassified_patient_count"] == fail_json["summary"]["misclassified_patient_count"]
    assert len(api_fail["misclassified_patients"]) == fail_json["summary"]["misclassified_patient_count"]
    # 14. Edge ONNX Runtime latency
    assert api_edge["models"]["custom_cnn"]["onnxruntime"]["latencies"]["4_threads"]["median_ms"] == edge_json["models"]["custom_cnn"]["onnxruntime"]["latencies"]["4_threads"]["median_ms"]


def test_frontend_security_no_unsafe_dom_sinks():
    """Zero innerHTML, outerHTML, insertAdjacentHTML, eval, new Function, or document.write in app/static/js."""
    forbidden = [
        r"\binnerHTML\b",
        r"\bouterHTML\b",
        r"\binsertAdjacentHTML\b",
        r"\beval\s*\(",
        r"\bnew\s+Function\b",
        r"\bdocument\.write\b",
    ]
    for path in (STATIC_DIR / "js").rglob("*.js"):
        src = path.read_text(encoding="utf-8")
        for pat in forbidden:
            assert re.search(pat, src) is None, f"Forbidden pattern {pat} found in {path}"


def test_frontend_offline_zero_external_urls():
    """Zero external http:// or https:// URLs in app/static/ (excluding standard SVG/XLink xmlns)."""
    allowed = {"http://www.w3.org/2000/svg", "http://www.w3.org/1999/xlink"}
    url_re = re.compile(r"https?://[^\s'\"`<>()]+")
    for path in STATIC_DIR.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".html", ".css", ".js", ".svg"}:
            continue
        txt = path.read_text(encoding="utf-8")
        for m in url_re.finditer(txt):
            u = m.group(0).rstrip(".,;:")
            assert u in allowed, f"External URL {u} found in {path}"


def test_live_ood_gate_rejects_blank_and_noise_without_tumor_label(full_client):
    """Real loaded InputGate rejects blank and uniform-noise PNGs and hides all tumor labels."""
    # 1. Blank constant PNG -> rejected by quality check
    buf_blank = io.BytesIO()
    Image.fromarray(np.full((128, 128), 120, dtype=np.uint8), mode="L").save(buf_blank, format="PNG")
    buf_blank.seek(0)
    resp_b = full_client.post("/predict", data={"image": (buf_blank, "blank.png")}, content_type="multipart/form-data")
    assert resp_b.status_code == 200
    jb = resp_b.get_json()
    assert jb["status"] == "rejected"
    assert jb["label"] is None
    assert jb["probabilities"] is None
    assert jb["hud"] is None
    assert jb["gate"]["accepted"] is False
    assert isinstance(jb["inference_ms"], (int, float))

    # 2. Uniform random noise PNG -> rejected by Mahalanobis OOD gate
    rng = np.random.default_rng(123)
    noise = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
    buf_noise = io.BytesIO()
    Image.fromarray(noise, mode="L").save(buf_noise, format="PNG")
    buf_noise.seek(0)
    resp_n = full_client.post("/predict", data={"image": (buf_noise, "noise.png")}, content_type="multipart/form-data")
    assert resp_n.status_code == 200
    jn = resp_n.get_json()
    assert jn["status"] == "rejected"
    assert jn["label"] is None
    assert jn["probabilities"] is None
    assert jn["hud"] is None
    assert jn["gate"]["accepted"] is False


def test_live_curated_patient_case_end_to_end(full_client):
    """End-to-end curated glioma patient case returns slices, ground truth, and multi-page PDF."""
    cases = full_client.get("/api/patient-cases").get_json()["cases"]
    glioma_case = next((c for c in cases if c["true_label"] == "glioma"), cases[0])
    resp = full_client.post(f"/api/patient-cases/{glioma_case['case_id']}/analyze")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["is_patient_case"] is True
    assert data["is_sample"] is True
    assert data["true_label"] == glioma_case["true_label"]
    assert len(data["slices"]) == glioma_case["n_slices"]
    assert data["slices"][0]["ground_truth_rgba"].startswith("data:image/png;base64,")

    # Verify high-resolution radiological viewer outputs (512x512 multi-slice, 768x768 single sample)
    import base64
    for layer_key in ("original_image", "ground_truth_rgba"):
        raw_png = base64.b64decode(data["slices"][0][layer_key].split(",", 1)[1])
        with Image.open(io.BytesIO(raw_png)) as im:
            assert im.size == (512, 512), f"Expected 512x512 for {layer_key}, got {im.size}"

    samples = full_client.get("/api/samples").get_json()["samples"]
    glioma_sample = next((s for s in samples if s["true_label"] == "glioma"), samples[0])
    s_resp = full_client.post(f"/api/samples/{glioma_sample['sample_id']}/analyze")
    assert s_resp.status_code == 200
    s_data = s_resp.get_json()
    assert s_data["hud"] is not None
    assert s_data["hud"]["detected"] is True
    assert s_data["hud"]["source"] == "segmentation"
    assert s_data["hud"]["major_axis"]["length_mm"] > 0
    assert s_data["hud"]["area_cm2"] > 0
    assert len(s_data["hud"]["contour_norm"]) >= 4
    for layer_key in ("original_image", "heatmap_rgba", "outline_rgba", "ground_truth_rgba"):
        raw_png = base64.b64decode(s_data[layer_key].split(",", 1)[1])
        with Image.open(io.BytesIO(raw_png)) as im:
            assert im.size == (768, 768), f"Expected 768x768 for sample {layer_key}, got {im.size}"

    pdf_resp = full_client.get(f"/report/{data['analysis_id']}")
    assert pdf_resp.status_code == 200
    assert pdf_resp.data.startswith(b"%PDF-")

    json_resp = full_client.get(f"/report/{data['analysis_id']}.json")
    assert json_resp.status_code == 200
    j_exp = json_resp.get_json()
    assert "disclaimer" in j_exp
    assert "config_hash" in j_exp


def test_every_misclassified_patient_appears_in_failures_api(light_client):
    """Every misclassified test patient from the active model confusion matrix appears in /api/failures."""
    api_sum = light_client.get("/api/summary").get_json()
    eval_sum = api_sum["evaluation_summary"]
    fail_data = light_client.get("/api/failures").get_json()["failure_cases"]
    active_clf = (
        fail_data.get("model_name")
        or (api_sum.get("best_classifier_meta") or {}).get("selected_model")
        or "custom_cnn"
    )
    cm_pat = eval_sum["patient_wise"][active_clf]["patient_level"]["confusion_matrix"]
    total = sum(sum(r) for r in cm_pat)
    diag = sum(cm_pat[i][i] for i in range(len(cm_pat)))
    expected_errors = total - diag

    assert len(fail_data["misclassified_patients"]) == expected_errors
    for item in fail_data["misclassified_patients"]:
        fig_resp = light_client.get(item["figure_url"])
        assert fig_resp.status_code == 200
        assert fig_resp.data[:8] == b"\x89PNG\r\n\x1a\n"


def test_updated_augmented_checkpoints_load_and_infer_in_flask(full_client):
    """Verify both retrained augmented checkpoints load cleanly and Flask serves the promoted model."""
    import torch
    from data_prep import load_config, prepare_classifier_tensor
    from evaluate import load_trained_classifier

    cfg = load_config()
    models_dir = ROOT / "results" / "models"
    best_meta = json.loads((models_dir / "best_classifier_meta.json").read_text(encoding="utf-8"))
    expected_active = best_meta["selected_model"]

    # 1. Both Custom CNN and MobileNetV2 checkpoints exist, carry augmentation metadata,
    #    preserve exact architectures, and run clean forward inference.
    expected_params = {"custom_cnn": 360051, "mobilenet_v2": 2388227}
    for model_name, ckpt_file, in_ch in (
        ("custom_cnn", models_dir / "custom_cnn_patient_best.pt", 1),
        ("mobilenet_v2", models_dir / "mobilenet_v2_patient_best.pt", 3),
    ):
        assert ckpt_file.is_file(), f"Missing updated checkpoint {ckpt_file}"
        model, ckpt = load_trained_classifier(ckpt_file, cfg, torch.device("cpu"))
        assert ckpt["model_name"] == model_name
        assert ckpt.get("augmentation_cfg", {}).get("enabled") is True
        total_params = sum(p.numel() for p in model.parameters())
        assert total_params == expected_params[model_name], (
            f"{model_name} architecture param count drifted: {total_params} != {expected_params[model_name]}"
        )
        dummy = prepare_classifier_tensor(np.full((128, 128), 0.5, dtype=np.float32), in_channels=in_ch).unsqueeze(0)
        with torch.no_grad():
            logits = model(dummy)
        assert logits.shape == (1, 3)
        assert torch.isfinite(logits).all()

    # 2. Flask health reports the promoted updated model, OOD gate, U-Net, and calibration temperature.
    health = full_client.get("/api/health").get_json()
    assert health["classifier_loaded"] is True
    assert health["classifier_name"] == expected_active
    assert health["unet_loaded"] is True
    assert health["ood_gate_loaded"] is True
    assert health["temperature_loaded"] is True

    # 3. All 4 CAM methods work end-to-end on the newly loaded Flask classifier.
    samples = full_client.get("/api/samples").get_json()["samples"]
    glioma_sample = next((s for s in samples if s["true_label"] == "glioma"), samples[0])
    sid = glioma_sample["sample_id"]
    for cam in ("gradcam", "hirescam", "gradcam_pp", "eigencam"):
        resp = full_client.post(f"/api/samples/{sid}/analyze?method={cam}")
        assert resp.status_code == 200
        payload = resp.get_json()
        assert payload["model_name"] == expected_active
        assert payload["explanation_method"] == cam
        assert payload["status"] in ("confident", "unsure")
        assert payload["label"] in ("meningioma", "glioma", "pituitary")
        assert payload["heatmap_rgba"].startswith("data:image/png;base64,")
