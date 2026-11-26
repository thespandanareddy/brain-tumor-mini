"""Phase 7 tests: failure list matches confusion matrix and edge quantization/ONNX parity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark_edge import apply_dynamic_int8
from data_prep import load_config, resolve_path
from models import CustomCNN


def test_failure_list_matches_confusion_matrix_counts() -> None:
    cfg = load_config()
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    fail_path = metrics_dir / "failure_cases.json"
    if not fail_path.exists():
        pytest.skip("failure_cases.json not yet generated")

    data = json.loads(fail_path.read_text(encoding="utf-8"))
    pat_cm = np.asarray(data["confusion_matrices"]["patient_counts"], dtype=np.int64)
    slice_cm = np.asarray(data["confusion_matrices"]["slice_counts"], dtype=np.int64)

    expected_wrong_patients = int(pat_cm.sum() - np.trace(pat_cm))
    expected_wrong_slices = int(slice_cm.sum() - np.trace(slice_cm))

    assert len(data["misclassified_patients"]) == expected_wrong_patients
    assert len(data["misclassified_slices"]) == expected_wrong_slices
    assert data["summary"]["misclassified_patient_count"] == expected_wrong_patients
    assert data["summary"]["misclassified_slice_count"] == expected_wrong_slices


def test_dynamic_int8_and_optional_onnx_parity() -> None:
    model = CustomCNN(num_classes=3, in_channels=1).eval()
    x = torch.randn(4, 1, 128, 128)
    with torch.no_grad():
        fp32_out = model(x).numpy()

    q_model, q_info = apply_dynamic_int8(model)
    assert q_info["quantized_layer_count"] == 2
    with torch.no_grad():
        q_out = q_model(x).numpy()
    assert q_out.shape == (4, 3)
    assert np.all(np.isfinite(q_out))

    # If ONNX model & onnxruntime exist, verify numerical parity on a batch
    cfg = load_config()
    onnx_path = resolve_path(cfg["paths"]["models_dir"]) / "custom_cnn.onnx"
    if onnx_path.exists():
        try:
            import onnxruntime as ort
        except Exception:
            return
        from evaluate import load_trained_classifier
        real_model, _ = load_trained_classifier(
            resolve_path(cfg["paths"]["models_dir"]) / "custom_cnn_patient_best.pt",
            cfg,
            torch.device("cpu"),
        )
        with torch.no_grad():
            ref = real_model(x).numpy()
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        got = sess.run(None, {sess.get_inputs()[0].name: x.numpy().astype(np.float32)})[0]
        assert np.allclose(ref, got, atol=1e-4)
