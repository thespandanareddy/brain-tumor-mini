"""Phase 1 tests: reproducibility utilities, config hashing, provenance metadata, and /api/info."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app
from models import CustomCNN
from utils.repro import config_hash, set_all_seeds, write_metrics_json


def test_seeds_make_forward_passes_identical() -> None:
    set_all_seeds(1234)
    m1 = CustomCNN(num_classes=3, in_channels=1).eval()
    x1 = torch.randn(2, 1, 128, 128)
    with torch.no_grad():
        y1 = m1(x1)

    set_all_seeds(1234)
    m2 = CustomCNN(num_classes=3, in_channels=1).eval()
    x2 = torch.randn(2, 1, 128, 128)
    with torch.no_grad():
        y2 = m2(x2)

    assert torch.equal(x1, x2)
    assert torch.equal(y1, y2)


def test_config_hash_stability_and_sensitivity() -> None:
    cfg_a = {"b": 2, "a": {"y": 10, "x": 20}}
    cfg_b = {"a": {"x": 20, "y": 10}, "b": 2}
    cfg_c = {"a": {"x": 21, "y": 10}, "b": 2}

    h_a = config_hash(cfg_a)
    h_b = config_hash(cfg_b)
    h_c = config_hash(cfg_c)

    assert len(h_a) == 64
    assert h_a == h_b
    assert h_a != h_c


def test_write_metrics_json_adds_provenance_keys(tmp_path: Path) -> None:
    out_file = tmp_path / "sample_metrics.json"
    cfg = {"project": {"random_seed": 77}}
    payload = {"accuracy": 0.9062, "n": 480}

    written = write_metrics_json(out_file, payload, config=cfg, script="unit_test.py")
    assert out_file.exists()

    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    for key in ("config_hash", "seed", "timestamp_utc", "git_commit", "script"):
        assert key in loaded
        assert loaded[key] == written[key]

    assert loaded["accuracy"] == 0.9062
    assert loaded["n"] == 480
    assert loaded["seed"] == 77
    assert loaded["script"] == "unit_test.py"
    assert loaded["config_hash"] == config_hash(cfg)


def test_existing_metrics_load_in_api_info() -> None:
    eval_path = PROJECT_ROOT / "results" / "metrics" / "evaluation_summary.json"
    expected_eval = json.loads(eval_path.read_text(encoding="utf-8"))
    app = create_app(load_models=False)
    client = app.test_client()
    resp = client.get("/api/info")
    assert resp.status_code == 200
    data = resp.get_json()
    assert (
        data["evaluation_summary"]["patient_wise"]["custom_cnn"]["slice_level"]["accuracy"]
        == expected_eval["patient_wise"]["custom_cnn"]["slice_level"]["accuracy"]
    )
    assert (
        data["evaluation_summary"]["patient_wise"]["mobilenet_v2"]["slice_level"]["accuracy"]
        == expected_eval["patient_wise"]["mobilenet_v2"]["slice_level"]["accuracy"]
    )
