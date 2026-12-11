"""Phase 15: Automated metric-consistency verifier across JSON, Flask API, and Markdown docs.

Verifies that key numeric claims in README.md, docs/RESULTS.md, docs/VIVA.md,
docs/DEMO_SCRIPT.md, and live Flask /api/* responses match results/metrics/*.json exactly.
Exits non-zero on ANY mismatch.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import create_app

METRICS_DIR = ROOT / "results" / "metrics"


def _load(name: str) -> dict:
    return json.loads((METRICS_DIR / name).read_text(encoding="utf-8"))


def main() -> int:
    ds = _load("dataset_statistics.json")
    eval_sum = _load("evaluation_summary.json")
    eval_ci = _load("evaluation_ci.json")
    mcn = _load("mcnemar.json")
    leak = _load("leakage_comparison.json")
    cv = _load("cv_summary.json")
    cal = _load("calibration.json")
    conf = _load("confidence_analysis.json")
    exp = _load("explainability_comparison.json")
    agree = _load("agreement_v2.json")
    seg = _load("segmentation_comparison.json")
    rob = _load("robustness.json")
    ood = _load("ood_gate.json")
    fail = _load("failure_cases.json")
    edge = _load("edge_benchmark.json")
    best_meta_path = ROOT / "results" / "models" / "best_classifier_meta.json"
    active_clf = (
        json.loads(best_meta_path.read_text(encoding="utf-8")).get("selected_model", "custom_cnn")
        if best_meta_path.is_file()
        else "custom_cnn"
    )

    # Canonical strings derived strictly from results/metrics/*.json
    act_sl_acc = f"{eval_sum['patient_wise'][active_clf]['slice_level']['accuracy'] * 100:.2f}%"
    act_pt_acc = f"{eval_sum['patient_wise'][active_clf]['patient_level']['accuracy'] * 100:.2f}%"
    act_pt_f1 = f"{eval_sum['patient_wise'][active_clf]['patient_level']['macro_f1'] * 100:.2f}%"
    cnn_sl_acc = f"{eval_sum['patient_wise']['custom_cnn']['slice_level']['accuracy'] * 100:.2f}%"
    cnn_pt_acc = f"{eval_sum['patient_wise']['custom_cnn']['patient_level']['accuracy'] * 100:.2f}%"
    cnn_pt_f1 = f"{eval_sum['patient_wise']['custom_cnn']['patient_level']['macro_f1'] * 100:.2f}%"
    cv_sl_acc = f"{cv['models']['custom_cnn']['summary']['slice_accuracy_mean'] * 100:.2f}%"
    cv_pt_acc = f"{cv['models']['custom_cnn']['summary']['patient_accuracy_mean'] * 100:.2f}%"
    leak_pct = f"{leak['leakage_stats']['test_patient_leakage_percent']}%"
    mcn_sl_p = f"{mcn['slice_level']['p_value']:.4f}"
    temp_4 = f"{cal['temperature_fit']['temperature']:.4f}"
    ece_after = f"{cal['test_after']['ece']:.5f}"
    conf_acc = f"{conf['test_slice_level_at_selected_threshold']['confident_accuracy'] * 100:.2f}%"
    seg_dice = f"{seg['selected_test_dice']:.4f}"
    seg_hd95 = f"{seg['selected_test_hd95_px']}"
    hires_faith = f"{exp['test_metrics']['custom_cnn']['hirescam']['faithfulness_score']:.4f}"
    agree_ratio = f"{agree['test_energy_summary']['error_rate_ratio']:.2f}x"
    ood_id_acc = f"{ood['test_id']['acceptance_rate_percent']}%"
    act_ort_ms = f"{edge['models'][active_clf]['onnxruntime']['latencies']['4_threads']['median_ms']:.2f} ms"
    cnn_ort_ms = f"{edge['models']['custom_cnn']['onnxruntime']['latencies']['4_threads']['median_ms']:.2f} ms"
    noise_worst = f"{min(rob['models'][active_clf]['perturbations']['gaussian_noise'], key=lambda x: x['slice_accuracy'])['slice_accuracy'] * 100:.2f}%"

    doc_expectations = {
        "README.md": [
            (f"Active ({active_clf}) slice acc", act_sl_acc),
            (f"Active ({active_clf}) patient acc", act_pt_acc),
            (f"Active ({active_clf}) patient F1", act_pt_f1),
            ("CustomCNN slice acc", cnn_sl_acc),
            ("CustomCNN patient acc", cnn_pt_acc),
            ("CustomCNN patient F1", cnn_pt_f1),
            ("5-fold CV slice acc", cv_sl_acc),
            ("5-fold CV patient acc", cv_pt_acc),
            ("Calibration T", temp_4),
            ("Test ECE after", ece_after),
            ("Confident slice acc", conf_acc),
            ("EncoderUNet test Dice", seg_dice),
            ("EncoderUNet test HD95", seg_hd95),
            ("HiResCAM faithfulness", hires_faith),
            ("OOD test ID accept", ood_id_acc),
            (f"Active ({active_clf}) ONNX 4T latency", act_ort_ms),
            ("CustomCNN ONNX 4T latency", cnn_ort_ms),
            ("Noise worst slice acc", noise_worst),
        ],
        "docs/RESULTS.md": [
            ("Dataset valid images", str(ds["total_valid_images"])),
            (f"Active ({active_clf}) slice acc", act_sl_acc),
            (f"Active ({active_clf}) patient acc", act_pt_acc),
            ("CustomCNN slice acc", cnn_sl_acc),
            ("CustomCNN patient acc", cnn_pt_acc),
            ("McNemar slice p", mcn_sl_p),
            ("Leakage overlap %", leak_pct),
            ("5-fold CV patient acc", cv_pt_acc),
            ("Test ECE after", ece_after),
            ("HiResCAM faithfulness", hires_faith),
            ("Agreement v2 ratio", agree_ratio),
            ("EncoderUNet test Dice", seg_dice),
            ("OOD test ID accept", ood_id_acc),
            ("Misclassified patients", f"{fail['summary']['misclassified_patient_count']} / {fail['summary']['total_test_patients']}"),
            (f"Active ({active_clf}) ONNX 4T median", f"{edge['models'][active_clf]['onnxruntime']['latencies']['4_threads']['median_ms']:.2f}"),
            ("CustomCNN ONNX 4T median", f"{edge['models']['custom_cnn']['onnxruntime']['latencies']['4_threads']['median_ms']:.2f}"),
        ],
        "docs/VIVA.md": [
            ("Leakage overlap %", leak_pct),
            (f"Active ({active_clf}) slice acc", act_sl_acc),
            (f"Active ({active_clf}) patient acc", act_pt_acc),
            ("CustomCNN slice acc", cnn_sl_acc),
            ("CustomCNN patient acc", cnn_pt_acc),
            ("5-fold CV patient acc", cv_pt_acc),
            ("McNemar slice p", mcn_sl_p),
            ("Calibration T", temp_4),
            ("Test ECE after", ece_after),
            ("Confident slice acc", conf_acc),
            ("HiResCAM faithfulness", hires_faith),
            ("Agreement v2 ratio", agree_ratio),
            ("EncoderUNet test Dice", seg_dice),
            ("EncoderUNet test HD95", seg_hd95),
            ("OOD test ID accept", ood_id_acc),
            (f"Active ({active_clf}) ONNX 4T latency", act_ort_ms),
            ("CustomCNN ONNX 4T latency", cnn_ort_ms),
            ("Noise worst slice acc", noise_worst),
        ],
        "docs/DEMO_SCRIPT.md": [
            (f"Active ({active_clf}) slice acc", act_sl_acc),
            (f"Active ({active_clf}) patient acc", act_pt_acc),
            ("CustomCNN slice acc", cnn_sl_acc),
            ("CustomCNN patient acc", cnn_pt_acc),
            ("Leakage overlap %", leak_pct),
            ("5-fold CV patient acc", cv_pt_acc),
            ("HiResCAM faithfulness", hires_faith),
            ("Agreement v2 ratio", agree_ratio),
            ("EncoderUNet test Dice", seg_dice),
            ("OOD test ID accept", ood_id_acc),
            (f"Active ({active_clf}) ONNX 4T latency", act_ort_ms),
            ("CustomCNN ONNX 4T latency", cnn_ort_ms),
        ],
    }

    mismatches: list[str] = []
    checks_passed = 0

    print("NeuroScan AI — Phase 15 Metric Consistency Audit")
    print("-" * 72)

    # 1. Document checks
    for rel_path, pairs in doc_expectations.items():
        p = ROOT / rel_path
        if not p.is_file():
            mismatches.append(f"Missing document: {rel_path}")
            continue
        text = p.read_text(encoding="utf-8")
        doc_fail = 0
        for label, expected in pairs:
            if expected in text:
                checks_passed += 1
            else:
                doc_fail += 1
                mismatches.append(f"[{rel_path}] Expected '{expected}' for '{label}' not found.")
        print(f"  {rel_path:28s} : {'PASS' if doc_fail == 0 else f'FAIL ({doc_fail})'} ({len(pairs)} claims checked)")

    # 2. Live API / Overview data checks against JSON
    client = create_app(load_models=False).test_client()
    api_sum = client.get("/api/summary").get_json()
    api_cv = client.get("/api/cv").get_json()["cv_summary"]
    api_cal = client.get("/api/calibration").get_json()["calibration"]
    api_exp = client.get("/api/explainability").get_json()
    api_rob = client.get("/api/robustness").get_json()
    api_fail = client.get("/api/failures").get_json()["failure_cases"]
    api_edge = client.get("/api/edge-benchmark").get_json()["edge_benchmark"]

    api_pairs = [
        (f"API /summary {active_clf} slice acc", api_sum["evaluation_summary"]["patient_wise"][active_clf]["slice_level"]["accuracy"], eval_sum["patient_wise"][active_clf]["slice_level"]["accuracy"]),
        (f"API /summary {active_clf} patient acc", api_sum["evaluation_summary"]["patient_wise"][active_clf]["patient_level"]["accuracy"], eval_sum["patient_wise"][active_clf]["patient_level"]["accuracy"]),
        ("API /summary custom_cnn slice acc", api_sum["evaluation_summary"]["patient_wise"]["custom_cnn"]["slice_level"]["accuracy"], eval_sum["patient_wise"]["custom_cnn"]["slice_level"]["accuracy"]),
        ("API /summary custom_cnn patient acc", api_sum["evaluation_summary"]["patient_wise"]["custom_cnn"]["patient_level"]["accuracy"], eval_sum["patient_wise"]["custom_cnn"]["patient_level"]["accuracy"]),
        (f"API /summary {active_clf} patient CI lower", api_sum["evaluation_ci"]["models"][active_clf]["patient_level"]["accuracy"]["lower"], eval_ci["models"][active_clf]["patient_level"]["accuracy"]["lower"]),
        ("API /cv patient acc mean", api_cv["models"]["custom_cnn"]["summary"]["patient_accuracy_mean"], cv["models"]["custom_cnn"]["summary"]["patient_accuracy_mean"]),
        ("API /calibration test ECE after", api_cal["test_after"]["ece"], cal["test_after"]["ece"]),
        ("API /explainability hirescam faith", api_exp["explainability_comparison"]["test_metrics"]["custom_cnn"]["hirescam"]["faithfulness_score"], exp["test_metrics"]["custom_cnn"]["hirescam"]["faithfulness_score"]),
        ("API /explainability agreement ratio", api_exp["agreement_v2"]["test_energy_summary"]["error_rate_ratio"], agree["test_energy_summary"]["error_rate_ratio"]),
        ("API /robustness OOD ID accept", api_rob["ood_gate"]["test_id"]["acceptance_rate_percent"], ood["test_id"]["acceptance_rate_percent"]),
        ("API /failures misclassified patients", api_fail["summary"]["misclassified_patient_count"], fail["summary"]["misclassified_patient_count"]),
        (f"API /edge-benchmark {active_clf} ONNX 4T ms", api_edge["models"][active_clf]["onnxruntime"]["latencies"]["4_threads"]["median_ms"], edge["models"][active_clf]["onnxruntime"]["latencies"]["4_threads"]["median_ms"]),
        ("API /edge-benchmark custom_cnn ONNX 4T ms", api_edge["models"]["custom_cnn"]["onnxruntime"]["latencies"]["4_threads"]["median_ms"], edge["models"]["custom_cnn"]["onnxruntime"]["latencies"]["4_threads"]["median_ms"]),
    ]

    api_fail_cnt = 0
    for label, actual, expected in api_pairs:
        if actual == expected:
            checks_passed += 1
        else:
            api_fail_cnt += 1
            mismatches.append(f"[{label}] API returned {actual!r} != JSON {expected!r}")
    print(f"  {'Live Flask /api/* endpoints':28s} : {'PASS' if api_fail_cnt == 0 else f'FAIL ({api_fail_cnt})'} ({len(api_pairs)} claims checked)")

    print("-" * 72)
    print(f"Total consistency checks passed: {checks_passed} | Mismatches: {len(mismatches)}")
    for m in mismatches:
        print(f"  MISMATCH -> {m}")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
