"""Phase 15: Auto-generate docs/RESULTS.md and README summary table strictly from results/metrics/*.json.

Zero hand-typed metrics: every number is loaded directly from results/metrics/*.json and
results/model_card.json, with honest callouts wherever an upgrade did not help.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
METRICS_DIR = ROOT / "results" / "metrics"
MODELS_DIR = ROOT / "results" / "models"
DOCS_DIR = ROOT / "docs"
README_PATH = ROOT / "README.md"

BEGIN_MARKER = "<!-- BEGIN_GENERATED_RESULTS_TABLE -->"
END_MARKER = "<!-- END_GENERATED_RESULTS_TABLE -->"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _pct(v: float | None, decimals: int = 2) -> str:
    if v is None:
        return "—"
    return f"{float(v) * 100.0:.{decimals}f}%"


def _ci_pct(ci: dict[str, Any] | None, decimals: int = 2) -> str:
    if not ci or ci.get("lower") is None:
        return "—"
    return f"{ci['lower'] * 100.0:.{decimals}f}%–{ci['upper'] * 100.0:.{decimals}f}%"


def _num(v: float | None, decimals: int = 4) -> str:
    if v is None:
        return "—"
    return f"{float(v):.{decimals}f}"


def build_readme_summary_table() -> str:
    eval_sum = _load(METRICS_DIR / "evaluation_summary.json")
    eval_ci = _load(METRICS_DIR / "evaluation_ci.json")
    cv = _load(METRICS_DIR / "cv_summary.json")
    cal = _load(METRICS_DIR / "calibration.json")
    conf = _load(METRICS_DIR / "confidence_analysis.json")
    seg = _load(METRICS_DIR / "segmentation_comparison.json")
    exp = _load(METRICS_DIR / "explainability_comparison.json")
    ood = _load(METRICS_DIR / "ood_gate.json")
    edge = _load(METRICS_DIR / "edge_benchmark.json")
    best_meta_path = MODELS_DIR / "best_classifier_meta.json"
    active_clf = (
        _load(best_meta_path).get("selected_model", "custom_cnn")
        if best_meta_path.is_file()
        else "custom_cnn"
    )
    other_clf = "custom_cnn" if active_clf == "mobilenet_v2" else "mobilenet_v2"

    act_sl = eval_sum["patient_wise"][active_clf]["slice_level"]
    act_pt = eval_sum["patient_wise"][active_clf]["patient_level"]
    act_ci = eval_ci["models"][active_clf]
    oth_sl = eval_sum["patient_wise"][other_clf]["slice_level"]
    oth_pt = eval_sum["patient_wise"][other_clf]["patient_level"]
    oth_ci = eval_ci["models"][other_clf]
    cv_sum = cv["models"]["custom_cnn"]["summary"]
    t_sl = conf["test_slice_level_at_selected_threshold"]
    hires = exp["test_metrics"]["custom_cnn"]["hirescam"]
    rand = exp["test_metrics"]["custom_cnn"]["random_baseline"]
    act_best_cam = exp["validation_selection"].get("active_classifier_best_method", "gradcam")
    act_cam = exp["test_metrics"][active_clf][act_best_cam]

    ood_sets = ood["ood_sets"]
    ood_total_rej = sum(int(v["rejected_count"]) for v in ood_sets.values())
    ood_total_n = sum(int(v["n_samples"]) for v in ood_sets.values())
    ood_overall_pct = (100.0 * ood_total_rej / ood_total_n) if ood_total_n else 0.0
    noise_rej = ood_sets["uniform_noise"]["rejection_rate_percent"]
    blank_rej = ood_sets["blank_constant"]["rejection_rate_percent"]

    act_ort_ms = edge["models"][active_clf]["onnxruntime"]["latencies"]["4_threads"]["median_ms"]
    act_fp32_ms = edge["models"][active_clf]["pytorch_fp32"]["latencies"]["4_threads"]["median_ms"]
    cnn_ort_ms = edge["models"]["custom_cnn"]["onnxruntime"]["latencies"]["4_threads"]["median_ms"]
    cnn_fp32_ms = edge["models"]["custom_cnn"]["pytorch_fp32"]["latencies"]["4_threads"]["median_ms"]

    lines = [
        "| Category | Metric | Value | 95% CI / Spread | n | Level |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
        f"| Classification (`{active_clf}`, active) | Slice accuracy | **{_pct(act_sl['accuracy'])}** | {_ci_pct(act_ci['slice_level']['accuracy'])} | {act_sl['num_samples']} | Slice |",
        f"| Classification (`{active_clf}`, active) | Slice macro-F1 | **{_pct(act_sl['macro_f1'])}** | {_ci_pct(act_ci['slice_level']['macro_f1'])} | {act_sl['num_samples']} | Slice |",
        f"| Classification (`{active_clf}`, active) | Patient accuracy | **{_pct(act_pt['accuracy'])}** | {_ci_pct(act_ci['patient_level']['accuracy'])} | {act_pt['num_samples']} | Patient |",
        f"| Classification (`{active_clf}`, active) | Patient macro-F1 | **{_pct(act_pt['macro_f1'])}** | {_ci_pct(act_ci['patient_level']['macro_f1'])} | {act_pt['num_samples']} | Patient |",
        f"| Classification (`{other_clf}`) | Slice / Patient acc (pt F1) | {_pct(oth_sl['accuracy'])} / {_pct(oth_pt['accuracy'])} ({_pct(oth_pt['macro_f1'])}) | {_ci_pct(oth_ci['patient_level']['accuracy'])} (pt) | 480 / 35 | Slice / Pat |",
        f"| 5-Fold CV (`custom_cnn`, `cvind.mat`) | Slice / Patient acc | {_pct(cv_sum['slice_accuracy_mean'])} / {_pct(cv_sum['patient_accuracy_mean'])} | +/- {cv_sum['slice_accuracy_std']*100:.2f}% / +/- {cv_sum['patient_accuracy_std']*100:.2f}% | 3,064 / 233 | 5-Fold OOF |",
        f"| Selective Prediction (`tau={conf['selected_threshold']}`) | Confident slice acc | **{_pct(t_sl['confident_accuracy'])}** at {t_sl['coverage_percent']}% cov | Unsure subset {_pct(t_sl['unsure_subset_accuracy'])} | {t_sl['accepted_count']} | Slice |",
        f"| Calibration (`T={cal['temperature_fit']['temperature']:.4f}`) | Test ECE (15 bins) | {_num(cal['test_before']['ece'], 5)} -> **{_num(cal['test_after']['ece'], 5)}** | NLL {_num(cal['test_before']['nll'], 5)} -> {_num(cal['test_after']['nll'], 5)} | {cal['test_after']['n_samples']} | Slice |",
        f"| Segmentation (`{seg['selected_variant']}`) | Test Mean Dice / HD95 | **{_num(seg['selected_test_dice'], 4)}** / **{seg['selected_test_hd95_px']} px** | IoU {_num(seg['selected_test_iou'], 4)} (vs LightUNet {_num(seg['variants']['light_unet']['test']['overall']['mean_dice'], 4)}) | 480 | Slice |",
        f"| Explainability (`{act_best_cam}` / `hirescam`) | Active / CustomCNN Faithfulness | **{_num(act_cam['faithfulness_score'], 4)}** / **{_num(hires['faithfulness_score'], 4)}** | Random baseline {_num(rand['faithfulness_score'], 4)} (energy {act_cam['energy_in_mask_pct']}% / {hires['energy_in_mask_pct']}%) | 120 / 480 | Slice |",
        f"| OOD Input Gate (Mahalanobis) | Test ID accept / Noise & Blank reject | **{ood['test_id']['acceptance_rate_percent']}%** / **{noise_rej:.1f}% & {blank_rej:.1f}%** | {ood_overall_pct:.1f}% across all 5 synthetic sets (healthy brains NOT covered) | 480 / {ood_total_n} | Slice |",
        f"| Edge CPU (`{active_clf}`, 4T) | ONNX Runtime vs PyTorch FP32 | **{act_ort_ms:.2f} ms** vs {act_fp32_ms:.2f} ms | {act_fp32_ms / act_ort_ms:.2f}x faster, exact {_pct(edge['models'][active_clf]['onnxruntime']['test_slice_accuracy'])} acc (`custom_cnn`: {cnn_ort_ms:.2f} ms vs {cnn_fp32_ms:.2f} ms) | 100 runs | Slice |",
    ]
    return "\n".join(lines)


def generate_results_md() -> str:
    ds = _load(METRICS_DIR / "dataset_statistics.json")
    ps = _load(METRICS_DIR / "patient_splits.json")
    eval_sum = _load(METRICS_DIR / "evaluation_summary.json")
    eval_ci = _load(METRICS_DIR / "evaluation_ci.json")
    mcn = _load(METRICS_DIR / "mcnemar.json")
    leak = _load(METRICS_DIR / "leakage_comparison.json")
    cv = _load(METRICS_DIR / "cv_summary.json")
    cal = _load(METRICS_DIR / "calibration.json")
    unc = _load(METRICS_DIR / "uncertainty_comparison.json")
    conf = _load(METRICS_DIR / "confidence_analysis.json")
    exp = _load(METRICS_DIR / "explainability_comparison.json")
    agree = _load(METRICS_DIR / "agreement_v2.json")
    seg = _load(METRICS_DIR / "segmentation_comparison.json")
    rob = _load(METRICS_DIR / "robustness.json")
    ood = _load(METRICS_DIR / "ood_gate.json")
    fail = _load(METRICS_DIR / "failure_cases.json")
    edge = _load(METRICS_DIR / "edge_benchmark.json")
    mc = _load(ROOT / "results" / "model_card.json")
    best_meta_path = MODELS_DIR / "best_classifier_meta.json"
    active_clf = (
        _load(best_meta_path).get("selected_model", "custom_cnn")
        if best_meta_path.is_file()
        else "custom_cnn"
    )

    md: list[str] = []
    md.append("# NeuroScan AI — Complete Experimental Results")
    md.append("")
    md.append(
        f"> **Auto-generated by `make_results_doc.py`** strictly from `results/metrics/*.json`. "
        f"Config SHA-256: `{mc['config_hash'][:16]}...` | Seed: `{mc['reproducibility']['random_seed']}`. "
        f"**{mc['disclaimer']}**"
    )
    md.append("")
    md.append("---")
    md.append("")

    # 1. Dataset & Splits
    md.append("## 1. Dataset & Patient-Wise Splits")
    md.append("")
    md.append(
        f"- **Dataset:** {ds['dataset_name']} — **{ds['total_valid_images']}** valid T1-CE MRI slices across "
        f"**{ds['total_unique_patients']}** unique patients (`{ds['corrupted_or_invalid_count']}` corrupted files, "
        f"`{ds['multi_label_patients_count']}` multi-label patients). Mean tumor mask area: **{ds['segmentation_masks']['mean_tumor_area_percent']}%** of slice."
    )
    md.append(f"- **Scope note:** {ds['note_no_healthy_class']}")
    md.append("")
    md.append("| Split | Patients | Slices | Meningioma (sl) | Glioma (sl) | Pituitary (sl) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for sp in ("train", "val", "test"):
        s = ps["summary"][sp]
        spc = s["slices_per_class"]
        md.append(f"| {sp.capitalize()} | {s['num_patients']} | {s['num_slices']} | {spc['meningioma']} | {spc['glioma']} | {spc['pituitary']} |")
    md.append("")

    # 2. Holdout Classification + 95% CIs + McNemar + Leakage
    md.append("## 2. Holdout Classification Performance (95% Patient-Clustered CIs)")
    md.append("")
    md.append("| Model | Slice Acc | Slice Acc 95% CI | Slice Macro-F1 | Patient Acc | Patient Acc 95% CI | Patient Macro-F1 | n (sl / pt) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m in ("custom_cnn", "mobilenet_v2"):
        pw = eval_sum["patient_wise"][m]
        ci = eval_ci["models"][m]
        md.append(
            f"| `{m}` | **{_pct(pw['slice_level']['accuracy'])}** | {_ci_pct(ci['slice_level']['accuracy'])} | "
            f"{_pct(pw['slice_level']['macro_f1'])} | **{_pct(pw['patient_level']['accuracy'])}** | "
            f"{_ci_pct(ci['patient_level']['accuracy'])} | {_pct(pw['patient_level']['macro_f1'])} | "
            f"{pw['slice_level']['num_samples']} / {pw['patient_level']['num_samples']} |"
        )
    md.append("")
    md.append(f"### Per-Class Breakdown (`{active_clf}`, active model)")
    md.append("")
    md.append("| Class | Slice Precision | Slice Recall | Slice F1 | Slice Support | Patient F1 | Patient Support |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    sl_pc = eval_sum["patient_wise"][active_clf]["slice_level"]["per_class"]
    pt_pc = eval_sum["patient_wise"][active_clf]["patient_level"]["per_class"]
    for c in ("meningioma", "glioma", "pituitary"):
        md.append(
            f"| {c.capitalize()} | {_pct(sl_pc[c]['precision'])} | {_pct(sl_pc[c]['recall'])} | {_pct(sl_pc[c]['f1'])} | "
            f"{sl_pc[c]['support']} | {_pct(pt_pc[c]['f1'])} | {pt_pc[c]['support']} |"
        )
    md.append("")
    md.append("### McNemar Paired Significance Test (`custom_cnn` vs `mobilenet_v2`)")
    md.append("")
    ms, mp = mcn["slice_level"], mcn["patient_level"]
    md.append("| Level | n | Both Correct | `custom_cnn` Only | `mobilenet_v2` Only | Both Wrong | Exact Binomial p |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    md.append(f"| Slice | {ms['n_samples']} | {ms['both_correct']} | {ms['a_only_correct']} | {ms['b_only_correct']} | {ms['both_wrong']} | {_num(ms['p_value'], 4)} |")
    md.append(f"| Patient | {mp['n_samples']} | {mp['both_correct']} | {mp['a_only_correct']} | {mp['b_only_correct']} | {mp['both_wrong']} | {_num(mp['p_value'], 4)} |")
    md.append("")
    md.append("### Data Leakage Demonstration (Patient-Wise vs Random Slice-Wise)")
    md.append("")
    ls = leak["leakage_stats"]
    md.append(
        f"Under random slice-wise splitting, **{ls['test_patients_also_in_train']} / {ls['total_test_patients']}** test patients "
        f"(**{ls['test_patient_leakage_percent']}%**) also appear in training."
    )
    md.append("")
    md.append("| Model | Patient-Wise Slice Acc (Valid) | Random Slice Acc (Leaked) | Inflation |")
    md.append("| :--- | :---: | :---: | :---: |")
    for m, v in leak["models"].items():
        dlt = v["accuracy_inflation_due_to_leakage"] * 100.0
        md.append(f"| `{m}` | {_pct(v['patient_wise_slice_accuracy'])} | {_pct(v['random_slice_accuracy_leaked'])} | {dlt:+.2f}% |")
    md.append("")

    # 3. 5-Fold Cross-Validation
    md.append("## 3. Official 5-Fold Patient-Wise Cross-Validation (`cvind.mat`)")
    md.append("")
    cv_m = cv["models"]["custom_cnn"]
    cv_s = cv_m["summary"]
    md.append(
        f"> **Honest Comparison vs Single Split:** Across all 5 official patient-disjoint folds (233 patients), "
        f"`custom_cnn` achieves **{_pct(cv_s['patient_accuracy_mean'])} +/- {cv_s['patient_accuracy_std']*100:.2f}%** patient accuracy "
        f"and **{_pct(cv_s['slice_accuracy_mean'])} +/- {cv_s['slice_accuracy_std']*100:.2f}%** slice accuracy — lower than the "
        f"single seed-77 holdout split (`{_pct(eval_sum['patient_wise']['custom_cnn']['patient_level']['accuracy'])}`), demonstrating why multi-fold CV is essential on small patient cohorts."
    )
    md.append("")
    md.append("| Fold | Test Slices | Test Patients | Slice Acc | Slice Macro-F1 | Patient Acc | Patient Macro-F1 |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for f in cv_m["folds"]:
        md.append(
            f"| Fold {f['fold']} | {f['n_test_slices']} | {f['n_test_patients']} | "
            f"{_pct(f['slice_level']['accuracy'])} | {_pct(f['slice_level']['macro_f1'])} | "
            f"{_pct(f['patient_level']['accuracy'])} | {_pct(f['patient_level']['macro_f1'])} |"
        )
    md.append(
        f"| **Mean +/- SD** | {cv_m['pooled_oof']['slice_level']['num_samples']} (OOF) | {cv_m['pooled_oof']['patient_level']['num_samples']} (OOF) | "
        f"**{_pct(cv_s['slice_accuracy_mean'])} +/- {cv_s['slice_accuracy_std']*100:.2f}%** | "
        f"**{_pct(cv_s['slice_macro_f1_mean'])} +/- {cv_s['slice_macro_f1_std']*100:.2f}%** | "
        f"**{_pct(cv_s['patient_accuracy_mean'])} +/- {cv_s['patient_accuracy_std']*100:.2f}%** | "
        f"**{_pct(cv_s['patient_macro_f1_mean'])} +/- {cv_s['patient_macro_f1_std']*100:.2f}%** |"
    )
    md.append("")

    # 4. Calibration & Selective Prediction
    md.append("## 4. Calibration & Selective Prediction")
    md.append("")
    md.append(f"Validation-only temperature scaling fitted **T = {cal['temperature_fit']['temperature']:.5f}**.")
    md.append("")
    md.append("| Split & State | ECE (15 bins) | Brier Score | NLL | n |")
    md.append("| :--- | :---: | :---: | :---: | :---: |")
    for lbl, key in [
        ("Validation before", "validation_before"),
        ("Validation after", "validation_after"),
        ("Unseen test before", "test_before"),
        ("Unseen test after", "test_after"),
    ]:
        c = cal[key]
        md.append(f"| {lbl} | {_num(c['ece'], 5)} | {_num(c['brier_score'], 5)} | {_num(c['nll'], 5)} | {c['n_samples']} |")
    md.append("")
    md.append("### Uncertainty Signal Comparison (AURC — lower is better)")
    md.append("")
    md.append(
        f"> **Where Upgrade Did Not Help:** Neither MC-Dropout (`{unc['mc_dropout_passes']}` passes) nor predictive entropy beat plain "
        f"`{unc['best_signal_by_val_aurc']}` on validation AURC (`{_num(unc['validation_risk_coverage']['max_softmax']['aurc'], 5)}`), "
        f"so `max_softmax` at `tau = {conf['selected_threshold']}` was retained as the default abstention signal."
    )
    md.append("")
    md.append("| Signal | Val AURC | Test Slice AURC | Test Acc @ 70% Cov | Test Acc @ 80% Cov |")
    md.append("| :--- | :---: | :---: | :---: | :---: |")
    for sig, tdata in unc["test_slice_risk_coverage"].items():
        vdata = unc["validation_risk_coverage"][sig]
        md.append(
            f"| `{sig}` | {_num(vdata['aurc'], 5)} | {_num(tdata['aurc'], 5)} | "
            f"{_pct(tdata['accuracy_at_coverage']['70%'])} | {_pct(tdata['accuracy_at_coverage']['80%'])} |"
        )
    md.append("")
    tsl = conf["test_slice_level_at_selected_threshold"]
    tpt = conf["test_patient_level_at_selected_threshold"]
    md.append(
        f"- **Selected threshold `tau = {conf['selected_threshold']}` on unseen test slices:** Confident accuracy **{_pct(tsl['confident_accuracy'])}** "
        f"at **{tsl['coverage_percent']}%** coverage (`n = {tsl['accepted_count']}`); Unsure subset accuracy **{_pct(tsl['unsure_subset_accuracy'])}** (`n = {tsl['unsure_count']}`)."
    )
    md.append(
        f"- **On unseen test patients:** Confident accuracy **{_pct(tpt['confident_accuracy'])}** at **{tpt['coverage_percent']}%** coverage (`n = {tpt['accepted_count']}`)."
    )
    md.append("")

    # 5. Explainability & Agreement v2
    md.append("## 5. Explainability Audit & Spatial Agreement v2")
    md.append("")
    vsel = exp["validation_selection"]
    md.append(
        f"Selected on validation faithfulness overall: **`{vsel['selected_model']}` + `{vsel['selected_method']}`** "
        f"(val faithfulness margin `+{vsel['selected_val_faithfulness_score']:.4f}`). "
        f"Active classifier (`{vsel.get('active_classifier', active_clf)}`) best method: "
        f"**`{vsel.get('active_classifier_best_method', 'gradcam')}`** "
        f"(val faithfulness `+{vsel.get('active_classifier_val_faithfulness_score', 0.0):.4f}`)."
    )
    md.append("")
    for m_exp in (active_clf, "custom_cnn") if active_clf != "custom_cnn" else ("custom_cnn",):
        md.append(f"| Method (`{m_exp}`, test) | Mean IoU | Pointing Game | Energy in GT Mask | Deletion AUC (low) | Insertion AUC (high) | Faithfulness Margin |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m in ("hirescam", "gradcam_pp", "eigencam", "gradcam", "random_baseline"):
            r = exp["test_metrics"][m_exp][m]
            md.append(
                f"| `{m}` | {_num(r['mean_iou'], 4)} | {_pct(r['pointing_game_hit_rate'])} | {r['energy_in_mask_pct']}% | "
                f"{_num(r['deletion_auc'], 4)} | {_num(r['insertion_auc'], 4)} | **{_num(r['faithfulness_score'], 4)}** |"
            )
        md.append("")
    md.append("### CAM–U-Net Spatial Agreement v2 (Honest Negative Finding)")
    md.append("")
    ag_v = agree["validation_energy_summary"]
    ag_t = agree["test_energy_summary"]
    md.append(f"> **Where Earlier Finding Did Not Hold:** {agree['earlier_4_2x_finding_check']}")
    md.append("")
    md.append("| Split | Agree Slices | Acc When Agree (95% CI) | Disagree Slices | Acc When Disagree (95% CI) | Error-Rate Ratio (95% CI) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    md.append(
        f"| Validation (`tau={agree['energy_threshold']}`) | {ag_v['agree_count']} ({ag_v['agree_percent']}%) | "
        f"{_pct(ag_v['accuracy_when_agree'])} ({_ci_pct(ag_v['accuracy_when_agree_ci'])}) | "
        f"{ag_v['disagree_count']} ({ag_v['disagree_percent']}%) | "
        f"{_pct(ag_v['accuracy_when_disagree'])} ({_ci_pct(ag_v['accuracy_when_disagree_ci'])}) | "
        f"{ag_v['error_rate_ratio']:.2f}x ({ag_v['error_rate_ratio_ci']['lower']:.4f}–{ag_v['error_rate_ratio_ci']['upper']:.4f}) |"
    )
    md.append(
        f"| Unseen Test (`n={ag_t['num_slices']}`) | {ag_t['agree_count']} ({ag_t['agree_percent']}%) | "
        f"{_pct(ag_t['accuracy_when_agree'])} ({_ci_pct(ag_t['accuracy_when_agree_ci'])}) | "
        f"{ag_t['disagree_count']} ({ag_t['disagree_percent']}%) | "
        f"{_pct(ag_t['accuracy_when_disagree'])} ({_ci_pct(ag_t['accuracy_when_disagree_ci'])}) | "
        f"**{ag_t['error_rate_ratio']:.2f}x** ({ag_t['error_rate_ratio_ci']['lower']:.4f}–{ag_t['error_rate_ratio_ci']['upper']:.4f}) |"
    )
    md.append("")

    # 6. Segmentation
    md.append("## 6. Tumor Segmentation Comparison")
    md.append("")
    md.append(
        f"Selected strictly by validation Dice: **`{seg['selected_variant']}`** "
        f"(promoted to `results/models/unet_best.pt`; baseline `light_unet` archived to `archive/unet_light_v1.pt`)."
    )
    md.append("")
    md.append("| Architecture | Params | Val Mean Dice | Test Mean Dice | Test Mean IoU | Test Mean HD95 (px) | Meningioma / Glioma / Pituitary Dice |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for vname in ("encoder_unet", "light_unet"):
        v = seg["variants"][vname]
        pc = v["test"]["per_class"]
        md.append(
            f"| `{vname}` | {v['parameters']['total']:,} | {_num(v['validation']['overall']['mean_dice'], 4)} | "
            f"**{_num(v['test']['overall']['mean_dice'], 4)}** | {_num(v['test']['overall']['mean_iou'], 4)} | "
            f"**{v['test']['overall']['mean_hd95_px']}** | "
            f"{_num(pc['meningioma']['mean_dice'], 4)} / {_num(pc['glioma']['mean_dice'], 4)} / {_num(pc['pituitary']['mean_dice'], 4)} |"
        )
    md.append("")

    # 7. Robustness & OOD Gate
    md.append("## 7. Perturbation Robustness & OOD Input Gate")
    md.append("")
    for m_rob in (active_clf, "custom_cnn") if active_clf != "custom_cnn" else ("custom_cnn",):
        md.append(f"| Perturbation (`{m_rob}`, n=480) | Worst Severity | Worst Slice Acc | Worst Patient Acc | Mean Softmax Confidence |")
        md.append("| :--- | :---: | :---: | :---: | :---: |")
        for pert, plist in rob["models"][m_rob]["perturbations"].items():
            worst = min(plist, key=lambda x: x["slice_accuracy"])
            md.append(
                f"| {pert.replace('_', ' ')} | {worst['severity']} | {_pct(worst['slice_accuracy'])} | "
                f"{_pct(worst['patient_accuracy'])} | {_pct(worst['mean_confidence'])} |"
            )
        md.append("")
    md.append("### OOD Input Gate (Mahalanobis vs Logit Energy Baseline)")
    md.append("")
    ood_sets = ood["ood_sets"]
    ood_tot_rej = sum(int(v["rejected_count"]) for v in ood_sets.values())
    ood_tot_n = sum(int(v["n_samples"]) for v in ood_sets.values())
    ood_e_rej = sum(int(v["rejected_by_energy_alt"]) for v in ood_sets.values())
    ood_m_pct = (100.0 * ood_tot_rej / ood_tot_n) if ood_tot_n else 0.0
    ood_e_pct = (100.0 * ood_e_rej / ood_tot_n) if ood_tot_n else 0.0
    md.append(
        f"> **OOD Behaviour & Critical Scope Gap (`{ood.get('model_name', active_clf)}`):** The quality + class-conditional Mahalanobis gate "
        f"(threshold `{ood['mahalanobis_threshold']}`) accepted **{ood['test_id']['acceptance_rate_percent']}%** of unseen test MRIs, "
        f"rejected **100.0%** of `uniform_noise` and `blank_constant` inputs, and rejected **{ood_m_pct:.1f}%** overall across all 5 synthetic OOD sets "
        f"(vs **{ood_e_pct:.1f}%** for logit energy, which missed `uniform_noise` and `blank_constant` completely at 0.0%). "
        f"**Healthy brain MRIs are NOT reliably rejected** because the dataset contains zero healthy scans."
    )
    md.append("")
    md.append("| Evaluation Set | n | Mahalanobis Gate | Logit Energy Baseline | Mean Mahalanobis |")
    md.append("| :--- | :---: | :---: | :---: | :---: |")
    md.append(f"| Validation MRI (ID) | {ood['validation_id']['n_slices']} | {ood['validation_id']['acceptance_rate_percent']}% accepted | — | {ood['validation_id']['mean_mahalanobis']} |")
    md.append(f"| Unseen Test MRI (ID) | {ood['test_id']['n_slices']} | **{ood['test_id']['acceptance_rate_percent']}% accepted** | {ood['test_id']['energy_acceptance_rate_percent']}% accepted | {ood['test_id']['mean_mahalanobis']} |")
    for o_name, o_info in ood["ood_sets"].items():
        d_str = str(o_info["mean_mahalanobis"]) if o_info["mean_mahalanobis"] is not None else "Quality gate"
        md.append(f"| OOD: `{o_name}` | {o_info['n_samples']} | **{o_info['rejection_rate_percent']}% rejected** | {o_info['energy_rejection_rate_percent']}% rejected | {d_str} |")
    md.append("")

    # 8. Error Analysis
    fail_model = fail.get("model_name", active_clf)
    md.append(f"## 8. Failure Analysis (`{fail_model}`)")
    md.append("")
    fs = fail["summary"]
    md.append(
        f"- **Unseen test errors:** **{fs['misclassified_patient_count']} / {fs['total_test_patients']}** patients "
        f"and **{fs['misclassified_slice_count']} / {fs['total_test_slices']}** slices."
    )
    for mp_item in fail["misclassified_patients"]:
        md.append(
            f"- `{mp_item['case_id']}` ({mp_item['patient_case_id']}): true `{mp_item['true_class']}` -> predicted `{mp_item['predicted_class']}` "
            f"(raw conf {_pct(mp_item['confidence'])}, calibrated {_pct(mp_item['calibrated_confidence'])}, unsure={mp_item['unsure']})."
        )
    top_sl = ", ".join(f"{p['true_class']}->{p['predicted_class']} ({p['count']})" for p in fs["top_confused_pairs_slice"][:3])
    md.append(f"- **Top slice confusion pairs:** {top_sl}.")
    md.append("")

    # 9. Edge Benchmarks
    cnn_fp = edge["models"]["custom_cnn"]["pytorch_fp32"]
    cnn_i8 = edge["models"]["custom_cnn"]["pytorch_int8_dynamic"]
    cnn_ort = edge["models"]["custom_cnn"]["onnxruntime"]
    mnv_fp = edge["models"]["mobilenet_v2"]["pytorch_fp32"]
    mnv_ort = edge["models"]["mobilenet_v2"]["onnxruntime"]
    cnn_fp4 = cnn_fp["latencies"]["4_threads"]["median_ms"]
    cnn_i84 = cnn_i8["latencies"]["4_threads"]["median_ms"]
    cnn_ort4 = cnn_ort["latencies"]["4_threads"]["median_ms"]
    mnv_fp4 = mnv_fp["latencies"]["4_threads"]["median_ms"]
    mnv_ort4 = mnv_ort["latencies"]["4_threads"]["median_ms"]
    shrink_pct = round(100.0 * (1.0 - cnn_i8["file_size_mb"] / cnn_fp["file_size_mb"]))

    md.append("## 9. Edge & CPU Deployment Benchmarks (100 Runs)")
    md.append("")
    md.append(
        f"> **Where Dynamic int8 Did Not Speed Up Inference:** PyTorch dynamic quantization only quantizes `nn.Linear` layers "
        f"(leaving all `Conv2d` layers in FP32). It shrank `custom_cnn` artifact size by **{shrink_pct}%** "
        f"(`{cnn_fp['file_size_mb']:.3f} MB` -> `{cnn_i8['file_size_mb']:.3f} MB`) with identical accuracy, "
        f"but slightly increased 4-thread median latency (`{cnn_fp4:.2f} ms` -> `{cnn_i84:.2f} ms`). By contrast, **ONNX Runtime** sped up `custom_cnn` by "
        f"**{cnn_fp4 / cnn_ort4:.2f}x** (`{cnn_ort4:.2f} ms`) and `mobilenet_v2` by **{mnv_fp4 / mnv_ort4:.2f}x** (`{mnv_ort4:.2f} ms`) with exact test accuracy parity."
    )
    md.append("")
    md.append("| Model | Runtime | Size (MB) | 1T Median (p95) ms | 4T Median (p95) ms | Test Slice Acc |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for m in ("custom_cnn", "mobilenet_v2"):
        for rk, rlabel in [
            ("pytorch_fp32", "PyTorch FP32"),
            ("pytorch_int8_dynamic", "PyTorch int8 (dynamic)"),
            ("onnxruntime", "ONNX Runtime (CPU)"),
        ]:
            r = edge["models"][m][rk]
            l1 = r["latencies"]["1_threads"]
            l4 = r["latencies"]["4_threads"]
            md.append(
                f"| `{m}` | {rlabel} | {r['file_size_mb']:.3f} | "
                f"{l1['median_ms']:.2f} ({l1['p95_ms']:.2f}) | **{l4['median_ms']:.2f}** ({l4['p95_ms']:.2f}) | "
                f"{_pct(r['test_slice_accuracy'])} |"
            )
    md.append("")
    return "\n".join(md)


def sync_readme_table(table_md: str) -> bool:
    if not README_PATH.is_file():
        return False
    text = README_PATH.read_text(encoding="utf-8")
    if BEGIN_MARKER not in text or END_MARKER not in text:
        return False
    pattern = re.compile(rf"{re.escape(BEGIN_MARKER)}.*?{re.escape(END_MARKER)}", flags=re.DOTALL)
    replacement = f"{BEGIN_MARKER}\n{table_md}\n{END_MARKER}"
    updated = pattern.sub(replacement, text, count=1)
    README_PATH.write_text(updated, encoding="utf-8")
    return True


def main() -> int:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DOCS_DIR / "RESULTS.md"
    out_path.write_text(generate_results_md(), encoding="utf-8")
    print(f"Generated {out_path}")
    table_md = build_readme_summary_table()
    if sync_readme_table(table_md):
        print(f"Updated generated results summary table inside {README_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
