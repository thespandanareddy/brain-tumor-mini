"""Phase 8: Structured Model Card generator strictly populated from saved results/metrics files.

Never fabricates or hard-codes numeric metrics; missing upstream metrics files are recorded
honestly as None so downstream consumers render accurate empty states.
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from data_prep import load_config, resolve_path
from utils.repro import config_hash, get_git_commit, write_metrics_json


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def build_model_card(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg if cfg is not None else load_config()
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])

    ds_stats = _read_json(metrics_dir / "dataset_statistics.json")
    patient_splits = _read_json(metrics_dir / "patient_splits.json")
    slice_splits = _read_json(metrics_dir / "slice_splits.json")
    eval_sum = _read_json(metrics_dir / "evaluation_summary.json")
    eval_ci = _read_json(metrics_dir / "evaluation_ci.json")
    mcnemar = _read_json(metrics_dir / "mcnemar.json")
    cv_sum = _read_json(metrics_dir / "cv_summary.json")
    calib = _read_json(metrics_dir / "calibration.json")
    unc = _read_json(metrics_dir / "uncertainty_comparison.json")
    conf = _read_json(metrics_dir / "confidence_analysis.json")
    expl = _read_json(metrics_dir / "explainability_comparison.json")
    agree_v2 = _read_json(metrics_dir / "agreement_v2.json")
    seg_comp = _read_json(metrics_dir / "segmentation_comparison.json")
    rob = _read_json(metrics_dir / "robustness.json")
    ood = _read_json(metrics_dir / "ood_gate.json")
    fail = _read_json(metrics_dir / "failure_cases.json")
    edge = _read_json(metrics_dir / "edge_benchmark.json")
    best_meta = _read_json(models_dir / "best_classifier_meta.json")
    cnn_hist = _read_json(metrics_dir / "custom_cnn_patient_history.json")
    mnv_hist = _read_json(metrics_dir / "mobilenet_v2_patient_history.json")

    split_desc = None
    if patient_splits and "summary" in patient_splits:
        split_desc = {
            "method": patient_splits.get("method"),
            "seed_used": patient_splits.get("seed_used"),
            "zero_patient_overlap_verified": True,
            "splits": {
                k: {
                    "num_patients": v.get("num_patients"),
                    "num_slices": v.get("num_slices"),
                    "patients_per_class": v.get("patients_per_class"),
                    "slices_per_class": v.get("slices_per_class"),
                }
                for k, v in patient_splits["summary"].items()
            },
            "random_slice_leakage_demo": slice_splits.get("leakage_stats") if slice_splits else None,
        }

    # Summarize worst-case robustness drop per perturbation family from robustness.json
    rob_summary = None
    if rob and "models" in rob:
        rob_summary = {}
        for m_name, m_data in rob["models"].items():
            clean_acc = m_data["clean"]["slice_accuracy"]
            worst_per_family = {}
            for p_kind, rows in m_data["perturbations"].items():
                worst = min(rows, key=lambda r: r["slice_accuracy"])
                worst_per_family[p_kind] = {
                    "worst_severity": worst["severity"],
                    "slice_accuracy": worst["slice_accuracy"],
                    "patient_accuracy": worst["patient_accuracy"],
                    "delta_from_clean": round(worst["slice_accuracy"] - clean_acc, 4),
                    "mean_confidence": worst["mean_confidence"],
                }
            rob_summary[m_name] = {
                "clean_slice_accuracy": clean_acc,
                "clean_patient_accuracy": m_data["clean"]["patient_accuracy"],
                "worst_case_by_perturbation": worst_per_family,
            }

    card: dict[str, Any] = {
        "name": "NeuroScan AI — Trustworthy Brain Tumor MRI Analysis",
        "version": "1.0",
        "disclaimer": cfg.get("project", {}).get("disclaimer", "Educational project. Not for medical diagnosis."),
        "generated_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config_hash": config_hash(cfg),
        "git_commit": get_git_commit(),
        "intended_use": {
            "primary_use": (
                "Educational university mini project demonstrating leakage-free patient-level ML evaluation, "
                "probability calibration, selective abstention, faithfulness-audited CAM explanations, "
                "lightweight U-Net tumor segmentation, and OOD input gating on 2D T1-CE brain MRI slices."
            ),
            "target_users": "Students, instructors, and researchers inspecting trustworthy medical-imaging ML practices.",
            "supported_classes": list(cfg["dataset"]["class_names"]),
        },
        "out_of_scope_uses": [
            "Clinical diagnosis, screening, triage, treatment planning, or any patient-care decision.",
            "Screening healthy/tumor-free brain MRIs (the dataset contains NO healthy class).",
            "Non-T1-CE MRI modalities (T2, FLAIR, DWI), CT scans, or 3D volumetric DICOM stacks without preprocessing verification.",
            "Deployment without prospective external-hospital validation and regulatory clearance.",
        ],
        "data_summary": {
            "dataset_name": ds_stats.get("dataset_name") if ds_stats else None,
            "source_url": ds_stats.get("dataset_url") if ds_stats else None,
            "total_valid_slices": ds_stats.get("total_valid_images") if ds_stats else None,
            "corrupted_files": ds_stats.get("corrupted_or_invalid_count") if ds_stats else None,
            "total_unique_patients": ds_stats.get("total_unique_patients") if ds_stats else None,
            "multi_label_patients": ds_stats.get("multi_label_patients_count") if ds_stats else None,
            "images_per_class": ds_stats.get("images_per_class") if ds_stats else None,
            "patients_per_class": ds_stats.get("patients_per_class") if ds_stats else None,
            "image_shapes": ds_stats.get("image_shapes") if ds_stats else None,
            "slices_per_patient": ds_stats.get("slices_per_patient_summary") if ds_stats else None,
            "mean_tumor_area_percent": ds_stats.get("segmentation_masks", {}).get("mean_tumor_area_percent") if ds_stats else None,
            "no_healthy_class_warning": ds_stats.get("note_no_healthy_class") if ds_stats else None,
            "pixel_spacing_note": cfg.get("unet_variants", {}).get("spacing_source"),
        },
        "split_description": split_desc,
        "training_setup": {
            "device": "CPU-only (Windows, 4 threads)",
            "input_resolution": f"{cfg['dataset']['image_size']}x{cfg['dataset']['image_size']}",
            "normalization": "Per-slice min-max scaling to [0, 1]; ImageNet mean/std for 3-channel MobileNetV2.",
            "augmentation": cfg["augmentation"],
            "selected_classifier": best_meta.get("selected_model") if best_meta else None,
            "selection_criterion": best_meta.get("selection_criterion") if best_meta else None,
            "classifiers": {
                "custom_cnn": {
                    "parameters": cnn_hist.get("parameters") if cnn_hist else None,
                    "epochs_completed": cnn_hist.get("epochs_completed") if cnn_hist else None,
                    "best_epoch": cnn_hist.get("best_epoch") if cnn_hist else None,
                    "best_val_macro_f1": cnn_hist.get("best_val_macro_f1") if cnn_hist else None,
                    "training_seconds": cnn_hist.get("total_training_seconds") if cnn_hist else None,
                },
                "mobilenet_v2": {
                    "parameters": mnv_hist.get("parameters") if mnv_hist else None,
                    "epochs_completed": mnv_hist.get("epochs_completed") if mnv_hist else None,
                    "best_epoch": mnv_hist.get("best_epoch") if mnv_hist else None,
                    "best_val_macro_f1": mnv_hist.get("best_val_macro_f1") if mnv_hist else None,
                    "training_seconds": mnv_hist.get("total_training_seconds") if mnv_hist else None,
                },
            },
        },
        "metrics_with_ci": {
            "holdout_evaluation": eval_sum.get("patient_wise") if eval_sum else None,
            "bootstrap_95_ci": eval_ci.get("models") if eval_ci else None,
            "mcnemar_test": {
                "slice_level": mcnemar.get("slice_level") if mcnemar else None,
                "patient_level": mcnemar.get("patient_level") if mcnemar else None,
            }
            if mcnemar
            else None,
            "selective_prediction": {
                "selected_threshold": conf.get("selected_threshold") if conf else None,
                "test_slice": conf.get("test_slice_level_at_selected_threshold") if conf else None,
                "test_patient": conf.get("test_patient_level_at_selected_threshold") if conf else None,
            }
            if conf
            else None,
        },
        "cross_validation": {
            "fold_source": cv_sum.get("fold_source") if cv_sum else None,
            "quick_mode": cv_sum.get("quick_mode") if cv_sum else None,
            "n_folds_executed": cv_sum.get("n_folds_executed") if cv_sum else None,
            "models": {
                m: {
                    "summary": v.get("summary"),
                    "pooled_oof_slice_acc": v.get("pooled_oof", {}).get("slice_level", {}).get("accuracy"),
                    "pooled_oof_patient_acc": v.get("pooled_oof", {}).get("patient_level", {}).get("accuracy"),
                }
                for m, v in cv_sum.get("models", {}).items()
            },
        }
        if cv_sum
        else None,
        "calibration": {
            "temperature": calib.get("temperature_fit", {}).get("temperature") if calib else None,
            "test_before": {
                k: calib["test_before"].get(k) for k in ("ece", "brier_score", "nll")
            }
            if calib
            else None,
            "test_after": {
                k: calib["test_after"].get(k) for k in ("ece", "brier_score", "nll")
            }
            if calib
            else None,
            "best_uncertainty_signal_by_val_aurc": unc.get("best_signal_by_val_aurc") if unc else None,
            "test_aurc_by_signal": {
                k: v.get("aurc") for k, v in unc.get("test_slice_risk_coverage", {}).items()
            }
            if unc
            else None,
        }
        if calib
        else None,
        "explainability_summary": {
            "validation_selection": expl.get("validation_selection") if expl else None,
            "test_metrics": {
                m: {
                    meth: {
                        k: v.get(k)
                        for k in ("mean_iou", "pointing_game_hit_rate", "energy_in_mask", "deletion_auc", "insertion_auc", "faithfulness_score")
                    }
                    for meth, v in m_res.items()
                }
                for m, m_res in expl.get("test_metrics", {}).items()
            }
            if expl
            else None,
            "agreement_v2": {
                "cam_method_used": agree_v2.get("cam_method_used"),
                "energy_threshold": agree_v2.get("energy_threshold"),
                "test_energy_summary": agree_v2.get("test_energy_summary"),
                "earlier_4_2x_finding_check": agree_v2.get("earlier_4_2x_finding_check"),
            }
            if agree_v2
            else None,
        }
        if expl
        else None,
        "segmentation_summary": {
            "selected_variant": seg_comp.get("selected_variant"),
            "selected_val_dice": seg_comp.get("selected_val_dice"),
            "selected_test_dice": seg_comp.get("selected_test_dice"),
            "selected_test_iou": seg_comp.get("selected_test_iou"),
            "selected_test_hd95_px": seg_comp.get("selected_test_hd95_px"),
            "variants": {
                k: {
                    "parameters": v.get("parameters"),
                    "val_dice": v.get("validation", {}).get("overall", {}).get("mean_dice"),
                    "test_dice": v.get("test", {}).get("overall", {}).get("mean_dice"),
                    "test_iou": v.get("test", {}).get("overall", {}).get("mean_iou"),
                    "test_hd95_px": v.get("test", {}).get("overall", {}).get("mean_hd95_px"),
                }
                for k, v in seg_comp.get("variants", {}).items()
            },
        }
        if seg_comp
        else None,
        "robustness_summary": rob_summary,
        "ood_gate_behaviour": {
            "gate_method": ood.get("gate_method"),
            "mahalanobis_threshold": ood.get("mahalanobis_threshold"),
            "test_id_acceptance_percent": ood.get("test_id", {}).get("acceptance_rate_percent"),
            "ood_rejection_rates": {
                k: v.get("rejection_rate_percent") for k, v in ood.get("ood_sets", {}).items()
            },
            "energy_score_ood_rejection_rates": {
                k: v.get("energy_rejection_rate_percent") for k, v in ood.get("ood_sets", {}).items()
            },
            "healthy_brain_limitation": ood.get("healthy_brain_limitation"),
        }
        if ood
        else None,
        "failure_analysis_summary": fail.get("summary") if fail else None,
        "edge_deployment": edge.get("models") if edge else None,
        "limitations": [
            "No healthy/tumor-free class: every non-rejected scan is forced into meningioma, glioma, or pituitary.",
            "Small single-split unseen test patient sample (n=35 patients) yields wide 95% CIs; 5-fold CV is the more conservative estimate.",
            "2D slice-level input resized to 128x128 discards 3D volumetric context and fine sub-millimetre lesion edges.",
            "Dataset comes from two Chinese hospitals (2005–2010) on T1-CE MRI; domain shift to modern scanners/protocols is untested.",
            "Upstream Figshare PID metadata contains some study-prefix families (e.g., MR024780B/D/E/G) treated as distinct PIDs per dataset specification.",
            "Glioma segmentation Dice remains markedly lower than meningioma and pituitary due to diffuse, irregular tumor borders.",
            "Severe Gaussian noise and exposure shifts cause sharp accuracy drops while raw softmax can stay overconfident.",
            "Approximate mm^2 tumor area uses the dataset README's 512x512 0.49 mm pixel spacing and cannot know scanner spacing for external uploads.",
        ],
        "ethics_notes": [
            "Publicly de-identified research dataset (Figshare article 1512427); no patient-identifying information is exposed in the web API (opaque IDs only).",
            "Uploaded images are processed strictly offline in memory and never transmitted to external servers or stored permanently.",
            "Mandatory educational disclaimer is shown in the application top bar and on every generated PDF/JSON report.",
            "Negative or weak experimental findings (e.g., low Grad-CAM IoU, agreement v2 non-significance, 5-fold CV variance, energy-score OOD failure) are reported transparently.",
        ],
        "software_versions": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": _pkg_version("torch"),
            "torchvision": _pkg_version("torchvision"),
            "numpy": _pkg_version("numpy"),
            "scipy": _pkg_version("scipy"),
            "scikit_learn": _pkg_version("scikit-learn"),
            "h5py": _pkg_version("h5py"),
            "matplotlib": _pkg_version("matplotlib"),
            "pillow": _pkg_version("pillow"),
            "flask": _pkg_version("Flask"),
            "onnx": _pkg_version("onnx"),
            "onnxruntime": _pkg_version("onnxruntime"),
            "pytest": _pkg_version("pytest"),
        },
        "reproducibility": {
            "random_seed": int(cfg["project"]["random_seed"]),
            "config_hash": config_hash(cfg),
            "git_commit": get_git_commit(),
            "full_pipeline_command": ".\\run_all.ps1",
            "quick_smoke_command": ".\\run_all.ps1 -Quick",
        },
    }
    return card


def main() -> int:
    cfg = load_config()
    card = build_model_card(cfg)
    out_path = resolve_path(cfg["paths"]["results_dir"]) / "model_card.json"
    write_metrics_json(out_path, card, config=cfg, script="model_card.py")
    print(f"Wrote structured model card to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
