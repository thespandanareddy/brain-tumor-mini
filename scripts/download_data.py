"""Stage 1: Download, extract, verify, and explore the Figshare Brain Tumor Dataset.

Dataset: Brain Tumor Dataset by Jun Cheng (Figshare Article ID: 1512427)
URL: https://figshare.com/articles/dataset/brain_tumor_dataset/1512427

Note: This dataset contains three brain tumor categories (meningioma, glioma,
pituitary tumor) and does NOT include a healthy/no-tumor class.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
import scipy.io
import yaml
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.repro import write_metrics_json


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or (PROJECT_ROOT / "config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def ensure_directories(cfg: dict[str, Any]) -> None:
    for key in [
        "results_dir",
        "metrics_dir",
        "charts_dir",
        "visualizations_dir",
        "models_dir",
        "logs_dir",
    ]:
        resolve_path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)
    resolve_path(cfg["dataset"]["raw_dir"]).mkdir(parents=True, exist_ok=True)
    resolve_path(cfg["dataset"]["extracted_dir"]).mkdir(parents=True, exist_ok=True)


def print_manual_download_instructions(raw_dir: Path, reason: str) -> None:
    print("\n" + "=" * 72)
    print("DATASET AUTOMATIC DOWNLOAD FAILED")
    print("=" * 72)
    print(f"Reason: {reason}\n")
    print("Please download the dataset manually:")
    print("  1. Visit: https://figshare.com/articles/dataset/brain_tumor_dataset/1512427")
    print("  2. Download all dataset files:")
    print("       - brainTumorDataPublic_1-766.zip")
    print("       - brainTumorDataPublic_767-1532.zip")
    print("       - brainTumorDataPublic_1533-2298.zip")
    print("       - brainTumorDataPublic_2299-3064.zip")
    print("       - cvind.mat (optional)")
    print("       - README 2024.txt (recommended)")
    print(f"  3. Place the downloaded files in:\n       {raw_dir}")
    print("  4. Re-run this script with:\n       python scripts/download_data.py --skip-download")
    print("=" * 72 + "\n")


def download_figshare_dataset(cfg: dict[str, Any]) -> bool:
    article_id = cfg["dataset"]["figshare_article_id"]
    raw_dir = resolve_path(cfg["dataset"]["raw_dir"])
    api_url = f"https://api.figshare.com/v2/articles/{article_id}"

    print(f"Querying Figshare API: {api_url}")
    try:
        resp = requests.get(api_url, timeout=30)
        resp.raise_for_status()
        article = resp.json()
    except requests.RequestException as exc:
        print_manual_download_instructions(raw_dir, f"Could not fetch Figshare metadata: {exc}")
        return False

    files = article.get("files", [])
    if not files:
        print_manual_download_instructions(raw_dir, "Figshare API returned no files.")
        return False

    print(f"Found {len(files)} files in '{article.get('title', 'dataset')}' (v{article.get('version', '?')}):")
    for file_info in files:
        fname = file_info["name"]
        expected_size = int(file_info["size"])
        url = file_info["download_url"]
        dest = raw_dir / fname

        if dest.exists() and dest.stat().st_size == expected_size:
            print(f"  [OK] Already downloaded: {fname} ({expected_size / (1024 * 1024):.1f} MB)")
            continue

        print(f"  Downloading {fname} ({expected_size / (1024 * 1024):.1f} MB)...")
        tmp_dest = raw_dir / f"{fname}.part"
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", expected_size))
                with open(tmp_dest, "wb") as f, tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=fname,
                ) as pbar:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            if tmp_dest.stat().st_size != expected_size:
                print_manual_download_instructions(
                    raw_dir,
                    f"Size mismatch for {fname}: expected {expected_size}, got {tmp_dest.stat().st_size}",
                )
                return False
            tmp_dest.replace(dest)
        except (requests.RequestException, OSError) as exc:
            if tmp_dest.exists():
                tmp_dest.unlink(missing_ok=True)
            print_manual_download_instructions(raw_dir, f"Failed downloading {fname}: {exc}")
            return False

    return True


def extract_archives(cfg: dict[str, Any]) -> int:
    raw_dir = resolve_path(cfg["dataset"]["raw_dir"])
    extracted_dir = resolve_path(cfg["dataset"]["extracted_dir"])
    extracted_dir.mkdir(parents=True, exist_ok=True)

    existing_mats = list(extracted_dir.glob("*.mat"))
    zip_files = sorted(raw_dir.glob("*.zip"))

    if not zip_files and not existing_mats:
        print_manual_download_instructions(
            raw_dir,
            f"No .zip files found in {raw_dir} and no .mat files in {extracted_dir}.",
        )
        return 0

    extracted_count = 0
    for zpath in zip_files:
        print(f"Extracting {zpath.name}...")
        try:
            with zipfile.ZipFile(zpath, "r") as zf:
                mat_members = [m for m in zf.namelist() if m.lower().endswith(".mat") and not m.endswith("/")]
                for member in tqdm(mat_members, desc=zpath.name, leave=False):
                    filename = Path(member).name
                    if filename.lower() == "cvind.mat":
                        continue
                    target = extracted_dir / filename
                    if not target.exists():
                        with zf.open(member) as src, open(target, "wb") as dst:
                            dst.write(src.read())
                    extracted_count += 1
        except zipfile.BadZipFile as exc:
            print(f"ERROR: Corrupted zip archive {zpath}: {exc}")
            return 0

    total_mats = len(list(extracted_dir.glob("*.mat")))
    print(f"Total extracted .mat slice files in {extracted_dir}: {total_mats}")
    return total_mats


def _decode_pid(raw_pid: Any) -> str:
    """Decode MATLAB PID stored in HDF5 (uint16 char array) or scipy struct."""
    if isinstance(raw_pid, str):
        return raw_pid.strip()
    arr = np.asarray(raw_pid)
    if arr.dtype.kind in ("U", "S"):
        return "".join(arr.astype(str).ravel()).strip()
    if arr.ndim >= 1 and arr.size > 1:
        chars = [chr(int(c)) for c in arr.ravel() if int(c) != 0]
        return "".join(chars).strip()
    return str(int(arr.ravel()[0]))


def read_mat_slice(mat_path: Path) -> tuple[dict[str, Any], list[str]]:
    """Read a single Figshare .mat file using h5py (v7.3) with scipy fallback.

    Returns (sample_dict, verified_field_names).
    HDF5 stores MATLAB column-major matrices transposed relative to MATLAB, so we
    transpose 2D image and tumorMask arrays identically to preserve alignment.
    """
    try:
        with h5py.File(mat_path, "r") as f:
            if "cjdata" not in f:
                raise KeyError(f"Missing 'cjdata' group in {mat_path.name}; keys={list(f.keys())}")
            grp = f["cjdata"]
            fields = sorted(list(grp.keys()))

            label = int(np.asarray(grp["label"]).ravel()[0])
            pid = _decode_pid(grp["PID"][()])
            image = np.asarray(grp["image"][()], dtype=np.float32).T
            mask = None
            if "tumorMask" in grp:
                mask = (np.asarray(grp["tumorMask"][()], dtype=np.uint8).T > 0).astype(np.uint8)
            has_border = "tumorBorder" in grp
            return {
                "file": mat_path.name,
                "label": label,
                "pid": pid,
                "image": image,
                "mask": mask,
                "has_border": has_border,
                "format": "hdf5_v7.3",
            }, fields
    except OSError:
        # Fallback for older MATLAB v5/v7 .mat files
        mat = scipy.io.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
        if "cjdata" not in mat:
            raise KeyError(f"Missing 'cjdata' struct in {mat_path.name}")
        cj = mat["cjdata"]
        fields = sorted([k for k in dir(cj) if not k.startswith("_")])
        label = int(np.asarray(cj.label).ravel()[0])
        pid = _decode_pid(cj.PID)
        image = np.asarray(cj.image, dtype=np.float32)
        mask = None
        if hasattr(cj, "tumorMask"):
            mask = (np.asarray(cj.tumorMask, dtype=np.uint8) > 0).astype(np.uint8)
        return {
            "file": mat_path.name,
            "label": label,
            "pid": pid,
            "image": image,
            "mask": mask,
            "has_border": hasattr(cj, "tumorBorder"),
            "format": "scipy_mat",
        }, fields


def normalize_to_uint8(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32)
    mn, mx = float(img.min()), float(img.max())
    if mx - mn < 1e-8:
        return np.zeros_like(img, dtype=np.uint8)
    scaled = (img - mn) / (mx - mn)
    return np.clip(np.round(scaled * 255.0), 0, 255).astype(np.uint8)


def inspect_and_explore(cfg: dict[str, Any]) -> dict[str, Any]:
    extracted_dir = resolve_path(cfg["dataset"]["extracted_dir"])
    label_map = {int(k): v for k, v in cfg["dataset"]["label_map"].items()}
    class_names = cfg["dataset"]["class_names"]

    mat_files = sorted(
        extracted_dir.glob("*.mat"),
        key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem,
    )
    if not mat_files:
        raise FileNotFoundError(f"No .mat files found in {extracted_dir}")

    print(f"\nInspecting {len(mat_files)} .mat files for integrity and metadata...")
    valid_records: list[dict[str, Any]] = []
    corrupted_files: list[dict[str, str]] = []
    observed_fields: set[str] = set()
    observed_formats: Counter[str] = Counter()
    observed_shapes: Counter[str] = Counter()
    slice_counts_by_class: Counter[str] = Counter()
    patients_by_class: dict[str, set[str]] = defaultdict(set)
    labels_per_patient: dict[str, set[int]] = defaultdict(set)
    slices_per_patient: Counter[str] = Counter()
    masks_valid = 0
    masks_non_empty = 0
    mask_area_ratios: list[float] = []

    sample_by_class: dict[str, dict[str, Any]] = {}

    for mat_path in tqdm(mat_files, desc="Verifying .mat files"):
        try:
            sample, fields = read_mat_slice(mat_path)
            observed_fields.update(fields)
            observed_formats[sample["format"]] += 1

            label = sample["label"]
            pid = sample["pid"]
            img = sample["image"]
            mask = sample["mask"]

            if label not in label_map:
                raise ValueError(f"Unexpected label {label}")
            if not pid:
                raise ValueError("Empty patient ID")
            if img.ndim != 2 or img.size == 0 or not np.isfinite(img).all():
                raise ValueError(f"Invalid image array shape={img.shape}")

            cls_name = label_map[label]
            shape_str = f"{img.shape[0]}x{img.shape[1]}"
            observed_shapes[shape_str] += 1
            slice_counts_by_class[cls_name] += 1
            patients_by_class[cls_name].add(pid)
            labels_per_patient[pid].add(label)
            slices_per_patient[pid] += 1

            has_valid_mask = mask is not None and mask.shape == img.shape
            if has_valid_mask:
                masks_valid += 1
                mask_pixels = int(mask.sum())
                if mask_pixels > 0:
                    masks_non_empty += 1
                    mask_area_ratios.append(mask_pixels / float(mask.size))

            valid_records.append(
                {
                    "file": sample["file"],
                    "pid": pid,
                    "label_raw": label,
                    "label_idx": class_names.index(cls_name),
                    "class_name": cls_name,
                    "shape": list(img.shape),
                    "has_mask": bool(has_valid_mask and int(mask.sum()) > 0),
                }
            )

            if cls_name not in sample_by_class and has_valid_mask and int(mask.sum()) > 0:
                sample_by_class[cls_name] = {
                    "file": sample["file"],
                    "pid": pid,
                    "image": img,
                    "mask": mask,
                }
        except Exception as exc:
            corrupted_files.append({"file": mat_path.name, "error": str(exc)})

    multi_label_patients = {
        pid: sorted(list(lbls)) for pid, lbls in labels_per_patient.items() if len(lbls) > 1
    }

    all_pids = sorted(list(labels_per_patient.keys()))
    counts_per_patient = list(slices_per_patient.values())

    stats = {
        "dataset_name": cfg["dataset"]["name"],
        "dataset_url": cfg["dataset"]["url"],
        "note_no_healthy_class": (
            "Dataset contains only 3 tumor categories (meningioma, glioma, pituitary tumor) "
            "and does NOT contain a healthy/no-tumor class."
        ),
        "verified_mat_fields": sorted(list(observed_fields)),
        "mat_file_formats": dict(observed_formats),
        "verified_label_mapping": {str(k): v for k, v in label_map.items()},
        "pid_representation": "String decoded from MATLAB cjdata.PID character array (e.g., first 5 PIDs listed)",
        "sample_pids": all_pids[:5],
        "total_mat_files_scanned": len(mat_files),
        "total_valid_images": len(valid_records),
        "corrupted_or_invalid_count": len(corrupted_files),
        "corrupted_files": corrupted_files[:20],
        "total_unique_patients": len(all_pids),
        "multi_label_patients_count": len(multi_label_patients),
        "images_per_class": {c: int(slice_counts_by_class[c]) for c in class_names},
        "class_distribution_percent": {
            c: round(100.0 * slice_counts_by_class[c] / max(len(valid_records), 1), 2)
            for c in class_names
        },
        "patients_per_class": {c: len(patients_by_class[c]) for c in class_names},
        "image_shapes": dict(observed_shapes),
        "slices_per_patient_summary": {
            "min": int(min(counts_per_patient)) if counts_per_patient else 0,
            "median": float(np.median(counts_per_patient)) if counts_per_patient else 0.0,
            "mean": round(float(np.mean(counts_per_patient)), 2) if counts_per_patient else 0.0,
            "max": int(max(counts_per_patient)) if counts_per_patient else 0,
        },
        "segmentation_masks": {
            "valid_shape_count": masks_valid,
            "non_empty_count": masks_non_empty,
            "coverage_percent": round(100.0 * masks_non_empty / max(len(valid_records), 1), 2),
            "mean_tumor_area_percent": round(100.0 * float(np.mean(mask_area_ratios)), 2)
            if mask_area_ratios
            else 0.0,
        },
    }

    # Save metadata index
    metadata_path = resolve_path(cfg["dataset"]["metadata_file"])
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(valid_records, f, indent=2)

    # Save JSON statistics with reproducibility provenance
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    stats_path = metrics_dir / "dataset_statistics.json"
    write_metrics_json(stats_path, stats, config=cfg, script="scripts/download_data.py")

    # Save human-readable text report
    report_lines = [
        "FIGSHARE BRAIN TUMOR DATASET EXPLORATION REPORT",
        "=" * 60,
        f"Dataset: {stats['dataset_name']}",
        f"Source URL: {stats['dataset_url']}",
        f"Verified MATLAB cjdata fields: {', '.join(stats['verified_mat_fields'])}",
        f"File formats detected: {stats['mat_file_formats']}",
        f"Verified label mapping: {stats['verified_label_mapping']}",
        f"Sample Patient IDs: {', '.join(stats['sample_pids'])}",
        "",
        f"Total .mat files scanned: {stats['total_mat_files_scanned']}",
        f"Total valid MRI slices:   {stats['total_valid_images']}",
        f"Corrupted/invalid files:  {stats['corrupted_or_invalid_count']}",
        f"Total unique patients:    {stats['total_unique_patients']}",
        f"Patients with >1 class:   {stats['multi_label_patients_count']}",
        "",
        "Slices & Patients per Tumor Category:",
    ]
    for c in class_names:
        report_lines.append(
            f"  - {c.capitalize():12s}: {stats['images_per_class'][c]:4d} slices "
            f"({stats['class_distribution_percent'][c]:5.2f}%) | "
            f"{stats['patients_per_class'][c]:3d} patients"
        )
    report_lines.extend(
        [
            "",
            f"Image shapes observed: {stats['image_shapes']}",
            f"Slices per patient: min={stats['slices_per_patient_summary']['min']}, "
            f"median={stats['slices_per_patient_summary']['median']}, "
            f"mean={stats['slices_per_patient_summary']['mean']}, "
            f"max={stats['slices_per_patient_summary']['max']}",
            f"Valid non-empty tumor masks: {stats['segmentation_masks']['non_empty_count']} / "
            f"{stats['total_valid_images']} ({stats['segmentation_masks']['coverage_percent']}%)",
            f"Mean tumor mask area: {stats['segmentation_masks']['mean_tumor_area_percent']}% of slice",
            "",
            "IMPORTANT SCOPE NOTE:",
            "This dataset contains ONLY three brain tumor classes (meningioma, glioma,",
            "pituitary tumor). It does NOT contain healthy/no-tumor brain MRI scans.",
        ]
    )
    report_text = "\n".join(report_lines)
    report_path = metrics_dir / "dataset_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")

    print("\n" + report_text)

    # Save class distribution chart
    save_class_distribution_chart(stats, class_names, resolve_path(cfg["paths"]["charts_dir"]))

    # Save sample MRI images grid + individual sample PNGs for testing the Flask app
    save_sample_visualizations(
        sample_by_class,
        class_names,
        resolve_path(cfg["paths"]["visualizations_dir"]),
    )

    return stats


def save_class_distribution_chart(
    stats: dict[str, Any], class_names: list[str], charts_dir: Path
) -> None:
    slice_counts = [stats["images_per_class"][c] for c in class_names]
    patient_counts = [stats["patients_per_class"][c] for c in class_names]
    labels = [c.capitalize() for c in class_names]
    colors = ["#0E7C86", "#2B5B84", "#4A90A4"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)

    bars1 = axes[0].bar(labels, slice_counts, color=colors, edgecolor="#12263A", linewidth=0.8)
    axes[0].set_title("MRI Slice Distribution by Tumor Category", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Number of 2D MRI Slices")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars1, slice_counts):
        pct = 100.0 * val / max(sum(slice_counts), 1)
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 20,
            f"{val}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[0].set_ylim(0, max(slice_counts) * 1.18)

    bars2 = axes[1].bar(labels, patient_counts, color=colors, edgecolor="#12263A", linewidth=0.8)
    axes[1].set_title("Unique Patient Distribution by Tumor Category", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Number of Unique Patients")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars2, patient_counts):
        pct = 100.0 * val / max(sum(patient_counts), 1)
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.5,
            f"{val}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[1].set_ylim(0, max(patient_counts) * 1.2)

    fig.suptitle(
        "Figshare Brain Tumor Dataset (Jun Cheng) — Class Distribution",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = charts_dir / "class_distribution.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved class distribution chart: {out_path}")


def save_sample_visualizations(
    sample_by_class: dict[str, dict[str, Any]],
    class_names: list[str],
    vis_dir: Path,
) -> None:
    if not sample_by_class:
        return

    samples_png_dir = vis_dir / "sample_inputs"
    samples_png_dir.mkdir(parents=True, exist_ok=True)

    rows = len(class_names)
    fig, axes = plt.subplots(rows, 3, figsize=(9.5, 3.2 * rows), dpi=150)
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, cls_name in enumerate(class_names):
        if cls_name not in sample_by_class:
            continue
        item = sample_by_class[cls_name]
        img_u8 = normalize_to_uint8(item["image"])
        mask = item["mask"]

        # Save clean grayscale PNG for easy manual testing in the web app
        sample_png_path = samples_png_dir / f"sample_{cls_name}_{Path(item['file']).stem}.png"
        Image.fromarray(img_u8, mode="L").save(sample_png_path)

        axes[row_idx, 0].imshow(img_u8, cmap="gray")
        axes[row_idx, 0].set_title(f"{cls_name.capitalize()} ({item['file']}, PID {item['pid']})", fontsize=9)
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(mask, cmap="gray")
        axes[row_idx, 1].set_title("Ground-Truth Tumor Mask", fontsize=9)
        axes[row_idx, 1].axis("off")

        axes[row_idx, 2].imshow(img_u8, cmap="gray")
        axes[row_idx, 2].imshow(np.ma.masked_where(mask == 0, mask), cmap="autumn", alpha=0.45)
        axes[row_idx, 2].set_title("MRI + Tumor Mask Overlay", fontsize=9)
        axes[row_idx, 2].axis("off")

    fig.suptitle("Sample MRI Slices and Ground-Truth Tumor Masks per Category", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path = vis_dir / "sample_mri_images.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved sample MRI visualization: {out_path}")
    print(f"Saved sample PNG inputs for Flask app in: {samples_png_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download, extract, verify, and explore the Figshare Brain Tumor Dataset."
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading from Figshare and use files already present in data/raw/ or data/extracted/mat/.",
    )
    args = parser.parse_args()

    cfg = load_config()
    ensure_directories(cfg)

    if not args.skip_download:
        ok = download_figshare_dataset(cfg)
        if not ok:
            return 1

    total_mats = extract_archives(cfg)
    if total_mats == 0:
        return 1

    inspect_and_explore(cfg)
    print("\nStage 1 complete: dataset downloaded, verified, and exploration report saved.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
