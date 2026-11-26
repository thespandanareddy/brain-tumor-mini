"""Phase 7B: Edge Deployment Benchmark (FP32 PyTorch, ONNX Runtime, Dynamic int8 Quantization).

Exports CustomCNN and MobileNetV2 to ONNX (opset 17 when supported), applies PyTorch
dynamic int8 quantization to Linear layers, and benchmarks:
  - Model file size (MB)
  - Median and p95 latency per slice over 100 runs at 1 thread and 4 threads
  - Unseen test slice accuracy (n=480) to prove accuracy is preserved.
"""

from __future__ import annotations

import copy
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from data_prep import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_or_load_dataset,
    load_config,
    resolve_path,
    save_or_load_splits,
)
from evaluate import load_trained_classifier
from utils.repro import set_all_seeds, write_metrics_json


def _prepare_test_tensor(dataset: dict[str, np.ndarray], test_idx: np.ndarray, in_channels: int) -> torch.Tensor:
    imgs = dataset["images"][test_idx].astype(np.float32) / 255.0
    if in_channels == 1:
        return torch.from_numpy(imgs[:, None, :, :].astype(np.float32))
    rgb = np.repeat(imgs[:, None, :, :], 3, axis=1).astype(np.float32)
    rgb = (rgb - IMAGENET_MEAN[None, :, :, :]) / IMAGENET_STD[None, :, :, :]
    return torch.from_numpy(rgb.astype(np.float32))


def _benchmark_torch_model(
    model: nn.Module,
    sample_x: torch.Tensor,
    test_x: torch.Tensor,
    test_y: np.ndarray,
    thread_counts: list[int],
    n_runs: int = 100,
    warmup: int = 10,
) -> dict[str, Any]:
    model.eval()
    latencies: dict[str, dict[str, float]] = {}
    for nt in thread_counts:
        torch.set_num_threads(int(nt))
        with torch.no_grad():
            for _ in range(warmup):
                _ = model(sample_x)
            times_ms = []
            for _ in range(n_runs):
                t0 = time.perf_counter()
                _ = model(sample_x)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
        latencies[f"{nt}_threads"] = {
            "median_ms": round(float(np.median(times_ms)), 3),
            "p95_ms": round(float(np.percentile(times_ms, 95)), 3),
            "mean_ms": round(float(np.mean(times_ms)), 3),
        }

    # Test accuracy on all 480 test slices
    torch.set_num_threads(max(thread_counts))
    preds = []
    with torch.no_grad():
        for i in range(0, len(test_x), 32):
            logits = model(test_x[i : i + 32])
            preds.append(logits.argmax(dim=1).numpy())
    y_pred = np.concatenate(preds, axis=0)
    acc = float((y_pred == test_y).mean())
    return {"latencies": latencies, "test_slice_accuracy": round(acc, 4)}


def apply_dynamic_int8(model: nn.Module) -> tuple[nn.Module, dict[str, Any]]:
    """Apply PyTorch dynamic int8 quantization to Linear layers and report what changed."""
    linear_layers = [name for name, mod in model.named_modules() if isinstance(mod, nn.Linear)]
    conv_layers = [name for name, mod in model.named_modules() if isinstance(mod, nn.Conv2d)]

    m_copy = copy.deepcopy(model).eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q_model = torch.ao.quantization.quantize_dynamic(
            m_copy, {nn.Linear}, dtype=torch.qint8
        )
    return q_model, {
        "quantized_layer_types": ["nn.Linear"],
        "quantized_layer_count": len(linear_layers),
        "quantized_layer_names": linear_layers,
        "unchanged_conv2d_count": len(conv_layers),
        "note": (
            f"Dynamic int8 quantized {len(linear_layers)} Linear layer(s); "
            f"{len(conv_layers)} Conv2d layers remain FP32 (PyTorch dynamic quantization targets Linear/RNN)."
        ),
    }


def export_onnx_safe(
    model: nn.Module,
    sample_x: torch.Tensor,
    onnx_path: Path,
    opset: int = 17,
) -> tuple[bool, str]:
    """Export model to ONNX (opset 17) using legacy TorchScript exporter for offline stability."""
    model.eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(
                model,
                (sample_x,),
                str(onnx_path),
                export_params=True,
                opset_version=int(opset),
                do_constant_folding=True,
                input_names=["input"],
                output_names=["logits"],
                dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                dynamo=False,
            )
        return True, "exported"
    except Exception as exc:
        return False, f"ONNX export failed: {exc}"


def _benchmark_onnxruntime(
    onnx_path: Path,
    sample_x: torch.Tensor,
    test_x: torch.Tensor,
    test_y: np.ndarray,
    fp32_logits_sample: np.ndarray,
    thread_counts: list[int],
    n_runs: int = 100,
    warmup: int = 10,
) -> dict[str, Any]:
    try:
        import onnxruntime as ort
    except Exception as exc:
        return {"available": False, "reason": f"onnxruntime not available ({exc})"}

    x_np = sample_x.numpy().astype(np.float32)
    latencies: dict[str, dict[str, float]] = {}
    max_abs_diff = None
    acc = None

    for nt in thread_counts:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(nt)
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name

        for _ in range(warmup):
            out = sess.run(None, {inp_name: x_np})[0]
        if max_abs_diff is None:
            max_abs_diff = float(np.max(np.abs(out - fp32_logits_sample)))

        times_ms = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = sess.run(None, {inp_name: x_np})
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        latencies[f"{nt}_threads"] = {
            "median_ms": round(float(np.median(times_ms)), 3),
            "p95_ms": round(float(np.percentile(times_ms, 95)), 3),
            "mean_ms": round(float(np.mean(times_ms)), 3),
        }

        if nt == max(thread_counts):
            preds = []
            tx_np = test_x.numpy().astype(np.float32)
            for i in range(0, len(tx_np), 32):
                lg = sess.run(None, {inp_name: tx_np[i : i + 32]})[0]
                preds.append(np.argmax(lg, axis=1))
            acc = float((np.concatenate(preds, axis=0) == test_y).mean())

    return {
        "available": True,
        "file_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "max_abs_diff_vs_fp32": round(float(max_abs_diff or 0.0), 6),
        "test_slice_accuracy": round(float(acc or 0.0), 4),
        "latencies": latencies,
    }


def save_edge_chart(bench: dict[str, Any], out_path: Path) -> None:
    models = list(bench["models"].keys())
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=150)

    # Panel 1: Median latency at 4 threads (ms)
    # Panel 2: Model size (MB)
    runtimes = ["pytorch_fp32", "pytorch_int8_dynamic", "onnxruntime"]
    rt_labels = {"pytorch_fp32": "PyTorch FP32", "pytorch_int8_dynamic": "PyTorch int8 (Linear)", "onnxruntime": "ONNX Runtime"}
    rt_colors = {"pytorch_fp32": "#0F5C7A", "pytorch_int8_dynamic": "#1E7B4F", "onnxruntime": "#16202A"}

    present_rts = [
        rt for rt in runtimes
        if any(bench["models"][m].get(rt, {}).get("available", True) and "latencies" in bench["models"][m].get(rt, {}) for m in models)
    ]
    x = np.arange(len(models))
    width = 0.72 / max(len(present_rts), 1)

    for idx_r, rt in enumerate(present_rts):
        offset = (idx_r - (len(present_rts) - 1) / 2.0) * width
        lats = []
        sizes = []
        for m in models:
            entry = bench["models"][m].get(rt, {})
            lats.append(entry.get("latencies", {}).get("4_threads", {}).get("median_ms", 0.0))
            sizes.append(entry.get("file_size_mb", 0.0))

        b1 = axes[0].bar(x + offset, lats, width, label=rt_labels[rt], color=rt_colors[rt], alpha=0.88)
        b2 = axes[1].bar(x + offset, sizes, width, label=rt_labels[rt], color=rt_colors[rt], alpha=0.88)
        for bar, v in zip(b1, lats):
            if v > 0:
                axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", fontsize=8)
        for bar, v in zip(b2, sizes):
            if v > 0:
                axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", fontsize=8)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models)
    axes[0].set_ylabel("Median Latency per Slice (ms, 4 threads)")
    axes[0].set_title("CPU Inference Latency (100 runs)", fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models)
    axes[1].set_ylabel("Serialized Model Size (MB)")
    axes[1].set_title("Artifact Footprint on Disk", fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8)

    fig.suptitle("Edge CPU Deployment Benchmark (Windows CPU, 128x128 Input)", fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    set_all_seeds(seed)
    device = torch.device("cpu")
    dataset = build_or_load_dataset(cfg)
    patient_splits, _ = save_or_load_splits(cfg, dataset)

    models_dir = resolve_path(cfg["paths"]["models_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    charts_dir = resolve_path(cfg["paths"]["charts_dir"])

    edge_cfg = cfg.get("edge", {})
    opset = int(edge_cfg.get("onnx_opset", 17))
    n_runs = int(edge_cfg.get("benchmark_runs", 100))
    warmup = int(edge_cfg.get("warmup_runs", 10))
    thread_counts = [int(t) for t in edge_cfg.get("thread_counts", [1, 4])]

    test_idx = np.asarray(patient_splits["test_idx"], dtype=np.int64)
    test_y = dataset["labels"][test_idx].astype(np.int64)

    bench_payload: dict[str, Any] = {
        "n_runs": n_runs,
        "warmup_runs": warmup,
        "thread_counts": thread_counts,
        "onnx_opset": opset,
        "n_test_slices": int(len(test_idx)),
        "models": {},
    }

    for model_name in ("custom_cnn", "mobilenet_v2"):
        ckpt_path = models_dir / f"{model_name}_patient_best.pt"
        if not ckpt_path.exists():
            continue
        model, ckpt = load_trained_classifier(ckpt_path, cfg, device)
        in_ch = int(ckpt["model_meta"]["in_channels"])
        test_x = _prepare_test_tensor(dataset, test_idx, in_ch)
        sample_x = test_x[:1]

        with torch.no_grad():
            fp32_sample_logits = model(sample_x).numpy()

        # 1. FP32 PyTorch
        fp32_state_path = models_dir / f"{model_name}_fp32_weights.pt"
        torch.save(model.state_dict(), fp32_state_path)
        fp32_res = _benchmark_torch_model(model, sample_x, test_x, test_y, thread_counts, n_runs, warmup)
        fp32_res["available"] = True
        fp32_res["file_size_mb"] = round(fp32_state_path.stat().st_size / (1024 * 1024), 3)
        fp32_state_path.unlink(missing_ok=True)

        # 2. Dynamic int8 quantization (Linear layers)
        q_model, q_info = apply_dynamic_int8(model)
        q_path = models_dir / f"{model_name}_int8_dynamic.pt"
        torch.save(q_model.state_dict(), q_path)
        q_res = _benchmark_torch_model(q_model, sample_x, test_x, test_y, thread_counts, n_runs, warmup)
        q_res["available"] = True
        q_res["file_size_mb"] = round(q_path.stat().st_size / (1024 * 1024), 3)
        q_res["quantization_details"] = q_info

        # 3. ONNX export + optional ONNX Runtime benchmark
        onnx_path = models_dir / f"{model_name}.onnx"
        exported, exp_msg = export_onnx_safe(model, sample_x, onnx_path, opset=opset)
        if exported and onnx_path.exists():
            ort_res = _benchmark_onnxruntime(
                onnx_path, sample_x, test_x, test_y, fp32_sample_logits, thread_counts, n_runs, warmup
            )
            ort_res["onnx_exported"] = True
            ort_res["onnx_file_size_mb"] = round(onnx_path.stat().st_size / (1024 * 1024), 3)
        else:
            ort_res = {"available": False, "onnx_exported": False, "reason": exp_msg}

        bench_payload["models"][model_name] = {
            "pytorch_fp32": fp32_res,
            "pytorch_int8_dynamic": q_res,
            "onnxruntime": ort_res,
        }

    # Restore default 4 CPU threads
    torch.set_num_threads(int(cfg["cpu"]["num_threads"]))
    write_metrics_json(metrics_dir / "edge_benchmark.json", bench_payload, config=cfg, seed=seed, script="benchmark_edge.py")
    save_edge_chart(bench_payload, charts_dir / "edge_benchmark.png")

    print("\n" + "=" * 96)
    print(f"EDGE BENCHMARK SUMMARY ({n_runs} runs/slice, n={len(test_idx)} test accuracy verification)")
    print("=" * 96)
    for m_name, m_res in bench_payload["models"].items():
        print(f"\nModel: {m_name}")
        for rt_name in ("pytorch_fp32", "pytorch_int8_dynamic", "onnxruntime"):
            r = m_res[rt_name]
            if not r.get("available"):
                print(f"  {rt_name:22s} | SKIPPED: {r.get('reason')}")
                continue
            l1 = r["latencies"]["1_threads"]
            l4 = r["latencies"]["4_threads"]
            print(
                f"  {rt_name:22s} | Size={r['file_size_mb']:6.3f} MB | "
                f"1T={l1['median_ms']:6.2f}ms (p95 {l1['p95_ms']:6.2f}) | "
                f"4T={l4['median_ms']:6.2f}ms (p95 {l4['p95_ms']:6.2f}) | "
                f"TestAcc={r['test_slice_accuracy']:.4f}"
            )
    print("=" * 96)
    return 0


if __name__ == "__main__":
    sys.exit(main())
