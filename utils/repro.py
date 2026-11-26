"""Reproducibility utilities: deterministic seeding, config hashing, and provenance metrics writing."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def set_all_seeds(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs and enable CPU-safe deterministic algorithms."""
    seed_int = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed_int)
    random.seed(seed_int)
    np.random.seed(seed_int)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)
    try:
        # warn_only=True avoids hard failure on CPU ops without deterministic kernels (e.g. bilinear backward)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def config_hash(config: dict[str, Any]) -> str:
    """Return a stable SHA-256 hex digest of a canonical YAML representation of config."""
    canonical = yaml.safe_dump(
        config,
        sort_keys=True,
        default_flow_style=False,
        allow_unicode=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def get_git_commit(repo_root: Path | None = None) -> str:
    """Return the current short git commit SHA, or 'unknown' if unavailable."""
    cwd = repo_root or PROJECT_ROOT
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return out.decode("utf-8").strip() or "unknown"
    except Exception:
        return "unknown"


def _load_default_config() -> dict[str, Any]:
    cfg_path = PROJECT_ROOT / "config.yaml"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
            if isinstance(data, dict):
                return data
    return {}


def _infer_caller_script() -> str:
    stack = inspect.stack()
    for frame_info in stack[2:]:
        fname = Path(frame_info.filename).name
        if fname != Path(__file__).name:
            return fname
    return "unknown"


def write_metrics_json(
    path: Path | str,
    payload: dict[str, Any],
    *,
    config: dict[str, Any] | None = None,
    seed: int | None = None,
    script: str | None = None,
) -> dict[str, Any]:
    """Write a metrics dictionary to JSON with automatic reproducibility provenance fields.

    Preserves all existing payload keys and attaches:
      - config_hash: SHA-256 of canonical config.yaml
      - seed: random seed used
      - timestamp_utc: ISO-8601 UTC timestamp
      - git_commit: short git SHA of HEAD
      - script: calling script filename
    """
    cfg = config if config is not None else _load_default_config()
    resolved_seed = (
        int(seed)
        if seed is not None
        else int(cfg.get("project", {}).get("random_seed", 42))
    )
    resolved_script = script or _infer_caller_script()

    enriched = dict(payload)
    enriched["config_hash"] = config_hash(cfg)
    enriched["seed"] = resolved_seed
    enriched["timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    enriched["git_commit"] = get_git_commit()
    enriched["script"] = resolved_script

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(enriched, f, indent=2)
    return enriched
