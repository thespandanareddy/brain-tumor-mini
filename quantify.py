"""Phase 5: Quantitative measurements from binary predicted or ground-truth tumor masks.

Pixel spacing source verified from data/raw/README 2024.txt:
  "The images have an in-plane resolution of 512 x 512 with pixel dimensions of 0.49 x 0.49 mm^2."
When resized to 128 x 128 (scale factor 4.0), one resized pixel approximates 1.96 x 1.96 mm^2 (3.8416 mm^2).
All metric areas in mm^2 are explicitly labelled approximate because 15 of 3,064 slices are natively
256 x 256 and uploaded external images may have unknown scanner pixel spacing.
"""

from __future__ import annotations

from typing import Any

import numpy as np

DEFAULT_NATIVE_SIZE = 512
DEFAULT_NATIVE_SPACING_MM = 0.49
DEFAULT_SPACING_SOURCE = "data/raw/README 2024.txt (512x512 in-plane resolution, 0.49x0.49 mm^2)"


def quantify_tumor_mask(
    mask: np.ndarray,
    *,
    native_reference_size: int = DEFAULT_NATIVE_SIZE,
    native_pixel_spacing_mm: float = DEFAULT_NATIVE_SPACING_MM,
    spacing_source: str = DEFAULT_SPACING_SOURCE,
) -> dict[str, Any] | None:
    """Compute quantitative spatial descriptors for a 2D binary tumor mask.

    Returns None when the mask is completely empty (0 foreground pixels).
    """
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D binary mask, got shape {arr.shape}")

    binary = arr > 0
    area_px = int(binary.sum())
    if area_px == 0:
        return None

    h, w = binary.shape
    total_px = int(h * w)
    area_pct = 100.0 * area_px / max(total_px, 1)

    # Scale native spacing proportionally to resized grid dimension
    scale_y = float(native_reference_size) / float(h)
    scale_x = float(native_reference_size) / float(w)
    px_mm_y = float(native_pixel_spacing_mm) * scale_y
    px_mm_x = float(native_pixel_spacing_mm) * scale_x
    area_mm2 = float(area_px) * px_mm_x * px_mm_y

    ys, xs = np.where(binary)
    cy = float(ys.mean())
    cx = float(xs.mean())
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())

    # Coarse anatomical image quadrant (in image coordinates, NOT DICOM left/right)
    rel_y = cy / float(h)
    rel_x = cx / float(w)
    if 0.40 <= rel_y <= 0.60 and 0.40 <= rel_x <= 0.60:
        location = "central"
    else:
        vert = "upper" if rel_y < 0.50 else "lower"
        horiz = "left" if rel_x < 0.50 else "right"
        location = f"{vert}-{horiz}"

    return {
        "area_px": area_px,
        "slice_pixels": total_px,
        "area_percent": round(float(area_pct), 2),
        "area_mm2_approx": round(area_mm2, 1),
        "equivalent_diameter_mm_approx": round(float(2.0 * np.sqrt(area_mm2 / np.pi)), 1),
        "pixel_spacing_mm_approx": round(float(0.5 * (px_mm_x + px_mm_y)), 4),
        "is_approximate": True,
        "spacing_source": spacing_source,
        "centroid_px": {"x": round(cx, 2), "y": round(cy, 2)},
        "bbox_px": {
            "x_min": x_min,
            "y_min": y_min,
            "x_max": x_max,
            "y_max": y_max,
            "width": int(x_max - x_min + 1),
            "height": int(y_max - y_min + 1),
        },
        "coarse_location": location,
    }
