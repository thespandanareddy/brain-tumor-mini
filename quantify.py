"""Phase 5: Quantitative measurements from binary predicted or ground-truth tumor masks.

Pixel spacing source verified from data/raw/README 2024.txt:
  "The images have an in-plane resolution of 512 x 512 with pixel dimensions of 0.49 x 0.49 mm^2."
When resized to 128 x 128 (scale factor 4.0), one resized pixel approximates 1.96 x 1.96 mm^2 (3.8416 mm^2).
All metric areas in mm^2 are explicitly labelled approximate because 15 of 3,064 slices are natively
256 x 256 and uploaded external images may have unknown scanner pixel spacing.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import binary_erosion, label as ndimage_label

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


def _trace_outer_contour(binary: np.ndarray) -> list[tuple[float, float]]:
    """Trace the ordered outer boundary of a single 2D binary component (Moore-Neighbor)."""
    h, w = binary.shape
    padded = np.pad(binary.astype(np.uint8), 1, mode="constant", constant_values=0)
    ys, xs = np.where(padded > 0)
    if len(ys) == 0:
        return []

    # Top-most, then left-most foreground pixel
    start_r = int(ys[0])
    start_c = int(xs[0])

    # Clockwise 8-neighborhood offsets starting from West (entry pixel is guaranteed background)
    dirs = [
        (0, -1),   # 0: W
        (-1, -1),  # 1: NW
        (-1, 0),   # 2: N
        (-1, 1),   # 3: NE
        (0, 1),    # 4: E
        (1, 1),    # 5: SE
        (1, 0),    # 6: S
        (1, -1),   # 7: SW
    ]

    contour: list[tuple[int, int]] = [(start_r, start_c)]
    cur_r, cur_c = start_r, start_c
    # Previous background direction index (from cur back toward the West empty pixel)
    back_dir = 0
    max_steps = int(padded.sum()) * 4 + 32

    for _ in range(max_steps):
        found = False
        for offset in range(1, 9):
            d_idx = (back_dir + offset) % 8
            nr = cur_r + dirs[d_idx][0]
            nc = cur_c + dirs[d_idx][1]
            if padded[nr, nc]:
                if nr == start_r and nc == start_c and len(contour) > 2:
                    return [((c - 0.5) / float(w), (r - 0.5) / float(h)) for (r, c) in contour]
                contour.append((nr, nc))
                cur_r, cur_c = nr, nc
                # Reverse of movement direction is (d_idx + 4) % 8; back-track starts from neighbor before entry
                back_dir = (d_idx + 4) % 8
                found = True
                break
        if not found:
            break

    return [((c - 0.5) / float(w), (r - 0.5) / float(h)) for (r, c) in contour]


def _rdp_simplify(points: list[tuple[float, float]], eps: float) -> list[tuple[float, float]]:
    """Ramer-Douglas-Peucker polyline simplification for clean geometric PACS polygons."""
    if len(points) <= 4:
        return points

    # Find farthest point from the segment connecting first and last points
    x1, y1 = points[0]
    x2, y2 = points[-1]
    dx = x2 - x1
    dy = y2 - y1
    seg_len = math.hypot(dx, dy)

    max_dist = -1.0
    max_idx = 0
    for i in range(1, len(points) - 1):
        px, py = points[i]
        if seg_len < 1e-9:
            dist = math.hypot(px - x1, py - y1)
        else:
            dist = abs(dy * px - dx * py + x2 * y1 - y2 * x1) / seg_len
        if dist > max_dist:
            max_dist = dist
            max_idx = i

    if max_dist > eps:
        left = _rdp_simplify(points[: max_idx + 1], eps)
        right = _rdp_simplify(points[max_idx:], eps)
        return left[:-1] + right
    return [points[0], points[-1]]


def compute_tumor_hud_geometry(
    mask: np.ndarray | None,
    heatmap_01: np.ndarray | None = None,
    *,
    native_reference_size: int = DEFAULT_NATIVE_SIZE,
    native_pixel_spacing_mm: float = DEFAULT_NATIVE_SPACING_MM,
) -> dict[str, Any] | None:
    """Compute normalized (0..1) PACS HUD annotation geometry directly from predicted mask.

    Returns bounding box, centroid, exact major/minor caliper axes in mm, area in cm^2 & mm^2,
    major-axis orientation angle, and simplified outer contour polygon for crisp Canvas drawing.
    Falls back to CAM peak focus (without size claims) if the U-Net mask is empty.
    """
    if mask is not None:
        arr = np.asarray(mask)
        if arr.ndim == 2 and int((arr > 0).sum()) >= 4:
            binary = arr > 0
            h, w = binary.shape
            px_mm_y = float(native_pixel_spacing_mm) * (float(native_reference_size) / float(h))
            px_mm_x = float(native_pixel_spacing_mm) * (float(native_reference_size) / float(w))
            area_px = int(binary.sum())
            area_mm2 = float(area_px) * px_mm_x * px_mm_y
            area_cm2 = area_mm2 / 100.0

            # Full-mask bounding box
            all_ys, all_xs = np.where(binary)
            bbox_norm = {
                "x_min": round(float(all_xs.min()) / float(w), 4),
                "y_min": round(float(all_ys.min()) / float(h), 4),
                "x_max": round(float(all_xs.max() + 1) / float(w), 4),
                "y_max": round(float(all_ys.max() + 1) / float(h), 4),
            }

            # Largest connected component for clean calipers & primary outer polygon
            labeled, n_comp = ndimage_label(binary)
            if n_comp > 1:
                counts = np.bincount(labeled.ravel())
                counts[0] = 0
                primary_id = int(counts.argmax())
                primary = labeled == primary_id
            else:
                primary = binary

            pys, pxs = np.where(primary)
            cx_px = float(pxs.mean())
            cy_px = float(pys.mean())
            centroid_norm = {
                "x": round((cx_px + 0.5) / float(w), 4),
                "y": round((cy_px + 0.5) / float(h), 4),
            }

            # Exact outer boundary pixels of primary component for Feret major axis
            eroded = binary_erosion(primary, iterations=1)
            boundary = np.logical_and(primary, np.logical_not(eroded))
            bys, bxs = np.where(boundary)
            if len(bys) < 2:
                bys, bxs = pys, pxs

            # Subsample boundary if extremely large to keep O(N^2) < 1ms
            if len(bys) > 400:
                step = max(1, len(bys) // 400)
                bys = bys[::step]
                bxs = bxs[::step]

            bx_mm = (bxs.astype(np.float64) + 0.5) * px_mm_x
            by_mm = (bys.astype(np.float64) + 0.5) * px_mm_y
            dx_mat = bx_mm[:, None] - bx_mm[None, :]
            dy_mat = by_mm[:, None] - by_mm[None, :]
            dist2 = dx_mat * dx_mat + dy_mat * dy_mat
            flat_idx = int(np.argmax(dist2))
            i1, i2 = divmod(flat_idx, len(bxs))
            major_mm = float(math.sqrt(float(dist2[i1, i2])))

            # Ensure consistent left-to-right ordering of major axis endpoints
            x1_px, y1_px = float(bxs[i1]) + 0.5, float(bys[i1]) + 0.5
            x2_px, y2_px = float(bxs[i2]) + 0.5, float(bys[i2]) + 0.5
            if x1_px > x2_px:
                x1_px, y1_px, x2_px, y2_px = x2_px, y2_px, x1_px, y1_px

            vx_mm = (x2_px - x1_px) * px_mm_x
            vy_mm = (y2_px - y1_px) * px_mm_y
            angle_deg = abs(math.degrees(math.atan2(vy_mm, vx_mm)))
            if angle_deg > 90.0:
                angle_deg = 180.0 - angle_deg

            major_axis = {
                "x1": round(x1_px / float(w), 4),
                "y1": round(y1_px / float(h), 4),
                "x2": round(x2_px / float(w), 4),
                "y2": round(y2_px / float(h), 4),
                "length_mm": round(max(major_mm, 0.5), 1),
            }

            # Widest perpendicular chord strictly spanning primary tumor pixels
            minor_axis: dict[str, Any] | None = None
            axis_len = math.hypot(vx_mm, vy_mm)
            if axis_len > 1e-6:
                ux, uy = vx_mm / axis_len, vy_mm / axis_len
                nx, ny = -uy, ux  # perpendicular unit vector in mm space
                pts_x_mm = (pxs.astype(np.float64) + 0.5) * px_mm_x
                pts_y_mm = (pys.astype(np.float64) + 0.5) * px_mm_y
                origin_x = x1_px * px_mm_x
                origin_y = y1_px * px_mm_y
                proj_u = (pts_x_mm - origin_x) * ux + (pts_y_mm - origin_y) * uy
                proj_n = (pts_x_mm - origin_x) * nx + (pts_y_mm - origin_y) * ny

                best_span = 0.0
                best_pair: tuple[int, int] | None = None
                band_half = max(px_mm_x, px_mm_y) * 0.9
                for frac in (0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75):
                    target_u = frac * axis_len
                    in_band = np.where(np.abs(proj_u - target_u) <= band_half)[0]
                    if len(in_band) >= 2:
                        band_n = proj_n[in_band]
                        lo_idx = int(in_band[int(np.argmin(band_n))])
                        hi_idx = int(in_band[int(np.argmax(band_n))])
                        span = float(proj_n[hi_idx] - proj_n[lo_idx])
                        if span > best_span:
                            best_span = span
                            best_pair = (lo_idx, hi_idx)

                if best_pair is not None and best_span >= 3.0:
                    lo_i, hi_i = best_pair
                    minor_axis = {
                        "x1": round((float(pxs[lo_i]) + 0.5) / float(w), 4),
                        "y1": round((float(pys[lo_i]) + 0.5) / float(h), 4),
                        "x2": round((float(pxs[hi_i]) + 0.5) / float(w), 4),
                        "y2": round((float(pys[hi_i]) + 0.5) / float(h), 4),
                        "length_mm": round(best_span, 1),
                    }

            # Traced & lightly simplified geometric polygon contour (matches PACS polygon look)
            raw_contour = _trace_outer_contour(primary)
            if len(raw_contour) > 6:
                half = len(raw_contour) // 2
                c1 = _rdp_simplify(raw_contour[: half + 1], eps=0.0075)
                c2 = _rdp_simplify(raw_contour[half:] + [raw_contour[0]], eps=0.0075)
                simplified = c1[:-1] + c2[:-1]
            else:
                simplified = raw_contour
            contour_norm = [[round(pt[0], 4), round(pt[1], 4)] for pt in simplified[:80]]

            return {
                "detected": True,
                "source": "segmentation",
                "centroid_norm": centroid_norm,
                "bbox_norm": bbox_norm,
                "major_axis": major_axis,
                "minor_axis": minor_axis,
                "angle_deg": round(angle_deg, 1),
                "area_mm2": round(area_mm2, 1),
                "area_cm2": round(area_cm2, 2),
                "equiv_diameter_mm": round(float(2.0 * math.sqrt(area_mm2 / math.pi)), 1),
                "contour_norm": contour_norm,
                "num_components": int(n_comp),
            }

    # Graceful fallback: if U-Net predicted empty mask on an accepted MRI, point arrow to CAM peak focus
    if heatmap_01 is not None:
        hm = np.asarray(heatmap_01, dtype=np.float32)
        if hm.ndim == 2 and float(hm.max()) > 0.05:
            h, w = hm.shape
            thr = max(0.55, float(np.percentile(hm, 92)))
            hot = hm >= thr
            hys, hxs = np.where(hot)
            if len(hys) > 0:
                cx = float(hxs.mean() + 0.5) / float(w)
                cy = float(hys.mean() + 0.5) / float(h)
                return {
                    "detected": True,
                    "source": "cam_focus",
                    "centroid_norm": {"x": round(cx, 4), "y": round(cy, 4)},
                    "bbox_norm": {
                        "x_min": round(float(hxs.min()) / float(w), 4),
                        "y_min": round(float(hys.min()) / float(h), 4),
                        "x_max": round(float(hxs.max() + 1) / float(w), 4),
                        "y_max": round(float(hys.max() + 1) / float(h), 4),
                    },
                    "major_axis": None,
                    "minor_axis": None,
                    "angle_deg": None,
                    "area_mm2": None,
                    "area_cm2": None,
                    "equiv_diameter_mm": None,
                    "contour_norm": [],
                    "num_components": 0,
                }

    return None
