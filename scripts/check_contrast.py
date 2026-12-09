"""WCAG 2.2 AA contrast ratio audit for all NeuroScan AI Black & #58A4AE Teal tokens."""

from __future__ import annotations

import sys


def _rel_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast_ratio(fg: str, bg: str) -> float:
    l1 = _rel_luminance(fg)
    l2 = _rel_luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


PAIRS = [
    ("Primary teal (#58A4AE) on black (#000000)", "#58A4AE", "#000000", 4.5),
    ("Primary teal (#58A4AE) on panel (#070B0C)", "#58A4AE", "#070B0C", 4.5),
    ("Primary teal (#58A4AE) on raised (#0B1214)", "#58A4AE", "#0B1214", 4.5),
    ("Primary teal (#58A4AE) on subtle (#0D1618)", "#58A4AE", "#0D1618", 4.5),
    ("Headline teal (#84CBD4) on black (#000000)", "#84CBD4", "#000000", 4.5),
    ("Headline teal (#84CBD4) on panel (#070B0C)", "#84CBD4", "#070B0C", 4.5),
    ("Ice teal (#A3DCE3) on black (#000000)", "#A3DCE3", "#000000", 4.5),
    ("Soft teal (#6EB8C2) on black (#000000)", "#6EB8C2", "#000000", 4.5),
    ("Secondary teal (#5199A3) on black (#000000)", "#5199A3", "#000000", 4.5),
    ("Secondary teal (#5199A3) on panel (#070B0C)", "#5199A3", "#070B0C", 4.5),
    ("Tertiary teal (#488B94) on panel (#070B0C)", "#488B94", "#070B0C", 4.5),
    ("Black CTA ink (#000000) on teal (#58A4AE)", "#000000", "#58A4AE", 4.5),
    ("Black CTA ink (#000000) on soft (#6EB8C2)", "#000000", "#6EB8C2", 4.5),
    ("Black CTA ink (#000000) on bright (#84CBD4)", "#000000", "#84CBD4", 4.5),
    ("Status OK (#4ADE80) on dark tint (#081F15)", "#4ADE80", "#081F15", 4.5),
    ("Status Warn (#FACC15) on dark tint (#211A06)", "#FACC15", "#211A06", 4.5),
    ("Status Bad (#FB7185) on dark tint (#260D14)", "#FB7185", "#260D14", 4.5),
    ("Focus ring (#84CBD4) on topbar (#0B1214)", "#84CBD4", "#0B1214", 3.0),
    ("GT overlay (#3DDC84) on DICOM void (#000000)", "#3DDC84", "#000000", 3.0),
    ("Pred overlay (#F5B83D) on DICOM void (#000000)", "#F5B83D", "#000000", 3.0),
]


def main() -> int:
    print(f"{'Token Pair':46s} | {'FG':7s} | {'BG':7s} | {'Ratio':7s} | {'Req':4s} | Status")
    print("-" * 88)
    failures = 0
    for name, fg, bg, req in PAIRS:
        ratio = contrast_ratio(fg, bg)
        ok = ratio >= req
        if not ok:
            failures += 1
        print(f"{name:46s} | {fg:7s} | {bg:7s} | {ratio:5.2f}:1 | {req:4.1f} | {'PASS' if ok else 'FAIL'}")
    print("-" * 88)
    print(f"Total WCAG 2.2 AA pairs checked: {len(PAIRS)} | Failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
