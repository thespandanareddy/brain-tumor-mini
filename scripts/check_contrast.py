"""WCAG 2.2 AA contrast ratio audit for all NeuroScan AI Obsidian Neon dark tokens."""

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
    ("Primary ink (#F8F7FC) on black (#000000)", "#F8F7FC", "#000000", 4.5),
    ("Primary ink (#F8F7FC) on canvas (#050507)", "#F8F7FC", "#050507", 4.5),
    ("Primary ink (#F8F7FC) on panel (#0E0E14)", "#F8F7FC", "#0E0E14", 4.5),
    ("Primary ink (#F8F7FC) on subtle (#181826)", "#F8F7FC", "#181826", 4.5),
    ("Secondary ink (#B4B0CC) on black (#000000)", "#B4B0CC", "#000000", 4.5),
    ("Secondary ink (#B4B0CC) on panel (#0E0E14)", "#B4B0CC", "#0E0E14", 4.5),
    ("Tertiary ink (#948FB0) on panel (#0E0E14)", "#948FB0", "#0E0E14", 4.5),
    ("Purple accent (#C084FC) on black (#000000)", "#C084FC", "#000000", 4.5),
    ("Purple accent (#C084FC) on panel (#0E0E14)", "#C084FC", "#0E0E14", 4.5),
    ("Pink accent (#F472B6) on black (#000000)", "#F472B6", "#000000", 4.5),
    ("Orange accent (#FB923C) on black (#000000)", "#FB923C", "#000000", 4.5),
    ("Yellow accent (#FACC15) on black (#000000)", "#FACC15", "#000000", 4.5),
    ("White CTA ink on purple (#9333EA)", "#FFFFFF", "#9333EA", 4.5),
    ("White CTA ink on magenta (#DB2777)", "#FFFFFF", "#DB2777", 4.5),
    ("Status OK (#4ADE80) on dark tint (#0E261A)", "#4ADE80", "#0E261A", 4.5),
    ("Status Warn (#FACC15) on dark tint (#29200A)", "#FACC15", "#29200A", 4.5),
    ("Status Bad (#FB7185) on dark tint (#2D1119)", "#FB7185", "#2D1119", 4.5),
    ("Focus ring (#F472B6) on topbar (#14141F)", "#F472B6", "#14141F", 3.0),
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
