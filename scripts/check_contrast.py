"""WCAG 2.2 AA contrast ratio audit for all NeuroScan AI Oracle Redwood Analytics tokens."""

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
    ("Primary ink (#161513) on panel (#FFFFFF)", "#161513", "#FFFFFF", 4.5),
    ("Primary ink (#161513) on canvas (#FBF9F8)", "#161513", "#FBF9F8", 4.5),
    ("Primary ink (#161513) on subtle (#F4F1EE)", "#161513", "#F4F1EE", 4.5),
    ("Secondary ink (#57534E) on panel (#FFFFFF)", "#57534E", "#FFFFFF", 4.5),
    ("Secondary ink (#57534E) on canvas (#FBF9F8)", "#57534E", "#FBF9F8", 4.5),
    ("Tertiary ink (#6B6660) on panel (#FFFFFF)", "#6B6660", "#FFFFFF", 4.5),
    ("Redwood topbar primary (#FBF9F8 on #211E1C)", "#FBF9F8", "#211E1C", 4.5),
    ("Redwood topbar secondary (#B0AEAB on #211E1C)", "#B0AEAB", "#211E1C", 4.5),
    ("Cobalt accent (#3A589E) on panel (#FFFFFF)", "#3A589E", "#FFFFFF", 4.5),
    ("Cobalt accent (#3A589E) on tint (#EEF2FA)", "#3A589E", "#EEF2FA", 4.5),
    ("White ink on cobalt CTA (#3A589E)", "#FFFFFF", "#3A589E", 4.5),
    ("White ink on cobalt hover (#2C457E)", "#FFFFFF", "#2C457E", 4.5),
    ("Status OK (#1B6B46) on tint (#EAF6F0)", "#1B6B46", "#EAF6F0", 4.5),
    ("Status Warn (#8F4F06) on tint (#FDF4E6)", "#8F4F06", "#FDF4E6", 4.5),
    ("Status Bad (#A62626) on tint (#FCEEEE)", "#A62626", "#FCEEEE", 4.5),
    ("Topbar OK badge (#4ADE80 on #142B20)", "#4ADE80", "#142B20", 4.5),
    ("Dark chrome focus ring (#93B4F5 on #211E1C)", "#93B4F5", "#211E1C", 3.0),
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
