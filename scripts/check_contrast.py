"""WCAG 2.2 AA contrast ratio audit for all NeuroScan AI InternDicom design token pairs."""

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
    ("Primary text on shell (#050607)", "#F2F5F9", "#050607", 4.5),
    ("Primary text on panel (#0B0E13)", "#F2F5F9", "#0B0E13", 4.5),
    ("Primary text on elevated (#11161F)", "#F2F5F9", "#11161F", 4.5),
    ("Secondary text on shell (#050607)", "#9BA8BC", "#050607", 4.5),
    ("Secondary text on panel (#0B0E13)", "#9BA8BC", "#0B0E13", 4.5),
    ("Secondary text on elevated (#11161F)", "#9BA8BC", "#11161F", 4.5),
    ("Tertiary text on panel (#0B0E13)", "#7D8CA3", "#0B0E13", 4.5),
    ("Accent cyan on panel (#0B0E13)", "#38BDF8", "#0B0E13", 4.5),
    ("Accent cyan on accent-tint (#0B2535)", "#38BDF8", "#0B2535", 4.5),
    ("Dark ink on primary CTA (#38BDF8)", "#050607", "#38BDF8", 4.5),
    ("Dark ink on hover CTA (#67E8F9)", "#050607", "#67E8F9", 4.5),
    ("Dark ink on active CTA (#0EA5E9)", "#050607", "#0EA5E9", 4.5),
    ("Status OK on ok-tint (#09261D)", "#34D399", "#09261D", 4.5),
    ("Status Warn on warn-tint (#291D06)", "#FBBF24", "#291D06", 4.5),
    ("Status Bad on bad-tint (#2C0E11)", "#F87171", "#2C0E11", 4.5),
    ("Confusion matrix max cell (#0369A1)", "#F2F5F9", "#0369A1", 4.5),
    ("Focus ring (#67E8F9) on shell (UI)", "#67E8F9", "#050607", 3.0),
    ("GT overlay (#3DDC84) on DICOM void", "#3DDC84", "#000000", 3.0),
    ("Pred overlay (#F5B83D) on DICOM void", "#F5B83D", "#000000", 3.0),
]


def main() -> int:
    print(f"{'Token Pair':38s} | {'FG':7s} | {'BG':7s} | {'Ratio':7s} | {'Req':4s} | Status")
    print("-" * 80)
    failures = 0
    for name, fg, bg, req in PAIRS:
        ratio = contrast_ratio(fg, bg)
        ok = ratio >= req
        if not ok:
            failures += 1
        print(f"{name:38s} | {fg:7s} | {bg:7s} | {ratio:5.2f}:1 | {req:4.1f} | {'PASS' if ok else 'FAIL'}")
    print("-" * 80)
    print(f"Total WCAG 2.2 AA pairs checked: {len(PAIRS)} | Failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
