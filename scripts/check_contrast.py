"""Phase 9: WCAG 2.1 AA contrast ratio audit for all NeuroScan AI design token pairs."""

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
    ("--ink on --panel", "#16202A", "#FFFFFF", 4.5),
    ("--ink on --paper", "#16202A", "#F4F5F6", 4.5),
    ("--ink-muted on --panel", "#4F5D6B", "#FFFFFF", 4.5),
    ("--ink-muted on --paper", "#4F5D6B", "#F4F5F6", 4.5),
    ("--accent on --panel", "#0F5C7A", "#FFFFFF", 4.5),
    ("White text on --accent", "#FFFFFF", "#0F5C7A", 4.5),
    ("White text on --accent-hover", "#FFFFFF", "#0B465E", 4.5),
    ("--ok on --panel", "#1E7B4F", "#FFFFFF", 4.5),
    ("--ok on --ok-tint", "#1E7B4F", "#ECF6F1", 4.5),
    ("--warn on --panel", "#A15C07", "#FFFFFF", 4.5),
    ("--warn-ink on --warn-tint", "#7F4704", "#FDF6EB", 4.5),
    ("--bad on --panel", "#A32A2A", "#FFFFFF", 4.5),
    ("--bad on --bad-tint", "#A32A2A", "#FBEFEF", 4.5),
    ("--viewer-ink on --viewer-bg", "#E8EEF2", "#0C0F12", 4.5),
    ("--viewer-muted on --viewer-bg", "#9BA8B4", "#0C0F12", 4.5),
    ("--gt-overlay on --viewer-bg (UI)", "#3DDC84", "#0C0F12", 3.0),
    ("--pred-overlay on --viewer-bg (UI)", "#F5B83D", "#0C0F12", 3.0),
]


def main() -> int:
    print(f"{'Token Pair':36s} | {'FG':7s} | {'BG':7s} | {'Ratio':7s} | {'Req':4s} | Status")
    print("-" * 78)
    failures = 0
    for name, fg, bg, req in PAIRS:
        ratio = contrast_ratio(fg, bg)
        ok = ratio >= req
        if not ok:
            failures += 1
        print(f"{name:36s} | {fg:7s} | {bg:7s} | {ratio:5.2f}:1 | {req:4.1f} | {'PASS' if ok else 'FAIL'}")
    print("-" * 78)
    print(f"Total pairs checked: {len(PAIRS)} | Failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
