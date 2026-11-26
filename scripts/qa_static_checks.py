"""Phase 14: Automated static security, offline-URL, and accessibility QA checks.

Exits with code 0 when all checks pass, or code 1 on any violation.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "app" / "static"

FORBIDDEN_JS_PATTERNS = [
    (re.compile(r"\binnerHTML\b"), "innerHTML"),
    (re.compile(r"\bouterHTML\b"), "outerHTML"),
    (re.compile(r"\binsertAdjacentHTML\b"), "insertAdjacentHTML"),
    (re.compile(r"\beval\s*\("), "eval("),
    (re.compile(r"\bnew\s+Function\b"), "new Function"),
    (re.compile(r"\bdocument\.write\b"), "document.write"),
]

# External URL check across HTML, CSS, JS, SVG in app/static/
# Allow XML namespace declarations (http://www.w3.org/2000/svg, http://www.w3.org/1999/xlink)
ALLOWED_XMLNS = {
    "http://www.w3.org/2000/svg",
    "http://www.w3.org/1999/xlink",
}
URL_RE = re.compile(r"https?://[^\s'\"`<>()]+")


def check_security() -> list[str]:
    issues: list[str] = []
    for path in sorted(STATIC_DIR.rglob("*.js")):
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for pat, label in FORBIDDEN_JS_PATTERNS:
                if pat.search(line):
                    issues.append(f"[SECURITY] {path.relative_to(ROOT)}:{lineno} contains forbidden '{label}'")
    return issues


def check_offline_urls() -> list[str]:
    issues: list[str] = []
    exts = {".html", ".css", ".js", ".svg"}
    for path in sorted(STATIC_DIR.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in exts:
            continue
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for m in URL_RE.finditer(line):
                url = m.group(0).rstrip(".,;:")
                if url in ALLOWED_XMLNS:
                    continue
                issues.append(f"[OFFLINE] {path.relative_to(ROOT)}:{lineno} contains external URL: {url}")
    return issues


def check_dynamic_img_validation() -> list[str]:
    """Verify every JS file assigning `.src =` validates with isValidImageUrl."""
    issues: list[str] = []
    src_assign_re = re.compile(r"\bsrc\s*[:=]\s*[^,\n;]+")
    for path in sorted((STATIC_DIR / "js").rglob("*.js")):
        text = path.read_text(encoding="utf-8")
        if "src" not in text:
            continue
        # Only care about image src assignments
        has_img_src = any(
            tok in text for tok in ('"img"', "'img'", "new Image()", "img.src")
        )
        if has_img_src and "isValidImageUrl" not in text:
            issues.append(
                f"[SECURITY] {path.relative_to(ROOT)} constructs images without importing/calling isValidImageUrl"
            )
    return issues


def check_html_accessibility() -> list[str]:
    issues: list[str] = []
    for fname in ("index.html", "design-system.html"):
        p = STATIC_DIR / fname
        if not p.is_file():
            issues.append(f"[A11Y] Missing {p.relative_to(ROOT)}")
            continue
        html = p.read_text(encoding="utf-8")
        if 'lang="en"' not in html:
            issues.append(f"[A11Y] {fname} missing lang='en'")
        if 'class="skip-link"' not in html:
            issues.append(f"[A11Y] {fname} missing skip-link")
        if "<main" not in html:
            issues.append(f"[A11Y] {fname} missing <main> landmark")
        if "<header" not in html:
            issues.append(f"[A11Y] {fname} missing <header> landmark")
        if fname == "index.html" and "<nav" not in html:
            issues.append(f"[A11Y] {fname} missing <nav> landmark")
        # Check for bare <img> tags missing alt attribute
        for m in re.finditer(r"<img\b[^>]*>", html, flags=re.IGNORECASE):
            tag = m.group(0)
            if "alt=" not in tag.lower():
                issues.append(f"[A11Y] {fname} has <img> without alt attribute: {tag}")

    base_css = (STATIC_DIR / "css" / "base.css").read_text(encoding="utf-8")
    if "prefers-reduced-motion" not in base_css:
        issues.append("[A11Y] base.css missing prefers-reduced-motion rule")
    if ":focus-visible" not in base_css:
        issues.append("[A11Y] base.css missing :focus-visible outline rule")
    return issues


def main() -> int:
    print("NeuroScan AI — Phase 14 Static Security, Offline & Accessibility Checks")
    print("-" * 72)

    checks = [
        ("JS Security (no innerHTML/eval/document.write)", check_security),
        ("Dynamic Image URL Validation", check_dynamic_img_validation),
        ("Offline Policy (zero external HTTP/HTTPS URLs)", check_offline_urls),
        ("HTML/CSS Accessibility Basics", check_html_accessibility),
    ]

    all_issues: list[str] = []
    for label, fn in checks:
        issues = fn()
        status = "PASS" if not issues else f"FAIL ({len(issues)})"
        print(f"  {label:52s} : {status}")
        for it in issues:
            print(f"    -> {it}")
        all_issues.extend(issues)

    print("-" * 72)
    print(f"Total static QA violations: {len(all_issues)}")
    return 1 if all_issues else 0


if __name__ == "__main__":
    sys.exit(main())
