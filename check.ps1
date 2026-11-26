# NeuroScan AI — CI Quality Gate (Phase 14)
# Runs unit/integration tests, WCAG AA contrast check, security & offline grep,
# accessibility basics, and (if present) documentation metric-consistency check.
# Exits non-zero on any failure.

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$Py = ".\venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    Write-Host "ERROR: venv python not found at $Py" -ForegroundColor Red
    exit 1
}

Write-Host "========================================================================"
Write-Host "NeuroScan AI — Quality Gate (check.ps1)"
Write-Host "========================================================================"

Write-Host "`n[1/4] Running WCAG 2.1 AA contrast audit..."
& $Py scripts/check_contrast.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n[2/4] Running static security, offline URL, and accessibility checks..."
& $Py scripts/qa_static_checks.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n[3/4] Running pytest suite..."
& $Py -m pytest -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (Test-Path "scripts/check_metrics_consistency.py") {
    Write-Host "`n[4/4] Running metric-consistency audit..."
    & $Py scripts/check_metrics_consistency.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "`n[4/4] Metric-consistency script not created yet (Phase 15); skipping."
}

Write-Host "`nALL QUALITY GATE CHECKS PASSED." -ForegroundColor Green
exit 0
