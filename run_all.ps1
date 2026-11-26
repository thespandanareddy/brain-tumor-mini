<#
.SYNOPSIS
    Run the full NeuroScan AI pipeline in reproducible stage order.

.DESCRIPTION
    Executes dataset verification, preprocessing, classifier training, evaluation,
    explainability, confidence calibration, U-Net segmentation, and agreement analysis.
    Stops immediately on the first failing stage and prints elapsed time per stage.

    With -Quick, executes only quick-mode training stages that write STRICTLY under
    results/quick_test/ so final results in results/metrics/ and results/models/ are never touched.

.EXAMPLE
    .\run_all.ps1 -Quick
    .\run_all.ps1
#>
[CmdletBinding()]
param(
    [switch]$Quick,
    [switch]$Download
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $RepoRoot

try {
    $Python = Join-Path $RepoRoot "venv\Scripts\python.exe"
    if (-not (Test-Path $Python)) {
        throw "Virtualenv Python not found at $Python"
    }

    function Invoke-Stage {
        param(
            [string]$Name,
            [string[]]$PyArgs
        )
        Write-Host ""
        Write-Host ("=" * 72) -ForegroundColor Cyan
        Write-Host "STAGE: $Name" -ForegroundColor Cyan
        Write-Host "CMD:   $Python $($PyArgs -join ' ')"
        Write-Host ("=" * 72) -ForegroundColor Cyan

        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        & $Python @PyArgs
        $code = $LASTEXITCODE
        $sw.Stop()

        if ($code -ne 0) {
            Write-Host "FAILED: $Name (exit code $code, elapsed $([math]::Round($sw.Elapsed.TotalSeconds, 2))s)" -ForegroundColor Red
            exit $code
        }
        Write-Host "DONE:   $Name (elapsed $([math]::Round($sw.Elapsed.TotalSeconds, 2))s)" -ForegroundColor Green
    }

    $totalSw = [System.Diagnostics.Stopwatch]::StartNew()

    if ($Quick) {
        Write-Host "Running in -Quick mode (writes ONLY under results/quick_test/)" -ForegroundColor Yellow
        Invoke-Stage -Name "Quick Train CustomCNN"   -PyArgs @("train_classifier.py", "--model", "custom_cnn", "--split", "patient", "--quick")
        Invoke-Stage -Name "Quick Train MobileNetV2" -PyArgs @("train_classifier.py", "--model", "mobilenet_v2", "--split", "patient", "--quick")
        Invoke-Stage -Name "Quick Train LightUNet"   -PyArgs @("train_unet.py", "--quick")
    }
    else {
        $dlArgs = if ($Download) { @("scripts/download_data.py") } else { @("scripts/download_data.py", "--skip-download") }
        Invoke-Stage -Name "1. Dataset Verification"         -PyArgs $dlArgs
        Invoke-Stage -Name "2. Data Prep & Patient Splits"   -PyArgs @("data_prep.py")
        Invoke-Stage -Name "3. Train CustomCNN"              -PyArgs @("train_classifier.py", "--model", "custom_cnn", "--split", "all")
        Invoke-Stage -Name "4. Train MobileNetV2"            -PyArgs @("train_classifier.py", "--model", "mobilenet_v2", "--split", "all")
        Invoke-Stage -Name "5. Evaluate Classifiers"         -PyArgs @("evaluate.py")
        Invoke-Stage -Name "6. Explainability (Grad-CAM)"    -PyArgs @("explain.py")
        Invoke-Stage -Name "7. Confidence Assessment"        -PyArgs @("confidence.py")
        Invoke-Stage -Name "8. Train LightUNet"              -PyArgs @("train_unet.py")
        Invoke-Stage -Name "9. Model Agreement Analysis"     -PyArgs @("agreement.py")
    }

    $totalSw.Stop()
    Write-Host ""
    Write-Host ("All stages completed in $([math]::Round($totalSw.Elapsed.TotalSeconds, 2))s.") -ForegroundColor Green
}
finally {
    Pop-Location
}
