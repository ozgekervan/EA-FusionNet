param(
    [string]$Python = "python",
    [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cu121",
    [switch]$SkipInstall,
    [switch]$AuditsOnly
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvDir = Join-Path $PSScriptRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$LogDir = Join-Path $PSScriptRoot "outputs\logs"

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Invoke-Step {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string[]]$Args
    )

    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $logFile = Join-Path $LogDir "$stamp-$Name.log"
    Write-Host ""
    Write-Host "==> $Name"
    Write-Host "    log: $logFile"

    $previousErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $VenvPython @Args 2>&1 | Tee-Object -FilePath $logFile
    }
    finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed: $Name"
    }
}

Set-Location $RepoRoot

if (-not (Test-Path -LiteralPath $VenvPython)) {
    Write-Host "Creating venv: $VenvDir"
    & $Python -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create venv with Python command: $Python"
    }
}

if (-not $SkipInstall) {
    Write-Host "Installing dependencies into $VenvDir"
    & $VenvPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }

    & $VenvPython -m pip install --index-url $TorchIndexUrl torch torchvision torchaudio
    if ($LASTEXITCODE -ne 0) { throw "CUDA PyTorch install failed" }

    & $VenvPython -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
    if ($LASTEXITCODE -ne 0) { throw "requirements install failed" }
}

Invoke-Step "00_setup_device_check" @("experiments\scripts\00_setup_device_check.py")
Invoke-Step "00a_data_integrity_audit" @("experiments\scripts\00a_data_integrity_audit.py")
Invoke-Step "00b_event_identifier_audit" @("experiments\scripts\00b_event_identifier_audit.py")
Invoke-Step "00c_category_normalization_audit" @("experiments\scripts\00c_category_normalization_audit.py")
Invoke-Step "01_temporal_feasibility_check" @("experiments\scripts\01_temporal_feasibility_check.py")
Invoke-Step "02_data_prep" @("experiments\scripts\02_data_prep.py")
Invoke-Step "00d_outcome_term_audit" @("experiments\scripts\00d_outcome_term_audit.py")

if ($AuditsOnly) {
    Write-Host ""
    Write-Host "Audits and data preparation completed. Full model training was skipped because -AuditsOnly was set."
    exit 0
}

Invoke-Step "10_tuning" @("experiments\scripts\10_tuning.py")
Invoke-Step "03_baseline_structured" @("experiments\scripts\03_baseline_structured.py")
Invoke-Step "04_baseline_text" @("experiments\scripts\04_baseline_text.py")
Invoke-Step "05_baseline_hybrid" @("experiments\scripts\05_baseline_hybrid.py")

foreach ($mode in @("a1", "a2", "a3", "a4", "a5")) {
    Invoke-Step "06_ea_fusionnet_$mode" @("experiments\scripts\06_ea_fusionnet.py", "--mode", $mode)
}

foreach ($seed in @("1729", "2718", "3141", "5772", "8119")) {
    Invoke-Step "06_ea_fusionnet_a4_seed$seed" @("experiments\scripts\06_ea_fusionnet.py", "--mode", "a4", "--seed", $seed)
}

Invoke-Step "07_cv_protocol" @("experiments\scripts\07_cv_protocol.py")
Invoke-Step "11_outcome_masking_sensitivity" @("experiments\scripts\11_outcome_masking_sensitivity.py")
Invoke-Step "12_unk_rate_report" @("experiments\scripts\12_unk_rate_report.py")
Invoke-Step "13_explainability" @("experiments\scripts\13_explainability.py")
Invoke-Step "14_calibration" @("experiments\scripts\14_calibration.py", "--prediction-file", "ea_a4_seed1729_test.parquet")
Invoke-Step "15_far_subgroup" @("experiments\scripts\15_far_subgroup.py", "--prediction-file", "ea_a4_seed1729_test.parquet")
Invoke-Step "16_threshold_sensitivity" @("experiments\scripts\16_threshold_sensitivity.py")
Invoke-Step "17_restricted_feature_sensitivity" @("experiments\scripts\17_restricted_feature_sensitivity.py")
Invoke-Step "18_predictions_and_confusion" @("experiments\scripts\18_predictions_and_confusion.py")
Invoke-Step "09_significance_tests" @("experiments\scripts\09_significance_tests.py", "--proposed", "ea_a4_seed1729_test.parquet", "--baseline", "b3_structured_tfidf_logistic_test.parquet")

Write-Host ""
Write-Host "Experiment pipeline completed."
