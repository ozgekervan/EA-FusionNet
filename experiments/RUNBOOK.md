# Experiments Runbook

All commands must be run from the repository root with `experiments/.venv` activated.

For the full setup and experiment run on Windows PowerShell:

```powershell
cd <repository-root>
.\experiments\run_experiments.ps1
```

Logs are written to `experiments/outputs/logs`.

If PowerShell script execution is blocked:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\experiments\run_experiments.ps1
```

To run only installation, GPU validation, audits, and data preparation:

```powershell
.\experiments\run_experiments.ps1 -AuditsOnly
```

## 1. Environment

```powershell
python -m venv experiments\.venv
.\experiments\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r experiments\requirements.txt
python experiments\scripts\00_setup_device_check.py
```

The device check must pass on CUDA. CPU fallback is intentionally disabled for deep-learning and embedding experiments.

## 2. Required Pre-Model Audits

```powershell
python experiments\scripts\00a_data_integrity_audit.py
python experiments\scripts\00b_event_identifier_audit.py
python experiments\scripts\00c_category_normalization_audit.py
python experiments\scripts\01_temporal_feasibility_check.py
python experiments\scripts\02_data_prep.py
python experiments\scripts\00d_outcome_term_audit.py
```

## 3. Baselines and Proposed Model

```powershell
python experiments\scripts\10_tuning.py
python experiments\scripts\03_baseline_structured.py
python experiments\scripts\04_baseline_text.py
python experiments\scripts\05_baseline_hybrid.py
python experiments\scripts\06_ea_fusionnet.py --mode a1
python experiments\scripts\06_ea_fusionnet.py --mode a2
python experiments\scripts\06_ea_fusionnet.py --mode a3
python experiments\scripts\06_ea_fusionnet.py --mode a4
python experiments\scripts\06_ea_fusionnet.py --mode a5
```

After screening, extend the selected A4/A5 variant to all five seeds:

```powershell
python experiments\scripts\06_ea_fusionnet.py --mode a4 --seed 1729
python experiments\scripts\06_ea_fusionnet.py --mode a4 --seed 2718
python experiments\scripts\06_ea_fusionnet.py --mode a4 --seed 3141
python experiments\scripts\06_ea_fusionnet.py --mode a4 --seed 5772
python experiments\scripts\06_ea_fusionnet.py --mode a4 --seed 8119
```

Use `a5` in the final commands only if A5 beats A4 by more than 0.005 mean validation Macro F1 during screening.

## 4. Validation and Reporting

```powershell
python experiments\scripts\07_cv_protocol.py
python experiments\scripts\11_outcome_masking_sensitivity.py
python experiments\scripts\12_unk_rate_report.py
python experiments\scripts\13_explainability.py
python experiments\scripts\14_calibration.py --prediction-file ea_a4_seed1729_test.parquet
python experiments\scripts\15_far_subgroup.py --prediction-file ea_a4_seed1729_test.parquet
python experiments\scripts\16_threshold_sensitivity.py
python experiments\scripts\17_restricted_feature_sensitivity.py
python experiments\scripts\18_predictions_and_confusion.py
python experiments\scripts\09_significance_tests.py --proposed ea_a4_seed1729_test.parquet --baseline b3_structured_tfidf_logistic_test.parquet
```

If A5 is selected, replace `ea_a4_seed1729_test.parquet` with `ea_a5_seed1729_test.parquet`.
