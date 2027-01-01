cd D:\swynex-task-03
@'
# Swynex AI Internship — Task 03: Evaluate Grounded Responses

## Overview
Offline, deterministic evaluation of grounded support knowledge assistant responses using the supplied synthetic practice set (`practice-data.csv`, 24 records) plus 3 clearly labeled synthetic held-out/edge cases (`SYN-HELD-01` to `SYN-HELD-03`). No API keys, credentials, or real user records are used.

## Folder Structure
- `01_inputs/`: Original inputs (`practice-data.csv`, `data-dictionary.csv`, `validation-template.csv`, `mock-input.json`).
- `02_outputs/`: `evaluation_table.csv` (27 rows) and `validation_results.csv` (`T01`–`T03`).
- `03_evidence/`: `test_run_log.txt` recorded from the evaluation run.
- `evaluate_grounded.py`: Reproducible Python evaluation script.

## Setup & Reproduction
1. Python 3.x with `pandas` installed.
2. From `D:\swynex-task-03`, run:
   ```powershell
   python .\evaluate_grounded.py
