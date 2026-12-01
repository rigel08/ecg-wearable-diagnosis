#!/usr/bin/env bash
# Reproduce everything from scratch on one machine (Apple M2 8 GB: ~4-5 h of compute).
# One heavy job at a time, each step logged to results/*_log.txt.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
PY=${PY:-.venv/bin/python}

bash scripts/download_ptbxl.sh            # ~0.5 GB, PhysioNet open access, no login
bash scripts/download_georgia.sh          # ~1.3 GB, external test set (optional)
$PY -m src.data                           # signal cache + split/leak check -> results/data_stats.json
$PY -m pytest -q tests                    # unit + data-integrity tests
PATH="$(dirname $PY):$PATH" bash scripts/train_all.sh > results/train_log.txt 2>&1   # 26 training runs
bash scripts/analyse_all.sh                               # evaluate, ablation, calibration/fairness,
                                                          # robustness, explainability, external, tables, demo assets
$PY -m ipykernel install --sys-prefix --name python3 > /dev/null   # kernel = this venv
$PY scripts/run_notebook.py                                # executed walkthrough notebook
