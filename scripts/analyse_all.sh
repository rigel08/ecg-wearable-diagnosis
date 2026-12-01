#!/usr/bin/env bash
# All analyses, one after another (run after training). Each step logs to results/<step>_log.txt.
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
STEPS=${STEPS:-"evaluate ablation calib_fair robustness explain external"}
for step in $STEPS; do
  echo "== $step $(date +%T)"
  $PY -m src.$step > results/${step}_log.txt 2>&1
done
$PY scripts/make_tables.py > /dev/null
$PY scripts/build_space.py > results/build_space_log.txt 2>&1
$PY scripts/fill_docs.py > /dev/null                        # README/REPORT/MODEL_CARD from results
echo "== all analyses done $(date +%T)"
