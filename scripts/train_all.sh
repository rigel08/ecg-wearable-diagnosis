#!/usr/bin/env bash
# All 26 training runs (the order actually used; finished runs are skipped on re-run).
# The smartwatch question comes first (12 vs 2 vs 1 lead), then seeds, then the rest.
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."
T="python -m src.train --skip_done"
$T --model resnet1d_wang --leads 12 1-leadI 2 1-leadII --seed 0
$T --model conv_transformer --leads 12 --seed 0
$T --model resnet1d_wang --leads 3 --seed 0
$T --model resnet1d_wang --leads 12 --seed 1 2
$T --model resnet1d_wang --leads 1-leadI --seed 1 2
$T --model resnet1d_wang --leads 2 --seed 1 2
$T --model resnet1d_wang --leads 12 --seed 0 --lead_dropout 0.5 --tag _leaddrop
$T --model resnet1d_wang --leads 6-limb --seed 0
$T --model conv_transformer --leads 12 --seed 1 2
$T --model resnet1d_wang --leads 1-leadII 3 6-limb --seed 1 2
$T --model resnet1d_wang --leads 12 --seed 1 2 --lead_dropout 0.5 --tag _leaddrop
