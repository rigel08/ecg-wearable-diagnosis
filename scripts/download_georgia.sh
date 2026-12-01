#!/usr/bin/env bash
# Fetch the Georgia 12-lead set (PhysioNet/CinC Challenge 2021 v1.0.3) for external validation, ~1.3 GB.
set -euo pipefail
B=https://physionet.org/files/challenge-2021/1.0.3/training/georgia
D=data/georgia
mkdir -p $D && cd $D
[ -s files.txt ] || for g in g1 g2 g3 g4 g5 g6 g7 g8 g9 g10 g11; do
  curl -sSfL $B/$g/RECORDS | while read r; do echo "$g/$r.hea"; echo "$g/$r.mat"; done >> files.txt
done
while read f; do [ -s "$f" ] || printf 'url = "%s/%s"\noutput = "%s"\n' "$B" "$f" "$f"; done < files.txt > .todo.cfg
[ -s .todo.cfg ] && curl -sS --fail --location --create-dirs --retry 5 --parallel --parallel-max 32 -K .todo.cfg
echo "done: $(find . -name '*.mat' | wc -l) mat files"
