#!/usr/bin/env bash
# Fetch PTB-XL v1.0.3 metadata + 100 Hz records only (no 500 Hz files), ~0.5 GB.
# Source: PhysioNet open-data mirror on S3 (https://physionet.org/files/ptb-xl/1.0.3/ redirects there).
set -euo pipefail
B=https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3
D=data/ptbxl
mkdir -p $D && cd $D
for f in ptbxl_database.csv scp_statements.csv RECORDS; do curl -sSfL -o $f $B/$f; done
grep -o 'records100/[0-9]*/[0-9]*_lr' RECORDS | while read r; do echo "$r.hea"; echo "$r.dat"; done > files100.txt
# (RECORDS lacks a newline between the last 100 Hz and first 500 Hz entry, hence grep -o)
# one curl process, 64 parallel transfers; files already present are skipped
while read f; do [ -s "$f" ] || printf 'url = "%s/%s"\noutput = "%s"\n' "$B" "$f" "$f"; done < files100.txt > .todo.cfg
[ -s .todo.cfg ] && curl -sS --fail --create-dirs --retry 5 --parallel --parallel-max 64 -K .todo.cfg
echo "done: $(find records100 -name '*.dat' | wc -l) dat files"
