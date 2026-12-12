#!/bin/bash
# Rebuilds the paper from results/: numbers, figures, PDF, then the checks.
#   paper/build.sh            draft build
#   paper/build.sh --final    also refuses unfinished work
set -euo pipefail
cd "$(dirname "$0")"
python3 make_numbers.py > /dev/null
for f in figures/fig_*.py; do python3 "$f"; done
tectonic -X compile main.tex
python3 check_paper.py "$@"
