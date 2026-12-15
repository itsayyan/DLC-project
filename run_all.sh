#!/bin/sh
# Runs the six notebooks in order. Usage: ./run_all.sh   (from the repository root, venv active or .venv present)
set -e
cd "$(dirname "$0")"
JUPYTER="jupyter"
[ -x .venv/bin/jupyter ] && JUPYTER=".venv/bin/jupyter"
for nb in notebooks/0[1-6]_*.ipynb; do
  echo "== $nb"
  start=$(date +%s)
  $JUPYTER nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb"
  echo "   done in $(( $(date +%s) - start )) s"
done
