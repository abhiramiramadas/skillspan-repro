#!/usr/bin/env bash
# Run the reproduction grid. Finished runs (results.json present) are skipped, so the
# script can be re-launched after a Colab disconnect.
#
#   bash scripts/run_all.sh quick   # 1 seed, BERT + JobBERT, STL skill/knowledge   (~4 runs)
#   bash scripts/run_all.sh full    # 5 seeds, BERT + JobBERT, skill/knowledge/multi (~30 runs)
#   RUNS=/content/drive/MyDrive/skillspan_runs bash scripts/run_all.sh full
set -euo pipefail
MODE=${1:-quick}
RUNS=${RUNS:-runs}
MODELS=${MODELS:-"bert-base-cased jjzha/jobbert-base-cased"}

if [ "$MODE" = "quick" ]; then
  SEEDS="3477689"; TASKS="skill knowledge"
else
  SEEDS="3477689 4213916 8749520 6828303 9364029"; TASKS="skill knowledge multi"
fi

for seed in $SEEDS; do
  for model in $MODELS; do
    for task in $TASKS; do
      name="$(basename "$model").$task.$seed"
      if [ -f "$RUNS/$name/results.json" ]; then echo "skip $name"; continue; fi
      echo "=== $name ==="
      python -m skillspan.train --model "$model" --task "$task" --seed "$seed" --out "$RUNS"
    done
  done
done
python -m skillspan.report --runs "$RUNS" --out results
