#!/usr/bin/env bash
set -euo pipefail

# Final 45-run paper matrix:
# 5 model configurations x k={10,50,100} x seeds={42,1,2}
# Usage:
#   DATA=/path/to/BenchmarkDatasets.zip GPU=0 bash run_paper_experiments.sh

DATA="${DATA:-BenchmarkDatasets.zip}"
GPU="${GPU:-0}"
PYTHON="${PYTHON:-python}"
RESULTS="${RESULTS:-results}"
mkdir -p "$RESULTS"
export CUDA_VISIBLE_DEVICES="$GPU"

run_one() {
  local output="$1"; shift
  if [[ -s "$output" ]]; then
    echo "SKIP completed: $output"
    return
  fi
  echo "RUN: $output"
  "$PYTHON" "$@" --data "$DATA" --out "$output"
}

for spec in "0 10" "3 50" "4 100"; do
  read -r k_index k <<< "$spec"
  for seed in 42 1 2; do
    run_one "$RESULTS/deeplob_k${k}_seed${seed}.json"       deeplob.py --k-index "$k_index" --seed "$seed" --filters 32

    run_one "$RESULTS/vglob_k${k}_seed${seed}.json"       vglob.py --k-index "$k_index" --seed "$seed" --gate-source decpre

    # Important: the paper uses top-k=20; sal.py's standalone default is 10.
    run_one "$RESULTS/sal_k${k}_seed${seed}_topk20.json"       sal.py --k-index "$k_index" --seed "$seed" --top-k 20 --n-heads 4 --n-layers 2

    run_one "$RESULTS/pvslob_k${k}_seed${seed}.json"       pvslob.py --k-index "$k_index" --seed "$seed"

    run_one "$RESULTS/pvslob_cross_attention_k${k}_seed${seed}.json"       pvslob_cross_attention.py --k-index "$k_index" --seed "$seed" --norm Zscore
  done
done

echo "Completed paper matrix. JSON files:"
find "$RESULTS" -maxdepth 1 -name '*.json' | wc -l
