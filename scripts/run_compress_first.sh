#!/bin/bash
# Usage: bash scripts/run_compress_first.sh JoPEQ mnist
set -e
R=${1:-JoPEQ}
M=${2:-mnist}
E="python3 -m src.experiments.runner --repo $R --mnist $M --mode compress_first"

for p in 1.0 0.5 0.25; do
    $E --subsample_p $p --stage tune_c
done

for pol in own fixed3 shared; do
    for p in 1.0 0.5 0.25; do
        $E --subsample_p $p --stage test_c --c_policy $pol
    done
done

for p in 0.5 0.25; do
    $E --subsample_p $p --stage test_c --c_policy own --accounting approx
done

python3 -m src.analysis.summarize_compress
