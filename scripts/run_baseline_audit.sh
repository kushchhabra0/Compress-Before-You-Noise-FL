#!/bin/bash
# Usage: bash scripts/run_baseline_audit.sh JoPEQ mnist
set -e
R=${1:-JoPEQ}
M=${2:-mnist}

python3 src/audit/audit_jopeq.py "$R"
python3 -m src.audit.verify_channels "$R"
python3 -m src.audit.regression_test "$R" "$M"

python3 -m src.experiments.runner --repo "$R" --mnist "$M" --out results/logs/tune.jsonl   --stage tune
python3 -m src.experiments.runner --repo "$R" --mnist "$M" --out results/logs/test.jsonl   --stage test   --tuned results/logs/tune.jsonl
python3 -m src.experiments.runner --repo "$R" --mnist "$M" --out results/logs/tune_c.jsonl --stage tune_c
python3 -m src.experiments.runner --repo "$R" --mnist "$M" --out results/logs/test_c.jsonl --stage test_c --tuned results/logs/tune_c.jsonl

python3 -m src.analysis.analyze_jopeq
python3 -m src.analysis.compare_clipping
python3 -m src.analysis.plot_results
