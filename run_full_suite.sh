#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SPARNET_HOME="${REPO_ROOT}"
cd "${REPO_ROOT}"

echo "[$(date)] Starting SPARNet end-to-end walk-forward replication suite..."

# Step 1: Build causal point-in-time CSBO tensors & friction/tail telemetry
python -u src/01_build_sparnet_data.py

# Step 2: Run Section 3 pre-modeling diagnostics & Table 4 two-way FE regressions
python -u src/02_empirical_diagnostics.py

# Step 3: Run 4-market benchmarks, 11 controlled ablations, 4 plug-in transfers, and sensitivity sweeps (3 seeds)
echo "[$(date)] === STAGE 1/4: CSI 500 (17 models + ablations + 4 plug-ins + sensitivity, 3 seeds) ==="
for suite in tabular neural_main ablation plugin sensitivity; do
  python -u src/04_run_sparnet_suite.py --market csi500 --suite "${suite}" --seeds 0,1,2
done

echo "[$(date)] === STAGE 2/4: S&P 500 (17 models + ablations, 3 seeds) ==="
for suite in tabular neural_main ablation; do
  python -u src/04_run_sparnet_suite.py --market sp500 --suite "${suite}" --seeds 0,1,2
done

echo "[$(date)] === STAGE 3/4: CSI 1000 (17 models + ablations, 3 seeds) ==="
for suite in tabular neural_main ablation; do
  python -u src/04_run_sparnet_suite.py --market csi1000 --suite "${suite}" --seeds 0,1,2
done

echo "[$(date)] === STAGE 4/4: CSI 300 (17 models, 3 seeds) ==="
for suite in tabular neural_main; do
  python -u src/04_run_sparnet_suite.py --market csi300 --suite "${suite}" --seeds 0,1,2
done

# Step 4: Aggregate multi-market statistics, extract held-out case studies, and regenerate figures/tables
python -u src/05_aggregate_audit_and_case.py
python -u scripts/render_figures.py
python -u scripts/emit_latex_tables.py

echo "[$(date)] SPARNet full replication suite complete!"
