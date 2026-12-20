#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SPARNET_HOME="${REPO_ROOT}"
cd "${REPO_ROOT}"

echo "[$(date)] Starting SPAR-Net end-to-end walk-forward replication suite..."

# Step 1: Build causal point-in-time CSBO tensors & friction/tail telemetry
python -u src/01_build_sparnet_data.py

# Step 2: Run Section III pre-modeling diagnostics & Table IV two-way FE regressions
python -u src/02_empirical_diagnostics.py

# Step 3: Run 4-market benchmarks, 11 controlled ablations, 4 plug-in transfers, and sensitivity sweeps (3 seeds)
echo "[$(date)] === STAGE 1/4: CSI 500 (17 models + 11 ablations + plug-ins + sensitivity, 3 seeds) ==="
python -u src/04_run_sparnet_suite.py --market csi500 --suite all --seeds 0,1,2

echo "[$(date)] === STAGE 2/4: S&P 500 (17 models + 11 ablations, 3 seeds) ==="
python -u src/04_run_sparnet_suite.py --market sp500 --suite main_abl --seeds 0,1,2

echo "[$(date)] === STAGE 3/4: CSI 1000 (17 models + 11 ablations, 3 seeds) ==="
python -u src/04_run_sparnet_suite.py --market csi1000 --suite main_abl --seeds 0,1,2

echo "[$(date)] === STAGE 4/4: CSI 300 (17 models, 3 seeds) ==="
python -u src/04_run_sparnet_suite.py --market csi300 --suite main --seeds 0,1,2

# Step 4: Aggregate multi-market statistics, extract held-out case studies, and regenerate figures/tables
python -u src/05_aggregate_audit_and_case.py
python -u scripts/render_figures.py
python -u scripts/emit_latex_tables.py

echo "[$(date)] SPAR-Net full replication suite complete!"
