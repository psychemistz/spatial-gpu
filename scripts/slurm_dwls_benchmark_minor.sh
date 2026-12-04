#!/bin/bash
#SBATCH --job-name=dwls_minor
#SBATCH --partition=norm
#SBATCH --mem=128g
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --output=validation_results/dwls_minor_%j.out
#SBATCH --error=validation_results/dwls_minor_%j.err

set -euo pipefail

# From the repo root: mkdir -p validation_results && sbatch scripts/<this script>
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"

eval "$(conda shell.bash hook)"
conda activate "${SPATIALGPU_CONDA_ENV:-secactpy}" || {
    echo "ERROR: conda env ${SPATIALGPU_CONDA_ENV:-secactpy} not found; set SPATIALGPU_CONDA_ENV" >&2
    exit 1
}
module load R/4.4.3

echo "=== DWLS (minor) Benchmark ==="
echo "Start: $(date)"
echo "Node: $(hostname)"
echo "R: $(R --version | head -1)"

ls docs/outputs/t8_real_sc_counts.csv      || { echo "ERROR: missing counts."; exit 1; }
ls docs/outputs/t8_real_sc_meta_minor.csv  || { echo "ERROR: run export_dwls_minor_meta.py first."; exit 1; }
ls docs/outputs/t8_real_bulk_uniform.csv   || { echo "ERROR: run tutorial t8 real BRCA first."; exit 1; }

Rscript scripts/run_dwls_benchmark_minor.R 2>&1

echo ""
echo "--- DWLS minor output files ---"
ls -lh docs/outputs/t8_dwls_minor_*.csv 2>/dev/null || true
ls -lh docs/outputs/t8_dwls_minor_signature.rds 2>/dev/null || true

echo ""
echo "End: $(date)"
