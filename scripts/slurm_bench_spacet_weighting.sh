#!/bin/bash
#SBATCH --job-name=spacet_wbench
#SBATCH --partition=norm
#SBATCH --mem=64g
#SBATCH --cpus-per-task=8
#SBATCH --time=1:00:00
#SBATCH --output=validation_results/spacet_wbench_%x_%j.out
#SBATCH --error=validation_results/spacet_wbench_%x_%j.err

# Usage: sbatch --export=ALL,METHOD=v2_absolute --job-name=wbench_v2 scripts/slurm_bench_spacet_weighting.sh
# METHOD: v0_none | v1_ratio | v2_absolute | v3_irwls | v4_per_type

set -euo pipefail

# From the repo root: mkdir -p validation_results && sbatch scripts/<this script>
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"

eval "$(conda shell.bash hook)"
conda activate "${SPATIALGPU_CONDA_ENV:-secactpy}" || {
    echo "ERROR: conda env ${SPATIALGPU_CONDA_ENV:-secactpy} not found; set SPATIALGPU_CONDA_ENV" >&2
    exit 1
}

: "${METHOD:?METHOD must be set via --export=ALL,METHOD=...}"

echo "=== SpaCET weighting benchmark — METHOD=${METHOD} ==="
echo "Start: $(date)  Node: $(hostname)"

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"  # use this checkout

python scripts/bench_spacet_weighting.py --method "${METHOD}" 2>&1

echo ""
echo "--- Output files ---"
ls -lh docs/outputs/t8_spacet_${METHOD}_*.csv docs/outputs/t8_spacet_${METHOD}_*.txt 2>/dev/null || true
echo "End: $(date)"
