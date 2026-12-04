#!/bin/bash
#SBATCH --job-name=sgpu_t8
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="x6710E|x6346"
#SBATCH --mem=32g
#SBATCH --cpus-per-task=4
#SBATCH --time=1:00:00
#SBATCH --output=validation_results/tutorial_t8_%j.out
#SBATCH --error=validation_results/tutorial_t8_%j.err

set -euo pipefail

# Environment setup
eval "$(conda shell.bash hook)"
conda activate "${SPATIALGPU_CONDA_ENV:-secactpy}" || {
    echo "ERROR: conda env ${SPATIALGPU_CONDA_ENV:-secactpy} not found; set SPATIALGPU_CONDA_ENV" >&2
    exit 1
}
module load cuda/12.8

# From the repo root: mkdir -p validation_results && sbatch scripts/<this script>
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"

echo "=== Tutorial T8: Bulk Deconvolution Benchmark ==="
echo "Start: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Python: $(python --version)"
echo ""

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"  # use this checkout

python docs/run_full_tutorial_t8_bulk_benchmark.py

echo ""
echo "End: $(date)"
