#!/bin/bash
#SBATCH --job-name=sgpu_t4t5
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="x6710E|x6346"
#SBATCH --mem=64g
#SBATCH --cpus-per-task=8
#SBATCH --time=6:00:00
#SBATCH --output=validation_results/tutorial_t4t5_%j.out
#SBATCH --error=validation_results/tutorial_t4t5_%j.err

set -euo pipefail

# From the repo root: mkdir -p validation_results && sbatch scripts/<this script>
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"

echo "=== Tutorials 4+5: GeneSetScore + SpatialCorrelation (Full Dataset, GPU) ==="
echo "Start: $(date)"
echo "Node: $(hostname)"

eval "$(conda shell.bash hook)"
conda activate "${SPATIALGPU_CONDA_ENV:-secactpy}" || {
    echo "ERROR: conda env ${SPATIALGPU_CONDA_ENV:-secactpy} not found; set SPATIALGPU_CONDA_ENV" >&2
    exit 1
}
module load cuda/12.8

echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Python: $(python --version)"

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"  # use this checkout
python -c "import spatialgpu; b = spatialgpu.get_backend(); print(f'GPU available: {b.is_gpu_available}, GPU active: {b.is_gpu_active}'); assert b.is_gpu_active, 'GPU not active!'"

# Verify data
ls data/Visium_BC/filtered_feature_bc_matrix.h5 || { echo "ERROR: Visium_BC data not found"; exit 1; }

# T4+T5 includes genome-wide Moran's I (all ~33K genes) and pairwise (33K x 33K)
# These are the heaviest computations — GPU accelerated
python docs/run_full_tutorial_t4_t5.py 2>&1

echo ""
echo "--- Output files ---"
ls -lh docs/outputs/t5_*.txt 2>/dev/null || true
echo "--- Figure files ---"
ls -lh docs/figures/gs_*.png docs/figures/sc_coexpression.png 2>/dev/null

echo ""
echo "End: $(date)"
