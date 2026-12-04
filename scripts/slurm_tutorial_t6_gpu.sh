#!/bin/bash
#SBATCH --job-name=sgpu_t6
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="x6710E|x6346"
#SBATCH --mem=48g
#SBATCH --cpus-per-task=8
#SBATCH --time=4:00:00
#SBATCH --output=validation_results/tutorial_t6_%j.out
#SBATCH --error=validation_results/tutorial_t6_%j.err

set -euo pipefail

# From the repo root: mkdir -p validation_results && sbatch scripts/<this script>
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"

echo "=== Tutorial 6: stPattern/HCC (Full Dataset, GPU) ==="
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

# Verify data
ls data/Visium_HCC/filtered_feature_bc_matrix/ || { echo "ERROR: Visium_HCC data not found"; exit 1; }

# Verify GPU backend is active
echo "Checking GPU backend..."
python -c "import spatialgpu; b = spatialgpu.get_backend(); print(f'GPU available: {b.is_gpu_available}, GPU active: {b.is_gpu_active}'); assert b.is_gpu_active, 'GPU not active!'"
echo ""

python docs/run_full_tutorial_t6.py 2>&1

echo ""
echo "--- Output files ---"
ls -lh docs/outputs/t6_*.txt 2>/dev/null
echo "--- Figure files ---"
ls -lh docs/figures/hcc_*.png docs/figures/hcc_*.gif 2>/dev/null

echo ""
echo "End: $(date)"
