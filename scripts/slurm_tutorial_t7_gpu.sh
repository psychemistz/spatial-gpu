#!/bin/bash
#SBATCH --job-name=sgpu_t7
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="x6710E|x6346"
#SBATCH --mem=64g
#SBATCH --cpus-per-task=8
#SBATCH --time=6:00:00
#SBATCH --output=validation_results/tutorial_t7_%j.out
#SBATCH --error=validation_results/tutorial_t7_%j.err

set -euo pipefail

# From the repo root: mkdir -p validation_results && sbatch scripts/<this script>
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"

echo "=== Tutorial 7: stCCC / CosMx LIHC (Full Dataset, GPU) ==="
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
python -c "import pycirclize" || { echo "ERROR: pycirclize missing in this env (pip install pycirclize)" >&2; exit 1; }

# Verify data
ls data/LIHC_CosMx/LIHC_CosMx.h5ad || { echo "ERROR: LIHC_CosMx h5ad not found. Run slurm_extract_cosmx.sh first."; exit 1; }

python docs/run_full_tutorial_t7.py 2>&1

echo ""
echo "--- Output files ---"
ls -lh docs/outputs/t7_*.txt 2>/dev/null || true
echo "--- Figure files ---"
ls -lh docs/figures/cosmx_*.png docs/figures/cosmx_*.html 2>/dev/null || true

echo ""
echo "End: $(date)"
