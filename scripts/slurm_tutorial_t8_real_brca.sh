#!/bin/bash
#SBATCH --job-name=sgpu_t8r
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="x6710E|x6346"
#SBATCH --mem=64g
#SBATCH --cpus-per-task=8
#SBATCH --time=4:00:00
#SBATCH --output=validation_results/tutorial_t8_real_%j.out
#SBATCH --error=validation_results/tutorial_t8_real_%j.err

set -euo pipefail

# From the repo root: mkdir -p validation_results && sbatch scripts/<this script>
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"

eval "$(conda shell.bash hook)"
conda activate "${SPATIALGPU_CONDA_ENV:-secactpy}" || {
    echo "ERROR: conda env ${SPATIALGPU_CONDA_ENV:-secactpy} not found; set SPATIALGPU_CONDA_ENV" >&2
    exit 1
}
module load cuda/12.8

echo "=== Tutorial 8b: Real BRCA Pseudobulk Benchmark (GPU) ==="
echo "Start: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Python: $(python --version)"

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"  # use this checkout

# Verify data
ls data/BRCA_scRNA/BRCA_scRNA_full.h5ad || { echo "ERROR: BRCA scRNA data not found. Run slurm_download_brca_scrna.sh first."; exit 1; }

# Verify GPU backend
echo "Checking GPU backend..."
python -c "import spatialgpu; b = spatialgpu.get_backend(); print(f'GPU available: {b.is_gpu_available}, GPU active: {b.is_gpu_active}'); assert b.is_gpu_active, 'GPU not active!'"
echo ""

python docs/run_full_tutorial_t8_real_brca.py 2>&1

echo ""
echo "--- Output files ---"
ls -lh docs/outputs/t8_real_*.txt 2>/dev/null || true
echo "--- Figure files ---"
ls -lh docs/figures/benchmark_real_brca_*.png 2>/dev/null || true

echo ""
echo "End: $(date)"
