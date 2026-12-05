#!/bin/bash
#SBATCH --job-name=sgpu_tests_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="x6710E|x6346"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32g
#SBATCH --time=1:00:00
#SBATCH --output=validation_results/tests_gpu_%j.out
#SBATCH --error=validation_results/tests_gpu_%j.err

# Run the test suite on a GPU node. CI has no GPU, so this is the only place
# the GPU tests run; SPATIALGPU_REQUIRE_GPU=1 makes a broken GPU stack fail
# the run instead of skipping every GPU test.
#
# From the repo root: mkdir -p validation_results && sbatch scripts/slurm_test_gpu.sh

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"

eval "$(conda shell.bash hook)"
conda activate "${SPATIALGPU_CONDA_ENV:-secactpy}" || {
    echo "ERROR: conda env ${SPATIALGPU_CONDA_ENV:-secactpy} not found; set SPATIALGPU_CONDA_ENV" >&2
    exit 1
}
module load cuda/12.8

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"  # use this checkout
export PYTHONNOUSERSITE=1
export SPATIALGPU_REQUIRE_GPU=1

nvidia-smi --query-gpu=name,memory.total --format=csv
git log --oneline -1

python -m pytest tests/ -o addopts= -p no:cacheprovider -rfEs --durations=15 \
    --ignore=tests/test_real_datasets.py
