#!/bin/bash
# Pre-generate trial data for one trial (SLURM array index = trial number).
#
# Usage: sbatch --array=0-9 scripts/slurm_trial_prep.sh

#SBATCH --job-name=trial_prep
#SBATCH --partition=norm
#SBATCH --mem=32g
#SBATCH --cpus-per-task=4
#SBATCH --time=1:00:00
#SBATCH --output=validation_results/trial_prep_%A_%a.out
#SBATCH --error=validation_results/trial_prep_%A_%a.err

set -euo pipefail

# From the repo root: mkdir -p validation_results && sbatch scripts/<this script>
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"

eval "$(conda shell.bash hook)"
conda activate "${SPATIALGPU_CONDA_ENV:-secactpy}" || {
    echo "ERROR: conda env ${SPATIALGPU_CONDA_ENV:-secactpy} not found; set SPATIALGPU_CONDA_ENV" >&2
    exit 1
}

TRIAL=${SLURM_ARRAY_TASK_ID}
echo "=== Trial prep T$(printf %02d ${TRIAL}) ==="
echo "Start: $(date)  Node: $(hostname)"

python scripts/prep_trial_data.py --trial "${TRIAL}"

echo "End: $(date)"
