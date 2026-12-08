#!/usr/bin/env bash
#SBATCH --job-name=seg-a15-sat
#SBATCH --account=torch_pr_676_general
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/wj2301/NLP_Project/logs/a15_%x_%j.out
#SBATCH --error=/scratch/wj2301/NLP_Project/logs/a15_%x_%j.err
# Amendment 15 (post-hoc): SaT attribution (source ablations of the fusion, refit with the frozen recipe) and
# same-family bias. CPU only; one job: unit tests, refits (9 in parallel, checkpointed; --resume after a timeout), analysis.
set -euo pipefail
source /scratch/wj2301/NLP_Project/scripts/env.sh
cd "$PROJECT_ROOT"
python=.venv/bin/python
export HF_HUB_OFFLINE=1
OMP_NUM_THREADS=4 "$python" -m unittest discover -s tests
"$python" -m src.a15_sat --stage all --bootstrap 1000 --threads 18 --workers 9
