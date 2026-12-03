#!/usr/bin/env bash
#SBATCH --job-name=seg-a14-qe
#SBATCH --account=torch_pr_676_general
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/wj2301/NLP_Project/logs/a14_%x_%j.out
#SBATCH --error=/scratch/wj2301/NLP_Project/logs/a14_%x_%j.err
# Amendment 14 (post-hoc): the score as a quality-estimation signal (E1-E8). CPU only; GPT-2 from the local cache.
set -euo pipefail
source /scratch/wj2301/NLP_Project/scripts/env.sh
cd "$PROJECT_ROOT"
python=.venv/bin/python
export HF_HUB_OFFLINE=1
OMP_NUM_THREADS=4 "$python" -m unittest discover -s tests
"$python" -m src.a14_qe --stage all --bootstrap 1000 --threads 16
