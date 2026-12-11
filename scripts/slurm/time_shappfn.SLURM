#!/bin/bash
# Timing run of the ShapPFN surrogate baseline on lotus, for the computational efficiency
# analysis (same node as time_shap.SLURM and the ETFM/surrogate timing runs). One task, five
# families in sequence. Needs third_party/ShapPFN (code + shappfn.pth, see
# scripts/eval/benchmark_shappfn.py).
#   sbatch --dependency=afterany:<shap_time job> scripts/slurm/time_shappfn.SLURM
# Results: notebooks/paper_results/pickles/timing_lotus/shappfn_dir/<family>/shappfn/<dataset>.pkl
#SBATCH --job-name=shappfn_time
#SBATCH --output=/mnt/storage/admindi/home/jfonseca/slurm_outputs/%x-%j.out
#SBATCH --error=/mnt/storage/admindi/home/jfonseca/slurm_outputs/%x-%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --partition=compute
#SBATCH --nodelist=lotus

set -uo pipefail
cd /mnt/storage/admindi/home/jfonseca/ExplainerTFM
source .venv/bin/activate
GT=notebooks/paper_results/pickles/ground_truth
OUT=notebooks/paper_results/pickles/timing_lotus/shappfn_dir
mkdir -p logs/benchmarks/timing_lotus
status=0
for family in random_forest xgboost mlp logreg knn; do
  python -u scripts/eval/benchmark_shappfn.py --results-pkl "${GT}/${family}" \
    --device cuda --save-predictions "${OUT}/${family}/shappfn" --resume \
    --output "logs/benchmarks/timing_lotus/shappfn_${family}.csv" || status=1
done
exit ${status}
