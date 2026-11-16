#!/bin/bash
# Stage B2 of the expanded benchmark: few-shot surrogates (TabPFN, MLP, RFR trained on
# n = 2, 4, 6, 8, 10 exact-SHAP rows) against the stored exact-SHAP ground truth, under the
# paper's 'original' protocol (rows drawn from X_train, labels = true y, random_state=42).
# One array task per dataset; each task loops over the five families. Needs the Stage A
# artifacts. Safe to resubmit the whole array (--resume).
#   sbatch scripts/slurm/evaluate_surrogates.SLURM
#   Smoke test without touching the real outputs: PRED=~/smoke/pred LOGS=~/smoke/logs sbatch --array=0 ...
# Results: notebooks/paper_results/pickles/predictions/<family>/surrogates/<dataset>.pkl
#   (keys <predictor>_n<n> and <predictor>_n<n>_time) and
#   logs/benchmarks/evaluation/surrogates/<family>/shard<i>.csv.
#SBATCH --job-name=epfn_surr
#SBATCH --output=/mnt/storage/admindi/home/jfonseca/slurm_outputs/%x-%A_%a.out
#SBATCH --error=/mnt/storage/admindi/home/jfonseca/slurm_outputs/%x-%A_%a.err
#SBATCH --array=0-45%6
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=7-00:00:00
#SBATCH --partition=compute
#SBATCH --nodelist=corsa

set -uo pipefail
cd /mnt/storage/admindi/home/jfonseca/ExplainerPFN
source .venv/bin/activate
export TQDM_MININTERVAL=60

FAMILIES="${FAMILIES:-random_forest xgboost mlp logreg knn}"
GT=notebooks/paper_results/pickles/ground_truth
PRED="${PRED:-notebooks/paper_results/pickles/predictions}"
LOGS="${LOGS:-logs/benchmarks/evaluation}"
N_SHARDS=$(python -c "from explainerpfn.datasets import REGISTRY; print(len(REGISTRY))")
if [ "${SLURM_ARRAY_TASK_ID}" -ge "${N_SHARDS}" ]; then
  echo "array index ${SLURM_ARRAY_TASK_ID} >= ${N_SHARDS} datasets: fix --array" >&2
  exit 1
fi

status=0
for family in ${FAMILIES}; do
  [ -d "${GT}/${family}" ] || { echo "no artifacts for ${family}, skipping"; continue; }
  mkdir -p "${LOGS}/surrogates/${family}"
  echo "== task ${SLURM_ARRAY_TASK_ID}/${N_SHARDS} ${family} on $(hostname)"
  python -u scripts/eval/benchmark_surrogates.py \
    --results-pkl "${GT}/${family}" \
    --protocols original --n-samples 2 4 6 8 10 --random-state 42 --device auto \
    --shard "${SLURM_ARRAY_TASK_ID}/${N_SHARDS}" \
    --save-predictions "${PRED}/${family}/surrogates" --resume \
    --output "${LOGS}/surrogates/${family}/shard${SLURM_ARRAY_TASK_ID}.csv" \
    || status=1
done
echo "task ${SLURM_ARRAY_TASK_ID} finished with status ${status}"
exit ${status}
