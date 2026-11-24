#!/bin/bash
# Stage B1 of the expanded benchmark: ExplainerPFN (final checkpoint) against the stored
# exact-SHAP ground truth, for every dataset and the five base-model families.
# One array task per dataset; each task loops over the families, so the model loads once
# per family from a warm cache. Needs the Stage A artifacts (compute_ground_truth.SLURM);
# datasets whose artifact is missing are skipped, and a later resubmission (--resume) fills
# them in. Safe to resubmit the whole array.
#   sbatch scripts/slurm/evaluate_epfn.SLURM
#   Linear passthrough variant (kept apart from the raw predictions):
#     R2_THRESHOLD=0.9 PRED=notebooks/paper_results/pickles/predictions_passthrough \
#     LOGS=logs/benchmarks/evaluation_passthrough sbatch scripts/slurm/evaluate_epfn.SLURM
#   Smoke test without touching the real outputs: PRED=~/smoke/pred LOGS=~/smoke/logs sbatch --array=0 ...
# Results: notebooks/paper_results/pickles/predictions/<family>/epfn/<dataset>.pkl
#   (explanations under the results-pickle keys) and
#   logs/benchmarks/evaluation/epfn/<family>/shard<i>.csv (corr, jaccard, spearman, time).
#SBATCH --job-name=epfn_eval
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
R2_THRESHOLD="${R2_THRESHOLD:-none}"
# One shard per dataset: N is the registry size (see compute_ground_truth.SLURM).
N_SHARDS=$(python -c "from explainerpfn.datasets import REGISTRY; print(len(REGISTRY))")
if [ "${SLURM_ARRAY_TASK_ID}" -ge "${N_SHARDS}" ]; then
  echo "array index ${SLURM_ARRAY_TASK_ID} >= ${N_SHARDS} datasets: fix --array" >&2
  exit 1
fi

status=0
for family in ${FAMILIES}; do
  [ -d "${GT}/${family}" ] || { echo "no artifacts for ${family}, skipping"; continue; }
  mkdir -p "${LOGS}/epfn/${family}"
  echo "== task ${SLURM_ARRAY_TASK_ID}/${N_SHARDS} ${family} on $(hostname)"
  python -u scripts/eval/benchmark_checkpoints.py \
    --results-pkl "${GT}/${family}" \
    --models epfn=checkpoints/final_model.ckp \
    --device auto --inference-precision float32 --mode auto --r2-threshold "${R2_THRESHOLD}" \
    --shard "${SLURM_ARRAY_TASK_ID}/${N_SHARDS}" \
    --save-predictions "${PRED}/${family}" --resume \
    --output "${LOGS}/epfn/${family}/shard${SLURM_ARRAY_TASK_ID}.csv" \
    || status=1
done
echo "task ${SLURM_ARRAY_TASK_ID} finished with status ${status}"
exit ${status}
