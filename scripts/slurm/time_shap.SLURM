#!/bin/bash
# Timing run of the exact-SHAP ground truth on one node with 32 threads, for the computational
# efficiency analysis. Same datasets, base models and SHAP method as compute_ground_truth.SLURM,
# but written to a separate directory so the ground truth is untouched. One array task per
# dataset, one at a time (each task takes the whole node, so timings are not disturbed).
#   sbatch scripts/slurm/time_shap.SLURM
# Results: notebooks/paper_results/pickles/timing_lotus/ground_truth/<family>/<dataset>.pkl
#SBATCH --job-name=shap_time
#SBATCH --output=/mnt/storage/admindi/home/jfonseca/slurm_outputs/%x-%A_%a.out
#SBATCH --error=/mnt/storage/admindi/home/jfonseca/slurm_outputs/%x-%A_%a.err
#SBATCH --array=0-45%1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=7-00:00:00
#SBATCH --partition=compute
#SBATCH --nodelist=lotus

set -uo pipefail
cd /mnt/storage/admindi/home/jfonseca/ExplainerTFM
source .venv/bin/activate
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32
export TQDM_MININTERVAL=60

OUT=notebooks/paper_results/pickles/timing_lotus/ground_truth
N_SHARDS=$(python -c "from explainertfm.datasets import REGISTRY; print(len(REGISTRY))")
if [ "${SLURM_ARRAY_TASK_ID}" -ge "${N_SHARDS}" ]; then
  echo "array index ${SLURM_ARRAY_TASK_ID} >= ${N_SHARDS} datasets: fix --array" >&2
  exit 1
fi
mkdir -p logs/benchmarks/timing_lotus
status=0
for family in random_forest xgboost mlp logreg knn; do
  python -u scripts/results/compute_ground_truth.py \
    --shard "${SLURM_ARRAY_TASK_ID}/${N_SHARDS}" --families "${family}" \
    --n-jobs 32 --resume --offline --out-dir "${OUT}" \
    --log logs/benchmarks/timing_lotus/shap_runs.csv || status=1
done
echo "task ${SLURM_ARRAY_TASK_ID} finished with status ${status}"
exit ${status}
