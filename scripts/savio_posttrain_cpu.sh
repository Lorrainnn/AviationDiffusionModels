#!/usr/bin/env bash
#SBATCH --account=fc_mixedav
#SBATCH --partition=savio3_htc
#SBATCH --qos=savio_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
: "${POSTTRAIN_ROOT:?Set the scratch evaluation root}"
: "${PILOT_DATA:?Set the shared processed data directory}"
: "${TRAINING_RUNS:?Set the immutable A/B/C training run root}"
: "${BERT_DIR:?Set the pinned offline pretrained BERT directory}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
PYTHON_BIN="${PILOT_PYTHON:-$HOME/.venvs/aviation-pilot/bin/python}"
EXTRA=()
if [[ -n "${CONDITION:-}" ]]; then EXTRA+=(--conditions "$CONDITION"); fi
"$PYTHON_BIN" scripts/posttrain_sample.py --data-dir "$PILOT_DATA" --runs "$TRAINING_RUNS" \
  --bert-model "$BERT_DIR" --plan "${EVAL_PLAN:-$POSTTRAIN_ROOT/audit/plan.json}" \
  --output "${EVAL_CACHE:-$POSTTRAIN_ROOT/cache_cpu}" --phase "${PHASE:-pilot}" --k "${K:-200}" \
  --experiments "${EXPERIMENT:?Set A, B or C}" --steps 20 --chunk 20 \
  --device cpu --threads "${SLURM_CPUS_PER_TASK:-8}" ${EXTRA[@]+"${EXTRA[@]}"}
