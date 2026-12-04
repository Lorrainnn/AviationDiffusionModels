#!/usr/bin/env bash
#SBATCH --account=fc_mixedav
#SBATCH --partition=savio3_gpu
#SBATCH --qos=savio_lowprio
#SBATCH --gres=gpu:TITAN:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
: "${POSTTRAIN_ROOT:?Set the scratch evaluation root}"
: "${PILOT_DATA:?Set the shared processed data directory}"
: "${TRAINING_RUNS:?Set the immutable A/B/C training run root}"
: "${BERT_DIR:?Set the pinned offline pretrained BERT directory}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PYTHON_BIN="${PILOT_PYTHON:-$HOME/.venvs/aviation-pilot/bin/python}"
nvidia-smi
"$PYTHON_BIN" scripts/posttrain_sample.py --data-dir "$PILOT_DATA" --runs "$TRAINING_RUNS" \
  --bert-model "$BERT_DIR" --plan "$POSTTRAIN_ROOT/audit/plan.json" \
  --output "$POSTTRAIN_ROOT/cache" --phase "${PHASE:-pilot}" --k "${K:-200}" \
  --experiments ${EXPERIMENTS:-A B C} --steps 20 --chunk 20
