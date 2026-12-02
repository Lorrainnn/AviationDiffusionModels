#!/usr/bin/env bash
#SBATCH --job-name=atc-pilot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Adapt account, partition, GPU syntax and environment activation to the cluster.
# Submit from the repository root, after creating logs/ and activating the venv.
set -euo pipefail
EXPERIMENT="${1:?Pass A, B or C}"
: "${PILOT_DATA:?Export the processed dataset directory}"
: "${PILOT_OUTPUT:?Export the output parent directory}"
SEED="${SEED:-42}"
TEXT_ARGS=()
if [[ "$EXPERIMENT" != A ]]; then
  : "${BERT_DIR:?Export the offline pretrained BERT directory}"
  TEXT_ARGS=(--bert-model "$BERT_DIR")
fi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python training/train_pilot.py --experiment "$EXPERIMENT" \
  --data-dir "$PILOT_DATA" --output-dir "$PILOT_OUTPUT/${EXPERIMENT}_seed${SEED}" \
  --device cuda --epochs 10 --batch-size 8 --n-layers 6 --seed "$SEED" \
  --num-workers 2 "${TEXT_ARGS[@]}"
