#!/usr/bin/env bash
#SBATCH --job-name=atc-ab
#SBATCH --account=fc_mixedav
#SBATCH --partition=savio3_gpu
#SBATCH --qos=gtx2080_gpu3_normal
#SBATCH --gres=gpu:GTX2080TI:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Submit from the clone root. Override account/QoS/GRES/CPU ratio after checking sinfo.
set -euo pipefail
MODE="${1:?Pass smoke, A, B or C}"
: "${PILOT_DATA:?Export the shared processed dataset directory}"
: "${BERT_DIR:?Export the pinned offline BERT directory}"
: "${PILOT_OUTPUT:?Export the output parent directory}"
PILOT_PYTHON="${PILOT_PYTHON:-$HOME/.venvs/aviation-pilot/bin/python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
if [[ "$MODE" == smoke ]]; then
  "$PILOT_PYTHON" scripts/smoke_ab.py --data-dir "$PILOT_DATA" --bert-model "$BERT_DIR" \
    --output-dir "$PILOT_OUTPUT/smoke_${SLURM_JOB_ID}" --device cuda \
    --batch-size "${SMOKE_BATCH_SIZE:-2}" --samples "${SMOKE_SAMPLES:-2}" --steps "${SMOKE_STEPS:-2}"
elif [[ "$MODE" == A || "$MODE" == B || "$MODE" == C ]]; then
  EXTRA=()
  RUN_DIR="$PILOT_OUTPUT/${MODE}_seed42"
  if [[ "${RESUME:-0}" == auto ]]; then
    if [[ -f "$RUN_DIR/last.pt" ]]; then
      EXTRA+=(--resume)
    elif [[ "${SLURM_RESTART_COUNT:-0}" -gt 0 && -d "$RUN_DIR" ]]; then
      # Preserve an interrupted first epoch and restart from the identical seed.
      mv "$RUN_DIR" "${RUN_DIR}.uncheckpointed_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT}"
    fi
  fi
  if [[ "${RESUME:-0}" == 1 ]]; then EXTRA+=(--resume); fi
  "$PILOT_PYTHON" training/train_pilot.py --experiment "$MODE" --data-dir "$PILOT_DATA" \
    --bert-model "$BERT_DIR" --output-dir "$RUN_DIR" --device cuda \
    --epochs "${EPOCHS:-10}" --batch-size "${BATCH_SIZE:-8}" --n-layers 6 --seed 42 --num-workers 2 ${EXTRA[@]+"${EXTRA[@]}"}
  "$PILOT_PYTHON" training/eval_pilot.py --data-dir "$PILOT_DATA" \
    --checkpoint "$PILOT_OUTPUT/${MODE}_seed42/best.pt" --bert-model "$BERT_DIR" \
    --output "$PILOT_OUTPUT/${MODE}_seed42/test_K20.json" --device cuda \
    --samples 20 --steps 20 --seed 142 --batch-size "${BATCH_SIZE:-8}" --num-workers 2
else
  echo 'Pass smoke, A, B or C.' >&2
  exit 2
fi
