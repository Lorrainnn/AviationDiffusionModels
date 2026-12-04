#!/usr/bin/env bash
#SBATCH --job-name=atc-preprocess
#SBATCH --account=fc_mixedav
#SBATCH --partition=savio3_htc
#SBATCH --qos=savio_normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
: "${RAW_MANIFEST:?Export the exact downloaded shard manifest}"
: "${PILOT_DATA:?Export a new empty processed output directory}"
PILOT_PYTHON="${PILOT_PYTHON:-$HOME/.venvs/aviation-pilot/bin/python}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
"$PILOT_PYTHON" Data/prepare_atc_adsb_pilot.py --source-manifest "$RAW_MANIFEST" --output "$PILOT_DATA"
