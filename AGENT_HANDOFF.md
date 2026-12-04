# Runtime instructions

The unified implementation supports A (ADS-B only), B (frozen BERT) and C (full
BERT fine-tuning). Follow the repository README for the shared data protocol,
59-epoch configuration and evaluation scopes.

## Portable GPU workflow

1. Clone the recommended A/B/C branch and create a Python 3.11/3.12 environment.
2. Install a suitable CUDA PyTorch build and `requirements-evaluation.txt`.
3. Authenticate to Hugging Face on a host with network access; use the existing
   read-only environment credentials, never a token committed to this repository.
4. Run `scripts/download_pairs.py` and `Data/prepare_atc_adsb_pilot.py` once. All
   experiments use the same checksummed processed directory.
5. Run `scripts/prepare_bert.py` once. Put the processed data and BERT assets on
   storage visible to compute nodes. The manifest pins model/tokenizer checksums.
6. Set `PILOT_DATA`, `BERT_DIR` and the run-output paths; training jobs run offline.

GPU smoke check with actual local pretrained weights:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python scripts/smoke_ab.py --experiments A B C --data-dir "$PILOT_DATA" \
  --bert-model "$BERT_DIR" --output-dir runs/smoke_ABC --device cuda \
  --batch-size 2 --samples 2 --steps 2
```

Use separate smoke and formal output directories. The smoke command performs
bounded updates and checks encoder/projection gradients, inference and checkpoints;
its metrics do not estimate research performance. Offline unit tests use tiny
random BERT fixtures and do not replace a real-weight GPU smoke check.

## Berkeley Savio

Use the existing certificate authentication. Check current allocation and GPU
availability before submission; permissions and scheduling may change.
Existing scripts accept scheduler overrides and environment variables.

```bash
sinfo -p savio3_gpu -o '%P %a %l %D %G'
sacctmgr show assoc where user="$USER" format=Account,Partition,QOS
mkdir -p logs

export PILOT_PYTHON="$HOME/.venvs/aviation-pilot/bin/python"
export PILOT_OUTPUT="$TRAINING_RUNS"
export EPOCHS=59 BATCH_SIZE=64 RESUME=auto

# Supply account, QoS, GPU type and CPUs appropriate for the allocated partition.
# The template's default 20-minute limit is for smoke checks, not formal training.
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION \
  --qos=YOUR_QOS --gres=gpu:YOUR_GPU_TYPE:1 --cpus-per-task=YOUR_CPU_COUNT \
  --time=24:00:00 scripts/savio_ab.sh A
# Submit independently with B or C for the other experiments.
```

`scripts/savio_preprocess.sh` runs preprocessing on an allowed CPU partition after
downloads complete. Downloads belong on a permitted network-enabled host, not an
offline GPU job. `requirements-savio.txt` preserves the tested Savio Torch 2.3.1
stack constraints; the original runs used TITAN RTX GPUs (24 GB).

The completed experiments used batch 64, six 256D DiT layers and 50,622 updates.
Use the same settings for comparisons; required memory depends on encoder mode,
software stack and batch size. Check available memory with the smoke/benchmark
scripts before submitting to a different GPU type.

The Savio A/B/C wrapper automatically evaluates its final best checkpoint on the
existing test split at K=20. That historical test evaluation is separate from the
validation-only exploratory comparison in the final research report.

## Checkpoints and evaluation

Each experiment writes `best.pt`, `last.pt`, `metrics.jsonl` and `run_config.json`
under its own `${EXPERIMENT}_seed42` directory. `--resume` restores the optimizer,
scheduler, RNG, loader generator and EMA from the last completed epoch; preserve
the original configuration. Verified BERT assets may move to another filesystem.

Use `training/eval_pilot.py` for displacement metrics in metres. Use the paired
post-training workflow in [evaluation/README.md](evaluation/README.md) for the
validation subset, text controls, saved trajectories and probabilistic scores.
Retain forecast caches outside Git to avoid repeating expensive inference.

## Research storage

Set storage paths for your own environment. Keep raw data, processed bundles,
checkpoints, forecast caches and internal reports on authorized private storage.
They are excluded from this public repository.
