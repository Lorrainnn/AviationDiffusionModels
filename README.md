# ATC-Conditioned Aircraft Trajectory Prediction

## Overview

We study whether air traffic control (ATC) communications add predictive information
beyond historical ADS-B observations. The experiments extend Mathurin's Trajectory
DiT + Conditional Flow Matching framework with BERT text conditioning.

## Dataset

The experiments use all 23 `pairs/` Parquet shards of
`atc-labelfree/liveatc-adsb-pairs-july2026`, pinned to revision
`6d79e0fe2cf0c7f09d72926db35ba878648f7769`.
The preprocessing pipeline deduplicates selected shards globally, splits by ICAO24,
and fits normalization statistics on the training split.

- 4-second grid; 43 observed states over 168 seconds and 43 future states at 4-172 seconds.
- Six features: local east/north position, geometric altitude and three velocity components.
- Maximum interpolation gap: 8 seconds; normalization fitted on training windows only.
- Text availability: utterance end plus 5 seconds of simulated ASR latency, strictly before the cutoff.

Source data requires separate access authorization and is not redistributed here.
Raw data, processed bundles, checkpoints, weights and forecast caches are not
included in Git. Internal reports and experiment results remain outside this public repository.

## Model architecture and experiments

All experiments share the trajectory backbone, CFM objective, data and evaluation settings.

| Experiment | Trajectory model | Text encoder |
| --- | --- | --- |
| A | Mathurin's ADS-B-only DiT + CFM baseline | None |
| B | Same backbone with ATC conditioning | Frozen BERT-base-uncased |
| C | Same architecture as B | Full BERT encoder fine-tuning |

B/C pool BERT's 768D token states and apply a trainable 256D projection. The text
condition is added to the diffusion-time embedding and passed through existing
AdaLN layers. Eligible transcripts are selected before encoding; the text context
is fixed during sampling. BERT/tokenizer revision:
`86b5e0934494bd15c9632b12f734a8a67f723594`.

## Evaluation

The evaluators report horizontal and vertical ADE/FDE, independent best-of-K
errors, ensemble-centre errors, Energy Score, marginal KDE-NLL, diversity and
predictive coverage. Mean sample, ensemble-centre and best-of-K errors measure
different properties and should be interpreted separately. KDE-NLL is a marginal
smoothed density score, not exact model or joint-trajectory likelihood.

Internal empirical results are not included in this public release.

## Repository structure

| Directory | Contents |
| --- | --- |
| `models/` | Shared DiT, CFM and BERT-conditioned model |
| `Data/`, `DataLoaders/` | Parquet conversion, trajectory loading and cutoff-safe text selection |
| `training/` | Unified A/B/C training and displacement evaluation; shared EMA implementation |
| `evaluation/` | Probabilistic metrics and post-training evaluation protocol |
| `scripts/` | Data/BERT preparation, smoke tests, Savio jobs and post-training analysis |
| `tests/` | Offline preprocessing, conditioning, metrics and checkpoint-resume tests |
| `reports/`, `output/` | Local internal results and final report; excluded from Git |

Legacy `pilot` filenames are retained for existing commands and checkpoints;
they support the complete multi-shard A/B/C experiments.

## Branches

A/B/C are experiment settings on one branch, not three separate branches.
The retained branches are:

| Branch | Purpose |
| --- | --- |
| `main` | Recommended unified A/B/C implementation and evaluation workflow |
| `skeleton` | Minimal ADS-B-only DiT + CFM framework, retaining the earlier baseline history |

The skeleton uses the original ADS-B data and training interfaces; it is not a
separate run of Experiment A under the shared multimodal-data protocol.

## Usage

Use Python 3.11/3.12 and a PyTorch build compatible with the target GPU.
Run commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-evaluation.txt

export RAW_ROOT="$PWD/data/raw"
export PILOT_DATA="$PWD/data/processed/all_pairs"
export BERT_DIR="$PWD/pretrained/bert-base-uncased"
export TRAINING_RUNS="$PWD/runs/ABC_seed42"
```

Authenticate to Hugging Face with the host's read-only credentials, then download
and preprocess once for all experiments. Use `--shards 0` for a single-shard smoke
check, `0,2,4` for selected shards, or `all` for the full corpus.

```bash
python scripts/download_pairs.py --shards all --directory "$RAW_ROOT"
python Data/prepare_atc_adsb_pilot.py \
  --source-manifest "$RAW_ROOT/6d79e0fe2cf0c7f09d72926db35ba878648f7769/raw_manifest.json" \
  --output "$PILOT_DATA"
python scripts/prepare_bert.py --output "$BERT_DIR"
```

Offline training, with one GPU per experiment:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for EXPERIMENT in A B C; do
  python training/train_pilot.py --experiment "$EXPERIMENT" \
    --data-dir "$PILOT_DATA" --bert-model "$BERT_DIR" \
    --output-dir "$TRAINING_RUNS/${EXPERIMENT}_seed42" --device cuda \
    --epochs 59 --batch-size 64 --lr 1e-4 --bert-lr 1e-5 \
    --d-model 256 --n-layers 6 --seed 42 --num-workers 2 \
    --sampling-steps 20 --val-samples 5
done
```

The loop runs sequentially; independent scheduler jobs can run concurrently.
Add `--resume` to the same command to continue from `last.pt`. Each run stores
`best.pt`, `last.pt`, `metrics.jsonl` and `run_config.json` in its output directory.

```bash
python training/eval_pilot.py --data-dir "$PILOT_DATA" \
  --checkpoint "$TRAINING_RUNS/B_seed42/best.pt" --bert-model "$BERT_DIR" \
  --split val --samples 200 --steps 20 --seed 20261202 \
  --batch-size 8 --device cuda --output "$TRAINING_RUNS/B_seed42/validation_K200.json"

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=tests:. \
  python -m unittest discover -s tests -v
```

The displacement evaluator above scores the full validation split. To reproduce
the paired 512-window comparison, ablations, KDE, Energy, calibration and bootstrap
results, follow [the post-training protocol](evaluation/README.md).
See [runtime instructions](AGENT_HANDOFF.md) for Savio and portable GPU execution.

## Research report

Internal research reports, detailed results, sampled trajectories and figures are
maintained separately on authorized research storage. They are not distributed
in this public repository. The reusable analysis workflow is documented in
[evaluation/README.md](evaluation/README.md).
