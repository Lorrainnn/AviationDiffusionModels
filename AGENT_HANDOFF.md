# Pilot experiment handoff

## Status and branch

Clone `https://github.com/Lorrainnn/AviationDiffusionModels.git`, branch
`experiments/atc-adsb-pilot`. This single branch covers all three experiments:

| Experiment | Trajectory model | Text encoder |
|---|---|---|
| A | Baseline DiT + CFM | None |
| B | Identical DiT + CFM | Frozen pretrained BERT + trainable 256D projection |
| C | Identical DiT + CFM | Fine-tuned pretrained BERT + trainable 256D projection |

Earlier branches are preserved; no merge or history rewrite is required.
Use [training/train_pilot.py](training/train_pilot.py), not the historical
Savio entry points, for this comparison. There is no Savio dependency in the Pilot
commands. C is a small extension of B controlled by BERT gradient/evaluation mode.

## Dataset location: owner action still required

The processed bundle is ready locally at `data/processed/atc_adsb_pilot_v1/`.
**No private Hugging Face repository has been selected or uploaded yet.** The owner
must provide `owner/repository`, upload using a write-scoped credential, and give
Nathan read access. A read-only token can download but cannot create/upload a repo.
Do not treat the variable names below as an existing published dataset location.

After upload, record the actual repository and returned commit SHA here or send
Nathan those two values. The code uses local authentication with `token=True`;
never place tokens in project files or command arguments.

Owner upload command (only when the destination and write access are ready):

```bash
hf auth login
python scripts/pilot_data.py upload \
  --repo-id "$HF_DATASET_REPO" \
  --directory data/processed/atc_adsb_pilot_v1
```

The helper creates a private dataset repository and refuses to upload to an
existing public repository. It uploads only the five processed bundle files,
never raw Parquet shards, recordings, weights, logs, or project credentials.
It prints the dataset commit SHA; pin downloads to that SHA.

Nathan download commands, on a networked login node:

```bash
hf auth login
export PILOT_DATA="$PWD/data/processed/atc_adsb_pilot_v1"
# Set HF_DATASET_REPO to the actual private owner/repository supplied by the owner.
# Set HF_DATASET_REVISION to the actual dataset commit SHA returned by upload.
: "${HF_DATASET_REPO:?Set the private dataset repository}"
: "${HF_DATASET_REVISION:?Set the pinned dataset commit SHA}"
python scripts/pilot_data.py download --repo-id "$HF_DATASET_REPO" \
  --revision "$HF_DATASET_REVISION" --directory "$PILOT_DATA"
python scripts/pilot_data.py verify --directory "$PILOT_DATA"
```

If upload is delayed, copying the same five files from the prepared directory to
Nathan's storage is sufficient; run the same verify command after copying. Do not
rebuild the dataset separately for A, B, or C.

## Environment

Use a Python 3.11 or 3.12 virtual environment. Install a PyTorch build compatible
with the cluster's GPU driver/CUDA stack; then install the shared dependencies:

```bash
git clone --branch experiments/atc-adsb-pilot \
  https://github.com/Lorrainnn/AviationDiffusionModels.git
cd AviationDiffusionModels
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-pilot.txt
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Keep the same dependency versions across all runs. Save the environment with
`python -m pip freeze > environment.txt` in the run storage, not in the dataset.
For compute nodes without network access, install on the login node using the
shared filesystem, or prepare wheels on a compatible Linux/Python environment.
The author tested the implementation on CPU; GPU memory and cluster runtime have
not been benchmarked.

## Pretrained BERT and offline compute nodes

B and C both start from `bert-base-uncased`; A does not require BERT weights.
On the networked login node, after HF authentication:

```bash
python scripts/prepare_bert.py --model bert-base-uncased \
  --output pretrained/bert-base-uncased
export BERT_DIR="$PWD/pretrained/bert-base-uncased"
```

Use this same directory for B and C. It contains tokenizer files, model config,
and pretrained weights. Put it on storage visible to the compute node. During
compute jobs, prevent accidental network access:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PILOT_DATA="$PWD/data/processed/atc_adsb_pilot_v1"
export BERT_DIR="$PWD/pretrained/bert-base-uncased"
```

These offline flags should be set **after** downloading the dataset and weights.
The local smoke tests use a small randomly initialized real BERT, not the full
pretrained checkpoint; they validate execution/gradients, not model quality.

## Data protocol and fixed shared samples

The single local source shard produced **3,920 unique windows**: **3,423 train,
334 validation, 163 test**. There were 4,528 quality-eligible rows before removing
608 duplicate aircraft/cutoff windows. The audio column was not loaded or decoded;
the source file was streamed only for its provenance checksum. No audio was downloaded.

- 4-second grid; 43 observed states span 168 s, 43 future states span 172 s.
- `available_at = epoch_end + 5 s`, a simulated ASR delay.
- Cutoff is the first real ADS-B timestamp strictly after availability.
- Historical interpolation only uses supporting points at or before cutoff.
  Maximum supporting gap is 8 s; missing support/extrapolation is rejected.
- Six features: local east/north position, geometric altitude, east/north velocity,
  vertical rate. Local projection origin is the observed cutoff position, never a
  future point; these are positions in a fixed local frame, not stepwise deltas.
- `hdg_true` is treated as true-north course for velocity decomposition. This is
  an explicit source-data assumption; coordinate origins are stored per sample.
- ICAO24-disjoint 85/10/5 split using the existing sorted `RandomState(42)` logic.
  Statistics use training windows only. The loader checks persisted split IDs.
- B/C use only raw `text` for the matching aircraft, with utterance end within the
  preceding 168 s and both end/availability strictly before cutoff. Filtering is
  before tokenization; at most 128 latest tokens are retained. Text remains fixed
  during sampling. No verdict, verification detail, completion time or audio is input.
- Metadata contains checksums for the shared NetCDF, transcript JSONL and sample
  manifest. Every training/evaluation launch verifies them.

The dataset is a Pilot, not an independent identity/ASR benchmark. Upstream aircraft
matching and upstream ASR/trajectory causality are inherited, not independently
proven. Do not infer match accuracy from the `verified` fraction or select only
successful future instruction execution for evaluation. An aircraft-level split
prevents identical aircraft trajectories crossing splits but does not ensure
recording- or airport-disjoint ASR evaluation.

Rebuild only if the owner intentionally creates a new dataset version:

```bash
python Data/prepare_atc_adsb_pilot.py \
  --source train-00000-of-00023.parquet \
  --output data/processed/atc_adsb_pilot_v1
```

The output directory must be empty. Other 22 shards are not required.

## Exact comparable training commands

Run from the repository root with the same processed dataset and environment:

```bash
python training/train_pilot.py --experiment A --data-dir "$PILOT_DATA" \
  --output-dir runs/pilot/A_seed42 --device cuda --epochs 10 \
  --batch-size 8 --n-layers 6 --seed 42 --num-workers 2

python training/train_pilot.py --experiment B --data-dir "$PILOT_DATA" \
  --bert-model "$BERT_DIR" --output-dir runs/pilot/B_seed42 --device cuda \
  --epochs 10 --batch-size 8 --n-layers 6 --seed 42 --num-workers 2

python training/train_pilot.py --experiment C --data-dir "$PILOT_DATA" \
  --bert-model "$BERT_DIR" --output-dir runs/pilot/C_seed42 --device cuda \
  --epochs 10 --batch-size 8 --n-layers 6 --seed 42 --num-workers 2
```

Shared settings: 256D DiT, 8 heads, 6 blocks, dropout 0.1, AdamW weight decay 0.01,
DiT/projection LR 1e-4, gradient clip 1, EMA decay 0.9999, logit-normal flow time
`sigmoid(N(1,1))`, velocity target `data-noise`, and the existing loss convention
(last 11 future steps weighted x2). C uses BERT LR 1e-5; BERT is excluded from B's
optimizer. C's BERT dropout is isolated from the trajectory RNG stream. No other
backbone or CFM configuration changes between experiments.

Warm-up defaults to 5% of the planned optimizer steps, followed by per-step cosine
decay. Validation runs every epoch over the full validation split using EMA,
K=5 and 20 Euler steps, with a fixed validation sampling seed. Best checkpoints
are selected only by validation minFDE@5, never test results.

Start with one GPU per run, 4 CPU cores and 16–32 GB host RAM. Suggested GPU memory
budgets (not measured guarantees): A 8 GB, B 16 GB, C 24 GB. Batch 8 and text length
128 are conservative starting settings. If C needs batch 4 on the available GPU,
rerun A/B with batch 4 too for the paired comparison. The implementation is FP32,
single GPU; do not request multiple GPUs expecting automatic distributed training.
Do not use `--max-train-batches`/`--max-val-batches` for reported benchmark runs.

## Checkpoints and resume

Each output directory contains `run_config.json`, `metrics.jsonl`, `last.pt`, and
`best.pt`. Checkpoints include model, EMA, optimizer, scheduler, epoch/global step,
best validation metric, dataset checksums, and RNG/loader states. Writes are atomic.
B/C checkpoints include BERT weights and can occupy several GB across last/best.
Use writable scratch storage and separate directories for every experiment/seed.

An existing nonempty output is rejected unless `--resume` is explicit. Resume by
repeating the exact original command and appending `--resume`; retain the original
epoch count and all experiment settings. The code rejects dataset/config drift.
Resuming across a different GPU count/type is not a promise of bitwise equivalence.

## Evaluation

For all three experiments, use the same test split, K, steps, batch size and seed:

```bash
for EXP in A B C; do
  python training/eval_pilot.py --data-dir "$PILOT_DATA" \
    --checkpoint "runs/pilot/${EXP}_seed42/best.pt" --bert-model "$BERT_DIR" \
    --output "runs/pilot/${EXP}_seed42/test_K20.json" --device cuda \
    --samples 20 --steps 20 --seed 142 --batch-size 8 --num-workers 2
done
```

The JSON reports horizontal FDE1, minFDE@K, meanFDE, minADE@K and meanADE in metres.
A sibling NPZ contains sample indices and per-sample metrics for paired comparisons.
Means are weighted by samples, not by batches. Keep the same test indices for all
experiments; do not compare minFDE scores with different K. Report this small Pilot
as feasibility evidence; repeat matched seeds before claiming a reliable advantage.

## Smoke tests and scheduler adaptation

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m unittest discover -s tests -v
```

Tests include synthetic-bundle preprocessing, causal history, train-only statistics,
A/B/C forward/backward, frozen versus trainable BERT, checkpoint restore, and future
text invariance. A separate local check used the actual processed dataset with
full 6-layer DiT, two updates per experiment, and a tiny offline BERT. No full-scale
training or full pretrained-BERT GPU run was performed locally.

After BERT setup, run a short real-data GPU smoke check before submitting longer jobs:

```bash
for EXP in A B C; do
  python training/train_pilot.py --experiment "$EXP" --data-dir "$PILOT_DATA" \
    --bert-model "$BERT_DIR" --output-dir "runs/smoke/${EXP}" --device cuda \
    --epochs 1 --batch-size 2 --n-layers 6 --num-workers 0 \
    --max-train-batches 2 --max-val-batches 1 --sampling-steps 2 --val-samples 2
done
```

These short runs are execution checks only; do not report their metrics as results
or reuse their output directories for the benchmark runs.

A generic SLURM example is [scripts/pilot_slurm.sh](scripts/pilot_slurm.sh):

```bash
mkdir -p logs
export PILOT_OUTPUT="$PWD/runs/pilot"
# Activate the environment and export PILOT_DATA/BERT_DIR before submitting.
sbatch scripts/pilot_slurm.sh A
sbatch scripts/pilot_slurm.sh B
sbatch scripts/pilot_slurm.sh C
```

Nathan must adapt account/partition/QoS, GPU request syntax, walltime, and environment
activation for the cluster. The template has no site-specific account or paths.
For PBS/LSF, place the identical Python command in the scheduler's job wrapper.
Submit from the clone root, ensure dataset/BERT/output paths are visible to compute
nodes, and create the log directory before submitting. Start A/B first; C can run
later if the available GPU budget is tight.
