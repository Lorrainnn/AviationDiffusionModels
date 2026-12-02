# AviationDiffusionModels

Aircraft trajectory forecasting with Trajectory DiT and Conditional Flow Matching.
The unified branch `experiments/atc-adsb-pilot` prepares three comparable experiments:

- **A:** ADS-B-only DiT + CFM.
- **B:** ADS-B + raw ATC text, frozen BERT + trainable 256D projection + DiT + CFM.
- **C:** The same model as B with trainable BERT.

Use [AGENT_HANDOFF.md](AGENT_HANDOFF.md) for exact remote setup, private dataset
transfer, offline BERT preparation, training/evaluation commands and scheduler setup.
All documentation and code comments are in English.

## Setup

Use Python 3.11/3.12 and a PyTorch installation compatible with the target GPU:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-pilot.txt
```

## Shared Pilot dataset

The owner converts the existing local shard once:

```bash
python Data/prepare_atc_adsb_pilot.py \
  --source train-00000-of-00023.parquet \
  --output data/processed/atc_adsb_pilot_v1
```

The prepared bundle has 3,920 unique windows (3,423 train / 334 validation / 163 test).
All three experiments read the identical NetCDF, split and train-only normalization.
The converter rejects a nonempty destination rather than silently rebuilding data.

Protocol: 4-second grid, 43 observed + 43 future states, six features
`(x,y,z,vx,vy,vz)`, geometric altitude, observed-cutoff local metric coordinates,
5-second simulated transcript latency, maximum interpolation gap 8 seconds,
and ICAO24-disjoint splitting. History cannot use future interpolation support.
The transcript timestamp contract and all dataset checksums are in the bundle's
metadata. No audio or post-hoc instruction verification fields are model inputs.

The processed data is excluded from Git. A private Hugging Face destination and
write access are still needed for upload; do not assume the dataset is published.
[scripts/pilot_data.py](scripts/pilot_data.py) verifies, uploads or downloads only
the processed files, using local HF credentials with `token=True`.

## Models and training

- [models/dit.py](models/dit.py): existing baseline DiT and optional AdaLN text condition.
- [models/cfm.py](models/cfm.py): logit-normal flow time, velocity target and Euler sampling.
- [models/atc_dit.py](models/atc_dit.py): BERT, pooling, 256D projection, and the B/C trainability switch.
- [DataLoaders/ADSBdataset.py](DataLoaders/ADSBdataset.py): existing loader, with configurable workers and generator.
- [DataLoaders/atc.py](DataLoaders/atc.py): filter aircraft text by end/availability before encoding.
- [training/train_pilot.py](training/train_pilot.py): portable shared A/B/C training.
- [training/eval_pilot.py](training/eval_pilot.py): shared held-out evaluation and per-sample metrics.

B/C add the text projection to diffusion-time conditioning before the existing AdaLN
blocks. Frozen BERT remains in eval mode without gradients; C enables BERT gradients.
Only eligible raw text from the preceding 168 seconds is encoded. Context stays
fixed during sampling; at most 128 recent tokens are used for both B and C.
CFM interpolation, velocity loss, endpoint weighting, and Euler updates are shared.
The historical DDIM model, UI and older training scripts remain available, but use
the Pilot entry points for controlled A/B/C comparisons. The UI is not a Pilot runner.

```bash
python training/train_pilot.py --experiment A \
  --data-dir data/processed/atc_adsb_pilot_v1 --output-dir runs/pilot/A_seed42
```

See the handoff for B/C commands, pretrained weights and GPU recommendations.
Independent run directories prevent accidental checkpoint mixing. Resume is explicit
and checks the dataset and run configuration. Evaluation uses EMA and reports
horizontal ADE/FDE metrics in metres on the same persisted split.

## Verification and limits

```bash
python -m unittest discover -s tests -v
```

The suite covers preprocessing, temporal leakage, splits/statistics, gradients,
frozen/fine-tuned BERT, and checkpoints. Lightweight CPU smoke tests use a small
randomly initialized real BERT; full pretrained-BERT GPU training is unverified.
Upstream matching and ASR causality remain source-data assumptions. Simulated
latency is not a measured online guarantee. No claim of model quality follows from
the smoke tests or this small, geographically limited Pilot.
