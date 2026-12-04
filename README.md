# Aircraft Trajectory Prediction Skeleton

Minimal ADS-B-only Trajectory DiT + Conditional Flow Matching framework based on
Mathurin's existing implementation. This branch retains the earlier baseline
history and its original model, data and training interfaces.

## Branches

| Branch | Purpose |
| --- | --- |
| `main` | Recommended unified A/B/C experiments, ATC conditioning, shared preprocessing and evaluation |
| `skeleton` | Minimal ADS-B-only framework for baseline development |

This skeleton is not the shared-data Experiment A run: its original NetCDF builder,
normalization and training protocol are separate from the multimodal experiments.

## Structure

- `models/dit.py`: trajectory transformer.
- `models/cfm.py`: flow interpolation, velocity targets and Euler sampling.
- `DataLoaders/ADSBdataset.py`: NetCDF trajectory loader and aircraft split.
- `Data/ADSBnetcdfbuilder.py`: original ADS-B CSV conversion utility.
- `training/trainCFMbaseSavio.py`: baseline training and EMA.

## Usage

Use Python 3.11/3.12 and a PyTorch installation compatible with your hardware.
Run commands from the repository root.

```bash
python -m pip install -r requirements.txt
python training/trainCFMbaseSavio.py --nc_path /path/to/trajectories.nc \
  --output_dir runs/baseline --epochs 100 --batch_size 64 \
  --d_model 256 --n_layers 6
```

Provide a compatible six-feature NetCDF trajectory dataset. Data, checkpoints and
research outputs are not distributed here. Use `main` for the ATC Parquet pipeline,
frozen/fine-tuned BERT and paired probabilistic evaluation.
