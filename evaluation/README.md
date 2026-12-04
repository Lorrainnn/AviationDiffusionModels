# Post-training evaluation

Reuse the processed `pilot-v2` bundle and immutable A/B/C EMA `best.pt` checkpoints.
This workflow performs inference and analysis only. Install the additional plotting
and scoring dependencies with `pip install -r requirements-evaluation.txt` in the
existing environment. The Savio implementation was tested with its existing
Python 3.11 / PyTorch 2.3.1 environment; all downloads stay outside evaluation jobs.

## Inputs and validation selection

```bash
python scripts/posttrain_audit.py --data-dir "$PILOT_DATA" \
  --raw-dir "$PAIRS_DIR" --output "$POSTTRAIN_ROOT/audit"
```

The audit reads non-audio columns from all selected local shards. It does not change
data, splits, normalization, models, or checkpoints. A deterministic aircraft hash
separates validation tuning aircraft from exploratory comparison aircraft. The
plan selects 64 tuning windows and 512 comparison windows by randomized
airport/aircraft round robin; it changes window weights relative to full validation.
Report window and aircraft counts and avoid population-wide claims from this subset.

Shuffle donors use the same airport, observed-history flight phase when available,
closest word count, a different aircraft and non-identical text. Future-derived
flight phase and maneuver intensity are used only for descriptive subgroups.
Donors are chosen with replacement, so this is a matched wrong-text control,
not an exact marginal-preserving permutation; donor reuse is reported explicitly.

## Cache forecasts

```bash
python scripts/posttrain_sample.py --data-dir "$PILOT_DATA" \
  --runs "$TRAINING_RUNS" --bert-model "$BERT_DIR" \
  --plan "$POSTTRAIN_ROOT/audit/plan.json" --output "$POSTTRAIN_ROOT/cache" \
  --phase pilot --experiments A B C --k 200 --steps 20 --chunk 20 --device cuda
```

Every window/chunk has a deterministic seed shared across models and conditions.
The existing Euler sampler is reused with a fixed context throughout each rollout.
K20/K100/K200 pilot scores are nested prefixes of the same K200 forecasts. Saved
arrays include all six predicted features, observed states, ground truth, sample
identities, cutoff, time grid and actual text. New caches also store token IDs and
an initial-noise fingerprint. Existing cached windows are preserved on restart;
configuration mismatches fail rather than silently overwrite results.

For portable CPU execution, use `--device cpu --threads 8`. Do not mix CPU/GPU
noise streams within a paired comparison. Timing and GPU peak allocation are
recorded separately; CPU results do not provide GPU memory measurements.

## Select the protocol on validation only

Place the original small logs/configurations under `$POSTTRAIN_ROOT/source/A/`,
`B/`, `C/` (each containing `metrics.jsonl`, `run_config.json`, `test_K20.json`).
The previously viewed test metrics are archived; they are not used for tuning.

```bash
python scripts/posttrain_analyze.py --root "$POSTTRAIN_ROOT" \
  --cache "$POSTTRAIN_ROOT/cache" --stage pilot
```

Gaussian KDE bandwidths are selected from a fixed grid by pooled equal-model
validation K200 NLL. XY uses an isotropic 2D kernel, Z a 1D kernel, in metres.
Log-sum-exp avoids underflow. Average negative log density over forecast times,
then over windows. These are marginal KDE scores, not exact model likelihoods or
joint trajectory likelihoods. Densities have units m^-2 and m^-1, respectively.

For dimension D and bandwidth h (kernel standard deviation in metres):

```text
kernel_h(delta) = (2*pi*h^2)^(-D/2) * exp(-||delta||^2 / (2*h^2))
KDE_NLL(window) = -mean_t log(mean_k kernel_h(truth_t - prediction_k,t))
Energy(window) = mean_k d(prediction_k, truth)
                 - sum_k,l d(prediction_k, prediction_l) / (2*K^2)
d(a,b) = ||flatten(a-b)||_2 / sqrt(T)
```

Choose K100 only if all model meanADE, XY/Z Energy Scores and marginal NLL change
by at most 5% versus K200, and coverage90 changes by at most three percentage
points. Otherwise use K200 for every model and condition. This is a bounded
single-noise-seed stability screen; K200 is not guaranteed to eliminate KDE
Monte Carlo error. Save the selected protocol before main evaluation.

Energy Score uses Euclidean distance on flattened trajectories divided by
sqrt(number of forecast times), so it is a joint-path RMS-distance score in metres.
The empirical-distribution V-statistic includes diagonal pairs and has finite-K
bias. Diversity reports mean pairwise displacement and pairwise trajectory RMS
distance. Coverage reports empirical radial regions around the ensemble mean at
50/80/90/95%, as XY disks and Z intervals; it is marginal, not simultaneous-path
coverage. Radius tables accompany coverage. Constant Velocity uses cutoff
vx/vy/vz and is deterministic; its kernel-smoothed point-density score is not a
comparable learned probabilistic model likelihood.

## Main ablations and controlled numeric edits

```bash
python scripts/posttrain_sample.py --data-dir "$PILOT_DATA" \
  --runs "$TRAINING_RUNS" --bert-model "$BERT_DIR" \
  --plan "$POSTTRAIN_ROOT/audit/plan.json" --output "$POSTTRAIN_ROOT/cache" \
  --phase main --experiments A B C --k "$EVAL_K" --steps 20 --chunk 20 --device cuda

python scripts/posttrain_audit.py --data-dir "$PILOT_DATA" \
  --output "$POSTTRAIN_ROOT/audit" --counter-only --bert-model "$BERT_DIR"

python scripts/posttrain_sample.py --data-dir "$PILOT_DATA" \
  --runs "$TRAINING_RUNS" --bert-model "$BERT_DIR" \
  --plan "$POSTTRAIN_ROOT/audit/counterfactual_plan.json" \
  --output "$POSTTRAIN_ROOT/cache_controlled" \
  --phase counterfactual --experiments B C --k "$EVAL_K" --steps 20 --device cuda
```

Controlled edits affect only the latest eligible utterance, are visible after the
actual left truncation, and use different aircraft. They preserve preceding text.
Literal digits, three spoken digits and integer-thousand altitude templates are
supported. Altitude targets are feet, speed knots and headings degrees; reported
trajectory changes are metric. Older utterances, readbacks, ASR errors and the
geometric/pressure-altitude difference limit semantic and compliance conclusions.

```bash
python scripts/posttrain_analyze.py --root "$POSTTRAIN_ROOT" \
  --cache "$POSTTRAIN_ROOT/cache" --stage main
```

The report includes sample counts, horizon prefixes at 60/120/172 seconds,
subgroups, paired aircraft-cluster bootstrap intervals (2,000 resamples), selected
improvement/failure/random/maneuver cases, and all CSV/JSON tables. Bootstrap
intervals condition on one training seed and do not remove across-aircraft
recording dependence or adjust for multiple exploratory comparisons.

## Savio fallback and resumption

`scripts/savio_posttrain.sh` runs one offline GPU evaluation job.
`scripts/savio_posttrain_cpu.sh` runs one model/condition on a CPU node.
Both accept paths through environment variables and keep training outputs intact.
`scripts/posttrain_dispatch.py` validates completed pilot caches, selects the
protocol, prepares the controlled latest-utterance plan, submits separate CPU
comparison/counterfactual jobs and an after-success report job.
Inspect its `dispatch.json` before rerunning to avoid duplicate submissions.
For manual controlled cases, generate the separate plan above and run B/C into
`cache_controlled`; the analyzer uses it when present.

If a job fails, preserve its cache, correct the external issue and rerun the same
sampling command. If an automatic report dependency becomes unsatisfiable, rerun
the analysis command after every required cache is complete. No retraining is needed.

Use a new independent holdout for final confirmation after changing models based
on these results: the existing test split has already been inspected.
