import netCDF4 as nc
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

def load_netcdf(filepath):
    ds = nc.Dataset(filepath, "r")
    trajectory = np.asarray(np.ma.filled(ds["trajectory"][:], np.nan))
    timestamps = np.asarray(np.ma.filled(ds["timestamps"][:], np.nan))
    icao24 = list(ds["icao24"][:])
    stats = {
        "feature_mean": np.array(ds.feature_mean),
        "feature_std":  np.array(ds.feature_std),
        "t_rel_mean":   float(ds.t_rel_mean),
        "t_rel_std":    float(ds.t_rel_std),
        "dt_mean":      float(ds.dt_mean),
        "dt_std":       float(ds.dt_std),
    }
    ds.close()
    return trajectory, timestamps, icao24, stats


def split_by_icao(icao24, train_frac=0.85, val_frac=0.10, seed=42):
    # Sort before shuffling: set iteration order depends on PYTHONHASHSEED, which would
    # make the split differ between processes (training vs. UI/eval) and leak train
    # flights into the test set.
    unique_icao = sorted(set(icao24))
    np.random.RandomState(seed).shuffle(unique_icao)
    n       = len(unique_icao)
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)
    train_icao = set(unique_icao[:n_train])
    val_icao   = set(unique_icao[n_train : n_train + n_val])
    test_icao  = set(unique_icao[n_train + n_val:])
    train_idx = [i for i, ic in enumerate(icao24) if ic in train_icao]
    val_idx   = [i for i, ic in enumerate(icao24) if ic in val_icao]
    test_idx  = [i for i, ic in enumerate(icao24) if ic in test_icao]
    return train_idx, val_idx, test_idx


def normalize(trajectory, stats):
    traj = trajectory.copy().astype(np.float32)
    traj = (traj - stats["feature_mean"]) / (stats["feature_std"] + 1e-8)
    return traj


class TrajectoryDataset(Dataset):
    def __init__(self, trajectory, timestamps, indices, stats, obs_len=43,
                 aircraft_ids=None, causal_timestamps=False):
        self.trajectory = trajectory
        self.timestamps = timestamps
        self.indices    = indices
        self.stats      = stats
        self.obs_len    = obs_len
        self.aircraft_ids = aircraft_ids
        self.causal_timestamps = causal_timestamps

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        traj     = self.trajectory[real_idx]
        traj     = normalize(traj, self.stats)
        obs      = traj[:self.obs_len]
        fut      = traj[self.obs_len:]
        ts       = self.timestamps[real_idx]
        cutoff = float(ts[self.obs_len - 1])
        if self.causal_timestamps:
            observed_ts = ts[:self.obs_len]
            if not np.isfinite(observed_ts).all() or np.any(np.diff(observed_ts) <= 0):
                raise ValueError("Observed timestamps must be finite and strictly increasing")
            cadence = np.median(np.diff(observed_ts))
            ts = np.concatenate([observed_ts, cutoff + cadence *
                                 np.arange(1, len(ts) - self.obs_len + 1)])
        t_rel    = ts - ts[0]
        t_rel    = (t_rel - self.stats["t_rel_mean"]) / (self.stats["t_rel_std"] + 1e-8)
        result = {
            "obs":   torch.tensor(obs,   dtype=torch.float32),
            "fut":   torch.tensor(fut,   dtype=torch.float32),
            "t_rel": torch.tensor(t_rel, dtype=torch.float32),
        }
        if self.aircraft_ids is not None:
            result["icao24"] = str(self.aircraft_ids[real_idx])
            result["cutoff"] = cutoff
        return result


def get_dataloaders(filepath, batch_size=64, obs_len=43, seed=42, subset=None,
                    multimodal=False, num_workers=4, generator=None):
    np.random.seed(seed)

    # BUG FIX: was calling load_netcdf twice — removed duplicate call
    trajectory, timestamps, icao24, stats = load_netcdf(filepath)

    if subset is not None:
        trajectory = trajectory[:subset]
        timestamps = timestamps[:subset]
        icao24     = icao24[:subset]

    train_idx, val_idx, test_idx = split_by_icao(icao24, seed=seed)

    options = dict(aircraft_ids=icao24 if multimodal else None,
                   causal_timestamps=multimodal)
    train_ds = TrajectoryDataset(trajectory, timestamps, train_idx, stats, obs_len, **options)
    val_ds   = TrajectoryDataset(trajectory, timestamps, val_idx,   stats, obs_len, **options)
    test_ds  = TrajectoryDataset(trajectory, timestamps, test_idx,  stats, obs_len, **options)

    # Keep CPU smoke tests and GPU jobs on the same loader implementation.
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=torch.cuda.is_available(), generator=generator)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=torch.cuda.is_available())
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=torch.cuda.is_available())

    return train_loader, val_loader, test_loader
