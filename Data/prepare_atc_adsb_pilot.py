"""Convert one local Parquet shard into a shared, causal A/B/C Pilot dataset."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import netCDF4 as nc
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from DataLoaders.ADSBdataset import split_by_icao


def sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def interpolate(times, values, grid, max_gap=8):
    """Reject missing support, large gaps, and extrapolation."""
    if not len(times) or grid[0] < times[0] or grid[-1] > times[-1]:
        raise ValueError('insufficient_coverage')
    right = np.searchsorted(times, grid).clip(0, len(times)-1)
    left = np.where(times[right] == grid, right, np.maximum(right-1, 0))
    gap = times[right]-times[left]
    if np.any(gap > max_gap) or not np.isfinite(values[left]).all() or not np.isfinite(values[right]).all():
        raise ValueError('missing_or_gap')
    weight = np.divide(grid-times[left], gap, out=np.zeros(len(grid)), where=gap != 0)
    return values[left] + weight[:, None]*(values[right]-values[left])


def make_window(row):
    track = json.loads(row['track'])
    fields = track['fields']
    a = np.asarray(track['points'], dtype=np.float64)
    col = {f: a[:, fields.index(f)] for f in ['t','lat','lon','geo_m','vel_ms','hdg_true','vr_ms']}
    ts = col['t']
    if not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
        raise ValueError('invalid_timestamps')
    candidates = np.flatnonzero(ts > float(row['epoch_end'])+5)
    if not len(candidates):
        raise ValueError('no_cutoff')
    k = int(candidates[0]); cutoff = float(ts[k])
    lat0, lon0 = col['lat'][k], col['lon'][k]
    direction = np.deg2rad(col['hdg_true'])
    # A fixed frame determined solely by the last observed position.
    x = 6371000*np.cos(np.deg2rad(lat0))*np.deg2rad(col['lon']-lon0)
    y = 6371000*np.deg2rad(col['lat']-lat0)
    states = np.column_stack([x, y, col['geo_m'], col['vel_ms']*np.sin(direction),
                              col['vel_ms']*np.cos(direction), col['vr_ms']])
    obs_ts = cutoff+4*np.arange(-42, 1, dtype=np.float64)
    fut_ts = cutoff+4*np.arange(1, 44, dtype=np.float64)
    # History cannot borrow interpolation support from the forecast target.
    obs = interpolate(ts[:k+1], states[:k+1], obs_ts)
    fut = interpolate(ts, states, fut_ts)
    return np.concatenate([obs,fut]).astype('f4'), np.concatenate([obs_ts,fut_ts]), (lat0,lon0)


def prepare(source, output):
    source, output = Path(source), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output directory must be empty; use a new dataset version')
    output.mkdir(parents=True, exist_ok=True)
    columns=['segment_id','epoch_end','text','matched','track','airport','recording_id']
    rows=pq.read_table(source, columns=columns).to_pylist()
    accepted=[]; events=[]; seen=set(); seen_events=set(); rejected=Counter()
    for row in sorted(rows, key=lambda r:r['segment_id']):
        identity=row['matched'] or {}; aircraft=identity.get('icao24')
        if not aircraft or not row['text'] or not row['track']:
            rejected['missing_identity_text_track']+=1;continue
        if row['segment_id'] not in seen_events:
            events.append(dict(icao24=aircraft,text=row['text'],end_time=float(row['epoch_end']),available_at=float(row['epoch_end'])+5))
            seen_events.add(row['segment_id'])
        try:
            states,times,origin=make_window(row)
        except (ValueError,KeyError,TypeError,IndexError) as exc:
            rejected[str(exc)]+=1;continue
        key=(aircraft,float(times[42]))
        if key in seen:
            rejected['duplicate_aircraft_cutoff']+=1;continue
        seen.add(key)
        accepted.append((row,states,times,origin))
    if not accepted:
        raise ValueError('No valid windows')
    data=np.stack([r[1] for r in accepted]);times=np.stack([r[2] for r in accepted])
    aircraft=[r[0]['matched']['icao24'] for r in accepted]
    split_indices=split_by_icao(aircraft,seed=42)
    if not all(split_indices):raise ValueError('Train/validation/test must all be nonempty')
    split=np.empty(len(data),dtype='i1')
    for i,indices in enumerate(split_indices):split[indices]=i
    train=data[split_indices[0]].astype('f8');train_times=times[split_indices[0]]
    rel=train_times-train_times[:,:1]
    stats=dict(feature_mean=train.mean((0,1)),feature_std=train.std((0,1)).clip(1e-8),
               t_rel_mean=float(rel.mean()),t_rel_std=float(rel.std()),dt_mean=4.,dt_std=0.)
    with nc.Dataset(output/'pilot.nc','w') as ds:
        ds.createDimension('sample',len(data));ds.createDimension('sequence',86);ds.createDimension('feature',6);ds.createDimension('latlon',2)
        ds.createVariable('trajectory','f4',('sample','sequence','feature'),zlib=True)[:]=data
        ds.createVariable('timestamps','f8',('sample','sequence'))[:]=times
        ds.createVariable('icao24',str,('sample',))[:]=np.array(aircraft,dtype=object)
        ds.createVariable('callsign',str,('sample',))[:]=np.array([r[0]['matched']['callsign'] for r in accepted],dtype=object)
        ds.createVariable('sample_id',str,('sample',))[:]=np.array([r[0]['segment_id'] for r in accepted],dtype=object)
        ds.createVariable('split','i1',('sample',))[:]=split
        ds.createVariable('origin_latlon','f8',('sample','latlon'))[:]=np.array([r[3] for r in accepted])
        for key,value in stats.items():ds.setncattr(key,np.asarray(value))
        ds.setncatts(dict(description='ATC ADS-B Pilot; observed-cutoff local metric frame',feature_names='x,y,z,vx,vy,vz',split_seed=42,grid_seconds=4,obs_len=43,fut_len=43,statistics_fit_split='train'))
    with open(output/'transcripts.jsonl','w') as stream:
        for event in events:stream.write(json.dumps(event)+'\n')
    with open(output/'sample_manifest.csv','w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['sample_index','sample_id','icao24','cutoff','split','airport','recording_id'])
        for i,(row,_,ts,_) in enumerate(accepted):
            writer.writerow([i,row['segment_id'],aircraft[i],ts[42],['train','val','test'][split[i]],row['airport'],row['recording_id']])
    metadata=dict(version='pilot-v1',source_file=source.name,source_sha256=sha256(source),rows_read=len(rows),windows=len(data),
        split_rows=dict(zip(['train','val','test'],map(len,split_indices))),split_seed=42,rejected=dict(rejected),
        protocol=dict(grid_seconds=4,obs_len=43,fut_len=43,simulated_transcript_latency_seconds=5,max_interpolation_gap_seconds=8,
                      cutoff='first actual ADS-B point strictly after epoch_end+5',projection='local equirectangular; origin at observed cutoff',
                      altitude='geo_m',direction_assumption='hdg_true treated as true-north course for velocity decomposition',text='raw text only; 168-second utterance-end lookback; filter before BERT'),
        statistics_fit='training windows only, including training targets; never validation/test',
        limitations=['Matched identity and upstream trajectory/ASR causality are inherited and not independently verified.','Transcript latency is simulated, not a measured online guarantee.','No audio or post-hoc verification fields are used.'])
    metadata['files']={f:sha256(output/f) for f in ['pilot.nc','transcripts.jsonl','sample_manifest.csv']}
    (output/'metadata.json').write_text(json.dumps(metadata,indent=2))
    (output/'README.md').write_text('---\npretty_name: ATC ADS-B Pilot v1\ntask_categories:\n- other\n---\n# ATC ADS-B Pilot v1\n\nPrivate derived research artifact. '+str(len(data))+' shared windows for experiments A/B/C.\n\nSee metadata.json for checksums, train-only normalization, simulated latency, projection, rejection counts and provenance limitations. No audio is included. Upstream licensing and redistribution permission must be confirmed before upload; no new license is asserted.\n')
    print(json.dumps(metadata,indent=2));return metadata


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('train-00000-of-00023.parquet'))
    parser.add_argument('--output',type=Path,default=Path('data/processed/atc_adsb_pilot_v1'))
    args=parser.parse_args();prepare(args.source,args.output)
