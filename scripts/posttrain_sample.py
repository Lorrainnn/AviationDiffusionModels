"""Cache validation forecasts with paired noise, immutable checkpoints and offline BERT."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.train_pilot import load_data,build_model,bert_assets,isolated_rng
from DataLoaders.atc import TranscriptIndex
from Data.prepare_atc_adsb_pilot import sha256
from models.cfm import euler_sample


def stable_seed(seed,index):
    return (seed+int(index)*1000003) % (2**31-1)


def paired_sample(model,obs,trel,context,index,seed,k,steps,chunk=20):
    """One window at a time, fixed K chunks: prefixes/noise invariant to conditions.

    Reuse the existing Euler sampler. Every (window,chunk) resets RNG to the
    same seed across all experiments and text conditions, before drawing noise.
    """
    samples=[]
    for start in range(0,k,chunk):
        with isolated_rng(obs.device,stable_seed(seed,index)+start):
            samples.append(euler_sample(model,obs,trel,n_samples=min(chunk,k-start),
                                       n_steps=steps,device=obs.device,text_condition=context))
    return torch.cat(samples)[:,0].cpu().numpy()


def noise_fingerprint(device,index,seed,k,chunk):
    """Hash the exact initial-noise draws without changing the sampler RNG state."""
    result=hashlib.sha256()
    for start in range(0,k,chunk):
        with isolated_rng(device,stable_seed(seed,index)+start):
            noise=torch.randn(min(chunk,k-start),43,6,device=device)
        result.update(noise.cpu().numpy().tobytes())
    return result.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--bert-model',required=True);p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--phase',choices=['pilot','main','counterfactual'],required=True)
    p.add_argument('--experiments',nargs='+',default=['A','B','C']);p.add_argument('--k',type=int,default=200)
    p.add_argument('--steps',type=int,default=20);p.add_argument('--seed',type=int,default=20261202)
    p.add_argument('--chunk',type=int,default=20);p.add_argument('--device',default='cuda')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--limit',type=int,default=0,help='Bounded cost probe only; zero processes the full plan')
    p.add_argument('--conditions',nargs='+',choices=['correct','shuffled','empty','counterfactual'])
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.k<1 or a.chunk<1:raise ValueError('Positive K and chunk required')
    loaders,metadata,_,_=load_data(a.data_dir,1,0)
    ds=loaders[1].dataset;valid=set(ds.indices);position={v:i for i,v in enumerate(ds.indices)}
    index=TranscriptIndex.from_jsonl(a.data_dir/'transcripts.jsonl',lookback_seconds=168)
    plan=json.loads(a.plan.read_text());records=plan[a.phase]
    if a.limit:records=records[:a.limit]
    if not all(r['index'] in valid for r in records):raise ValueError('Validation-only evaluation required')
    device=torch.device(a.device);torch.set_num_threads(a.threads)
    scale=np.asarray(ds.stats['feature_std'],dtype='f4')+1e-8
    mean=np.asarray(ds.stats['feature_mean'],dtype='f4')
    conditions=['correct'] if a.phase=='pilot' else ['correct','shuffled','empty']
    if a.phase=='counterfactual':conditions=['correct','counterfactual']
    if a.conditions:conditions=a.conditions
    for experiment in a.experiments:
        checkpoint_path=a.runs/f'{experiment}_seed42'/'best.pt'
        checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
        config=checkpoint['config'];checkpoint_epoch=checkpoint['epoch']+1
        if config['experiment']!=experiment:raise ValueError('Checkpoint experiment and requested label disagree')
        if config['dataset_files']!=metadata['files']:raise ValueError('Dataset changed')
        if experiment!='A' and bert_assets(a.bert_model)!=config['bert_assets']:raise ValueError('BERT assets changed')
        model=build_model(config,a.bert_model).to(device)
        model.load_state_dict(checkpoint['ema_state']);model.eval()
        del checkpoint
        provenance=dict(experiment=experiment,checkpoint_sha256=sha256(checkpoint_path),
                        checkpoint_epoch=checkpoint_epoch,dataset_files=metadata['files'],
                        plan_sha256=sha256(a.plan),seed=a.seed,K=a.k,steps=a.steps,chunk=a.chunk,
                        torch=torch.__version__,gpu=torch.cuda.get_device_name() if device.type=='cuda' else 'cpu',
                        coordinate_units='metres',features='x,y,z,vx,vy,vz',phase=a.phase)
        for condition in (['correct'] if experiment=='A' else conditions):
            target=a.output/f'{a.phase}_{experiment}_{condition}'
            target.mkdir(exist_ok=True)
            config_path=target/'configuration.json'
            condition_config=dict(provenance,condition=condition)
            if config_path.exists() and json.loads(config_path.read_text())!=condition_config:
                raise ValueError('Cache provenance mismatch; choose a new output directory')
            config_path.write_text(json.dumps(condition_config,indent=2))
            started=time.perf_counter();new=0
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
            for r in records:
                i=r['index'];file=target/f'{i:06d}.npz'
                if file.exists():continue
                batch=ds[position[i]]
                obs=batch['obs'][None].to(device);trel=batch['t_rel'][None].to(device)
                text=index.context(batch['icao24'],batch['cutoff'])
                if condition=='shuffled':text=r['shuffled_text']
                elif condition=='empty':text=''
                elif condition=='counterfactual':text=r['counterfactual_text']
                token_ids=np.array([],dtype='i8')
                if experiment!='A':
                    token_ids=np.array(model.text_encoder.tokenizer(text,truncation=True,
                        max_length=config['max_text_length'])['input_ids'],dtype='i8')
                with torch.no_grad():
                    context=None if experiment=='A' else model.text_encoder([text])
                    pred=paired_sample(model,obs,trel,context,i,a.seed,a.k,a.steps,a.chunk)
                fingerprint=noise_fingerprint(device,i,a.seed,a.k,a.chunk)
                raw_observed=batch['obs'].numpy()*scale+mean
                truth=batch['fut'].numpy()*scale+mean
                predictions=pred*scale+mean
                if not np.isfinite(predictions).all():raise ValueError('Nonfinite forecast')
                temporary=file.with_suffix('.tmp')
                with temporary.open('wb') as f:
                    np.savez_compressed(f,predictions=predictions,truth=truth,observed=raw_observed,
                                        sample_index=i,sample_id=r['sample_id'],icao24=batch['icao24'],
                                        cutoff=batch['cutoff'],text=text,times=np.arange(1,44)*4,
                                        token_ids=token_ids,cpu_threads=a.threads,initial_noise_sha256=fingerprint)
                temporary.replace(file);new+=1
                if new%16==0:print(json.dumps(dict(experiment=experiment,condition=condition,completed=new,seconds=time.perf_counter()-started)),flush=True)
            timing=dict(new_windows=new,seconds=time.perf_counter()-started,
                        peak_cuda_memory_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else 0)
            (target/f'timing_{int(time.time())}.json').write_text(json.dumps(timing,indent=2))
            print(json.dumps(dict(experiment=experiment,condition=condition,**timing)),flush=True)
        del model
        if device.type=='cuda':torch.cuda.empty_cache()


if __name__=='__main__':main()
