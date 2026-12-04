"""Portable single-GPU A/B/C training using the existing DiT, CFM and loader."""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import random
import sys

import netCDF4 as nc
import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from Data.prepare_atc_adsb_pilot import sha256
from DataLoaders.ADSBdataset import get_dataloaders
from DataLoaders.atc import TranscriptIndex
from models.dit import TrajectoryDiT
from models.cfm import sample_flow_time, forward_cfm, euler_sample
from training.trainCFMbaseSavio import EMA


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


@contextmanager
def isolated_rng(device, seed=None):
    devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        if seed is not None:
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(devices[0]):torch.cuda.manual_seed(seed)
        yield


def load_data(data_dir,batch_size=8,num_workers=0,seed=42):
    folder=Path(data_dir);metadata=json.loads((folder/'metadata.json').read_text())
    for name,expected in metadata['files'].items():
        if sha256(folder/name)!=expected:raise ValueError(f'Dataset checksum mismatch: {name}')
    generator=torch.Generator().manual_seed(seed)
    loaders=get_dataloaders(folder/'pilot.nc',batch_size=batch_size,seed=metadata['split_seed'],
                            multimodal=True,num_workers=num_workers,generator=generator)
    with nc.Dataset(folder/'pilot.nc') as ds:
        stored_split=np.asarray(ds['split'][:]);std=np.asarray(ds.feature_std,dtype='f4')
        if ds.statistics_fit_split!='train':raise ValueError('Normalization provenance must be train-only')
        if ds['trajectory'].shape[1:]!=(86,6):raise ValueError('Expected 86x6 trajectories')
        ts=np.asarray(ds['timestamps'][:])
        if not np.all(np.diff(ts,axis=1)==4):raise ValueError('Expected exact 4-second fixed grid')
    for i,loader in enumerate(loaders):
        if not len(loader.dataset) or not np.array_equal(np.flatnonzero(stored_split==i),loader.dataset.indices):
            raise ValueError('Stored split and loader split disagree')
    return loaders,metadata,std,generator


def build_model(config,bert_override=None):
    options=dict(d_model=config['d_model'],n_heads=8,n_layers=config['n_layers'],dropout=.1)
    if config['experiment']=='A':return TrajectoryDiT(**options)
    from models.atc_dit import ATCTrajectoryDiT
    return ATCTrajectoryDiT(**options,bert_model=bert_override or config['bert_model'],
                            fine_tune_bert=config['experiment']=='C',max_text_length=config['max_text_length'])


def bert_assets(folder):
    """Verify the pinned local model and tokenizer before training or evaluation."""
    folder=Path(folder)
    manifest=json.loads((folder/'asset_manifest.json').read_text())
    actual={p.name for p in folder.iterdir() if p.is_file() and p.name!='asset_manifest.json'}
    if not manifest['files'] or actual!=set(manifest['files']):
        raise ValueError('BERT asset inventory differs from its manifest')
    for name,expected in manifest['files'].items():
        if Path(name).name != name or sha256(folder/name)!=expected:
            raise ValueError(f'BERT asset checksum mismatch: {name}')
    return manifest


def text_context(model,batch,transcripts,device):
    if transcripts is None:return None
    # BERT dropout in C must not perturb the trajectory model's RNG stream.
    with isolated_rng(device):
        return model.prepare_context(transcripts,batch['icao24'],batch['cutoff'])


@torch.no_grad()
def evaluate(model,loader,std,device,transcripts=None,K=5,steps=20,seed=123,max_batches=0):
    model.eval();results={k:[] for k in ['FDE1','minFDE','meanFDE','minADE','meanADE',
                                       'verticalADE','verticalFDE','verticalMinADE','verticalMinFDE']}
    indices=[];scale=torch.as_tensor(std[:3],device=device)
    with isolated_rng(device,seed):
        for i,batch in enumerate(loader):
            if max_batches and i>=max_batches:break
            obs,fut,trel=(batch[k].to(device) for k in ['obs','fut','t_rel'])
            context=text_context(model,batch,transcripts,device)
            predictions=euler_sample(model,obs,trel,n_samples=K,n_steps=steps,device=device,text_condition=context)
            delta=(predictions[...,:3]-fut[None,...,:3])*(scale+1e-8)
            errors=torch.linalg.vector_norm(delta[...,:2],dim=-1)
            fde=errors[:,:,-1];ade=errors.mean(-1)
            values=dict(FDE1=fde[0],minFDE=fde.min(0).values,meanFDE=fde.mean(0),minADE=ade.min(0).values,meanADE=ade.mean(0))
            vertical=delta[...,2].abs();vade=vertical.mean(-1);vfde=vertical[:,:,-1]
            # Each minimum selects one complete sampled trajectory per window.
            values.update(verticalADE=vade.mean(0),verticalFDE=vfde.mean(0),
                          verticalMinADE=vade.min(0).values,verticalMinFDE=vfde.min(0).values)
            for name,value in values.items():results[name].extend(value.cpu().tolist())
            indices.extend(loader.dataset.indices[i*loader.batch_size:i*loader.batch_size+len(obs)])
    if not indices:raise ValueError('Evaluation split is empty')
    metrics={name:float(np.mean(values)) for name,values in results.items()}
    metrics.update(samples=len(indices),K=K,steps=steps,units='metres')
    return metrics,dict(sample_index=np.array(indices),**{k:np.array(v) for k,v in results.items()})


def train(args):
    if args.epochs<1 or args.batch_size<1 or args.sampling_steps<1 or args.val_samples<1:
        raise ValueError('Epochs, batch size, sampling steps and samples must be positive')
    if args.max_train_batches<0 or args.max_val_batches<0 or args.n_layers<1 or not 2<=args.max_text_length<=512:
        raise ValueError('Invalid batch limits, layer count or text length')
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA requested but unavailable')
    if args.d_model!=256:raise ValueError('Use d_model=256 for comparable A/B/C experiments')
    output=Path(args.output_dir)
    if output.exists() and any(output.iterdir()) and not args.resume:raise ValueError('Output is not empty; choose a new run directory or --resume')
    output.mkdir(parents=True,exist_ok=True)
    loaders,metadata,std,generator=load_data(args.data_dir,args.batch_size,args.num_workers,args.seed)
    train_loader,val_loader,_=loaders
    transcripts=(TranscriptIndex.from_jsonl(Path(args.data_dir)/'transcripts.jsonl',lookback_seconds=168)
                 if args.experiment!='A' else None)
    config=vars(args).copy();config={k:str(v) if isinstance(v,Path) else v for k,v in config.items()}
    config={k:v for k,v in config.items() if k not in ['data_dir','output_dir','resume','device','num_workers']}
    config.update(dataset_files=metadata['files'],split_seed=metadata['split_seed'],text_lookback=168)
    if args.experiment!='A':
        manifest=Path(args.bert_model)/'asset_manifest.json'
        if manifest.is_file():config['bert_assets']=bert_assets(args.bert_model)
        elif args.device!='cpu':raise ValueError('GPU runs require pinned local BERT assets from scripts/prepare_bert.py')
    seed_all(args.seed)
    model=build_model(config).to(device)
    ema=EMA(model);ema.shadow.requires_grad_(False)
    bert_params=[];main_params=[]
    for name,param in model.named_parameters():
        if param.requires_grad:
            (bert_params if name.startswith('text_encoder.bert.') else main_params).append(param)
    groups=[dict(params=main_params,lr=args.lr)]
    if bert_params:groups.append(dict(params=bert_params,lr=args.bert_lr))
    optimizer=AdamW(groups,weight_decay=.01)
    batches=min(len(train_loader),args.max_train_batches) if args.max_train_batches else len(train_loader)
    total_steps=args.epochs*batches
    warmup=max(1,int(.05*total_steps)) if args.warmup_steps<0 else args.warmup_steps
    if warmup>total_steps:raise ValueError('Warm-up exceeds run length')
    def schedule(step):
        if step<warmup:return (step+1)/max(1,warmup)
        return .5*(1+math.cos(math.pi*min(1,(step-warmup)/max(1,total_steps-warmup))))
    scheduler=LambdaLR(optimizer,schedule)
    start_epoch=0;global_step=0;best=float('inf')
    # Reset after all pretrained/model construction; A/B get paired CFM draws.
    seed_all(args.seed+1)
    if args.resume:
        checkpoint=torch.load(output/'last.pt',map_location='cpu',weights_only=False)
        saved=checkpoint['config'].copy();current=config.copy()
        if saved.get('bert_assets') and saved.get('bert_assets')==current.get('bert_assets'):
            saved.pop('bert_model',None);current.pop('bert_model',None)
        if saved!=current:raise ValueError('Resume config/dataset differs; retain original run settings')
        model.load_state_dict(checkpoint['model_state']);ema.shadow.load_state_dict(checkpoint['ema_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state']);scheduler.load_state_dict(checkpoint['scheduler_state'])
        start_epoch=checkpoint['epoch']+1;global_step=checkpoint['global_step'];best=checkpoint['best_minFDE']
        generator.set_state(checkpoint['loader_rng'])
        torch.set_rng_state(checkpoint['torch_rng']);np.random.set_state(checkpoint['numpy_rng']);random.setstate(checkpoint['python_rng'])
        if device.type=='cuda' and checkpoint['cuda_rng'] is not None:torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
    (output/'run_config.json').write_text(json.dumps(dict(config,device=str(device),effective_warmup_steps=warmup),indent=2))
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    print(json.dumps(dict(experiment=args.experiment,device=str(device),train=len(train_loader.dataset),val=len(val_loader.dataset),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),warmup_steps=warmup)),flush=True)
    for epoch in range(start_epoch,args.epochs):
        model.train();loss_sum=0.;count=0
        for i,batch in enumerate(train_loader):
            if i>=batches:break
            obs,fut,trel=(batch[k].to(device) for k in ['obs','fut','t_rel'])
            t=sample_flow_time(len(obs),device=device);xt,_,target=forward_cfm(fut,t)
            context=text_context(model,batch,transcripts,device)
            prediction=model(obs,xt,t,trel,text_condition=context)
            weights=torch.ones(fut.shape[1],device=device);weights[-fut.shape[1]//4:]=2.
            loss=((prediction-target).square()*weights[None,:,None]).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite training loss')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
            optimizer.step();scheduler.step();ema.update(model)
            with torch.no_grad():
                for dest,src in zip(ema.shadow.buffers(),model.buffers()):dest.copy_(src)
            global_step+=1;loss_sum+=loss.item()*len(obs);count+=len(obs)
        metrics,_=evaluate(ema.shadow,val_loader,std,device,transcripts,K=args.val_samples,
                           steps=args.sampling_steps,seed=args.seed+100,max_batches=args.max_val_batches)
        improved=metrics['minFDE']<best;best=min(best,metrics['minFDE'])
        checkpoint=dict(config=config,epoch=epoch,global_step=global_step,best_minFDE=best,
            model_state=model.state_dict(),ema_state=ema.shadow.state_dict(),optimizer_state=optimizer.state_dict(),
            scheduler_state=scheduler.state_dict(),torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),
            python_rng=random.getstate(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None,
            loader_rng=generator.get_state(),validation=metrics)
        torch.save(checkpoint,output/'last.tmp');(output/'last.tmp').replace(output/'last.pt')
        if improved:
            torch.save(checkpoint,output/'best.tmp');(output/'best.tmp').replace(output/'best.pt')
        record=dict(epoch=epoch+1,global_step=global_step,train_loss=loss_sum/count,validation=metrics)
        if device.type=='cuda':record['peak_cuda_memory_bytes']=torch.cuda.max_memory_allocated(device)
        with open(output/'metrics.jsonl','a') as stream:stream.write(json.dumps(record)+'\n')
        print(json.dumps(record),flush=True)
    return output/'last.pt'


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',choices=['A','B','C'],required=True)
    p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--bert-model',default='bert-base-uncased');p.add_argument('--max-text-length',type=int,default=128)
    p.add_argument('--epochs',type=int,default=10);p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--bert-lr',type=float,default=1e-5)
    p.add_argument('--d-model',type=int,default=256);p.add_argument('--n-layers',type=int,default=6)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--warmup-steps',type=int,default=-1)
    p.add_argument('--num-workers',type=int,default=2);p.add_argument('--device',default='auto')
    p.add_argument('--sampling-steps',type=int,default=20);p.add_argument('--val-samples',type=int,default=5)
    p.add_argument('--max-train-batches',type=int,default=0);p.add_argument('--max-val-batches',type=int,default=0)
    p.add_argument('--resume',action='store_true')
    return p


if __name__=='__main__':train(parser().parse_args())
