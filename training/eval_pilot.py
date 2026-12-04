"""Evaluate A/B/C EMA checkpoints on the identical stored Pilot split."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from DataLoaders.atc import TranscriptIndex
from training.train_pilot import build_model,evaluate,load_data,bert_assets


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--bert-model')
    p.add_argument('--split',choices=['val','test'],default='test');p.add_argument('--samples',type=int,default=20)
    p.add_argument('--steps',type=int,default=20);p.add_argument('--seed',type=int,default=142)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--num-workers',type=int,default=2)
    p.add_argument('--device',default='auto');p.add_argument('--max-batches',type=int,default=0)
    args=p.parse_args()
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False);config=checkpoint['config']
    loaders,metadata,std,_=load_data(args.data_dir,args.batch_size,args.num_workers)
    if config['dataset_files']!=metadata['files']:raise ValueError('Checkpoint and dataset checksums disagree')
    if config.get('bert_assets') and bert_assets(args.bert_model or config['bert_model'])!=config['bert_assets']:
        raise ValueError('Checkpoint and BERT/tokenizer assets disagree')
    model=build_model(config,args.bert_model).to(device);model.load_state_dict(checkpoint['ema_state'])
    transcripts=TranscriptIndex.from_jsonl(args.data_dir/'transcripts.jsonl',lookback_seconds=config['text_lookback']) if config['experiment']!='A' else None
    metrics,arrays=evaluate(model,loaders[1 if args.split=='val' else 2],std,device,transcripts,
                            K=args.samples,steps=args.steps,seed=args.seed,max_batches=args.max_batches)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(experiment=config['experiment'],split=args.split,seed=args.seed,
                                          checkpoint_epoch=checkpoint['epoch']+1,metrics=metrics),indent=2))
    np.savez_compressed(args.output.with_suffix('.npz'),**arrays)
    print(args.output.read_text())


if __name__=='__main__':main()
