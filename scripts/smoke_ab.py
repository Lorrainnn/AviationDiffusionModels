"""Bounded A/B/C execution checks with pinned BERT and a shared dataset."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import training.train_pilot as runner


def checksum(named_tensors):
    digest=hashlib.sha256()
    for name,tensor in named_tensors:
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--bert-model',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--samples',type=int,default=2)
    p.add_argument('--steps',type=int,default=2)
    p.add_argument('--experiments',nargs='+',choices=['A','B','C'],default=['A','B'])
    args=p.parse_args()
    torch.set_num_threads(2)
    runner.bert_assets(args.bert_model)
    results=[];initial_backbones=[]
    original_build=runner.build_model
    for experiment in args.experiments:
        captured={};gradients=[];bert_gradients=[];bert_modes=[]
        def build(config):
            model=original_build(config)
            captured['model']=model
            initial_backbones.append(checksum((n,t) for n,t in model.state_dict().items() if not n.startswith('text_encoder.')))
            if experiment in ['B','C']:
                captured['bert_before']=checksum(model.text_encoder.bert.state_dict().items())
                model.text_encoder.projection.weight.register_hook(lambda grad:gradients.append(float(grad.norm())))
                def encoder_mode(encoder,inputs):
                    bert_modes.append(encoder.training)
                    if experiment=='B' and encoder.training:raise AssertionError('Frozen BERT entered training mode')
                model.text_encoder.bert.register_forward_pre_hook(encoder_mode)
                if experiment=='C':
                    model.text_encoder.bert.embeddings.word_embeddings.weight.register_hook(
                        lambda grad:bert_gradients.append(float(grad.norm())))
            return model
        command=['--experiment',experiment,'--data-dir',str(args.data_dir),
                 '--output-dir',str(args.output_dir/experiment),'--bert-model',str(args.bert_model),
                 '--device',args.device,'--epochs','2','--batch-size',str(args.batch_size),'--n-layers','6',
                 '--num-workers','0','--max-train-batches','1','--max-val-batches','1',
                 '--sampling-steps',str(args.steps),'--val-samples',str(args.samples)]
        started=time.monotonic()
        with patch.object(runner,'build_model',build):
            checkpoint_path=runner.train(runner.parser().parse_args(command))
        model=captured['model']
        checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
        if checkpoint['global_step']!=2:raise AssertionError('Unexpected smoke update count')
        record=dict(experiment=experiment,seconds=time.monotonic()-started,validation=checkpoint['validation'],
                    checkpoint=str(checkpoint_path),global_step=checkpoint['global_step'])
        if args.device=='cuda':
            record.update(gpu=torch.cuda.get_device_name(),peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(),
                          total_cuda_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
        if experiment=='B':
            unchanged=captured['bert_before']==checksum(model.text_encoder.bert.state_dict().items())
            no_grad=all(param.grad is None for param in model.text_encoder.bert.parameters())
            if not unchanged or not no_grad or not any(value>0 for value in gradients):
                raise AssertionError('Frozen encoder/projection gradient audit failed')
            record.update(bert_unchanged=unchanged,bert_has_no_gradients=no_grad,projection_gradient_norms=gradients)
        if experiment=='C':
            changed=captured['bert_before']!=checksum(model.text_encoder.bert.state_dict().items())
            groups=checkpoint['optimizer_state']['param_groups']
            if not changed or not any(value>0 for value in bert_gradients) or not any(value>0 for value in gradients):
                raise AssertionError('Fine-tuned BERT/projection gradient audit failed')
            if not any(bert_modes) or all(bert_modes) or len(groups)!=2 or groups[1]['initial_lr']!=1e-5:
                raise AssertionError('C encoder modes or separate optimizer group failed')
            bert_states=[checkpoint['optimizer_state']['state'].get(key,{}) for key in groups[1]['params']]
            if not any('exp_avg' in state and state['exp_avg'].abs().sum()>0 for state in bert_states):
                raise AssertionError('C BERT optimizer moments were not saved')
            record.update(bert_weights_changed=changed,bert_gradient_norms=bert_gradients,
                          projection_gradient_norms=gradients,bert_train_and_eval_modes='passed',
                          bert_optimizer_state='passed')
        # Reload model, EMA, optimizer, scheduler and RNG; a completed run adds no steps.
        model.cpu();captured.clear();del model,checkpoint
        gc.collect()
        if args.device=='cuda':torch.cuda.empty_cache()
        runner.train(runner.parser().parse_args(command+['--resume']))
        record['checkpoint_resume_load']='passed'
        results.append(record)
    if any(value!=initial_backbones[0] for value in initial_backbones):raise AssertionError('Backbone initialization differs')
    payload=dict(torch_version=torch.__version__,device=args.device,batch_size=args.batch_size,
                 samples=args.samples,steps=args.steps,backbone_initialization='identical',experiments=results)
    (args.output_dir/'smoke_results.json').write_text(json.dumps(payload,indent=2))
    print(json.dumps(payload,indent=2))


if __name__=='__main__':main()
