"""Short CUDA throughput check using the production A/B training path."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import training.train_pilot as runner


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--bert-model',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    results=[]
    original_forward=runner.forward_cfm
    original_update=runner.EMA.update
    original_evaluate=runner.evaluate
    for batch_size in [32,64]:
        for experiment in ['A','B']:
            times=[];start=[0.];evaluation=[]
            def forward(*a,**kw):
                torch.cuda.synchronize();start[0]=time.perf_counter()
                return original_forward(*a,**kw)
            def update(ema,model):
                original_update(ema,model)
                torch.cuda.synchronize();times.append(time.perf_counter()-start[0])
            def evaluate(*a,**kw):
                torch.cuda.synchronize();begin=time.perf_counter()
                value=original_evaluate(*a,**kw)
                torch.cuda.synchronize();evaluation.append(time.perf_counter()-begin)
                return value
            command=['--experiment',experiment,'--data-dir',str(args.data_dir),
                     '--bert-model',str(args.bert_model),'--output-dir',str(args.output_dir/f'{experiment}_batch{batch_size}'),
                     '--device','cuda','--epochs','1','--batch-size',str(batch_size),'--n-layers','6','--num-workers','2',
                     '--max-train-batches','15','--max-val-batches','1','--sampling-steps','20','--val-samples','20']
            with patch.object(runner,'forward_cfm',forward),patch.object(runner.EMA,'update',update),patch.object(runner,'evaluate',evaluate):
                runner.train(runner.parser().parse_args(command))
            steady=times[3:]
            if len(steady)<5:raise ValueError('Insufficient full-sized batches for benchmark')
            row=dict(experiment=experiment,batch_size=batch_size,warmup_steps=3,measured_steps=len(steady),
                     mean_step_seconds=statistics.mean(steady),samples_per_second=batch_size/statistics.mean(steady),
                     eval_K20_batch_seconds=evaluation[0],peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(),
                     gpu=torch.cuda.get_device_name())
            results.append(row)
            (args.output_dir/'benchmark.json').write_text(json.dumps(results,indent=2))
            print(json.dumps(row),flush=True)
            torch.cuda.empty_cache()


if __name__=='__main__':main()
