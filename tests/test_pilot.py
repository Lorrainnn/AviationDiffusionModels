"""Small offline tests for shared data, causal preprocessing and all three experiments."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys

import netCDF4 as nc
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import BertConfig,BertModel,BertTokenizerFast
from Data.prepare_atc_adsb_pilot import make_window,prepare
from DataLoaders.atc import Transcript,TranscriptIndex
from models.atc_dit import FrozenBertConditioner
from training.train_pilot import build_model,evaluate,load_data,parser,train


def tiny_bert(folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    words=['[PAD]','[UNK]','[CLS]','[SEP]','[MASK]','climb','descend','turn','left','right','maintain','three','thousand']
    (folder/'vocab.txt').write_text('\n'.join(words)+'\n')
    tokenizer=BertTokenizerFast(vocab_file=str(folder/'vocab.txt'),do_lower_case=True)
    tokenizer.save_pretrained(folder)
    BertModel(BertConfig(vocab_size=len(words),hidden_size=16,num_hidden_layers=1,num_attention_heads=2,
                         intermediate_size=32,hidden_dropout_prob=.1)).save_pretrained(folder)
    return folder


def fixture_row(i):
    ts=np.arange(0,484,4,dtype=float)
    points=[[float(t),33+.0001*t,-97+.0001*t,1000+t,1050+t,100.,90.,1.,0.] for t in ts]
    return dict(segment_id=f'row{i:03}',epoch_end=180.,text='climb three thousand',
                matched=dict(icao24=f'{i:06x}',callsign=f'TST{i}'),track=json.dumps(dict(fields=['t','lat','lon','baro_m','geo_m','vel_ms','hdg_true','vr_ms','gnd'],points=points)),airport='TEST',recording_id=f'recording{i}')


class PilotTests(unittest.TestCase):
    def test_causal_interpolation_and_fixed_targets(self):
        row=fixture_row(0);a,ts,origin=make_window(row)
        self.assertEqual(a.shape,(86,6));self.assertEqual(ts[42],188)
        self.assertTrue(np.all(np.diff(ts)==4));self.assertEqual(ts[-1],360)
        changed=json.loads(row['track'])
        for point in changed['points']:
            if point[0]>ts[42]:point[1]+=1;point[4]+=500
        row['track']=json.dumps(changed);b,_,_=make_window(row)
        np.testing.assert_array_equal(a[:43],b[:43]);self.assertFalse(np.array_equal(a[43:],b[43:]))
        np.testing.assert_allclose(a[42,:2],0,atol=1e-6)

    def test_missing_support_and_large_gap_rejected(self):
        row=fixture_row(0);tr=json.loads(row['track'])
        tr['points']=[p for p in tr['points'] if not 80<=p[0]<=100]
        row['track']=json.dumps(tr)
        with self.assertRaisesRegex(ValueError,'missing_or_gap'):make_window(row)

    def test_context_lookback_and_availability(self):
        index=TranscriptIndex([Transcript('abc','old',1,6),Transcript('abc','climb',180,185),Transcript('abc','future',190,195)],lookback_seconds=168)
        self.assertEqual(index.context('abc',188),'climb')
        self.assertEqual(index.context('abc',185),'')

    def test_finetuned_bert_receives_gradient(self):
        with tempfile.TemporaryDirectory() as folder:
            path=tiny_bert(folder);model=FrozenBertConditioner(str(path),fine_tune=True).train()
            self.assertTrue(model.bert.training)
            model(['climb']).square().mean().backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.bert.parameters()))

    def test_bundle_and_abc_checkpoint_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source.parquet';rows=[fixture_row(i) for i in range(24)]
            rows.append(dict(rows[0],segment_id='duplicate'))
            pq.write_table(pa.Table.from_pylist(rows),source)
            with contextlib.redirect_stdout(io.StringIO()):meta=prepare(source,root/'data')
            self.assertEqual(meta['windows'],24);self.assertEqual(meta['rejected']['duplicate_aircraft_cutoff'],1)
            loaders,_,std,_=load_data(root/'data',2,0)
            with nc.Dataset(root/'data'/'pilot.nc') as ds:
                data=np.array(ds['trajectory'][:]);split=np.array(ds['split'][:])
                np.testing.assert_allclose(ds.feature_mean,data[split==0].astype('f8').mean((0,1)))
                for a in range(3):
                    for b in range(a):self.assertFalse(set(ds['icao24'][:][split==a]) & set(ds['icao24'][:][split==b]))
            bert=tiny_bert(root/'bert');base_states=[]
            for experiment in ['A','B','C']:
                args=parser().parse_args(['--experiment',experiment,'--data-dir',str(root/'data'),'--output-dir',str(root/experiment),
                    '--bert-model',str(bert),'--epochs','1','--batch-size','2','--n-layers','1','--num-workers','0','--device','cpu',
                    '--max-train-batches','1','--max-val-batches','1','--sampling-steps','2','--val-samples','2'])
                torch.manual_seed(42);initial=build_model(dict(vars(args)))
                base_states.append(initial.input_proj.weight.detach().clone())
                with contextlib.redirect_stdout(io.StringIO()):checkpoint_path=train(args)
                checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
                self.assertEqual(checkpoint['global_step'],1);self.assertTrue((root/experiment/'best.pt').is_file())
                restored=build_model(checkpoint['config']);restored.load_state_dict(checkpoint['ema_state'])
                transcript_index=TranscriptIndex.from_jsonl(root/'data'/'transcripts.jsonl',lookback_seconds=168) if experiment!='A' else None
                metrics,_=evaluate(restored,loaders[2],std,torch.device('cpu'),transcript_index,K=2,steps=2,max_batches=1)
                self.assertTrue(np.isfinite(metrics['minFDE']))
                cli_output=root/experiment/'test.json'
                subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'training/eval_pilot.py'),
                    '--data-dir',str(root/'data'),'--checkpoint',str(checkpoint_path),'--output',str(cli_output),
                    '--device','cpu','--batch-size','2','--num-workers','0','--samples','2','--steps','2','--max-batches','1'],
                    check=True,capture_output=True,text=True)
                self.assertEqual(json.loads(cli_output.read_text())['experiment'],experiment)
                with contextlib.redirect_stdout(io.StringIO()):train(parser().parse_args([
                    '--experiment',experiment,'--data-dir',str(root/'data'),'--output-dir',str(root/experiment),'--bert-model',str(bert),
                    '--epochs','1','--batch-size','2','--n-layers','1','--num-workers','0','--device','cpu','--max-train-batches','1',
                    '--max-val-batches','1','--sampling-steps','2','--val-samples','2','--resume']))
            for state in base_states[1:]:torch.testing.assert_close(state,base_states[0],atol=0,rtol=0)


if __name__=='__main__':unittest.main()
