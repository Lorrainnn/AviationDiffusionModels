"""Bounded A/B/C handoff regressions without network access or GPU jobs."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import shutil
import unittest
from unittest.mock import patch

import netCDF4 as nc
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, DataLoader

from Data.prepare_atc_adsb_pilot import prepare, sha256
from scripts.download_pairs import select_shards
from training.train_pilot import evaluate, load_data
import training.train_pilot as runner
from test_pilot import fixture_row, tiny_bert


class RemotePreparationTests(unittest.TestCase):
    def test_shard_selection(self):
        self.assertEqual(select_shards('0,2-4,2'), [0,2,3,4])
        self.assertEqual(len(select_shards('all')), 23)
        for bad in ['23','-1','2-0','ambiguous','']:
            with self.assertRaises(ValueError):select_shards(bad)

    def test_multiple_shards_global_split_statistics_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pairs=root/'pairs';pairs.mkdir()
            rows=[fixture_row(i) for i in range(24)]
            paths=[pairs/'a.parquet',pairs/'b.parquet']
            pq.write_table(pa.Table.from_pylist(rows[:15]),paths[0])
            pq.write_table(pa.Table.from_pylist(rows[10:]+[dict(rows[0],segment_id='duplicate')]),paths[1])
            manifest=dict(dataset_id='fixture',dataset_revision='fixed',files=[dict(file='pairs/'+p.name,sha256=sha256(p)) for p in paths])
            (root/'raw_manifest.json').write_text(json.dumps(manifest))
            with contextlib.redirect_stdout(io.StringIO()):
                metadata=prepare(None,root/'data',source_manifest=root/'raw_manifest.json')
                prepare(paths[::-1],root/'reordered')
            self.assertEqual(metadata['windows'],24)
            self.assertEqual(metadata['rejected']['duplicate_aircraft_cutoff'],6)
            self.assertEqual(metadata['dataset_revision'],'fixed')
            self.assertEqual(len(metadata['sources']),2)
            loaders,_,_,_=load_data(root/'data',2,0)
            ids=[set(loader.dataset.aircraft_ids[i] for i in loader.dataset.indices) for loader in loaders]
            for i in range(3):
                for j in range(i):self.assertFalse(ids[i]&ids[j])
            with nc.Dataset(root/'data'/'pilot.nc') as ds, nc.Dataset(root/'reordered'/'pilot.nc') as other:
                data=np.array(ds['trajectory'][:]);split=np.array(ds['split'][:])
                np.testing.assert_allclose(ds.feature_mean,data[split==0].astype('f8').mean((0,1)))
                np.testing.assert_allclose(ds.feature_std,data[split==0].astype('f8').std((0,1)).clip(1e-8))
                np.testing.assert_array_equal(data,other['trajectory'][:])
                np.testing.assert_array_equal(split,other['split'][:])
            manifest['files'][0]['sha256']='bad'
            (root/'raw_manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'checksum'):
                prepare(None,root/'bad',source_manifest=root/'raw_manifest.json')
            self.assertFalse((root/'bad').exists())

    def test_conflicting_transcripts_fail_without_partial_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);row=fixture_row(0)
            pq.write_table(pa.Table.from_pylist([row,dict(row,text='different')]),root/'a.parquet')
            with self.assertRaisesRegex(ValueError,'Conflicting transcript'):
                prepare(root,root/'out')
            self.assertFalse((root/'out').exists())

    def test_horizontal_vertical_metrics_denormalization_and_best_of_k(self):
        class Examples(Dataset):
            indices=[7,8,9]
            def __len__(self):return 3
            def __getitem__(self,i):
                return dict(obs=torch.zeros(43,6),fut=torch.zeros(43,6),t_rel=torch.zeros(86))
        predictions=torch.zeros(2,3,43,6)
        predictions[...,0]=1.5;predictions[...,1]=4/3
        predictions[0,:,21:,2]=1
        predictions[1,:,:21,2]=1
        position=[0]
        def sample(model,obs,trel,**kwargs):
            start=position[0];position[0]+=len(obs)
            return predictions[:,start:position[0]]
        with patch('training.train_pilot.euler_sample',sample):
            metrics,arrays=evaluate(torch.nn.Identity(),DataLoader(Examples(),batch_size=2),
                                   np.array([2,3,10,1,1,1]),torch.device('cpu'),K=2)
        for name in ['FDE1','minFDE','meanFDE','minADE','meanADE']:
            self.assertAlmostEqual(metrics[name],5,places=5)
        self.assertAlmostEqual(metrics['verticalADE'],5,places=5)
        self.assertAlmostEqual(metrics['verticalFDE'],5,places=5)
        self.assertAlmostEqual(metrics['verticalMinADE'],210/43,places=5)
        self.assertEqual(metrics['verticalMinFDE'],0)
        self.assertEqual(arrays['sample_index'].tolist(),[7,8,9])

    def test_abc_interrupted_resume_and_verified_asset_relocation(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source.parquet'
            pq.write_table(pa.Table.from_pylist([fixture_row(i) for i in range(24)]),source)
            with contextlib.redirect_stdout(io.StringIO()):prepare(source,root/'data')
            bert=tiny_bert(root/'bert')
            manifest=dict(model='fixture',revision='fixed',files={p.name:sha256(p) for p in bert.iterdir() if p.is_file()})
            (bert/'asset_manifest.json').write_text(json.dumps(manifest))
            shutil.copytree(bert,root/'moved_bert')
            extra=root/'moved_bert'/'added_tokens.json'
            extra.write_text('{}')
            with self.assertRaisesRegex(ValueError,'inventory'):
                runner.bert_assets(root/'moved_bert')
            extra.unlink()
            original=runner.evaluate
            for experiment in ['A','B','C']:
                def command(output,model_path=bert,resume=False):
                    args=['--experiment',experiment,'--data-dir',str(root/'data'),'--output-dir',str(output),
                          '--bert-model',str(model_path),'--epochs','2','--batch-size','2','--n-layers','1',
                          '--num-workers','0','--device','cpu','--max-train-batches','1','--max-val-batches','1',
                          '--sampling-steps','2','--val-samples','2']
                    return runner.parser().parse_args(args+(['--resume'] if resume else []))
                with contextlib.redirect_stdout(io.StringIO()):
                    reference=runner.train(command(root/(experiment+'reference')))
                calls=[0]
                def interrupt(*args,**kwargs):
                    calls[0]+=1
                    if calls[0]==2:raise RuntimeError('simulated interruption')
                    return original(*args,**kwargs)
                with self.assertRaisesRegex(RuntimeError,'simulated interruption'):
                    with patch.object(runner,'evaluate',interrupt),contextlib.redirect_stdout(io.StringIO()):
                        runner.train(command(root/(experiment+'resume')))
                with contextlib.redirect_stdout(io.StringIO()):
                    resumed=runner.train(command(root/(experiment+'resume'),root/'moved_bert' if experiment!='A' else bert,True))
                expected=torch.load(reference,map_location='cpu',weights_only=False)
                actual=torch.load(resumed,map_location='cpu',weights_only=False)
                for state in ['model_state','ema_state']:
                    for key,value in expected[state].items():
                        torch.testing.assert_close(value,actual[state][key],atol=0,rtol=0)
                self.assertEqual(expected['validation'],actual['validation'])
                self.assertEqual(expected['scheduler_state'],actual['scheduler_state'])


if __name__=='__main__':unittest.main()
