"""Exercise cached-score aggregation without network, inference or checkpoints."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scripts.posttrain_analyze import compare,counterfactuals


class CachePipelineTests(unittest.TestCase):
    def test_paired_cache_report_tables_and_counterfactual(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'audit').mkdir();cache=root/'cache';cache.mkdir()
            records=[dict(index=i,icao24=f'{i:06x}',sample_id=f'fixture_{i}',airport='FIXTURE',
                          flight_phase='climb',maneuver='low',commands=['climb'],context='climb and maintain four thousand') for i in range(2)]
            cf=dict(records[0],counterfactual_type='climb',original_number=4000,changed_number=5000)
            (root/'audit'/'plan.json').write_text(json.dumps(dict(main=records,counterfactual=[cf])))
            (root/'audit'/'sample_metadata.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
            for model in ['A','B','C']:
                for phase,conditions in [('main',['correct'] if model=='A' else ['correct','empty','shuffled']),('counterfactual',[] if model=='A' else ['correct','counterfactual'])]:
                    for condition in conditions:
                        folder=cache/f'{phase}_{model}_{condition}';folder.mkdir()
                        (folder/'configuration.json').write_text(json.dumps(dict(K=3,steps=20)))
                        for r in (records if phase=='main' else [records[0]]):
                            prediction=np.ones((3,43,6),dtype='f4');prediction[:,:,3]=10
                            np.savez_compressed(folder/f'{r["index"]:06d}.npz',predictions=prediction,
                                                truth=np.zeros((43,6)),observed=np.zeros((43,6)),
                                                times=np.arange(1,44)*4,sample_index=r['index'],text='fixture')
            summary,bootstrap,subgroups,horizons,cases=compare(root,cache,dict(K=3,bandwidth_metres=dict(horizontal=500,vertical=100)))
            self.assertEqual(len(summary),8)
            self.assertEqual(len(cases),5)
            self.assertTrue(bootstrap and subgroups and horizons)
            self.assertEqual(len(counterfactuals(root,cache)),2)
            self.assertTrue((root/'per_window_scores.csv').is_file())


if __name__=='__main__':unittest.main()
