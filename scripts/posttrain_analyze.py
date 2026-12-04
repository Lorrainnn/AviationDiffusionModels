"""Render English post-training curves, paired scores, bootstrap tables and figures."""
import argparse
from collections import defaultdict,Counter
import csv
import html
import json
from pathlib import Path
import sys
import textwrap
import re
import hashlib
import os
import importlib.metadata
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluation.posttrain_metrics import scores,kde_nll,constant_velocity,clustered_difference

COLORS=dict(A='#356a9b',B='#cd8528',C='#198476',CV='#777777')


def hash_file(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def provenance(root,cache):
    """Verify immutable artifacts when their original paths are available."""
    result=dict(python=sys.version,packages={},checkpoint_integrity='not rechecked: original paths not supplied',
                dataset_integrity='not rechecked: original paths not supplied')
    for name in ['torch','numpy','scipy','matplotlib','transformers','netCDF4','pyarrow','huggingface-hub']:
        try:result['packages'][name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:result['packages'][name]='not installed in this analysis environment'
    runs=os.environ.get('TRAINING_RUNS')
    if runs:
        result['checkpoints']={}
        for model in ['A','B','C']:
            config=json.loads((cache/f'main_{model}_correct'/'configuration.json').read_text())
            actual=hash_file(Path(runs)/f'{model}_seed42'/'best.pt')
            if actual!=config['checkpoint_sha256']:raise ValueError('Checkpoint changed since sampling')
            result['checkpoints'][model]=dict(epoch=config['checkpoint_epoch'],sha256=actual)
        result['checkpoint_integrity']='passed: best.pt hashes match pre-sampling cache provenance'
    data=os.environ.get('PILOT_DATA')
    if data:
        meta=json.loads((Path(data)/'metadata.json').read_text())
        cached=json.loads((cache/'main_A_correct'/'configuration.json').read_text())
        if meta['files']!=cached['dataset_files']:raise ValueError('Dataset metadata differs from sampling provenance')
        for name,expected in meta['files'].items():
            if hash_file(Path(data)/name)!=expected:raise ValueError('Dataset changed after training')
        result['dataset_integrity']='passed: shared bundle matches stored checksums'
    repo=Path(__file__).resolve().parents[1]
    files=['models/dit.py','models/cfm.py','models/atc_dit.py','DataLoaders/atc.py','DataLoaders/ADSBdataset.py',
           'training/train_pilot.py','evaluation/posttrain_metrics.py','scripts/posttrain_sample.py',
           'scripts/posttrain_analyze.py','scripts/posttrain_audit.py','scripts/posttrain_dispatch.py']
    result['analysis_delivery_source_sha256']={name:hash_file(repo/name) for name in files}
    result['note']='Current delivered source hashes; early cache schema versions may lack later instrumentation fields. No missing fields were reconstructed.'
    (root/'reproducibility.json').write_text(json.dumps(result,indent=2));return result


def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def table(rows,columns=None):
    if not rows:return '<p>No eligible samples.</p>'
    columns=columns or list(rows[0])
    def fmt(v):return f'{v:.4g}' if isinstance(v,float) else str(v)
    return '<table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in columns)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(fmt(r.get(k,'')))+'</td>' for k in columns)+'</tr>' for r in rows)+'</table>'


def audit_figures(root):
    audit=json.loads((root/'audit'/'audit.json').read_text())
    meta=[json.loads(line) for line in (root/'audit'/'sample_metadata.jsonl').read_text().splitlines()]
    by_index={r['index']:r for r in meta}
    plan=json.loads((root/'audit'/'plan.json').read_text())
    if plan.get('main') and all('donor_index' in r for r in plan['main']):
        chosen=plan['main'];donors=Counter(r['donor_index'] for r in chosen)
        differences=[abs(len(r['context'].split())-len(r['shuffled_text'].split())) for r in chosen]
        shuffle=dict(method='Same-airport nearest-word-length wrong-text donor from a different aircraft; observed-phase preference; donor selection with replacement, not an exact marginal-preserving permutation',
                     windows=len(chosen),unique_donor_windows=len(donors),maximum_donor_reuse=max(donors.values()),
                     same_airport=sum(r['airport']==by_index[r['donor_index']]['airport'] for r in chosen),
                     same_aircraft=sum(r['icao24']==by_index[r['donor_index']]['icao24'] for r in chosen),
                     same_observed_phase=sum(r.get('observed_phase')==by_index[r['donor_index']].get('observed_phase') for r in chosen),
                     identical_text=sum(r['context']==r['shuffled_text'] for r in chosen),
                     absolute_word_count_difference_median=float(np.median(differences)),
                     absolute_word_count_difference_p95=float(np.quantile(differences,.95)))
        (root/'shuffle_audit.json').write_text(json.dumps(shuffle,indent=2))
    texts=defaultdict(list)
    for r in meta:texts[re.sub(r'\W+',' ',r['text'].lower()).strip()].append(r)
    shared=[]
    for text,rows in texts.items():
        counts=Counter(r['split'] for r in rows)
        if len(counts)>1:shared.append(dict(text=text,train=counts['train'],val=counts['val'],test=counts['test'],aircraft=len({r['icao24'] for r in rows})))
    shared.sort(key=lambda r:r['train']+r['val']+r['test'],reverse=True)
    write_csv(root/'shared_transcripts.csv',shared)
    similar=json.loads((root/'audit'/'similar_windows.json').read_text())
    for row in similar:
        l=by_index[row['index']];r=by_index[row['nearest_train_index']]
        row.update(holdout_icao24=l['icao24'],train_icao24=r['icao24'],holdout_date=l['date'],train_date=r['date'],
                   holdout_airport=l['airport'],train_airport=r['airport'],cutoff_separation_seconds=abs(float(l['cutoff'])-float(r['cutoff'])))
    write_csv(root/'similarity_screen_details.csv',similar)
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for ax,field in zip(axes,['airport','date']):
        levels=sorted({k for s in audit[field+'_distribution'].values() for k in s})
        for j,split in enumerate(['train','val','test']):
            counts=audit[field+'_distribution'][split];denom=sum(counts.values())
            ax.bar(np.arange(len(levels))+(j-1)*.25,[counts.get(k,0)/denom for k in levels],width=.25,label=split)
        ax.set_xticks(np.arange(len(levels)),levels,rotation=70,fontsize=8);ax.set_ylabel('Fraction of split windows');ax.set_title(field+' distributions');ax.legend()
    fig.tight_layout();fig.savefig(root/'split_distributions.png',dpi=140);plt.close(fig)


def curves(root):
    rows=[];summaries=[];logs={}
    for model in ['A','B','C']:
        records=[json.loads(line) for line in (root/'source'/model/'metrics.jsonl').read_text().splitlines()]
        logs[model]=records
        best=min(records,key=lambda r:r['validation']['minFDE'])
        first,last=records[0],records[-1]
        summaries.append(dict(experiment=model,epochs=len(records),best_minFDE_epoch=best['epoch'],
                              logged_validation_windows=last['validation'].get('samples','not logged'),
                              logged_validation_K=last['validation'].get('K','not logged'),
                              logged_validation_Euler_steps=last['validation'].get('steps','not logged'),
                              last_train_CFM_loss=last['train_loss'],first_val_meanADE=first['validation']['meanADE'],
                              last_val_meanADE=last['validation']['meanADE'],last_val_minFDE=last['validation']['minFDE'],
                              final10_train_loss_std=float(np.std([r['train_loss'] for r in records[-10:]])),
                              final10_val_meanADE_change=float(last['validation']['meanADE']-records[-10]['validation']['meanADE'])))
        for r in records:rows.append(dict(experiment=model,epoch=r['epoch'],global_step=r['global_step'],train_loss=r['train_loss'],**r['validation']))
    write_csv(root/'learning_curves.csv',rows);write_csv(root/'learning_summary.csv',summaries)
    fig,axes=plt.subplots(2,4,figsize=(17,8))
    keys=['train_loss','meanADE','meanFDE','minADE','minFDE','verticalADE','verticalFDE','verticalMinFDE']
    for ax,key in zip(axes.ravel(),keys):
        for model,records in logs.items():
            values=[r['train_loss'] if key=='train_loss' else r['validation'][key] for r in records]
            ax.plot([r['epoch'] for r in records],values,label=model,color=COLORS[model])
            best=min(records,key=lambda r:r['validation']['minFDE'])
            ax.axvline(best['epoch'],color=COLORS[model],alpha=.25,ls=':')
        ax.set_title('Training CFM loss' if key=='train_loss' else 'Validation '+key)
        ax.set_xlabel('Epoch');ax.set_ylabel('CFM loss' if key=='train_loss' else 'Metres');ax.legend()
    fig.tight_layout();fig.savefig(root/'learning_curves.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for model,records in logs.items():ax.plot([r['global_step'] for r in records],[r['train_loss'] for r in records],label=model,color=COLORS[model])
    ax.set_xlabel('Optimizer step');ax.set_ylabel('Training CFM loss');ax.legend();fig.tight_layout();fig.savefig(root/'training_steps.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for model,records in logs.items():ax.plot([r['epoch'] for r in records],[r['validation']['verticalMinADE'] for r in records],label=model,color=COLORS[model])
    ax.set_xlabel('Epoch');ax.set_ylabel('Validation vertical minADE (m)');ax.legend();fig.tight_layout();fig.savefig(root/'vertical_minADE_curve.png',dpi=150);plt.close(fig)
    return summaries


def tune(root,cache):
    rows=[];configs=[]
    for model in ['A','B','C']:
        folder=cache/f'pilot_{model}_correct';configs.append(json.loads((folder/'configuration.json').read_text()))
        expected={r['index'] for r in json.loads((root/'audit'/'plan.json').read_text())['pilot']}
        actual={int(file.stem) for file in folder.glob('*.npz')}
        if actual!=expected:raise ValueError(f'Incomplete pilot cache: {model} {len(actual)}/{len(expected)}')
        for file in sorted(folder.glob('*.npz')):
            with np.load(file) as data:
                pred=data['predictions'];truth=data['truth']
                for k in [20,100,200]:
                    for dimension,grid in [('horizontal',[50.,100.,250.,500.,1000.,2000.,4000.]),('vertical',[10.,25.,50.,100.,200.,400.,800.])]:
                        for bandwidth in grid:
                            dims=slice(0,2) if dimension=='horizontal' else slice(2,3)
                            rows.append(dict(model=model,index=int(data['sample_index']),K=k,dimension=dimension,bandwidth=bandwidth,
                                             NLL=float(kde_nll(pred[:k,...,dims],truth[...,dims],bandwidth))))
    write_csv(root/'bandwidth_search.csv',rows)
    selected={}
    for dimension in ['horizontal','vertical']:
        values={b:np.mean([r['NLL'] for r in rows if r['dimension']==dimension and r['K']==200 and r['bandwidth']==b]) for b in sorted({r['bandwidth'] for r in rows if r['dimension']==dimension})}
        selected[dimension]=min(values,key=values.get)
    summary=[]
    for model in ['A','B','C']:
        folder=cache/f'pilot_{model}_correct'
        for file in sorted(folder.glob('*.npz')):
            with np.load(file) as data:
                for k in [20,100,200]:
                    summary.append(dict(model=model,K=k,index=int(data['sample_index']),**scores(data['predictions'][:k,:,:3],data['truth'][:,:3],selected['horizontal'],selected['vertical'])))
    write_csv(root/'K_stability_per_window.csv',summary)
    aggregate=[]
    for model in ['A','B','C']:
        for k in [20,100,200]:
            group=[r for r in summary if r['model']==model and r['K']==k]
            aggregate.append(dict(model=model,K=k,n=len(group),**{key:float(np.mean([r[key] for r in group])) for key in group[0] if key not in ['model','K','index']}))
    write_csv(root/'K_stability.csv',aggregate)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,key in zip(axes,['horizontalKDE_NLL','verticalKDE_NLL','horizontalEnergy']):
        for model in ['A','B','C']:
            group=[r for r in aggregate if r['model']==model]
            ax.plot([r['K'] for r in group],[r[key] for r in group],marker='o',label=model,color=COLORS[model])
        ax.set_title(key);ax.set_xlabel('Nested K');ax.legend()
    fig.tight_layout();fig.savefig(root/'K_stability.png',dpi=140);plt.close(fig)
    # Compare accuracy of empirical-distribution scores; best-of-K is inherently K-dependent.
    changes=[]
    for model in ['A','B','C']:
        lower=next(r for r in aggregate if r['model']==model and r['K']==100)
        higher=next(r for r in aggregate if r['model']==model and r['K']==200)
        changes.append(dict(model=model,**{key:abs(lower[key]-higher[key])/max(abs(higher[key]),1e-8) for key in ['meanADE','horizontalEnergy','verticalEnergy','horizontalKDE_NLL','verticalKDE_NLL']},
                            horizontalCoverage90_absolute=abs(lower['horizontalCoverage90']-higher['horizontalCoverage90']),
                            verticalCoverage90_absolute=abs(lower['verticalCoverage90']-higher['verticalCoverage90'])))
    # Fix a single K for all models/conditions. Upgrade if any key score shifts >5%.
    chosen=100 if all(all(r[k]<=(.03 if k.endswith('_absolute') else .05) for k in r if k!='model') for r in changes) else 200
    protocol=dict(K=chosen,Euler_steps=20,seed=20261202,chunk=20,bandwidth_metres=selected,
                  inference_devices=[c['gpu'] for c in configs],
                  selected_from='64 validation tuning windows, aircraft disjoint from main subset; minimize pooled equal-model K200 marginal NLL over fixed grid',
                  K_decision='K100 if all model meanADE, XY/Z energy and marginal NLL changes versus K200 <=5%, and XY/Z coverage90 changes <=3 percentage points; otherwise K200',
                  K100_vs200_relative_changes=changes,kde='Isotropic Gaussian per time, XY D=2 and Z D=1; logsumexp; mean NLL over times then windows; density units m^-D; NOT joint or exact likelihood',
                  energy='Whole trajectory RMS distance in metres; empirical-distribution V statistic including self pairs; XY and Z separately',
                  calibration='Central radial empirical forecast regions around ensemble mean; horizontal disks and vertical intervals at 50/80/90/95%; marginal coverage averaged over time; not simultaneous-path coverage',
                  diversity='Mean pairwise Euclidean distance over samples then times, XY/Z in metres',
                  CV='Point forecast using cutoff vx,vy,vz; deterministic K1; zero spread; no comparable calibrated density claim',
                  caveat='K stability measured for one nested initial-noise seed only, not repeated-Monte-Carlo uncertainty')
    (root/'protocol.json').write_text(json.dumps(protocol,indent=2))
    return protocol,aggregate


def compare(root,cache,protocol):
    metadata={r['index']:r for r in (json.loads(line) for line in (root/'audit'/'sample_metadata.jsonl').read_text().splitlines())}
    plan=json.loads((root/'audit'/'plan.json').read_text());expected={r['index'] for r in plan['main']}
    h=protocol['bandwidth_metres'];k=protocol['K'];rows=[];horizon=[];files={};paired_inputs={};fingerprint_count=0;reference_config=None;sensitivity=[];correct_tokens={};token_changes=Counter()
    for model in ['A','B','C']:
        for condition in (['correct'] if model=='A' else ['correct','shuffled','empty']):
            folder=cache/f'main_{model}_{condition}'
            actual={int(p.stem) for p in folder.glob('*.npz')}
            if actual!=expected:raise ValueError(f'Incomplete cache: {folder}; {len(actual)}/{len(expected)}')
            config=json.loads((folder/'configuration.json').read_text())
            if config['K']!=k or config['steps']!=20:raise ValueError('Cache/protocol mismatch')
            comparison_config={key:config[key] for key in ['dataset_files','plan_sha256','seed','K','steps','chunk','gpu','torch'] if key in config}
            if reference_config is None:reference_config=comparison_config
            elif reference_config!=comparison_config:raise ValueError('Paired cache configurations differ')
            for file in sorted(folder.glob('*.npz')):
                with np.load(file) as data:
                    i=int(data['sample_index']);m=metadata[i];pred=data['predictions'][:k,:,:3];truth=data['truth'][:,:3]
                    if len(pred)!=k or int(file.stem)!=i:raise ValueError('Cached shape or identity mismatch')
                    fingerprint=str(data['initial_noise_sha256']) if 'initial_noise_sha256' in data else None
                    fingerprint_count+=int(fingerprint is not None)
                    if i in paired_inputs:
                        old_noise,old_truth,old_observed=paired_inputs[i]
                        if ((fingerprint is not None and old_noise is not None and fingerprint!=old_noise) or
                                not np.array_equal(data['truth'],old_truth) or not np.array_equal(data['observed'],old_observed)):
                            raise ValueError('Unpaired initial noise or trajectory inputs')
                        if old_noise is None and fingerprint is not None:paired_inputs[i]=(fingerprint,old_truth,old_observed)
                    else:paired_inputs[i]=(fingerprint,data['truth'].copy(),data['observed'].copy())
                    if model!='A' and 'token_ids' in data:
                        tokens=data['token_ids']
                        if condition=='correct':correct_tokens[(model,i)]=tokens.copy()
                        elif (model,i) in correct_tokens:
                            token_changes[f'{model}_{condition}_checked']+=1
                            token_changes[f'{model}_{condition}_changed']+=int(not np.array_equal(correct_tokens[(model,i)],tokens))
                    row=dict(model=model,condition=condition,index=i,icao24=m['icao24'],sample_id=m['sample_id'],
                             airport=m['airport'],flight_phase=m['flight_phase'],maneuver=m['maneuver'],commands='|'.join(m['commands']),
                             turning='turning' if abs(m.get('heading_change',0))>30 else 'straight',
                             **scores(pred,truth,h['horizontal'],h['vertical']))
                    rows.append(row);files[(model,condition,i)]=file
                    for t in [15,30,43]:
                        e=np.linalg.norm(pred[:,:t,:2]-truth[None,:t,:2],axis=-1);v=abs(pred[:,:t,2]-truth[None,:t,2])
                        horizon.append(dict(model=model,condition=condition,index=i,seconds=t*4,meanADE=float(e.mean()),meanFDE=float(e[:,-1].mean()),minADE=float(e.mean(1).min()),minFDE=float(e[:,-1].min()),verticalADE=float(v.mean()),verticalFDE=float(v[:,-1].mean()),verticalMinADE=float(v.mean(1).min()),verticalMinFDE=float(v[:,-1].min())))
                    if condition=='correct':
                        for factor in [.5,1.,2.]:
                            sensitivity.append(dict(model=model,index=i,bandwidth_factor=factor,
                                                    horizontalKDE_NLL=float(kde_nll(pred[...,:2],truth[:,:2],h['horizontal']*factor)),
                                                    verticalKDE_NLL=float(kde_nll(pred[...,2:],truth[:,2:],h['vertical']*factor))))
                    if model=='A':
                        cv=constant_velocity(data['observed'],data['times'])
                        rows.append(dict(row,model='CV',**scores(cv[None],truth,h['horizontal'],h['vertical'])))
                        for t in [15,30,43]:
                            e=np.linalg.norm(cv[:t,:2]-truth[:t,:2],axis=-1);v=abs(cv[:t,2]-truth[:t,2])
                            horizon.append(dict(model='CV',condition='correct',index=i,seconds=t*4,meanADE=float(e.mean()),meanFDE=float(e[-1]),minADE=float(e.mean()),minFDE=float(e[-1]),verticalADE=float(v.mean()),verticalFDE=float(v[-1]),verticalMinADE=float(v.mean()),verticalMinFDE=float(v[-1])))
    write_csv(root/'per_window_scores.csv',rows);write_csv(root/'per_window_horizons.csv',horizon)
    shuffle_path=root/'shuffle_audit.json'
    shuffle_info=json.loads(shuffle_path.read_text()) if shuffle_path.exists() else {}
    shuffle_info['actual_encoded_token_changes']=dict(token_changes)
    shuffle_path.write_text(json.dumps(shuffle_info,indent=2))
    (root/'pairing_audit.json').write_text(json.dumps(dict(windows=len(paired_inputs),forecast_cache_files=7*len(expected),
        initial_noise_fingerprints_recorded=fingerprint_count,inputs_and_targets='exactly equal across paired models/conditions',
        configuration=reference_config,noise_control='Deterministic per-window/chunk RNG reset, analytical paired sampler test; fingerprints verified wherever recorded, not reconstructed for older files'),indent=2))
    grouped_sensitivity=defaultdict(list)
    for r in sensitivity:grouped_sensitivity[(r['model'],r['bandwidth_factor'])].append(r)
    write_csv(root/'kde_bandwidth_sensitivity.csv',[dict(model=m,bandwidth_factor=f,n=len(g),horizontalKDE_NLL=float(np.mean([r['horizontalKDE_NLL'] for r in g])),verticalKDE_NLL=float(np.mean([r['verticalKDE_NLL'] for r in g]))) for (m,f),g in grouped_sensitivity.items()])
    numeric=list(scores(np.zeros((2,2,3)),np.zeros((2,3))))
    summary=[]
    for model in ['A','B','C','CV']:
        for condition in sorted({r['condition'] for r in rows if r['model']==model}):
            group=[r for r in rows if r['model']==model and r['condition']==condition]
            summary.append(dict(model=model,condition=condition,n=len(group),aircraft=len({r['icao24'] for r in group}),**{key:float(np.mean([r[key] for r in group])) for key in numeric}))
    write_csv(root/'summary.csv',summary)
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    bootstrap=[]
    comparisons=[('B','correct','A','correct'),('C','correct','A','correct'),('C','correct','B','correct'),('A','correct','CV','correct')]
    comparisons += [(m,c,m,'correct') for m in ['B','C'] for c in ['shuffled','empty']]
    for left,lc,right,rc in comparisons:
        l={r['index']:r for r in rows if r['model']==left and r['condition']==lc}
        rr={r['index']:r for r in rows if r['model']==right and r['condition']==rc}
        ordered=sorted(expected)
        for key in numeric:
            bootstrap.append(dict(comparison=f'{left}/{lc} minus {right}/{rc}',metric=key,**clustered_difference([l[i][key] for i in ordered],[rr[i][key] for i in ordered],[l[i]['icao24'] for i in ordered])))
    write_csv(root/'clustered_bootstrap.csv',bootstrap)
    subgroups=[]
    for field in ['airport','flight_phase','maneuver','turning','command']:
        levels=sorted({level for r in rows for level in (r['commands'].split('|') if field=='command' else [r[field]]) if level})
        for level in levels:
            for model in ['A','B','C','CV']:
                for condition in sorted({r['condition'] for r in rows if r['model']==model}):
                    g=[r for r in rows if r['condition']==condition and r['model']==model and (level in r['commands'].split('|') if field=='command' else r[field]==level)]
                    if g:subgroups.append(dict(group=field,level=level,model=model,condition=condition,n=len(g),aircraft=len({r['icao24'] for r in g}),**{key:float(np.mean([r[key] for r in g])) for key in numeric}))
    write_csv(root/'subgroups.csv',subgroups)
    grouped=defaultdict(list)
    for r in horizon:
        if r['condition']=='correct':grouped[(r['model'],r['seconds'])].append(r)
    hs=[dict(model=m,seconds=t,n=len(g),**{key:float(np.mean([r[key] for r in g])) for key in ['meanADE','meanFDE','minADE','minFDE','verticalADE','verticalFDE','verticalMinADE','verticalMinFDE']}) for (m,t),g in grouped.items()]
    write_csv(root/'horizons.csv',hs)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,key in zip(axes,['meanADE','minADE','verticalADE']):
        for model in ['A','B','C','CV']:
            group=sorted([r for r in hs if r['model']==model],key=lambda r:r['seconds'])
            ax.plot([r['seconds'] for r in group],[r[key] for r in group],marker='o',label=model,color=COLORS[model])
        ax.set_title(key+' (m)');ax.set_xlabel('Forecast horizon (s)');ax.legend()
    fig.tight_layout();fig.savefig(root/'horizons.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,key in zip(axes,['meanADE','verticalADE','horizontalEnergy']):
        for model in ['A','B','C']:
            g=[r for r in summary if r['model']==model]
            ax.plot([r['condition'] for r in g],[r[key] for r in g],marker='o',label=model,color=COLORS[model])
        ax.set_title(key+' (m)');ax.legend()
    fig.tight_layout();fig.savefig(root/'conditioning_ablation.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,prefix in zip(axes,['horizontal','vertical']):
        for model in ['A','B','C']:
            row=next(r for r in summary if r['model']==model and r['condition']=='correct')
            ax.plot([.5,.8,.9,.95],[row[f'{prefix}Coverage{n}'] for n in [50,80,90,95]],marker='o',label=model,color=COLORS[model])
        ax.plot([0,1],[0,1],'k:',label='Nominal');ax.set_title(prefix+' marginal coverage');ax.set_xlabel('Nominal');ax.set_ylabel('Observed');ax.legend()
    fig.tight_layout();fig.savefig(root/'calibration.png',dpi=150);plt.close(fig)
    # Choose by a fixed paired error rule, then add deterministic random examples.
    arows={r['index']:r for r in rows if r['model']=='A'};crows={r['index']:r for r in rows if r['model']=='C' and r['condition']=='correct'}
    ordered=sorted(expected,key=lambda i:crows[i]['meanADE']-arows[i]['meanADE'])
    chosen=[('improvement',ordered[0]),('failure_absolute',max(expected,key=lambda i:crows[i]['meanADE']))]
    if crows[ordered[-1]]['meanADE']>arows[ordered[-1]]['meanADE']:
        chosen.append(('failure_relative',ordered[-1]))
    rng=np.random.default_rng(42)
    chosen += [('random',int(i)) for i in rng.choice(sorted(expected),min(3,len(expected)),replace=False)]
    # Add one maneuver example per available category, irrespective of model benefit.
    for category in ['climb','descend','heading','speed']:
        candidates=[i for i in expected if any(category in c for c in metadata[i]['commands'])]
        if candidates:chosen.append((category,sorted(candidates)[len(candidates)//2]))
    selected=[]
    for label,i in chosen:
        fig,axes=plt.subplots(2,3,figsize=(15,9))
        xy_limits=[];alt_limits=[];drawn={}
        for j,model in enumerate(['A','B','C']):
            with np.load(files[(model,'correct',i)]) as data:
                pred=data['predictions'][:min(k,30),:,:3];truth=data['truth'];obs=data['observed'];t=data['times']
                drawn[model]=pred.copy()
                xy_limits.extend([pred[...,:2].reshape(-1,2),truth[:,:2],obs[:,:2]])
                alt_limits.extend([pred[...,2].ravel(),truth[:,2],obs[:,2]])
                for sample in pred:
                    axes[0,j].plot(sample[:,0],sample[:,1],color=COLORS[model],alpha=.12,lw=.6)
                    axes[1,j].plot(t,sample[:,2],color=COLORS[model],alpha=.12,lw=.6)
                axes[0,j].plot(obs[:,0],obs[:,1],'k--',label='Observed');axes[0,j].plot(truth[:,0],truth[:,1],'r',label='Ground truth')
                axes[0,j].set_aspect('equal',adjustable='box');axes[0,j].set_xlabel('East (m)');axes[0,j].set_ylabel('North (m)');axes[0,j].set_title(model);axes[0,j].legend(fontsize=8)
                axes[1,j].plot(np.arange(-42,1)*4,obs[:,2],'k--');axes[1,j].plot(t,truth[:,2],'r');axes[1,j].axvline(0,color='grey',ls=':');axes[1,j].set_xlabel('Seconds from cutoff');axes[1,j].set_ylabel('Geometric altitude (m)')
                trigger=metadata[i]
                if 'epoch_start' in trigger:
                    cutoff=float(trigger['cutoff'])
                    axes[1,j].axvspan(float(trigger['epoch_start'])-cutoff,float(trigger['epoch_end'])-cutoff,color='#cd8528',alpha=.22,label='ATC utterance')
                    axes[1,j].axvline(float(trigger['epoch_end'])+5-cutoff,color='#cd8528',ls=':',label='Text available (+5s)')
                    axes[1,j].legend(fontsize=7)
        all_xy=np.concatenate(xy_limits);all_z=np.concatenate(alt_limits)
        lower=all_xy.min(0);upper=all_xy.max(0);centre=(lower+upper)/2;radius=max(float(np.max(upper-lower))*.525,1)
        zpad=max(float(np.ptp(all_z))*.05,1)
        for ax in axes[0]:ax.set_xlim(centre[0]-radius,centre[0]+radius);ax.set_ylim(centre[1]-radius,centre[1]+radius)
        for ax in axes[1]:ax.set_ylim(all_z.min()-zpad,all_z.max()+zpad)
        text=metadata[i]['context'];fig.suptitle(label+' | '+metadata[i]['sample_id']+'\n'+textwrap.fill(text[-900:],150),fontsize=9)
        fig.tight_layout();name=f'case_{label}_{i}.png';fig.savefig(root/name,dpi=130)
        # Preserve the full-range figure; an explicitly marked zoom exposes the GT.
        reference=np.concatenate([obs[:,:3],truth[:,:3]])
        low=reference.min(0);high=reference.max(0);centre=(low[:2]+high[:2])/2
        radius=max(float(np.max(high[:2]-low[:2]))*.6,100)
        zpad=max(float(high[2]-low[2])*.2,100)
        for j,model in enumerate(['A','B','C']):
            axes[0,j].set_xlim(centre[0]-radius,centre[0]+radius);axes[0,j].set_ylim(centre[1]-radius,centre[1]+radius)
            axes[1,j].set_ylim(low[2]-zpad,high[2]+zpad)
            outside=np.any((drawn[model][...,2]<low[2]-zpad)|(drawn[model][...,2]>high[2]+zpad),axis=1)
            outside_xy=np.any(np.max(abs(drawn[model][...,:2]-centre),axis=-1)>radius,axis=1)
            axes[1,j].text(.02,.04,f'Zoom: {outside.sum()}/{len(outside)} paths leave altitude view; {outside_xy.sum()} leave XY view',transform=axes[1,j].transAxes,fontsize=7,bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
        fig.suptitle(label+' | zoom (full-range view retained) | '+metadata[i]['sample_id']+'\n'+textwrap.fill(text[-900:],150),fontsize=9)
        fig.tight_layout();fig.savefig(root/(Path(name).stem+'_zoom.png'),dpi=130);plt.close(fig)
        selected.append(dict(case=label,index=i,sample_id=metadata[i]['sample_id'],C_minus_A_meanADE=crows[i]['meanADE']-arows[i]['meanADE'],figure=name))
    write_csv(root/'qualitative_cases.csv',selected)
    return summary,bootstrap,subgroups,hs,selected


def counterfactuals(root,cache):
    controlled=root/'audit'/'counterfactual_plan.json'
    plan=json.loads((controlled if controlled.exists() else root/'audit'/'plan.json').read_text());rows=[]
    if controlled.exists():cache=root/'cache_controlled'
    for model in ['B','C']:
        for r in plan['counterfactual']:
            i=r['index']
            with np.load(cache/f'counterfactual_{model}_correct'/f'{i:06d}.npz') as correct,np.load(cache/f'counterfactual_{model}_counterfactual'/f'{i:06d}.npz') as changed:
                p=correct['predictions'].mean(0);q=changed['predictions'].mean(0)
                if 'initial_noise_sha256' in correct and str(correct['initial_noise_sha256'])!=str(changed['initial_noise_sha256']):raise ValueError('Counterfactual noise mismatch')
                heading=lambda a:np.rad2deg(np.arctan2(a[-1,3],a[-1,4]))%360
                shift=(heading(q)-heading(p)+180)%360-180
                path_v=lambda a:(a[-1,:2]-a[-6,:2])/20
                path_heading=lambda a:np.rad2deg(np.arctan2(path_v(a)[0],path_v(a)[1]))%360
                path_shift=(path_heading(q)-path_heading(p)+180)%360-180
                rows.append(dict(model=model,index=i,type=r['counterfactual_type'],original_number=r['original_number'],changed_number=r['changed_number'],
                                 token_edit_visible=not np.array_equal(correct['token_ids'],changed['token_ids']) if 'token_ids' in correct and 'token_ids' in changed else 'unrecorded',
                                 final_altitude_shift_m=float(q[-1,2]-p[-1,2]),final_heading_shift_deg=float(shift),
                                 final_path_heading_shift_deg=float(path_shift),
                                 final_path_speed_shift_ms=float(np.linalg.norm(path_v(q))-np.linalg.norm(path_v(p))),
                                 final_speed_shift_ms=float(np.linalg.norm(q[-1,3:5])-np.linalg.norm(p[-1,3:5])),
                                 mean_XY_shift_m=float(np.linalg.norm(q[:,:2]-p[:,:2],axis=-1).mean()),
                                 figure=f'counterfactual_{model}_{i}.png',
                                 original_text=str(correct['text']),changed_text=str(changed['text'])))
                fig,axes=plt.subplots(1,3,figsize=(13,3))
                axes[0].plot(p[:,0],p[:,1],label='Original');axes[0].plot(q[:,0],q[:,1],label='Edited');axes[0].set_xlabel('East (m)');axes[0].set_ylabel('North (m)');axes[0].legend()
                axes[1].plot(correct['times'],p[:,2]);axes[1].plot(changed['times'],q[:,2]);axes[1].set_ylabel('Altitude (m)')
                axes[2].plot(correct['times'],np.linalg.norm(p[:,3:5],axis=-1));axes[2].plot(changed['times'],np.linalg.norm(q[:,3:5],axis=-1));axes[2].set_ylabel('Speed (m/s)')
                fig.suptitle(f"{model} {r['counterfactual_type']} {r['original_number']} -> {r['changed_number']}");fig.tight_layout();fig.savefig(root/f'counterfactual_{model}_{i}.png',dpi=120);plt.close(fig)
    write_csv(root/'counterfactuals.csv',rows);return rows


def findings(root,summary,bootstrap,subgroups,horizons,counter):
    """Produce a compact interpretation from measured results, without seed claims."""
    correct={r['model']:r for r in summary if r['condition']=='correct'}
    a,b,c,cv=(correct[m] for m in ['A','B','C','CV'])
    lines=['# Post-training evaluation findings','',
           f"Validation comparison: {c['n']} paired windows from {c['aircraft']} aircraft. One training seed (42); inference seed 20261202. This is an aircraft-balanced exploratory subset, not the full validation window distribution.",'',
           '## Learning and generalization','',
           'All three logged best checkpoints occur at epoch 59 under validation minFDE selection. C improves the complete recorded validation trajectory-error curves late in training. There is no clear late validation reversal, but no validation CFM loss was logged, so a train/validation CFM loss gap cannot be assessed. This does not establish absence of memorization.',
           'The full-corpus audit finds zero ICAO24/session-proxy cross-split overlap and train-only normalization. Shared recordings, callsigns, airports, dates and some text limit the scope to unseen aircraft in largely shared environments. The pinned dataset card confirms retrospective pairing using +/-2 minute callsign candidates and +/-5 minute airframe uniqueness. The downstream predictor filters text causally, but this benchmark is not an independently validated online causal matching pipeline. Some source audio was used to train the upstream ASR.','',
           '## Point error and Constant Velocity','',
           f"C meanADE is {c['meanADE']:.1f} m versus A {a['meanADE']:.1f} m and B {b['meanADE']:.1f} m; relative reductions {100*(1-c['meanADE']/a['meanADE']):.1f}% and {100*(1-c['meanADE']/b['meanADE']):.1f}%.",
           f"Ensemble-mean trajectory ADE (not mean sample ADE): A {a['ensembleMeanADE']:.1f} m, B {b['ensembleMeanADE']:.1f} m, C {c['ensembleMeanADE']:.1f} m. This separates centre accuracy from the dispersion contribution to average sample error.",
           f"CV meanADE is {cv['meanADE']:.1f} m and meanFDE {cv['meanFDE']:.1f} m. CV is a deterministic cutoff-velocity baseline; its best-of-K does not gain from drawing additional samples."]
    if cv['meanADE']<c['meanADE']:lines.append('CV has lower meanADE than C on this subset. Text-conditioned DiT improvements over A/B therefore do not establish superiority to simple motion extrapolation.')
    lines+=['','## Does text help?','']
    for model in ['B','C']:
        for condition in ['shuffled','empty']:
            comparison=f'{model}/{condition} minus {model}/correct'
            r=next(r for r in bootstrap if r['comparison']==comparison and r['metric']=='meanADE')
            label=('clear degradation in mean sample ADE' if r['ci_low']>0 else
                   'lower mean sample ADE; this alone is not an overall forecast improvement' if r['ci_high']<0 else
                   'inconclusive mean sample ADE difference at this exploratory interval level')
            lines.append(f"{model} {condition} minus correct meanADE: {r['difference']:.1f} m, aircraft-cluster 95% CI [{r['ci_low']:.1f}, {r['ci_high']:.1f}]: {label}.")
    lines.append('Wrong-text and empty-text responses establish conditional sensitivity or predictive utility under these controls, not language reasoning. Donor callsigns and other content also change; the comparison cannot isolate target-number semantics by itself.')
    lines.append('The matched wrong-text control samples donors with replacement; it is not an exact marginal-preserving text permutation. Donor reuse and matching diagnostics are saved in shuffle_audit.json.')
    lines.append('Empty ATC removes a conditioning signal present in all accepted ATC-triggered training windows; it is an out-of-distribution ablation, not a newly trained ADS-B-only baseline. Matched shuffled text is the stronger content control. All windows are ATC-event anchored, not an unconditional sample of arbitrary ADS-B forecasts.')
    be=next(r for r in summary if r['model']=='B' and r['condition']=='empty')
    lines.append(f"The B-empty counterexample: mean sample ADE falls from {b['meanADE']:.1f} to {be['meanADE']:.1f} m, while ensemble-centre ADE worsens from {b['ensembleMeanADE']:.1f} to {be['ensembleMeanADE']:.1f} m, horizontal Energy Score from {b['horizontalEnergy']:.1f} to {be['horizontalEnergy']:.1f} m, and nominal-90% coverage from {b['horizontalCoverage90']:.3f} to {be['horizontalCoverage90']:.3f}. Its narrower forecast is not a blanket improvement.")
    visible=[r for r in counter if r['token_edit_visible'] is True]
    lines.append(f"Numeric edits: {len(counter)} B/C case evaluations, {len(visible)} with changed token IDs visible after actual BERT truncation. Individual direction/magnitude results are in counterfactuals.csv; small selected cases are not proof of compliance or reasoning. Altitude commands use pressure-altitude feet while predictions use geometric metres; the forecast horizon is 172 seconds and may be shorter than maneuver completion.")
    lines+=['','## Distribution quality','',
            f"C/A horizontal diversity ratio: {c['horizontalDiversity']/max(a['horizontalDiversity'],1e-8):.3f}; C/B: {c['horizontalDiversity']/max(b['horizontalDiversity'],1e-8):.3f}. Lower spread alone is not evidence of harmful mode collapse.",
            f"Observed nominal-90% horizontal coverage: A {a['horizontalCoverage90']:.3f}, B {b['horizontalCoverage90']:.3f}, C {c['horizontalCoverage90']:.3f}; vertical coverage: A {a['verticalCoverage90']:.3f}, B {b['verticalCoverage90']:.3f}, C {c['verticalCoverage90']:.3f}.",
            f"XY marginal KDE-NLL: A {a['horizontalKDE_NLL']:.4f}, B {b['horizontalKDE_NLL']:.4f}, C {c['horizontalKDE_NLL']:.4f}; Z marginal KDE-NLL: A {a['verticalKDE_NLL']:.4f}, B {b['verticalKDE_NLL']:.4f}, C {c['verticalKDE_NLL']:.4f}.",
            f"Whole-trajectory RMS-distance Energy Score (XY metres): A {a['horizontalEnergy']:.1f}, B {b['horizontalEnergy']:.1f}, C {c['horizontalEnergy']:.1f}; Z metres: A {a['verticalEnergy']:.1f}, B {b['verticalEnergy']:.1f}, C {c['verticalEnergy']:.1f}.",
            'KDE scores are Gaussian-smoothed time-marginal density estimates in metre coordinates, not exact model or joint-path likelihoods. Bandwidths and K were fixed on a separate validation-aircraft subset. K200 is the maximum tested budget; residual Monte Carlo sensitivity, especially C horizontal NLL, remains possible. Raw caches permit alternative numerical scoring without another forward pass.','',
            '## Horizons and subgroups','']
    for metric in ['horizontalKDE_NLL','verticalKDE_NLL','minADE','minFDE','verticalMinADE','verticalMinFDE']:
        r=next(r for r in bootstrap if r['comparison']=='C/correct minus B/correct' and r['metric']==metric)
        lines.insert(lines.index('## Horizons and subgroups'),f"C-B {metric}: {r['difference']:.4f}, aircraft-cluster 95% CI [{r['ci_low']:.4f}, {r['ci_high']:.4f}]. A positive error/NLL difference favours B; intervals spanning zero are inconclusive. These are exploratory intervals conditional on one training and inference seed.")
    for t in [60,120,172]:
        br=next(r for r in horizons if r['model']=='B' and r['seconds']==t)
        cr=next(r for r in horizons if r['model']=='C' and r['seconds']==t)
        lines.append(f"At {t}s, C versus B meanADE reduction is {100*(1-cr['meanADE']/br['meanADE']):.1f}% (N={cr['n']}). These are prefix-horizon errors, not separate re-issued forecasts.")
    eligible=[]
    for r in subgroups:
        if r['model']=='C' and r['condition']=='correct' and r['n']>=20:
            br=next(x for x in subgroups if x['model']=='B' and x['condition']=='correct' and x['group']==r['group'] and x['level']==r['level'])
            eligible.append((1-r['meanADE']/br['meanADE'],r))
    for gain,r in sorted(eligible,key=lambda item:item[0],reverse=True)[:6]:
        lines.append(f"Exploratory subgroup {r['group']}={r['level']}: C/B meanADE reduction {100*gain:.1f}%, N={r['n']}, aircraft={r['aircraft']}.")
    lines+=['Subgroup rankings are descriptive, multi-label where applicable, and selected from many comparisons. Outcome-derived flight phase/turning/intensity are descriptive stratifiers, not causal annotations. Sparse groups and recording-level dependence remain limitations.','',
            '## Recommended next experiments','',
            '1. Reserve a new independent future-date/recording/airport holdout before changing models; retain aircraft grouping and replace retrospective pairing with a cutoff-causal identity procedure.',
            '2. Repeat A/B/C with multiple training seeds and fixed data/protocol. Aircraft bootstrap intervals quantify evaluation sampling uncertainty, not training variance; shared-recording correlations can remain.',
            '3. Treat Constant Velocity as a mandatory benchmark. Separate ensemble-centre accuracy from spread, KDE bandwidth sensitivity, coverage and Energy Score when deciding whether narrower forecasts are beneficial.',
            '4. Expand controlled, tokenizer-visible target edits and semantically matched wrong-instruction controls; audit ASR errors and true availability/clock offsets. Do not infer language reasoning from these few cases.',
            '5. If probability estimates are a primary objective, investigate remaining K sensitivity and uncertainty calibration using validation data only. The existing test results have already been viewed and are not a fresh confirmatory holdout.','']
    text='\n'.join(lines);(root/'findings.md').write_text(text)
    return '<h2>Interpretation</h2><pre>'+html.escape(text)+'</pre>'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--cache',type=Path);p.add_argument('--stage',choices=['curves','pilot','main'],default='curves')
    args=p.parse_args();root=args.root;root.mkdir(parents=True,exist_ok=True)
    summaries=curves(root)
    audit_figures(root)
    body='<h1>ATC–ADS-B post-training validation exploration</h1><p>One training seed (42). Validation-first exploratory analysis; the previously viewed test set is not an independent confirmatory holdout. No model retraining or checkpoint edits.</p>'
    body+='<h2>Learning curves</h2>'+table(summaries)+'<img src="learning_curves.png"><img src="training_steps.png"><img src="vertical_minADE_curve.png">'
    body+='<p>Vertical dotted lines mark the logged minimum validation minFDE epoch (checkpoint selection rule). Training loss points are epoch averages, including on the global-step plot; no per-update loss curve is invented. Logged validation uses the full stored validation split and its logged K, shown above. The main exploratory subset uses a different sample population and K; absolute values across these sections are not directly interchangeable. Training CFM loss and sampled validation trajectory errors measure different objectives; validation CFM loss was not recorded and is not reconstructed as if it had been logged. Late sampled validation improvement does not by itself rule out memorization or distribution-specific overfitting.</p>'
    if args.stage=='pilot':
        protocol,stability=tune(root,args.cache)
        body+='<h2>Validation-only protocol selection</h2><img src="K_stability.png">'+table(stability,['model','K','n','meanADE','minADE','horizontalKDE_NLL','verticalKDE_NLL','horizontalEnergy','verticalEnergy'])+'<pre>'+html.escape(json.dumps(protocol,indent=2))+'</pre>'
    if args.stage=='main':
        protocol=json.loads((root/'protocol.json').read_text())
        summary,bootstrap,subgroups,hs,cases=compare(root,args.cache,protocol)
        cf=counterfactuals(root,args.cache)
        body+=findings(root,summary,bootstrap,subgroups,hs,cf)
        body+='<h2>Protocol</h2><pre>'+html.escape(json.dumps(protocol,indent=2))+'</pre>'
        body+='<h2>Paired validation subset</h2>'+table(summary,['model','condition','n','aircraft','meanADE','ensembleMeanADE','meanFDE','minADE','minFDE','verticalADE','verticalFDE','horizontalKDE_NLL','verticalKDE_NLL','horizontalEnergy','verticalEnergy','horizontalDiversity','verticalDiversity','horizontalCoverage90','verticalCoverage90'])
        body+='<p>CV is deterministic; its KDE numbers merely smooth a point mass with the shared kernel and are not a comparable learned probabilistic forecast. Best-of-K selects one complete trajectory independently per metric. XY and Z best trajectories need not be the same.</p><img src="conditioning_ablation.png"><img src="calibration.png">'
        body+='<h2>Aircraft-cluster bootstrap</h2><p>2,000 resamples of aircraft clusters; paired, window-weighted metric differences. Percentile 95% intervals describe evaluation sampling uncertainty conditional on this checkpoint and subset, not training-seed uncertainty. Recording correlations across different aircraft are not removed. Intervals are exploratory and unadjusted for multiple comparisons.</p>'+table([r for r in bootstrap if r['metric'] in ['meanADE','horizontalEnergy','verticalEnergy','horizontalDiversity','horizontalCoverage90']])
        body+='<h2>Prediction horizons</h2><img src="horizons.png">'+table(hs)+'<h2>Subgroups</h2><p>Command types are parsed upstream from the trigger utterance, multi-label and used only for descriptive grouping. BERT can also see other eligible utterances in its 168-second context; contact/none group gains do not isolate the semantics of those trigger words. Flight phase, turning and maneuver intensity are post-cutoff outcome-derived proxies, not independent causal labels. Shuffled donors use only airport, observed-history phase, and closest text word count, from a different aircraft. All subgroup counts are included; rare groups are uncertain. The CSV retains every metric and correct/shuffled/empty subgroup condition.</p>'+table([r for r in subgroups if r['condition']=='correct'],['group','level','model','n','aircraft','meanADE','minADE','verticalADE','verticalMinADE','horizontalEnergy','horizontalDiversity','horizontalCoverage90'])
        body+='<h2>Counterfactual numeric edits</h2><p>Conservative explicit-digit and literal three-digit-word / integer-thousand replacements; same checkpoint, history and noise. Controlled edits change only the latest utterance and use different aircraft. Earlier multi-utterance edit caches are retained as auxiliary data, excluded from this interpretation. Controlled target-number sensitivity is not proof of compliance, causal effects or language reasoning. Only recognized templates are included; altitude targets are in feet, heading degrees, speed knots; output shifts are metric. Token-edit visibility is checked after the actual left truncation; invisible edits cannot establish semantic insensitivity. Both independently predicted velocity-feature and final-20-second path-derived heading/speed shifts are saved.</p>'+table(cf,['model','index','type','original_number','changed_number','token_edit_visible','final_altitude_shift_m','final_heading_shift_deg','final_path_heading_shift_deg','final_speed_shift_ms','mean_XY_shift_m'])
        displayed=set()
        for r in cf:
            key=(r['model'],r['type'])
            if key not in displayed:body+=f'<img src="{r["figure"]}">';displayed.add(key)
        body+='<h2>Qualitative cases</h2><p>Largest paired improvement, worst absolute C error, largest relative degradation if present, three seeded random windows, and maneuver examples selected without optimizing model benefit. Up to 30 trajectories per panel; shared axis limits across models. Case selection is descriptive and uses outcomes.</p>'+table(cases)
        for case in cases:body+=f'<img src="{case["figure"]}"><img src="{Path(case["figure"]).stem}_zoom.png">'
    audit=json.loads((root/'audit'/'audit.json').read_text())
    if (root/'audit'/'physical_point_audit.json').exists():audit['physical_point_screen']=json.loads((root/'audit'/'physical_point_audit.json').read_text())
    if (root/'source'/'dataset_metadata.json').exists():
        source=json.loads((root/'source'/'dataset_metadata.json').read_text())
        audit['dataset_provenance']={k:source[k] for k in ['dataset_id','dataset_revision','version','files','protocol']}
    body+='<h2>Data integrity and generalization</h2><img src="split_distributions.png"><pre>'+html.escape(json.dumps(audit,indent=2))+'</pre>'
    if (root/'shuffle_audit.json').exists():body+='<h3>Matched wrong-text control audit</h3><pre>'+html.escape((root/'shuffle_audit.json').read_text())+'</pre>'
    body+='<p>Evidence: <a href="audit/dataset_card.md">pinned upstream dataset card</a>, <a href="source/dataset_metadata.json">processed source metadata and checksums</a>, <a href="similarity_screen_details.csv">nearest-shape candidates and time separation</a>, <a href="shared_transcripts.csv">shared normalized transcript strings</a>. Shape candidates in this screen are separated in time; they are not by themselves evidence of shared labels.</p>'
    body+='<p>Zero ICAO/session-proxy overlap supports unseen-aircraft evaluation. Shared callsigns, airports and dates are normal distribution overlap; shared recordings and duplicated text create dependence/memorization risks. The nearest-shape screen is approximate and does not prove exhaustive absence of duplicates. Same-aircraft overlapping windows remain within split and motivate cluster bootstrap.</p>'
    body+='<p><strong>Confirmed upstream future dependence:</strong> the pinned dataset card specifies callsign candidates within +/-2 minutes and airframe uniqueness within +/-5 minutes. Pairing selection/identity is therefore retrospective. Verification also inspects future maneuvers; it is excluded from predictor inputs and no verified-only selection was used. Historical interpolation is restricted to raw support at or before cutoff, text must end+5s before cutoff, and normalization is train-only. These downstream checks do not establish a causal end-to-end online matching system. ASR training on some source clips and uncorrected recording-clock skew add upstream risks. An independent airport/day/recording holdout with causal pairing is needed for stronger claims.</p>'
    style='body{max-width:1500px;margin:30px auto;font:15px Arial;line-height:1.5;padding:0 20px}table{border-collapse:collapse;display:block;overflow:auto;font-size:12px}td,th{border:1px solid #ddd;padding:6px}img{max-width:100%;margin:15px 0}pre{white-space:pre-wrap;background:#f6f6f6;padding:12px}'
    (root/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>Post-training evaluation</title><style>'+style+'</style>'+body)
    if args.stage=='main':
        from datetime import datetime,timezone
        verified=provenance(root,args.cache)
        (root/'evaluation_status.json').write_text(json.dumps(dict(status='complete',completed_at=datetime.now(timezone.utc).isoformat(),
            validation_comparison_windows=len(json.loads((root/'audit'/'plan.json').read_text())['main']),
            protocol=protocol,cache_path=str(args.cache.resolve()),integrity=verified,
            limits=['One training seed','Shared recording/airport/date domains','Retrospective upstream matching','KDE marginal Monte Carlo estimate; not exact or joint likelihood']),indent=2))
    print(root/'report.html')


if __name__=='__main__':main()
