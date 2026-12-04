"""Read-only full-corpus leakage audit and deterministic validation evaluation plan."""
import argparse
from collections import Counter,defaultdict
import csv
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np
import netCDF4 as nc
import pyarrow.parquet as pq
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from DataLoaders.atc import TranscriptIndex


def digest(text):return hashlib.sha256(text.encode()).hexdigest()


def overlap(values,splits):
    sets=[{str(v) for v,s in zip(values,splits) if s==label and str(v).strip()} for label in ['train','val','test']]
    return {f'{a}_{b}':len(sets[i]&sets[j]) for i,a in enumerate(['train','val','test']) for j,b in enumerate(['train','val','test']) if j>i}


def describe(values):
    return dict(zip(['min','median','p95','max'],map(float,np.quantile(values,[0,.5,.95,1]))))


def future_heading_change(states,cutoff_index=42):
    """Unwrap continuously from cutoff through the future, across north crossings."""
    course=np.unwrap(np.arctan2(states[...,cutoff_index:,3],states[...,cutoff_index:,4]),axis=-1)
    return np.rad2deg(course[...,-1]-course[...,0])


def repair_derived_groups(data_dir,output):
    """Correct audit-only labels without changing the frozen sampling plan."""
    with nc.Dataset(data_dir/'pilot.nc') as ds:
        states=np.asarray(ds['trajectory'][:]);ids=list(ds['sample_id'][:])
    changes=future_heading_change(states)
    path=output/'sample_metadata.jsonl'
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    changed_heading=0;changed_group=0;distribution={s:Counter() for s in ['train','val','test']}
    for r in rows:
        i=r['index']
        if r['sample_id']!=ids[i]:raise ValueError('Audit and dataset identities differ')
        heading=float(changes[i]);dz=r['altitude_change']
        intensity='high' if abs(heading)>30 or abs(dz)>300 else 'moderate' if abs(heading)>10 or abs(dz)>100 else 'low'
        changed_heading+=int(abs(r['heading_change']-heading)>1)
        changed_group+=int(intensity!=r['maneuver'])
        r.update(heading_change=heading,maneuver=intensity);distribution[r['split']][intensity]+=1
    temporary=path.with_suffix('.tmp')
    with temporary.open('w') as f:
        for r in rows:f.write(json.dumps(r)+'\n')
    temporary.replace(path)
    report=dict(method='Continuous angular unwrap from observed cutoff through future; fixes separate-history/future 0/360 branch mismatch',
                heading_labels_changed_by_more_than_1_degree=changed_heading,intensity_labels_changed=changed_group,
                sampling_plan_unchanged=True,model_inputs_and_forecasts_unchanged=True)
    audit_path=output/'audit.json';audit=json.loads(audit_path.read_text())
    audit['maneuver_distribution']={s:dict(c) for s,c in distribution.items()};audit['derived_heading_correction']=report
    audit_path.write_text(json.dumps(audit,indent=2))
    (output/'heading_wrap_correction.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


def physical_point_keys(trajectory,timestamps,origins):
    """Recover absolute positions and screen time/location matches without ICAO keys."""
    lat=origins[:,0,None]+trajectory[...,1]/6371000*180/np.pi
    lon=origins[:,1,None]+trajectory[...,0]/(6371000*np.cos(np.deg2rad(origins[:,0,None])))*180/np.pi
    result=np.empty(timestamps.shape,dtype=[('t','f8'),('lat_1e5','i4'),('lon_1e5','i4'),('z_m','i4')])
    result['t']=timestamps;result['lat_1e5']=np.rint(lat*1e5).astype('i4')
    result['lon_1e5']=np.rint(lon*1e5).astype('i4');result['z_m']=np.rint(trajectory[...,2]).astype('i4')
    return result


def physical_point_audit(data_dir,output):
    with nc.Dataset(data_dir/'pilot.nc') as ds:
        keys=physical_point_keys(np.asarray(ds['trajectory'][:]),np.asarray(ds['timestamps'][:]),np.asarray(ds['origin_latlon'][:]))
        splits=np.asarray(ds['split'][:])
    sets=[np.unique(keys[splits==s]) for s in range(3)]
    pairs={f'{a}_{b}':len(np.intersect1d(sets[i],sets[j],assume_unique=True))
           for i,a in enumerate(['train','val','test']) for j,b in enumerate(['train','val','test']) if j>i}
    report=dict(method='UTC timestamp plus recovered absolute lat/lon rounded to 1e-5 degree and geometric altitude to 1 metre; ignores ICAO to screen possible identity aliases',
                unique_points=dict(zip(['train','val','test'],map(len,sets))),cross_split_shared_quantized_points=pairs,
                limitation='Quantized point screen, not an exhaustive fuzzy sequence search; collisions require manual review and are not automatically label leakage')
    (output/'physical_point_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


def counterfactual(text):
    """Conservative literal numeric edits; support explicit ATC digit-word templates."""
    patterns=[('climb',r'(climb(?:(?: and)? maintain| to)?\s+)(\d{3,5})',1000),
              ('descend',r'(descend(?:(?: and)? maintain| to)?\s+)(\d{3,5})',-1000),
              ('heading',r'(heading\s+)(\d{1,3})',30),
              ('speed',r'((?:speed|maintain|reduce to)\s+)(\d{2,3})(?=\s+knots)',20)]
    for category,pattern,change in patterns:
        match=re.search(pattern,text,re.I)
        if not match:continue
        old=int(match[2]);new=(old+change)%360 if category=='heading' else max(100,old+change)
        if category in ['climb','descend'] and old<500:continue
        replacement=str(new).zfill(3) if category=='heading' else str(new)
        return category,text[:match.start(2)]+replacement+text[match.end(2):],old,new
    digits=['zero','one','two','three','four','five','six','seven','eight','nine']
    lookup={w:i for i,w in enumerate(digits)};lookup.update(oh=0,niner=9)
    word='(?:'+'|'.join(lookup)+')'
    number=word+r'\s+'+word+r'\s+'+word
    for category,prefix,suffix,delta in [('heading',r'heading\s+',r'\b',30),
                                         ('speed',r'(?:speed(?: to)?|maintain|reduce to|increase to)\s+',r'\s+knots\b',20)]:
        match=re.search('('+prefix+')('+number+')'+suffix,text,re.I)
        if match:
            old=int(''.join(str(lookup[w]) for w in match[2].lower().split()))
            if category=='heading' and old>359:continue
            if category=='speed' and not 100<=old<=350:continue
            new=(old+delta)%360 if category=='heading' else old+delta
            replacement=' '.join(digits[int(c)] for c in f'{new:03d}')
            return category,text[:match.start(2)]+replacement+text[match.end(2):],old,new
    names=['zero','one','two','three','four','five','six','seven','eight','nine','ten',
           'eleven','twelve','thirteen','fourteen','fifteen','sixteen','seventeen','eighteen','nineteen','twenty']
    thousands={name:i for i,name in enumerate(names[1:],1)}
    thousands.update({'one '+word:10+i for i,word in enumerate(digits)})
    thousands['two zero']=20
    for category,delta in [('climb',1),('descend',-1)]:
        pattern='('+category+r'(?:(?: and)? maintain| to)?\s+)('+'|'.join(sorted(thousands,key=len,reverse=True))+r')(\s+thousand)'
        match=re.search(pattern,text,re.I)
        if match:
            old=thousands[match[2].lower()];new=old+delta
            if not 1<=new<=20:continue
            suffix=re.match(r'\s+('+word+r')\s+hundred',text[match.end():],re.I)
            hundreds=lookup[suffix[1].lower()]*100 if suffix else 0
            replacement=' '.join(digits[int(c)] for c in str(new)) if ' ' in match[2] else names[new]
            return category,text[:match.start(2)]+replacement+text[match.end(2):],old*1000+hundreds,new*1000+hundreds
    return None


def controlled_counter_plan(output,bert_model):
    """Edit only the latest utterance; use different aircraft and visible tokens."""
    from transformers import BertTokenizerFast
    tokenizer=BertTokenizerFast.from_pretrained(bert_model,local_files_only=True)
    tokenizer.truncation_side='left'
    plan=json.loads((output/'plan.json').read_text())
    rows=[json.loads(line) for line in (output/'sample_metadata.jsonl').read_text().splitlines()]
    counts=Counter();chosen=[];aircraft=set()
    for r in sorted(rows,key=lambda r:digest(str(r['index']))):
        if r['split']!='val' or int(digest(r['icao24'])[:8],16)%4==0 or r['icao24'] in aircraft:continue
        last=r['context'].split(' [SEP] ')[-1]
        change=counterfactual(last)
        if not change or counts[change[0]]>=4:continue
        category,new_text,old,new=change
        edited=r['context'][:-len(last)]+new_text
        ids=[tokenizer(t,truncation=True,max_length=128)['input_ids'] for t in [r['context'],edited]]
        if ids[0]==ids[1]:continue
        chosen.append(dict(r,counterfactual_type=category,counterfactual_text=edited,
                           original_number=old,changed_number=new,edit_scope='latest utterance only'))
        counts[category]+=1;aircraft.add(r['icao24'])
    plan['counterfactual']=chosen;plan['counterfactual_counts']=dict(counts)
    plan['counterfactual_selection']='Latest-utterance edit, tokenizer-visible, at most one case per aircraft; no post-hoc verification-based selection'
    (output/'counterfactual_plan.json').write_text(json.dumps(plan,indent=2))
    print(json.dumps(dict(cases=len(chosen),counts=dict(counts),aircraft=len(aircraft)),indent=2))


def main():
    from scipy.spatial import cKDTree
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--raw-dir',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--main-size',type=int,default=512)
    p.add_argument('--pilot-size',type=int,default=64)
    p.add_argument('--counter-only',action='store_true');p.add_argument('--bert-model')
    p.add_argument('--point-only',action='store_true')
    p.add_argument('--repair-derived',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.repair_derived:repair_derived_groups(a.data_dir,a.output);return
    if a.point_only:physical_point_audit(a.data_dir,a.output);return
    if a.counter_only:
        if not a.bert_model:p.error('--counter-only requires --bert-model')
        controlled_counter_plan(a.output,a.bert_model);return
    if a.raw_dir is None:p.error('--raw-dir is required for the full audit')
    manifest=list(csv.DictReader((a.data_dir/'sample_manifest.csv').open()))
    with nc.Dataset(a.data_dir/'pilot.nc') as ds:
        trajectory=np.asarray(ds['trajectory'][:]);timestamps=np.asarray(ds['timestamps'][:])
        callsigns=list(ds['callsign'][:]);icao=list(ds['icao24'][:]);split=np.asarray(ds['split'][:])
        feature_mean=np.asarray(ds.feature_mean);feature_std=np.asarray(ds.feature_std)
    ids={r['sample_id']:i for i,r in enumerate(manifest)}
    enriched={};matching=Counter();raw_rows=0;schema=None;examples=[]
    wanted=['segment_id','epoch_start','epoch_end','utc_start','text','matched','command_types',
            'match_reason','match_status','verified','verdict','asr_trained_on_clip','instructions']
    for path in sorted(a.raw_dir.glob('*.parquet')):
        pf=pq.ParquetFile(path);schema=pf.schema_arrow.names
        for batch in pf.iter_batches(batch_size=512,columns=[k for k in wanted if k in schema]):
            for r in batch.to_pylist():
                raw_rows+=1
                reason=str(r.get('match_reason',''));matched=r.get('matched') or {}
                matching['asr_trained_on_clip_'+str(r.get('asr_trained_on_clip'))]+=1
                matching['match_status_'+str(r.get('match_status'))]+=1
                for token in ['exact','suffix','fuzzy','verification withheld','all checks PASS','within +-30 s']:
                    matching['reason_'+token]+=int(token.lower() in reason.lower())
                if len(examples)<8 and any(t in reason.lower() for t in ['verification','pass','30 s']):
                    examples.append(dict(segment_id=r['segment_id'],reason=reason,matched=matched))
                if r['segment_id'] in ids:
                    i=ids[r['segment_id']]
                    enriched[i]=dict(text=r['text'],commands=r.get('command_types') or [],
                                     epoch_start=r['epoch_start'],epoch_end=r['epoch_end'],
                                     phase_at_call=matched.get('phase_at_call'),
                                     upstream_verified=r.get('verified'),upstream_verdict=r.get('verdict'))
    if len(enriched)!=len(manifest):raise ValueError('Raw and processed sample identities disagree')
    text_index=TranscriptIndex.from_jsonl(a.data_dir/'transcripts.jsonl',lookback_seconds=168)
    contexts=[];violations=0;timing=[]
    for i,r in enumerate(manifest):
        cutoff=float(r['cutoff']);context=text_index.context(r['icao24'],cutoff);contexts.append(context)
        info=enriched[i];timing.append(cutoff-info['epoch_end']-5)
        for event in text_index.records.get(r['icao24'],[]):
            if event.available_at<cutoff and event.end_time>=cutoff-168:
                violations+=int(event.end_time>=cutoff or event.available_at<event.end_time+5)
        dz=float(trajectory[i,-1,2]-trajectory[i,42,2]);dh=float(future_heading_change(trajectory[i]))
        phase='climb' if dz>100 else 'descend' if dz< -100 else 'level'
        past_dz=float(trajectory[i,42,2]-trajectory[i,0,2])
        observed_phase='climb' if past_dz>100 else 'descend' if past_dz< -100 else 'level'
        info.update(index=i,**r,callsign=callsigns[i],context=context,
                    date=datetime.fromtimestamp(cutoff,timezone.utc).date().isoformat(),
                    flight_phase=phase,observed_phase=observed_phase,altitude_change=dz,heading_change=dh,
                    maneuver='high' if abs(dh)>30 or abs(dz)>300 else 'moderate' if abs(dh)>10 or abs(dz)>100 else 'low')
        info['index']=i
    labels=[r['split'] for r in manifest]
    report=dict(raw_rows=raw_rows,processed_windows=len(manifest),split_counts=dict(Counter(labels)),
                overlaps={name:overlap(values,labels) for name,values in dict(icao24=icao,callsign=callsigns,
                    recording=[r['recording_id'] for r in manifest],airport=[r['airport'] for r in manifest],
                    date=[enriched[i]['date'] for i in range(len(manifest))],
                    transcript=[digest(re.sub(r'\W+',' ',enriched[i]['text'].lower()).strip()) for i in range(len(manifest))],
                    context=[digest(t.lower().strip()) if t.strip() else '' for t in contexts]).items()},
                matching=dict(matching),matching_examples=examples,context_timing_violations=violations,
                extra_delay_after_end_plus5=describe(timing),normalization_train_mean_max_error=float(np.max(abs(trajectory[split==0].astype('f8').mean((0,1))-feature_mean))),
                normalization_train_std_max_error=float(np.max(abs(trajectory[split==0].astype('f8').std((0,1))-feature_std))))
    for field in ['airport','date','flight_phase','maneuver']:
        report[field+'_distribution']={s:dict(Counter(enriched[i][field] for i,r in enumerate(manifest) if r['split']==s)) for s in ['train','val','test']}
    sessions=[];last={};session=Counter();overlapping=Counter()
    for i in np.argsort(timestamps[:,42]):
        aircraft=icao[i];t=timestamps[i,42]
        if aircraft in last:
            gap=t-last[aircraft]
            if gap>1800:session[aircraft]+=1
            if gap<340:overlapping[labels[i]]+=1
        last[aircraft]=t;sessions.append((int(i),f'{aircraft}_{session[aircraft]}'))
    session_map=dict(sessions)
    report['session_proxy_overlap']=overlap([session_map[i] for i in range(len(manifest))],labels)
    report['adjacent_same_aircraft_windows_with_overlapping_time_span']=dict(overlapping)
    hashes=[hashlib.sha256(np.round(t[:,:3],0).tobytes()).hexdigest() for t in trajectory]
    report['rounded_1m_local_xyz_full_window_hash_overlap']=overlap(hashes,labels)
    train=np.flatnonzero(split==0);hold=np.flatnonzero(split!=0)
    # A bounded nearest-descriptor screen, not an exhaustive all-pairs guarantee.
    relative=trajectory[:,:,:3]-trajectory[:,42:43,:3]
    descriptor=relative[:,[0,21,42,64,85]].reshape(len(trajectory),-1)/np.tile([4000,4000,500],5)
    tree=cKDTree(descriptor[train]);_,nearest=tree.query(descriptor[hold],workers=2)
    xy=np.sqrt(((relative[hold,:,:2]-relative[train[nearest],:,:2])**2).sum(-1).mean(-1))
    z=np.sqrt(((relative[hold,:,2]-relative[train[nearest],:,2])**2).mean(-1))
    v=np.sqrt(((trajectory[hold,:,3:]-trajectory[train[nearest],:,3:])**2).sum(-1).mean(-1))
    near=(xy<50)&(z<25)&(v<5)
    report['near_shape_screen']=dict(method='Nearest 5-point xyz descriptor; full 86-point relative-shape RMS XY<50m, Z<25m, velocity<5m/s; not physical track identity or exhaustive search',
                                   holdout_windows=len(hold),similar_candidates=int(near.sum()),
                                   horizontal_RMS_m=describe(xy),vertical_RMS_m=describe(z))
    pairs=[dict(index=int(i),nearest_train_index=int(j),horizontal_RMS_m=float(x),vertical_RMS_m=float(h),velocity_RMS_ms=float(w)) for i,j,x,h,w in zip(hold[near],train[nearest[near]],xy[near],z[near],v[near])]
    (a.output/'similar_windows.json').write_text(json.dumps(pairs,indent=2))
    # Aircraft-disjoint tuning versus exploratory comparison, both inside val.
    val=[enriched[i] for i in np.flatnonzero(split==1)]
    tune=[r for r in val if int(digest(r['icao24'])[:8],16)%4==0]
    comparison=[r for r in val if int(digest(r['icao24'])[:8],16)%4!=0]
    rng=np.random.default_rng(20261202)
    def select(rows,n):
        groups=defaultdict(list)
        for r in rows:groups[(r['airport'],r['icao24'])].append(r)
        keys=list(groups);rng.shuffle(keys)
        for values in groups.values():rng.shuffle(values)
        selected=[]
        while keys and len(selected)<n:
            next_keys=[]
            for key in keys:
                if groups[key] and len(selected)<n:selected.append(groups[key].pop())
                if groups[key]:next_keys.append(key)
            keys=next_keys
        return selected
    pilot=select(tune,a.pilot_size);main=select(comparison,a.main_size)
    for r in main:
        donors=[d for d in main if d['icao24']!=r['icao24'] and d['airport']==r['airport'] and d['context'] and d['context']!=r['context']]
        if not donors:raise ValueError('No same-airport cross-aircraft shuffle donor')
        scenario=[d for d in donors if d['observed_phase']==r['observed_phase']]
        if scenario:donors=scenario
        # Restrict by observed text length; deterministic tie breaking.
        donor=min(donors,key=lambda d:(abs(len(d['context'].split())-len(r['context'].split())),digest(str(r['index'])+'_'+str(d['index']))))
        r['shuffled_text']=donor['context'];r['donor_index']=donor['index']
    counter=[];counts=Counter()
    for r in sorted(comparison,key=lambda r:digest(str(r['index']))):
        change=counterfactual(r['context'])
        if change and counts[change[0]]<4:
            kind,text,old,new=change;counter.append(dict(r,counterfactual_type=kind,counterfactual_text=text,original_number=old,changed_number=new));counts[kind]+=1
    plan=dict(pilot=pilot,main=main,counterfactual=counter,selection_seed=20261202,
              scope='Validation only; tuning aircraft disjoint from main/counterfactual aircraft; airport-aircraft round robin random selection; not full-val weighted population inference',
              pilot_aircraft=len({r['icao24'] for r in pilot}),main_aircraft=len({r['icao24'] for r in main}),
              counterfactual_counts=dict(counts))
    (a.output/'plan.json').write_text(json.dumps(plan,indent=2))
    (a.output/'audit.json').write_text(json.dumps(report,indent=2))
    with (a.output/'sample_metadata.jsonl').open('w') as stream:
        for i in range(len(manifest)):stream.write(json.dumps(enriched[i])+'\n')
    print(json.dumps(dict(windows=len(manifest),pilot=len(pilot),main=len(main),counterfactual=len(counter),overlaps=report['overlaps']),indent=2))


if __name__=='__main__':main()
