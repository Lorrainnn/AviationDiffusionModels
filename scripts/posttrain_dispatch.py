"""Select the validation-only protocol, then schedule cached CPU evaluations and report.

Run this bounded controller as an afterok dependency of all three pilot jobs.
Only evaluation jobs are submitted; no training/checkpoint-writing code is called.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def submit(arguments,environment):
    result=subprocess.run(['sbatch','--parsable',*arguments],env=environment,
                          check=True,capture_output=True,text=True)
    return result.stdout.strip().split(';')[0]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--bert-model',type=Path,required=True)
    a=p.parse_args();root=a.root.resolve();repo=Path(__file__).resolve().parents[1]
    state=root/'dispatch.json'
    if state.exists():raise ValueError('A dispatch already exists; inspect before scheduling duplicates')
    for experiment in ['A','B','C']:
        folder=root/'source'/experiment;folder.mkdir(parents=True,exist_ok=True)
        for name in ['metrics.jsonl','run_config.json','test_K20.json']:
            shutil.copy2(a.runs/f'{experiment}_seed42'/name,folder/name)
    shutil.copy2(a.data_dir/'metadata.json',root/'source'/'dataset_metadata.json')
    subprocess.run([sys.executable,str(repo/'scripts'/'posttrain_analyze.py'),'--root',str(root),
                    '--cache',str(root/'cache_cpu'),'--stage','pilot'],check=True)
    protocol=json.loads((root/'protocol.json').read_text())
    subprocess.run([sys.executable,str(repo/'scripts'/'posttrain_audit.py'),
                    '--data-dir',str(a.data_dir),'--output',str(root/'audit'),
                    '--counter-only','--bert-model',str(a.bert_model)],check=True)
    environment=os.environ.copy()
    environment.update(POSTTRAIN_ROOT=str(root),PILOT_DATA=str(a.data_dir.resolve()),
                       TRAINING_RUNS=str(a.runs.resolve()),BERT_DIR=str(a.bert_model.resolve()),
                       K=str(protocol['K']),EVAL_PLAN=str(root/'audit'/'plan.json'),
                       EVAL_CACHE=str(root/'cache_cpu'))
    jobs=[]
    state.write_text(json.dumps(dict(status='submitting',protocol=protocol,jobs=jobs),indent=2))
    for model in ['A','B','C']:
        for condition in (['correct'] if model=='A' else ['correct','shuffled','empty']):
            environment.update(PHASE='main',EXPERIMENT=model,CONDITION=condition)
            job=submit(['--job-name',f'atc-score-{model}-{condition}',str(repo/'scripts'/'savio_posttrain_cpu.sh')],environment)
            jobs.append(dict(job=job,phase='main',model=model,condition=condition))
            state.write_text(json.dumps(dict(status='submitting',protocol=protocol,jobs=jobs),indent=2))
    for model in ['B','C']:
        environment.update(PHASE='counterfactual',EXPERIMENT=model,
                           EVAL_PLAN=str(root/'audit'/'counterfactual_plan.json'),EVAL_CACHE=str(root/'cache_controlled'))
        environment.pop('CONDITION',None)
        job=submit(['--time=00:30:00','--job-name',f'atc-counter-{model}',str(repo/'scripts'/'savio_posttrain_cpu.sh')],environment)
        jobs.append(dict(job=job,phase='counterfactual',model=model))
        state.write_text(json.dumps(dict(status='submitting',protocol=protocol,jobs=jobs),indent=2))
    report=root/'finish_report.sh'
    # Paths are passed through the environment, never interpolated as shell code.
    report.write_text('#!/usr/bin/env bash\nset -euo pipefail\nexport OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8\n"$PILOT_PYTHON" scripts/posttrain_analyze.py --root "$POSTTRAIN_ROOT" --cache "$POSTTRAIN_ROOT/cache_cpu" --stage main\n')
    environment['PILOT_PYTHON']=sys.executable
    job=submit(['--dependency=afterok:'+':'.join(r['job'] for r in jobs),
                '--account=fc_mixedav','--partition=savio3_htc','--qos=savio_normal',
                '--cpus-per-task=8','--mem=16G','--time=01:00:00','--job-name=atc-score-report',
                '--output=logs/%x-%j.out','--error=logs/%x-%j.err',str(report)],environment)
    state.write_text(json.dumps(dict(status='submitted',protocol=protocol,jobs=jobs,report_job=job),indent=2))
    print(state.read_text(),flush=True)


if __name__=='__main__':main()
