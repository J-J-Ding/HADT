"""Six final-architecture no-RevIN retrainings using the frozen V4 job body."""
import argparse
import fcntl
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.provenance import source_manifest,sha256,atomic_json
from scripts import reviewer_experiments as base
OUT=ROOT/'outputs/followup_no_revin_20261129'


def read(p):return json.loads(Path(p).read_text())
def path_for(job):return OUT/f"H{job['horizon']}"/f"seed{job['seed']}"


def verify():
    protocol=read(OUT/'protocol.json');assert source_manifest()==protocol['source']
    for f,digest in protocol['files'].items():assert sha256(f)==digest,f


def job_function():
    source=inspect.getsource(base.run_job)
    anchor="    if job['variant']=='interior_grid':install_interior_grid(model)"
    assert source.count(anchor)==1
    source=source.replace(anchor,anchor+"\n    if job['variant']=='no_revin':model.ablation='no_revin'")
    namespace=dict(vars(base));namespace.update(OUT=OUT,verify=verify,run_path=path_for)
    exec(compile(source,str(Path(__file__).resolve())+':no_revin_job','exec'),namespace)
    return namespace['run_job']


def main():
    os.chdir(ROOT);p=argparse.ArgumentParser();p.add_argument('--worker',action='store_true');args=p.parse_args()
    if args.worker:
        run=job_function();gpu=os.environ['CUDA_VISIBLE_DEVICES']
        while True:
            with (OUT/'queue.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX);q=read(OUT/'queue.json');i=q['next']
                if i>=len(q['jobs']):return
                job=q['jobs'][i];q['next']+=1;atomic_json(OUT/'queue.json',q)
            atomic_json(OUT/'workers'/f'gpu{gpu}.json',dict(status='running',job=job,pid=os.getpid()))
            try:run(job)
            except BaseException as error:
                atomic_json(OUT/'workers'/f'gpu{gpu}.json',dict(status='failed',job=job,error=str(error)));raise
            atomic_json(OUT/'workers'/f'gpu{gpu}.json',dict(status='waiting',last_job=job))
    OUT.mkdir(exist_ok=True);(OUT/'workers').mkdir(exist_ok=True)
    lock=(OUT/'controller.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    assert read(ROOT/'outputs/reviewer_revision_20261128/progress.json')['status']=='complete'
    jobs=[dict(id=f'no_revin_H{h}_seed{s}',phase='formal',variant='no_revin',horizon=h,seed=s,dataset='ETTh1',changes={},epochs=30,requires=[]) for h in (720,96) for s in (2024,2025,2026)]
    protocol=dict(source=source_manifest(),files={str(f):sha256(f) for f in [Path(__file__).resolve(),ROOT/'scripts/reviewer_experiments.py',ROOT/'scripts/reviewer_components.py',ROOT/'scripts/paper_resume_training.py',ROOT/'configs/optimized_etth1.yaml',ROOT/'dataset/ETT-small/ETTh1.csv']},
        intervention="model.ablation='no_revin'; global training scaler retained; both decoder route and history correction use the existing supported intervention",job_policy='Same frozen ETTh1 configuration; six independent retrainings; no test selection.',jobs=jobs)
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
    else:atomic_json(OUT/'protocol.json',protocol)
    atomic_json(OUT/'queue.json',dict(jobs=jobs,next=0))
    children=[]
    try:
        for gpu in range(4):
            env=os.environ.copy();env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(gpu))
            log=(OUT/'workers'/f'gpu{gpu}.log').open('a')
            proc=subprocess.Popen([sys.executable,__file__,'--worker'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            children.append((proc,log))
        while any(p.poll() is None for p,_ in children):
            if any(p.poll() not in (None,0) for p,_ in children):raise RuntimeError('No-RevIN worker failed')
            done=sum((path_for(j)/'complete.json').exists() for j in jobs)
            atomic_json(OUT/'progress.json',dict(status='running',completed=done,total=6));time.sleep(5)
        assert all(p.returncode==0 for p,_ in children)
        records=[read(path_for(j)/'complete.json') for j in jobs]
        atomic_json(OUT/'records.json',records);atomic_json(OUT/'progress.json',dict(status='complete',completed=6,total=6))
    finally:
        for p,log in children:
            if p.poll() is None:p.terminate()
            p.wait();log.close()


if __name__=='__main__':
    try:main()
    except BaseException as error:
        if '--worker' not in sys.argv:atomic_json(OUT/'progress.json',dict(status='failed',error=str(error)))
        raise
