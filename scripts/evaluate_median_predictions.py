"""Evaluate frozen primary checkpoints; no training or model-source changes."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.provenance import atomic_json, sha256, source_manifest

OUT = ROOT / 'outputs/median_point_evaluation_20261129'
DATASETS = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Traffic', 'Weather', 'Electricity')
MODELS = ('hadt', 'dlinear', 'patchtst', 'timemixer', 'itransformer')


def read(path):
    return json.loads(Path(path).read_text())


def result_path(job):
    return OUT / job['dataset'] / job['name'] / f"H{job['horizon']}" / f"seed{job['seed']}.json"


def initialize():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'protocol.json').exists():
        return read(OUT / 'protocol.json')
    paths = sorted((ROOT / 'outputs/paper_completion_20261126/baseline').glob('*/H*/seed*/complete.json'))
    paths += sorted((ROOT / 'outputs/paper_seven_datasets_20261126').glob('*/*/H*/seed*/complete.json'))
    paths += sorted((ROOT / 'outputs/etth1_detail_search/confirm/L336/linear_skip').glob('H*/seed*/test_complete.json'))
    jobs = []
    for path in paths:
        record = read(path)
        reused = path.name == 'test_complete.json'
        job = (dict(dataset='ETTh1', name='hadt', horizon=record['horizon'], seed=record['seed'])
               if reused else {k: record['job'].get(k, 'ETTh1') for k in ('dataset', 'name', 'horizon', 'seed')})
        artifacts = record['artifact_sha256' if reused else 'artifacts']
        config_path = path.parent / 'resolved_config.json'
        checkpoint = path.parent / 'best_checkpoint.pt'
        assert sha256(checkpoint) == artifacts['best_checkpoint.pt']
        if 'resolved_config.json' in artifacts:
            assert sha256(config_path) == artifacts['resolved_config.json']
        metrics = record['test' if reused else 'metrics']
        details = record['test_detail' if reused else 'details']
        job.update(source_record=str(path.relative_to(ROOT)), source_sha256=sha256(path),
                   checkpoint_sha256=artifacts['best_checkpoint.pt'], config_sha256=sha256(config_path),
                   reference_pinball=metrics['QuantileLoss_standardized'],
                   reference_mae=details.get('median_mae'))
        jobs.append(job)
    assert len(jobs) == 420
    assert len({(j['dataset'], j['name'], j['horizon'], j['seed']) for j in jobs}) == 420
    jobs.sort(key=lambda j: (DATASETS.index(j['dataset']), j['horizon'], MODELS.index(j['name']), j['seed']))
    data = {}
    for job in jobs:
        cfg = read((ROOT / job['source_record']).parent / 'resolved_config.json')['config']
        path = Path(cfg['data']['root_path']) / cfg['data']['files'][job['dataset']]
        if str(path) not in data:
            data[str(path)] = sha256(ROOT / path)
    protocol = dict(jobs=jobs, source=source_manifest(), driver_sha256=sha256(__file__),
                    data_sha256=data, prediction='quantile 0.5 of the unchanged quantile model',
                    scale='per-variable training-standardized units',
                    population='all test windows, future steps, and variables; no subsampling',
                    aggregation='pooled MAE and sqrt(pooled MSE) per run; equal horizon average within seed, then seed mean/sample SD',
                    training=False, test_used_for_selection=False)
    atomic_json(OUT / 'protocol.json', protocol)
    return protocol


def evaluate(job):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from tqdm.auto import tqdm
    from data_provider.data_factory import build_data_bundle
    from engine.checkpoint import load_checkpoint
    from utils.channel_policy import channel_slices
    from utils.model_registry import build_model
    started = time.time()
    path = ROOT / job['source_record']
    assert sha256(path) == job['source_sha256']
    assert sha256(path.parent / 'best_checkpoint.pt') == job['checkpoint_sha256']
    assert sha256(path.parent / 'resolved_config.json') == job['config_sha256']
    resolved = read(path.parent / 'resolved_config.json')
    cfg = copy.deepcopy(resolved['config'])
    cfg['runtime']['num_workers'] = 0
    torch.set_num_threads(3)
    torch.manual_seed(job['seed'])
    device = torch.device('cuda:0')
    bundle = build_data_bundle(cfg, job['dataset'], job['horizon'])
    assert bundle.scaler.state_dict() == resolved['scaler']
    model = build_model(cfg, job['horizon'], bundle.n_vars).to(device)
    checkpoint = load_checkpoint(path.parent / 'best_checkpoint.pt', model, map_location='cpu')
    del checkpoint
    model.eval()
    quantiles = list(model.quantiles)
    assert quantiles.count(.5) == 1
    median_index = quantiles.index(.5)
    # Match the original evaluation batch size and channel policy. Reduce only
    # after OOM, without omitting observations or variable context.
    batch_size = int(cfg['evaluation']['batch_size'])
    while True:
        try:
            totals = torch.zeros(3, dtype=torch.float64, device=device)
            count = 0
            loader = DataLoader(bundle.test_loader.dataset, batch_size=batch_size,
                                shuffle=False, drop_last=False, num_workers=0, pin_memory=True)
            tau = torch.tensor(quantiles, dtype=torch.float64, device=device)
            label = f"{job['dataset']} {job['name']} H{job['horizon']} s{job['seed']}"
            with torch.inference_mode():
                for x, y in tqdm(loader, desc=label, mininterval=15, dynamic_ncols=True):
                    x, y = x.to(device), y.to(device)
                    for chunk in channel_slices(model, bundle.n_vars, cfg['evaluation'].get('channel_chunk_size', 32)):
                        q = model(x[:, :, chunk]).double()
                        target = y[:, :, chunk].double()
                        if not torch.isfinite(q).all():
                            raise ValueError('Non-finite predictions')
                        error = q[..., median_index] - target
                        residual = target.unsqueeze(-1) - q
                        totals += torch.stack((error.abs().sum(), error.square().sum(),
                                               torch.maximum(tau * residual, (tau - 1) * residual).sum()))
                        count += target.numel()
            absolute, squared, pinball = totals.cpu().tolist()
            break
        except torch.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            torch.cuda.empty_cache()
    assert count == len(loader.dataset) * job['horizon'] * bundle.n_vars
    mae, mse, ql = absolute / count, squared / count, pinball / (count * len(quantiles))
    assert abs(ql - job['reference_pinball']) < 1e-6, (job, ql)
    if job['reference_mae'] is not None:
        assert abs(mae - job['reference_mae']) < 1e-6, (job, mae)
    result = dict(job=job, MAE=mae, MSE=mse, RMSE=float(np.sqrt(mse)),
                  pinball_recheck=ql, elements=count, test_windows=len(loader.dataset),
                  variables=bundle.n_vars, evaluation_batch_size=batch_size,
                  elapsed_seconds=time.time() - started, device=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  scale='training-standardized', median_quantile=.5,
                  source_checkpoint_verified=True, reference_metrics_reproduced=True)
    atomic_json(result_path(job), result)
    return result


def worker():
    protocol = read(OUT / 'protocol.json')
    assert protocol['source'] == source_manifest()
    assert protocol['driver_sha256'] == sha256(__file__)
    for path, digest in protocol['data_sha256'].items():
        assert sha256(ROOT / path) == digest
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    while True:
        with (OUT / 'queue.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            queue = read(OUT / 'queue.json')
            if not queue:
                atomic_json(OUT / f'gpu{gpu}.json', dict(status='complete', pid=os.getpid()))
                return
            job = queue.pop(0)
            atomic_json(OUT / 'queue.json', queue)
        atomic_json(OUT / f'gpu{gpu}.json', dict(status='running', job=job, pid=os.getpid()))
        evaluate(job)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--one', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.worker:
        worker()
        return
    protocol = initialize()
    pending = [j for j in protocol['jobs'] if not result_path(j).exists()]
    if args.one:
        evaluate(pending[0])
        return
    atomic_json(OUT / 'queue.json', pending)
    children = []
    for gpu in range(4):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='3', MKL_NUM_THREADS='3', OPENBLAS_NUM_THREADS='3')
        log = (OUT / f'gpu{gpu}.log').open('a')
        child = subprocess.Popen([sys.executable, '-u', __file__, '--worker'], env=env, stdout=log, stderr=subprocess.STDOUT)
        log.close()
        children.append(child)
    while any(c.poll() is None for c in children):
        completed = sum(result_path(j).exists() for j in protocol['jobs'])
        atomic_json(OUT / 'progress.json', dict(completed=completed, total=420, status='evaluating', updated=time.time()))
        time.sleep(20)
    failed = [c.returncode for c in children if c.returncode]
    completed = sum(result_path(j).exists() for j in protocol['jobs'])
    atomic_json(OUT / 'progress.json', dict(completed=completed, total=420,
                                          status='failed' if failed or completed != 420 else 'complete', updated=time.time()))
    if failed or completed != 420:
        raise RuntimeError(f'Evaluation incomplete: {completed}/420, worker exits {failed}')


if __name__ == '__main__':
    main()
