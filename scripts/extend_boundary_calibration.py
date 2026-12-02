"""Matched, resumable seven-dataset grid/calibration study on idle GPUs."""
import argparse
import copy
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from utils.provenance import atomic_json, sha256, source_manifest

DEFAULT_ROOT = REPO / 'outputs/boundary_calibration_extension_20261202'
DATASETS = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Traffic', 'Weather', 'Electricity')
HORIZONS = (96, 192, 336, 720)
SEEDS = (2024, 2025, 2026)
VARIANTS = ('default', 'interior_grid', 'calibration')


def read(path):
    return json.loads(Path(path).read_text())


def json_normalized(value):
    """Match persisted JSON types when checking an interrupted run."""
    return json.loads(json.dumps(value, allow_nan=False))


def run_path(root, job):
    return root / job['dataset'] / job['variant'] / ('H%d' % job['horizon']) / ('seed%d' % job['seed'])


def reference_config(dataset, horizon, seed):
    if dataset == 'ETTh1':
        return REPO / 'outputs/etth1_detail_search/confirm/L336/linear_skip' / ('H%d' % horizon) / ('seed%d' % seed) / 'resolved_config.json'
    return REPO / 'outputs/paper_seven_datasets_20261126' / dataset / 'hadt' / ('H%d' % horizon) / ('seed%d' % seed) / 'resolved_config.json'


def prepare(root):
    """Freeze the full matrix before observing any new test result."""
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'protocol.json').exists():
        verify(root)
        return
    selection_file = REPO / 'outputs/reviewer_revision_20261128/selection.json'
    selection = read(selection_file)
    assert selection['test_used_for_selection'] is False
    assert float(selection['weight']) == 1.0 and float(selection['temperature']) == 0.1
    configs, data, jobs = {}, {}, []
    for dataset in DATASETS:
        for horizon in HORIZONS:
            for seed in SEEDS:
                cfg_file = reference_config(dataset, horizon, seed)
                cfg = read(cfg_file)['config']
                configs[str(cfg_file.relative_to(REPO))] = sha256(cfg_file)
                data_file = REPO / cfg['data']['root_path'] / cfg['data']['files'][dataset]
                data[str(data_file.resolve().relative_to(REPO))] = sha256(data_file)
                for variant in VARIANTS:
                    jobs.append(dict(id=len(jobs), dataset=dataset, horizon=horizon,
                                     seed=seed, variant=variant,
                                     reference_config=str(cfg_file.relative_to(REPO))))
    assert len(jobs) == 252
    driver_files = [Path(__file__), REPO / 'scripts/reviewer_extension_metrics.py',
                    REPO / 'scripts/reviewer_components.py', REPO / 'scripts/paper_resume_training.py']
    protocol = dict(source=source_manifest(),
                    drivers={str(p.relative_to(REPO)): sha256(p) for p in driver_files},
                    reference_configs=configs, data=data, selection_file=str(selection_file),
                    selection_sha256=sha256(selection_file), calibration_weight=1.0, temperature=0.1,
                    datasets=list(DATASETS), horizons=list(HORIZONS), seeds=list(SEEDS),
                    variants=list(VARIANTS), total_training_jobs=252,
                    controls='Fresh default runs match current constructor, initialization seed, training budget and data policy; historical results remain separate.',
                    checkpoint_selection='Lowest validation pinball for every variant.',
                    config_overrides=dict(epochs_ETT=30, epochs_other=10,
                        high_dim_datasets=['Traffic', 'Weather', 'Electricity'],
                        high_dim_train_batch_size=32, high_dim_train_sample_variables=16,
                        high_dim_eval_channel_chunk_size=32,
                        Traffic_Electricity_eval_batch_size=16),
                    result_policy='Save all completed metrics and seed aggregates, including unchanged or worse results; no test-driven tuning or seed filtering.',
                    boundary_population='All variables at three fixed test origins per seed; diagnostic, not the full test population.',
                    resource_policy='One job per idle GPU, no other compute processes, >=12 GiB free and <=10% utilization on two successive polls.')
    atomic_json(root / 'jobs.json', jobs)
    atomic_json(root / 'protocol.json', protocol)
    (root / 'workers').mkdir(exist_ok=True)
    atomic_json(root / 'progress.json', dict(status='prepared', completed=0, total=len(jobs)))


def verify(root, with_data=True):
    protocol = read(root / 'protocol.json')
    assert source_manifest() == protocol['source'], 'Core source changed during frozen study'
    for group in ['drivers', 'reference_configs'] + (['data'] if with_data else []):
        for name, digest in protocol[group].items():
            assert sha256(REPO / name) == digest, name
    assert sha256(protocol['selection_file']) == protocol['selection_sha256']
    return protocol


def config_for(job):
    cfg = copy.deepcopy(read(REPO / job['reference_config'])['config'])
    cfg['training']['epochs'] = 30 if job['dataset'].startswith('ETT') else 10
    cfg['runtime'].update(device='cuda:0', torch_threads=3, num_workers=0)
    cfg['visualization']['enabled'] = False
    if job['dataset'] in ('Traffic', 'Weather', 'Electricity'):
        cfg['training'].update(channel_policy='sample', channel_sample_size=16, batch_size=32)
        cfg['evaluation'].update(channel_policy='chunk', channel_chunk_size=32)
        if job['dataset'] in ('Traffic', 'Electricity'):
            cfg['evaluation']['batch_size'] = 16
    cfg['reviewer_extension'] = dict(job=job, calibration_weight=1.0, temperature=0.1,
                                    fresh_matched_control=True, test_used_for_selection=False)
    return cfg


def completed_record(root, job):
    run = run_path(root, job)
    file = run / 'complete.json'
    if not file.exists():
        return None
    record = read(file)
    assert record['job'] == job
    for name, digest in record['artifacts'].items():
        assert sha256(run / name) == digest, str(run / name)
    return record


def job_available(root, job):
    """A restarted controller must not duplicate a surviving worker."""
    run = run_path(root, job)
    run.mkdir(parents=True, exist_ok=True)
    with (run / 'job.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


def run_job(root, job):
    import torch
    from utils.seed import set_seed
    from utils.model_registry import build_model
    from utils.logger import create_logger
    from data_provider.data_factory import build_data_bundle
    from engine.trainer import Trainer
    from engine.checkpoint import load_checkpoint
    from scripts.paper_resume_training import fit_with_resume
    from scripts.reviewer_components import install_interior_grid, CalibrationObjective, ObjectiveLoggingLoader
    from scripts.reviewer_extension_metrics import evaluate_extended, boundary_diagnostics_extended

    verify(root)
    if completed_record(root, job) is not None:
        return
    run = run_path(root, job)
    run.mkdir(parents=True, exist_ok=True)
    set_seed(job['seed'])
    torch.set_num_threads(3)
    cfg = config_for(job)
    bundle = build_data_bundle(cfg, job['dataset'], job['horizon'])
    cfg['data_scaler'] = bundle.scaler.state_dict()
    cfg['feature_columns'] = bundle.feature_columns
    model = build_model(cfg, job['horizon'], bundle.n_vars)
    # Patching the grid and constructing the objective consume no random numbers.
    initial_signature = __import__('hashlib').sha256()
    for name, tensor in model.state_dict().items():
        initial_signature.update(name.encode())
        initial_signature.update(tensor.detach().cpu().numpy().tobytes())
    if job['variant'] == 'interior_grid':
        install_interior_grid(model)
    device = torch.device('cuda:0')
    model.to(device)
    resolved = dict(job=job, config=cfg, split_bounds=bundle.split_bounds,
                    feature_columns=bundle.feature_columns, n_vars=bundle.n_vars,
                    scaler=bundle.scaler.state_dict(), initial_state_sha256=initial_signature.hexdigest(),
                    core_source_sha256=__import__('hashlib').sha256(json.dumps(source_manifest(), sort_keys=True).encode()).hexdigest())
    resolved = json_normalized(resolved)
    if (run / 'resolved_config.json').exists():
        assert read(run / 'resolved_config.json') == resolved, 'Resume configuration changed'
    else:
        atomic_json(run / 'resolved_config.json', resolved)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['training']['learning_rate'],
                                  weight_decay=cfg['training']['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=.5, patience=2, min_lr=1e-6)
    objective = CalibrationObjective(1.0, .1) if job['variant'] == 'calibration' else None
    trainer = Trainer(model, optimizer, scheduler, device, cfg, run, create_logger(run / 'train.log'), train_objective=objective)
    train_loader = bundle.train_loader
    if objective is not None:
        if (run / 'best_checkpoint.pt').exists():
            objective.epoch = int(torch.load(run / 'best_checkpoint.pt', map_location='cpu', weights_only=False)['epoch'])
        train_loader = ObjectiveLoggingLoader(train_loader, objective, run)
    checkpoint_file, best, elapsed = fit_with_resume(trainer, train_loader, bundle.val_loader, job['seed'])
    checkpoint = load_checkpoint(checkpoint_file, model, map_location=device)
    metrics = evaluate_extended(model, bundle.test_loader, device, bundle, run, chunk_size=32)
    diagnostics = boundary_diagnostics_extended(model, bundle, device, run, chunk_size=32)
    record = dict(job=job, metrics=metrics, diagnostics=diagnostics, best_val=float(best),
                  best_epoch=int(checkpoint['epoch']), training_seconds=float(elapsed),
                  initial_state_sha256=resolved['initial_state_sha256'], test_used_for_selection=False,
                  gpu_name=torch.cuda.get_device_name(0))
    files = ['best_checkpoint.pt', 'resolved_config.json', 'training_history.csv', 'metrics.json',
             'horizon_metrics.csv', 'quantile_calibration.npz', 'attention_diagnostics.json']
    if (run / 'objective_components.csv').exists():
        files.append('objective_components.csv')
    record['artifacts'] = {name: sha256(run / name) for name in files}
    verify(root)
    atomic_json(run / 'complete.json', record)


def aggregate(root):
    import pandas as pd
    jobs = read(root / 'jobs.json')
    rows, records = [], []
    for job in jobs:
        file = run_path(root, job) / 'complete.json'
        if not file.exists():
            continue
        record = read(file)
        assert record['job'] == job
        records.append(record)
        rows.append(dict(job, **record['metrics'], **{k: v for k, v in record['diagnostics'].items() if isinstance(v, (int, float))},
                         initial_state_sha256=record['initial_state_sha256']))
    if not rows:
        return 0
    frame = pd.DataFrame(rows)
    frame.to_csv(root / 'runs.csv', index=False)
    groups = []
    for (dataset, horizon, variant), group in frame.groupby(['dataset', 'horizon', 'variant']):
        if len(group) != 3 or set(group.seed) != set(SEEDS):
            continue
        row = dict(dataset=dataset, horizon=int(horizon), variant=variant, n_seeds=3)
        for key in group.select_dtypes(include='number').columns:
            if key in ('id', 'horizon', 'seed'):
                continue
            row[key + '_mean'] = float(group[key].mean())
            row[key + '_std'] = float(group[key].std(ddof=1))
        groups.append(row)
    if groups:
        aggregate_frame = pd.DataFrame(groups)
        aggregate_frame.to_csv(root / 'aggregates.csv', index=False)
        indexed = {(r['dataset'], r['horizon'], r['variant']): r for r in groups}
        comparisons = []
        directions = {'QuantileLoss_standardized': 'lower', 'ACE': 'lower',
                      'NormalizedWinkler90': 'lower', 'PICP90': 'closer_to_0.9',
                      'boundary_rate': 'lower'}
        for (dataset, horizon, variant), row in indexed.items():
            baseline = indexed.get((dataset, horizon, 'default'))
            if variant == 'default' or baseline is None:
                continue
            for metric, direction in directions.items():
                a, b = baseline[metric + '_mean'], row[metric + '_mean']
                improvement = abs(a - .9) - abs(b - .9) if direction == 'closer_to_0.9' else a - b
                comparisons.append(dict(dataset=dataset, horizon=horizon, variant=variant,
                    metric=metric, direction=direction, default_mean=a,
                    default_std=baseline[metric + '_std'], variant_mean=b,
                    variant_std=row[metric + '_std'], improvement=improvement,
                    improved=improvement > 0, seeds=3))
        if comparisons:
            comparison_frame = pd.DataFrame(comparisons)
            comparison_frame.to_csv(root / 'paired_comparisons.csv', index=False)
            comparison_frame[comparison_frame.improved].to_csv(root / 'improved_metrics.csv', index=False)
    # Matched conditions must start from byte-identical weights within each seed.
    for _, group in frame.groupby(['dataset', 'horizon', 'seed']):
        assert group.initial_state_sha256.nunique() == 1, 'Unmatched initialization'
    atomic_json(root / 'records.json', records)
    return len(rows)


def gpu_inventory():
    text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
    occupied = set(line.split(',')[0].strip() for line in processes.splitlines() if ',' in line)
    rows = []
    for line in text.splitlines():
        index, uuid, free, utilization = [part.strip() for part in line.split(',')]
        rows.append(dict(index=int(index), uuid=uuid, free_mib=int(free), utilization=int(utilization),
                         has_compute_process=uuid in occupied))
    return rows


def required_free_mib(root, job):
    """Keep the training recipe fixed; allow smaller evaluation-only jobs."""
    run = run_path(root, job)
    history = run / 'training_history.csv'
    cap = 30 if job['dataset'].startswith('ETT') else 10
    if (run / 'best_checkpoint.pt').exists() and history.exists():
        try:
            rows = list(csv.DictReader(history.open()))
            if rows and int(rows[-1]['epoch']) >= cap:
                return 6144
        except (ValueError, KeyError, TypeError):
            pass
    return 12288


def controller(root, poll_seconds=20, shared_gpus=()):
    prepare(root)
    lock = (root / 'controller.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('An extension controller is already running.', flush=True)
        return
    shared_gpus = set(shared_gpus)
    atomic_json(root / 'controller.json', dict(pid=os.getpid(), python=sys.executable,
                started=time.time(), shared_gpus=sorted(shared_gpus)))
    jobs = read(root / 'jobs.json')
    active, stable, failed = {}, {}, set()
    while True:
        for gpu, item in list(active.items()):
            proc, job, stream = item
            code = proc.poll()
            if code is None:
                continue
            stream.close()
            del active[gpu]
            if code:
                failed.add(job['id'])
                atomic_json(run_path(root, job) / 'failure.json', dict(job=job, returncode=code, log=str(root / 'workers' / ('job_%03d.log' % job['id']))))
        done = aggregate(root)
        if done == len(jobs):
            verify(root)
            atomic_json(root / 'progress.json', dict(status='complete', completed=done, total=len(jobs), failed=[]))
            return
        running = {item[1]['id'] for item in active.values()}
        pending = [j for j in jobs if j['id'] not in running and j['id'] not in failed
                   and not (run_path(root, j) / 'complete.json').exists() and job_available(root, j)]
        inventory = gpu_inventory()
        for row in inventory:
            gpu = row['index']
            eligible = gpu not in active and row['free_mib'] >= 6144 and (
                gpu in shared_gpus or (not row['has_compute_process'] and row['utilization'] <= 10))
            stable[gpu] = stable.get(gpu, 0) + 1 if eligible else 0
            fitting = [job for job in pending if row['free_mib'] >= required_free_mib(root, job)]
            if stable[gpu] < 2 or not fitting:
                continue
            verify(root, with_data=False)
            refreshed = next(item for item in gpu_inventory() if item['uuid'] == row['uuid'])
            job = fitting[0]
            if refreshed['free_mib'] < required_free_mib(root, job) or (
                gpu not in shared_gpus and (refreshed['has_compute_process'] or refreshed['utilization'] > 10)):
                stable[gpu] = 0
                continue
            pending.remove(job)
            env = os.environ.copy()
            env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=row['uuid'], OMP_NUM_THREADS='3', MKL_NUM_THREADS='3', PYTHONUNBUFFERED='1')
            stream = (root / 'workers' / ('job_%03d.log' % job['id'])).open('a')
            proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--root', str(root), '--job-id', str(job['id'])], cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT)
            active[gpu] = proc, job, stream
            atomic_json(root / 'workers' / ('gpu%d.json' % gpu), dict(pid=proc.pid, job=job, status='running'))
            print('Started job %d on GPU %d: %s' % (job['id'], gpu, job), flush=True)
        waiting_status = 'waiting_for_gpu_memory' if shared_gpus else 'waiting_for_idle_gpu'
        status = 'running' if active else ('failed' if failed and not pending else waiting_status)
        atomic_json(root / 'progress.json', dict(status=status, completed=done, total=len(jobs),
                    running=[dict(gpu=gpu, pid=item[0].pid, job=item[1]) for gpu, item in active.items()],
                    pending=len(pending), failed=sorted(failed), shared_gpus=sorted(shared_gpus),
                    gpu_inventory=inventory, updated=time.time()))
        if failed and not active and not pending:
            raise RuntimeError('Study has failed jobs; inspect failure.json and worker logs before restarting.')
        time.sleep(poll_seconds)


def main():
    os.chdir(REPO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--aggregate-only', action='store_true')
    parser.add_argument('--job-id', type=int)
    parser.add_argument('--shared-gpus', type=int, nargs='*', default=[],
                        help='Explicitly authorized GPUs that may share with existing tasks when memory is sufficient.')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.prepare_only:
        prepare(root)
        print('Prepared %d jobs.' % len(read(root / 'jobs.json')))
    elif args.aggregate_only:
        print('Completed:', aggregate(root))
    elif args.job_id is not None:
        job = read(root / 'jobs.json')[args.job_id]
        run = run_path(root, job)
        run.mkdir(parents=True, exist_ok=True)
        with (run / 'job.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print('Job already claimed by another worker.', flush=True)
                return
            try:
                run_job(root, job)
            except BaseException:
                print(traceback.format_exc(), flush=True)
                raise
    else:
        try:
            controller(root, shared_gpus=args.shared_gpus)
        except Exception as error:
            previous = read(root / 'progress.json') if (root / 'progress.json').exists() else {}
            atomic_json(root / 'progress.json', dict(previous, status='failed', error=str(error), updated=time.time()))
            raise


if __name__ == '__main__':
    main()
