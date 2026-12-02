"""Add at most one memory-admitted worker per GPU beside the main controller."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts import extend_boundary_calibration as study
from utils.provenance import atomic_json

DRIVER = REPO / 'scripts/extend_boundary_calibration.py'
EXTRA_ENV = 'HDA_BOUNDARY_CALIBRATION_EXTRA_ROOT'


def _argument(args, name, default=None):
    for i, token in enumerate(args):
        if token == name and i + 1 < len(args):
            return args[i + 1]
        if token.startswith(name + '='):
            return token.split('=', 1)[1]
    return default


def scan_workers(root, inventory, proc_root=Path('/proc')):
    """Count Python workers before they acquire a CUDA context or job lock."""
    mapping = {str(row['index']): row['uuid'] for row in inventory}
    mapping.update({row['uuid']: row['uuid'] for row in inventory})
    workers = []
    for process in Path(proc_root).iterdir():
        if not process.name.isdigit():
            continue
        try:
            args = [part.decode(errors='replace') for part in (process / 'cmdline').read_bytes().split(b'\0') if part]
            if not any(Path(arg).name == DRIVER.name for arg in args):
                continue
            job_id = _argument(args, '--job-id')
            if job_id is None:
                continue
            worker_root = Path(_argument(args, '--root', str(study.DEFAULT_ROOT))).resolve()
            if worker_root != Path(root).resolve():
                continue
            env = {}
            try:
                for part in (process / 'environ').read_bytes().split(b'\0'):
                    if b'=' in part:
                        key, value = part.split(b'=', 1)
                        env[key.decode(errors='replace')] = value.decode(errors='replace')
            except (PermissionError, FileNotFoundError, ProcessLookupError):
                pass
            visible = env.get('CUDA_VISIBLE_DEVICES', '').split(',')
            gpu_uuid = mapping.get(visible[0]) if len(visible) == 1 else None
            if gpu_uuid is None and len(visible) == 1 and visible[0].startswith('GPU-'):
                matches = [row['uuid'] for row in inventory if row['uuid'].startswith(visible[0])]
                gpu_uuid = matches[0] if len(matches) == 1 else None
            workers.append(dict(pid=int(process.name), job_id=int(job_id), gpu_uuid=gpu_uuid,
                                extra=env.get(EXTRA_ENV) == str(Path(root).resolve())))
        except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError, OSError):
            continue
    return workers


def pending_jobs(root, jobs, workers, attempted=()):
    active_ids = {worker['job_id'] for worker in workers}
    excluded = active_ids | set(attempted)
    return [job for job in jobs if job['id'] not in excluded
            and not (study.run_path(root, job) / 'complete.json').exists()
            and study.job_available(root, job)]


def gpu_can_admit(row, workers, required, local_extra=False):
    # An unreadable environment means the process cannot safely be assigned to
    # a GPU; wait instead of accidentally exceeding the concurrency limit.
    if any(worker['gpu_uuid'] is None for worker in workers):
        return False
    on_gpu = [worker for worker in workers if worker['gpu_uuid'] == row['uuid']]
    return (len(on_gpu) < 2 and not local_extra and not any(w['extra'] for w in on_gpu)
            and row['free_mib'] >= required)


def run(root, poll_seconds=20, gpu_indices=None, inspect_only=False):
    root = Path(root).resolve()
    study.verify(root, with_data=False)
    jobs = study.read(root / 'jobs.json')
    directory = root / 'extra_workers'
    directory.mkdir(exist_ok=True)
    if inspect_only:
        inventory = study.gpu_inventory()
        workers = scan_workers(root, inventory)
        import json
        print(json.dumps(dict(workers=workers, pending=len(pending_jobs(root, jobs, workers)),
                              gpu_inventory=inventory), indent=2))
        return
    lock = (directory / 'controller.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('An extra-worker controller is already running')
    attempts_file = directory / 'attempts.json'
    attempts = study.read(attempts_file) if attempts_file.exists() else {}
    active, stability = {}, {}
    while True:
        inventory = study.gpu_inventory()
        workers = scan_workers(root, inventory)
        observed_pids = {worker['pid'] for worker in workers}
        for gpu_uuid, item in list(active.items()):
            process, job, stream = item
            result = process.poll()
            if result is None:
                # Reserve newly started children even before /proc exposes the
                # Python worker command line to the next controller poll.
                if process.pid not in observed_pids:
                    workers.append(dict(pid=process.pid, job_id=job['id'], gpu_uuid=gpu_uuid, extra=True))
                continue
            stream.close()
            del active[gpu_uuid]
            completed = (study.run_path(root, job) / 'complete.json').exists()
            attempts[str(job['id'])].update(status='complete' if completed else 'failed', returncode=result,
                                            finished=time.time())
            atomic_json(attempts_file, attempts)
        for job_id, attempt in attempts.items():
            if attempt['status'] == 'running' and attempt['pid'] not in {worker['pid'] for worker in workers}:
                completed = (study.run_path(root, jobs[int(job_id)]) / 'complete.json').exists()
                attempt.update(status='complete' if completed else 'failed', finished=time.time(),
                               note='Prior worker is no longer present; no automatic retry.')
                atomic_json(attempts_file, attempts)
        completed = sum((study.run_path(root, job) / 'complete.json').exists() for job in jobs)
        if completed == len(jobs):
            atomic_json(root / 'extra_progress.json', dict(status='complete', completed=completed,
                                                         total=len(jobs), updated=time.time()))
            return
        pending = pending_jobs(root, jobs, workers, attempted={int(job_id) for job_id in attempts})
        for row in inventory:
            if gpu_indices is not None and row['index'] not in gpu_indices:
                continue
            uuid = row['uuid']
            for required in (6144, 12288):
                key = (uuid, required)
                eligible = gpu_can_admit(row, workers, required, local_extra=uuid in active)
                stability[key] = stability.get(key, 0) + 1 if eligible else 0
            fitting = [job for job in pending if stability[(uuid, study.required_free_mib(root, job))] >= 2]
            if not fitting:
                continue
            study.verify(root, with_data=False)
            refreshed_inventory = study.gpu_inventory()
            refreshed_workers = scan_workers(root, refreshed_inventory)
            refreshed = next(item for item in refreshed_inventory if item['uuid'] == uuid)
            job = fitting[0]
            if (not gpu_can_admit(refreshed, refreshed_workers, study.required_free_mib(root, job), uuid in active)
                    or job['id'] not in {item['id'] for item in pending_jobs(root, [job], refreshed_workers, {int(key) for key in attempts})}):
                stability[(uuid, 6144)] = stability[(uuid, 12288)] = 0
                continue
            env = os.environ.copy()
            env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS='3',
                       MKL_NUM_THREADS='3', PYTHONUNBUFFERED='1', **{EXTRA_ENV: str(root)})
            log_file = directory / ('job_%03d.log' % job['id'])
            stream = log_file.open('a')
            try:
                process = subprocess.Popen([sys.executable, str(DRIVER), '--root', str(root), '--job-id', str(job['id'])],
                                           cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT)
            except Exception:
                stream.close()
                raise
            active[uuid] = process, job, stream
            attempts[str(job['id'])] = dict(pid=process.pid, gpu_uuid=uuid, gpu=row['index'], status='running',
                                           started=time.time(), required_free_mib=study.required_free_mib(root, job), log=str(log_file))
            atomic_json(attempts_file, attempts)
            pending.remove(job)
            workers.append(dict(pid=process.pid, job_id=job['id'], gpu_uuid=uuid, extra=True))
            stability[(uuid, 6144)] = stability[(uuid, 12288)] = 0
            print(f"Extra worker job {job['id']} on GPU {row['index']} ({uuid}), PID {process.pid}", flush=True)
        atomic_json(root / 'extra_progress.json', dict(status='running' if active else 'waiting_for_gpu_memory',
                    completed=completed, total=len(jobs), workers=workers, pending=len(pending),
                    failed=[int(key) for key, attempt in attempts.items() if attempt['status'] == 'failed'],
                    gpu_inventory=inventory, updated=time.time()))
        time.sleep(poll_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=study.DEFAULT_ROOT)
    parser.add_argument('--poll-seconds', type=float, default=20)
    parser.add_argument('--gpus', type=int, nargs='+')
    parser.add_argument('--inspect-only', action='store_true')
    args = parser.parse_args()
    if args.poll_seconds <= 0:
        parser.error('--poll-seconds must be positive')
    try:
        run(args.root, args.poll_seconds, set(args.gpus) if args.gpus is not None else None, args.inspect_only)
    except Exception as error:
        atomic_json(args.root / 'extra_progress.json', dict(status='failed', error=str(error),
                                                         traceback=traceback.format_exc(), updated=time.time()))
        raise


if __name__ == '__main__':
    main()
