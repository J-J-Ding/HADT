"""Half-hourly local watchdog for training and verified manuscript publication."""
import argparse
import collections
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts import extend_boundary_calibration as study
from scripts.run_boundary_calibration_extra_workers import scan_workers
from utils.provenance import atomic_json

MAIN_UNIT = 'hda-boundary-calibration-20261202.service'
EXTRA_UNIT = 'hda-boundary-calibration-extra-20261202.service'
TIMER_UNIT = 'hda-boundary-calibration-monitor-20261202.timer'


def optional_json(path):
    try:
        return study.read(path)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def publication_finished(completed, total, pipeline, publication):
    return (total == 252 and completed == total and pipeline.get('stage') == 'complete'
            and publication.get('status') == 'success' and bool(pipeline.get('commit')))


def service_state(name):
    result = subprocess.run(['systemctl', '--user', 'show', name, '-p', 'ActiveState', '-p', 'SubState', '-p', 'MainPID'],
                            capture_output=True, text=True, timeout=15)
    values = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
    values['query_returncode'] = result.returncode
    return values


def check(root=study.DEFAULT_ROOT, repair=True, stop_finished_timer=True):
    root = Path(root).resolve()
    directory = root / 'monitor'
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory / 'check.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    jobs = study.read(root / 'jobs.json')
    if len(jobs) != 252:
        raise RuntimeError('Unexpected registered experiment matrix')
    counts = collections.Counter()
    invalid = []
    for job in jobs:
        file = study.run_path(root, job) / 'complete.json'
        if not file.exists():
            continue
        record = optional_json(file)
        if record.get('job') != job:
            invalid.append(job['id'])
        else:
            counts[job['dataset']] += 1
    completed, total = sum(counts.values()), len(jobs)
    pipeline = optional_json(root / 'pipeline.json')
    publication = optional_json(root / 'publication.json')
    finished = publication_finished(completed, total, pipeline, publication) and not invalid
    inventory, workers, errors = [], [], []
    if not finished:
        try:
            inventory = study.gpu_inventory()
            workers = scan_workers(root, inventory)
        except Exception as error:
            errors.append('GPU/process query: ' + str(error))
    units, actions = {}, []
    for unit in [MAIN_UNIT, EXTRA_UNIT]:
        state = service_state(unit)
        units[unit] = state
        needed = (unit == MAIN_UNIT and not finished) or (unit == EXTRA_UNIT and completed < total)
        if repair and needed and state.get('ActiveState') not in ('active', 'activating', 'reloading'):
            result = subprocess.run(['systemctl', '--user', 'start', unit], capture_output=True, text=True, timeout=30)
            actions.append(dict(action='start', unit=unit, returncode=result.returncode))
            if result.returncode:
                errors.append(result.stderr.strip())
    previous = optional_json(directory / 'latest.json')
    now = time.time()
    progress_time = now if previous.get('completed') != completed else previous.get('last_completion_change_unix', now)
    stamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
    report = dict(checked_at=stamp, checked_unix=now, completed=completed, total=total,
                  remaining=total-completed, percentage=round(100*completed/total, 2),
                  by_dataset={dataset: counts[dataset] for dataset in study.DATASETS},
                  active_workers=workers, gpu_inventory=inventory, services=units,
                  pipeline=pipeline, publication_status=publication.get('status'),
                  finished=finished, invalid_completion_records=invalid, errors=errors,
                  actions=actions, last_completion_change_unix=progress_time,
                  minutes_without_new_completion=round((now-progress_time)/60, 1),
                  note='Long training/evaluation can run without a new complete.json; active workers are not killed for slow progress.')
    atomic_json(directory / 'latest.json', report)
    with (directory / 'history.jsonl').open('a') as stream:
        stream.write(json.dumps(report, ensure_ascii=False) + '\n')
    lines = ['# 实验监控', '', '检查时间：' + stamp,
             f'已完成：{completed}/{total}（{report["percentage"]}%）；剩余：{total-completed}。',
             f'当前研究进程数：{len(workers)}；自动流程阶段：{pipeline.get("stage", "尚无状态")}。', '',
             '| 数据集 | 已完成 / 36 |', '|---|---:|']
    lines += [f'| {dataset} | {counts[dataset]} / 36 |' for dataset in study.DATASETS]
    lines += ['', '论文已完成更新、编译及推送。' if finished else '全量实验及论文更新流程仍在进行。']
    if actions:
        lines += ['', '本次恢复操作：' + json.dumps(actions, ensure_ascii=False)]
    if errors or invalid:
        lines += ['', '需检查：' + json.dumps(dict(errors=errors, invalid_records=invalid), ensure_ascii=False)]
    (directory / 'latest.md').write_text('\n'.join(lines) + '\n')
    if finished and stop_finished_timer:
        subprocess.run(['systemctl', '--user', 'disable', '--now', TIMER_UNIT], capture_output=True, text=True, timeout=30)
    lock.close()
    print(json.dumps({key: report[key] for key in ['checked_at', 'completed', 'total', 'remaining', 'finished', 'actions', 'errors']}, ensure_ascii=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=study.DEFAULT_ROOT)
    parser.add_argument('--read-only', action='store_true')
    args = parser.parse_args()
    check(args.root, repair=not args.read_only, stop_finished_timer=not args.read_only)


if __name__ == '__main__':
    main()
