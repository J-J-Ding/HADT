"""Finish the fixed experiment matrix, then publish its reviewed improvement summary."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.extend_boundary_calibration import DEFAULT_ROOT, controller, read
from utils.provenance import atomic_json


def run(root, shared_gpus):
    root.mkdir(parents=True, exist_ok=True)
    state_file = root / 'pipeline.json'

    def status(stage, **extra):
        atomic_json(state_file, dict(stage=stage, updated=time.time(), **extra))

    try:
        status('training')
        controller(root, shared_gpus=shared_gpus)
        progress = read(root / 'progress.json')
        if progress.get('status') != 'complete' or progress['completed'] != progress['total']:
            raise RuntimeError('The experiment matrix is not complete; publication is deferred.')
        status('publishing', completed=progress['completed'])
        subprocess.run([sys.executable, str(REPO / 'scripts/publish_boundary_calibration_extension.py'),
                        '--root', str(root), '--publish'], cwd=REPO, check=True)
        paths = ['HADT_NQ_ICCRD2027_LaTeX/main.tex', 'HADT_NQ_ICCRD2027_LaTeX/main.pdf']
        changed = subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', *paths], cwd=REPO)
        if changed.returncode not in (0, 1):
            raise RuntimeError('Unable to inspect manuscript changes for publication.')
        if changed.returncode == 1:
            status('committing', completed=progress['completed'])
            # --only confines the commit to the manuscript, preserving other staged work.
            subprocess.run(['git', 'commit', '--only', '-m',
                            'paper: report completed boundary and calibration extension', '--', *paths],
                           cwd=REPO, check=True)
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
        status('pushing', completed=progress['completed'], commit=commit)
        subprocess.run(['git', 'push', 'origin', 'main'], cwd=REPO, check=True)
        status('complete', completed=progress['completed'], commit=commit)
    except Exception as error:
        previous = read(state_file) if state_file.exists() else {}
        atomic_json(state_file, dict(previous, failed_stage=previous.get('stage'),
                    stage='failed', error=str(error), updated=time.time()))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--shared-gpus', type=int, nargs='*', default=[])
    args = parser.parse_args()
    run(args.root.resolve(), args.shared_gpus)


if __name__ == '__main__':
    main()
