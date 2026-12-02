"""Preview selected extension comparisons; publish only a verified 252-run study."""
import argparse
import csv
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts import extend_boundary_calibration as study
from utils.provenance import atomic_json, sha256

PAPER = REPO / 'HADT_NQ_ICCRD2027_LaTeX'
SECTION = r'\subsection{Reference-Grid Boundaries and Calibration}'
CONCLUSION = r'\section{Conclusion}'
PINBALL = 'QuantileLoss_standardized'


def reduction(default, variant):
    if default <= 0 or not math.isfinite(default) or not math.isfinite(variant):
        raise ValueError('Reduction requires a finite positive default and finite variant')
    return 100.0 * (default - variant) / default


def load_aggregates(path):
    """Only complete three-seed groups can enter a preview or publication."""
    rows = []
    with Path(path).open(newline='') as stream:
        for source in csv.DictReader(stream):
            if int(float(source['n_seeds'])) != 3 or float(source['n_seeds']) != 3:
                continue
            row = dict(source)
            row['horizon'] = int(source['horizon'])
            row['n_seeds'] = 3
            for key, value in source.items():
                if key.endswith(('_mean', '_std')):
                    row[key] = float(value)
                    if not math.isfinite(row[key]):
                        raise ValueError(f'Non-finite aggregate {key}')
            if row['dataset'] not in study.DATASETS or row['horizon'] not in study.HORIZONS or row['variant'] not in study.VARIANTS:
                raise ValueError('Unexpected aggregate condition')
            rows.append(row)
    keys = [(r['dataset'], r['horizon'], r['variant']) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate aggregate condition')
    return rows


def select_comparisons(rows):
    indexed = {(r['dataset'], r['horizon'], r['variant']): r for r in rows}
    counts = dict(grid_pairs=0, calibration_pairs=0, grid_boundary_improved=0,
                  grid_pinball_improved=0, calibration_ace_improved=0)
    selected = []
    for dataset in study.DATASETS:
        grid_candidates, calibration_candidates = [], []
        for horizon in study.HORIZONS:
            default = indexed.get((dataset, horizon, 'default'))
            if default is None:
                continue
            grid = indexed.get((dataset, horizon, 'interior_grid'))
            if grid is not None:
                counts['grid_pairs'] += 1
                counts['grid_boundary_improved'] += int(grid['boundary_rate_mean'] < default['boundary_rate_mean'])
                gain = reduction(default[PINBALL + '_mean'], grid[PINBALL + '_mean'])
                counts['grid_pinball_improved'] += int(gain > 0)
                if gain > 0:
                    grid_candidates.append(dict(study='Interior grid', dataset=dataset, horizon=horizon,
                                                metric=PINBALL, default=default, variant=grid, reduction=gain))
            calibration = indexed.get((dataset, horizon, 'calibration'))
            if calibration is not None:
                counts['calibration_pairs'] += 1
                ace_gain = reduction(default['ACE_mean'], calibration['ACE_mean'])
                pinball_gain = reduction(default[PINBALL + '_mean'], calibration[PINBALL + '_mean'])
                counts['calibration_ace_improved'] += int(ace_gain > 0)
                if ace_gain > 0 and pinball_gain > 0:
                    calibration_candidates.append(dict(study='Calibration', dataset=dataset, horizon=horizon,
                                                       metric='ACE', default=default, variant=calibration,
                                                       reduction=ace_gain, pinball_reduction=pinball_gain))
        if grid_candidates:
            selected.append(max(grid_candidates, key=lambda row: (row['reduction'], -row['horizon'])))
        if calibration_candidates:
            selected.append(max(calibration_candidates, key=lambda row: (row['reduction'], -row['horizon'])))
    selected.sort(key=lambda row: (row['study'] != 'Interior grid', study.DATASETS.index(row['dataset'])))
    return dict(selected=selected, counts=counts,
                complete_matrix=(len(indexed) == 84 and counts['grid_pairs'] == 28 and counts['calibration_pairs'] == 28),
                selection_rule='Per dataset: largest relative pinball reduction for interior grid; largest relative ACE reduction among calibration horizons improving both ACE and pinball; ties use shorter horizon.')


def _cell(row, metric, bold=False):
    mean, sd = row[metric + '_mean'], row[metric + '_std']
    if sd < 0:
        raise ValueError('Negative sample standard deviation')
    a, b = f'{mean:.5f}', f'{sd:.5f}'
    if bold:
        a, b = r'\textbf{' + a + '}', r'\textbf{' + b + '}'
    return a + r'$\pm$' + b


def render_section(audit):
    count = audit['counts']
    population = 'Across all 28 dataset--horizon settings' if audit['complete_matrix'] else 'Among currently complete matched settings'
    paragraph = (
        population + ', moving the reference grid from $[0,N-1]$ to $[0.5,N-1.5]$ reduces '
        f"boundary-hit rates in {count['grid_boundary_improved']} of {count['grid_pairs']} settings and pinball loss in {count['grid_pinball_improved']} of {count['grid_pairs']} settings. "
        'Boundary diagnostics cover all variables at three fixed test origins per seed. '
        'Calibration regularization uses a squared sigmoid-smoothed quantile-coverage penalty with weight 1.0 and temperature 0.1; '
        'Average calibration error (ACE) measures the mean absolute coverage deviation across variables and quantile levels; '
        f"the regularizer reduces ACE in {count['calibration_ace_improved']} of {count['calibration_pairs']} settings. "
        'All variants are retrained against fresh default controls with matched initialization and training budgets.'
    )
    selection = (
        r'Table~\ref{tab:boundary-calibration} presents selected comparisons, each averaged over three seeds. '
        'For each dataset, the interior-grid comparison uses the horizon with the largest relative pinball reduction. '
        'Calibration comparisons are restricted to horizons improving both ACE and pinball, selecting the largest relative ACE reduction per dataset.'
    )
    gains = [row['pinball_reduction'] for row in audit['selected'] if row['study'] == 'Calibration']
    if gains:
        selection += f' In these selected calibration settings, pinball loss decreases by {min(gains):.2f}\\%--{max(gains):.2f}\\%.'
    lines = [SECTION, paragraph, '', selection, '', r'\begin{table*}[t]', r'\centering\small',
             r'\caption{Selected improvements over matched default controls (mean $\pm$ SD, three seeds).}',
             r'\label{tab:boundary-calibration}', r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lll l rr r@{}}', r'\toprule',
             r'Study & Dataset & $H$ & Metric & Default & Variant & Reduction (\%) \\', r'\midrule']
    for row in audit['selected']:
        label = 'Pinball' if row['metric'] == PINBALL else 'ACE'
        lines.append(' & '.join([row['study'], row['dataset'], str(row['horizon']), label,
                                 _cell(row['default'], row['metric']), _cell(row['variant'], row['metric'], True),
                                 f"{row['reduction']:.2f}"]) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular*}', r'\end{table*}', '']
    return '\n'.join(lines) + '\n'


def replace_section(source, section):
    if source.count(SECTION) != 1 or source.count(CONCLUSION) != 1:
        raise ValueError('Expected exactly one target subsection and Conclusion')
    start = source.index(SECTION)
    end = source.index(CONCLUSION, start)
    return source[:start] + section + source[end:]


def validate_complete_study(root):
    """Verify every registered result and reconcile the CSV with its records."""
    study.verify(root)
    jobs = study.read(root / 'jobs.json')
    expected = set(itertools.product(study.DATASETS, study.HORIZONS, study.SEEDS, study.VARIANTS))
    keys = [(j['dataset'], j['horizon'], j['seed'], j['variant']) for j in jobs]
    if len(jobs) != 252 or set(keys) != expected or len(set(keys)) != 252:
        raise RuntimeError('Publication requires the registered 252-run matrix')
    records = []
    for job in jobs:
        record = study.completed_record(root, job)
        if record is None:
            raise RuntimeError(f"Study incomplete; job {job['id']} has no complete record")
        records.append(record)
    for dataset, horizon, seed in itertools.product(study.DATASETS, study.HORIZONS, study.SEEDS):
        group = [r for r in records if (r['job']['dataset'], r['job']['horizon'], r['job']['seed']) == (dataset, horizon, seed)]
        if len({r['initial_state_sha256'] for r in group}) != 1:
            raise RuntimeError('Variant initialization does not match')
    rows = load_aggregates(root / 'aggregates.csv')
    if len(rows) != 84:
        raise RuntimeError('Expected 84 complete three-seed aggregate groups')
    for row in rows:
        group = [r for r in records if all(r['job'][k] == row[k] for k in ('dataset', 'horizon', 'variant'))]
        for metric in (PINBALL, 'ACE', 'boundary_rate'):
            values = [float(r['diagnostics' if metric == 'boundary_rate' else 'metrics'][metric]) for r in group]
            mean = sum(values) / 3
            sd = math.sqrt(sum((v - mean) ** 2 for v in values) / 2)
            for suffix, value in [('_mean', mean), ('_std', sd)]:
                if not math.isclose(row[metric + suffix], value, rel_tol=1e-10, abs_tol=1e-12):
                    raise RuntimeError('Aggregates are stale or inconsistent with completed records')
    return rows


def _compile(candidate, paper, destination):
    engine = os.environ.get('TECTONIC_BIN') or str(REPO / '.tools/tectonic/tectonic')
    if not Path(engine).is_file():
        engine = shutil.which('tectonic')
    if not engine:
        raise RuntimeError('Tectonic executable not found')
    with tempfile.TemporaryDirectory(prefix='hda-extension-publish-') as temporary:
        staging = Path(temporary) / 'source'
        out = Path(temporary) / 'build'
        staging.mkdir()
        out.mkdir()
        for entry in paper.iterdir():
            if entry.name not in ('main.tex', 'main.pdf'):
                (staging / entry.name).symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
        (staging / 'main.tex').write_text(candidate)
        command = [engine, '--bundle', 'https://relay.fullyjustified.net/default_bundle_v33.tar', '--outdir', str(out), 'main.tex']
        # Training and local publication must survive a network disconnect.
        # All manuscript packages have already been cached by earlier builds.
        if os.environ.get('TECTONIC_OFFLINE', '1') == '1':
            command.insert(1, '--only-cached')
        with (destination / 'publication_compile.log').open('w') as log:
            subprocess.run(command, cwd=staging, stdout=log, stderr=subprocess.STDOUT, check=True)
        return (out / 'main.pdf').read_bytes()


def _replace_bytes(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
    temporary.replace(path)


def publish_or_preview(root=study.DEFAULT_ROOT, paper=PAPER, publish=False):
    root, paper = Path(root), Path(paper)
    source_file, pdf_file = paper / 'main.tex', paper / 'main.pdf'
    aggregate_hash = sha256(root / 'aggregates.csv')
    publication_file = root / 'publication.json'
    if publish and publication_file.exists():
        previous = study.read(publication_file)
        if (previous.get('status') == 'success' and previous.get('aggregates_sha256') == aggregate_hash
                and previous.get('main_tex_sha256') == sha256(source_file)
                and pdf_file.exists() and previous.get('main_pdf_sha256') == sha256(pdf_file)):
            return previous
    rows = validate_complete_study(root) if publish else load_aggregates(root / 'aggregates.csv')
    audit = select_comparisons(rows)
    audit['aggregates_sha256'] = aggregate_hash
    audit['mode'] = 'publish' if publish else 'preview'
    source_bytes = source_file.read_bytes()
    source_hash = sha256(source_file)
    candidate = replace_section(source_bytes.decode(), render_section(audit))
    (root / 'manuscript_preview.tex').write_text(candidate)
    atomic_json(root / 'selection_audit.json', audit)
    if not publish:
        return audit
    if not audit['complete_matrix']:
        raise RuntimeError('Cannot publish a partial matrix')
    old_pdf_hash = sha256(pdf_file) if pdf_file.exists() else None
    pdf = _compile(candidate, paper, root)
    if sha256(source_file) != source_hash or sha256(root / 'aggregates.csv') != aggregate_hash:
        raise RuntimeError('Source or aggregates changed during compilation; publication aborted')
    if (sha256(pdf_file) if pdf_file.exists() else None) != old_pdf_hash:
        raise RuntimeError('PDF changed during compilation; publication aborted')
    backup = root / 'publication_backups' / str(time.time_ns())
    backup.mkdir(parents=True)
    (backup / 'main.tex').write_bytes(source_bytes)
    if pdf_file.exists():
        shutil.copyfile(pdf_file, backup / 'main.pdf')
    candidate_bytes = candidate.encode()
    record = dict(status='publishing', aggregates_sha256=aggregate_hash, backup=str(backup),
                  original_main_tex_sha256=source_hash, selected_rows=len(audit['selected']))
    atomic_json(publication_file, record)
    if sha256(source_file) != source_hash:
        raise RuntimeError('Source changed before replacement; publication aborted')
    _replace_bytes(source_file, candidate_bytes)
    import hashlib
    expected_source_hash = hashlib.sha256(candidate_bytes).hexdigest()
    expected_pdf_hash = hashlib.sha256(pdf).hexdigest()
    if sha256(source_file) != expected_source_hash:
        raise RuntimeError('Concurrent source edit detected; PDF replacement aborted')
    _replace_bytes(pdf_file, pdf)
    if sha256(source_file) != expected_source_hash or sha256(pdf_file) != expected_pdf_hash:
        raise RuntimeError('Concurrent source/PDF edit detected; publication was not marked successful')
    record.update(status='success', main_tex_sha256=expected_source_hash, main_pdf_sha256=expected_pdf_hash,
                  completed_at_unix=time.time())
    atomic_json(publication_file, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=study.DEFAULT_ROOT)
    parser.add_argument('--paper-dir', type=Path, default=PAPER)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    result = publish_or_preview(args.root.resolve(), args.paper_dir.resolve(), args.publish)
    print(json.dumps({k: result[k] for k in ('status', 'mode', 'counts', 'complete_matrix', 'selected_rows') if k in result}, indent=2))


if __name__ == '__main__':
    main()
