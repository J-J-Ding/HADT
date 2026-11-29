"""Build compact median-MAE/RMSE tables only after all 420 tests finish."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.provenance import atomic_json, sha256
from scripts.evaluate_median_predictions import DATASETS, MODELS, OUT, result_path

PAPER = ROOT / 'HADT_NQ_ICCRD2027_LaTeX'
RESULTS = PAPER / 'results'


def main():
    import pandas as pd
    protocol = json.loads((OUT / 'protocol.json').read_text())
    assert len(protocol['jobs']) == 420
    rows = []
    result_hashes = {}
    for job in protocol['jobs']:
        path = result_path(job)
        result = json.loads(path.read_text())
        assert result['job'] == job and result['reference_metrics_reproduced']
        assert result['elements'] == result['test_windows'] * job['horizon'] * result['variables']
        assert abs(result['RMSE'] ** 2 - result['MSE']) < 1e-12
        assert result['RMSE'] + 1e-12 >= result['MAE'] >= 0
        rows.append({**{k: job[k] for k in ('dataset', 'name', 'horizon', 'seed')},
                     **{k: result[k] for k in ('MAE', 'MSE', 'RMSE', 'elements', 'test_windows')},
                     'source_record': job['source_record'], 'checkpoint_sha256': job['checkpoint_sha256']})
        result_hashes[str(path.relative_to(ROOT))] = sha256(path)
    frame = pd.DataFrame(rows)
    assert len(frame) == 420 and not frame.duplicated(['dataset', 'name', 'horizon', 'seed']).any()
    for _, group in frame.groupby(['dataset', 'name']):
        assert set(group.horizon) == {96, 192, 336, 720} and len(group) == 12
    frame.to_csv(RESULTS / 'median_point_runs.csv', index=False)
    per_horizon = frame.groupby(['dataset', 'horizon', 'name'])[['MAE', 'RMSE']].agg(['mean', 'std'])
    per_horizon.columns = ['_'.join(c) for c in per_horizon.columns]
    per_horizon.to_csv(RESULTS / 'median_point_horizon_aggregates.csv')
    # RMSE is computed separately for every trained model before averaging.
    within_seed = frame.groupby(['dataset', 'name', 'seed'])[['MAE', 'RMSE']].mean()
    grouped = within_seed.groupby(['dataset', 'name']).agg(['mean', 'std'])
    grouped.columns = ['_'.join(c) for c in grouped.columns]
    grouped.to_csv(RESULTS / 'median_point_dataset_aggregates.csv')
    headers = [r'Dataset', r'Metric', r'\shortstack{HDA-NQ\\(Ours)}',
               r'DLinear', r'\shortstack{Patch\\TST}', r'\shortstack{Time\\Mixer}', 'iTrans.']
    lines = [r'\begin{table}[t]', r'\centering\small',
             r'\caption{Median point-forecast MAE and RMSE.}',
             r'\label{tab:median-point}', r'\setlength{\tabcolsep}{1.5pt}',
             r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llrrrrr@{}}',
             r'\toprule', ' & '.join(headers) + r' \\', r'\midrule']
    counts = {metric: {name: 0 for name in MODELS} for metric in ('MAE', 'RMSE')}
    for dataset in DATASETS:
        group = grouped.loc[dataset]
        for index, metric in enumerate(('MAE', 'RMSE')):
            best = group[metric + '_mean'].min()
            cells = [dataset if index == 0 else '', metric]
            for name in MODELS:
                value = group.loc[name, metric + '_mean']
                win = value == best
                counts[metric][name] += int(win)
                text = f'{value:.4f}'
                cells.append(r'\textbf{' + text + '}' if win else text)
            lines.append(' & '.join(cells) + r' \\')
        if dataset != DATASETS[-1]:
            lines.append(r'\addlinespace[2pt]')
    lines += [r'\midrule']
    for index, metric in enumerate(('MAE', 'RMSE')):
        lines.append(' & '.join([r'\textbf{1st Count}' if index == 0 else '', metric,
                                 *[str(counts[metric][m]) for m in MODELS]]) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular*}', r'\end{table}']
    (RESULTS / 'median_point_comparison.tex').write_text('\n'.join(lines) + '\n')
    # Full 28-setting table retains seed variability without crowding the main text.
    full = [r'\begingroup\small', r'\setlength{\tabcolsep}{3pt}',
            r'\begin{longtable}{@{}llrrrrr@{}}',
            r'\caption{Median point errors at every prediction length: MAE / RMSE, each as mean $\pm$ sample SD over three seeds.}\label{tab:median-point-full}\\',
            r'\toprule', r'Dataset & $H$ & HDA-NQ (Ours) & DLinear-NQ & PatchTST-NQ & TimeMixer-NQ & iTransformer-NQ \\',
            r'\midrule', r'\endfirsthead', r'\toprule',
            r'Dataset & $H$ & HDA-NQ (Ours) & DLinear-NQ & PatchTST-NQ & TimeMixer-NQ & iTransformer-NQ \\',
            r'\midrule', r'\endhead']
    # Stack metrics in each cell; supplementary manuscript is single-column and wider.
    for dataset in DATASETS:
        for horizon in (96, 192, 336, 720):
            group = per_horizon.loc[(dataset, horizon)]
            cells = [dataset, str(horizon)]
            for name in MODELS:
                values = []
                for metric in ('MAE', 'RMSE'):
                    r = group.loc[name]
                    text = f'{r[metric + "_mean"]:.4f}' + r'\pm' + f'{r[metric + "_std"]:.4f}'
                    if r[metric + '_mean'] == group[metric + '_mean'].min():
                        text = r'\boldsymbol{' + text + '}'
                    values.append('$' + text + '$')
                cells.append(r'\shortstack{' + r'\\'.join(values) + '}')
            full.append(' & '.join(cells) + r' \\')
    full += [r'\bottomrule', r'\end{longtable}', r'\endgroup']
    # Use MAE above RMSE rather than a slash, allowing sufficient width for SDs.
    full = [line.replace('MAE / RMSE, each as', 'MAE above RMSE, each as') for line in full]
    (RESULTS / 'supplement_median_point.tex').write_text('\n'.join(full) + '\n')
    wins = counts['MAE']['hadt'], counts['RMSE']['hadt']
    analysis = ('Table~\\ref{tab:median-point} evaluates the median ($\\tau=0.5$) of every unchanged quantile model; '
                'the backbones are not retrained with a point-only objective. Errors are measured in the same training-standardized units as pinball, '
                'pooling all test windows, future steps, and variables within each run. RMSE is the square root of that run\'s pooled squared error. '
                'We average each metric equally over $H\\in\\{96,192,336,720\\}$ within each seed, then average the three seeds. '
                'Thus, the reported RMSE is an average of run-level RMSEs, not the square root of a horizon-averaged MSE. '
                'Bold and 1st Count use unrounded dataset means separately for each metric. '
                'Column labels abbreviate the same common-head NQ adaptations as Table~\\ref{tab:external}; iTrans. denotes iTransformer-NQ. '
                f'HDA-NQ has the lowest horizon-averaged MAE on {wins[0]} of seven datasets and RMSE on {wins[1]} of seven datasets. '
                'The point-error ranking differs from the multi-quantile ranking; lower pinball does not imply uniformly lower median errors. '
                'These point-error results complement the probabilistic scores and do not establish performance of the original point-only baselines. '
                'The supplementary point-error table retains all 28 dataset--horizon settings and three-seed variability.\n')
    (RESULTS / 'median_point_analysis.tex').write_text(analysis)
    atomic_json(RESULTS / 'median_point_audit.json', dict(status='passed', completed=420,
        datasets=list(DATASETS), horizons=[96, 192, 336, 720], seeds=[2024, 2025, 2026],
        protocol_sha256=sha256(OUT / 'protocol.json'), result_sha256=result_hashes,
        mae_reference_checks=int(frame.dataset.str.startswith('ETT').sum()),
        pinball_reference_checks=420, first_place_counts=counts,
        point_objective_retraining=False, performance_filtering=False,
        scale=protocol['scale'], aggregation=protocol['aggregation']))
    print(json.dumps(dict(completed=420, first_place_counts=counts), indent=2))


if __name__ == '__main__':
    main()
