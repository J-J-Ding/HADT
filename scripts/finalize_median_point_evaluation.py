"""Wait for the existing-checkpoint evaluations, then publish and back up."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.provenance import atomic_json, sha256
from scripts.evaluate_median_predictions import OUT
from scripts.paper_publish_update import intro


def main():
    os.chdir(ROOT)
    while True:
        progress_path = OUT / 'progress.json'
        progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
        if progress.get('status') == 'failed':
            raise RuntimeError('Point evaluation failed; manuscript left unchanged')
        if progress.get('status') == 'complete':
            assert progress['completed'] == 420
            break
        time.sleep(20)
    subprocess.run([sys.executable, 'scripts/publish_median_point_table.py'], check=True)
    paper = ROOT / 'HADT_NQ_ICCRD2027_LaTeX'
    before_intro = intro((paper / 'main.tex').read_text())
    backup = OUT / 'before_publication'
    backup.mkdir(exist_ok=True)
    for name in ('sections/experiments.tex', 'supplement.tex'):
        path = paper / name
        target = backup / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(path.read_bytes())
    path = paper / 'sections/experiments.tex'
    text = path.read_text()
    metrics = ('We additionally evaluate the predictive median as a point forecast using MAE and RMSE, '
               'in training-standardized units. Within each trained run, errors are pooled over all test windows, future steps, and variables; '
               'RMSE is the square root of the pooled mean squared error.\n\n')
    if 'We additionally evaluate the predictive median' not in text:
        anchor = r'\subsection{Seven-Dataset Backbone Comparisons}'
        assert text.count(anchor) == 1
        text = text.replace(anchor, metrics + anchor)
    if r'\input{results/median_point_comparison}' not in text:
        anchor = r'\subsection{Component Contributions}'
        assert text.count(anchor) == 1
        text = text.replace(anchor, '\n'.join([r'\subsection{Median Point-Forecast Accuracy}',
                            r'\input{results/median_point_comparison}',
                            r'\input{results/median_point_analysis}', '', anchor]))
    path.write_text(text)
    path = paper / 'supplement.tex'
    text = path.read_text()
    if r'\usepackage{longtable}' not in text:
        text = text.replace(r'\begin{document}', r'\usepackage{longtable}' + '\n' + r'\begin{document}')
    if r'\input{results/supplement_median_point}' not in text:
        text = text.replace(r'\end{document}', '\n'.join([r'\section{Complete Median Point-Forecast Results}',
            'The quantile models and their checkpoints are unchanged. Errors use training-standardized units and all test windows, future steps, and variables. '
            'Every setting contains three seeds. MAE and RMSE are reported separately at each prediction length; bold marks the lowest unrounded mean for each metric.',
            r'\input{results/supplement_median_point}', r'\end{document}']))
    path.write_text(text)
    subprocess.run([sys.executable, 'scripts/paper_publish_update.py'], check=True)
    assert intro((paper / 'main.tex').read_text()) == before_intro
    receipt = json.loads((ROOT / 'outputs/paper_hourly_monitor/last_publication.json').read_text())
    receipt.update(median_point_evaluations=420, introduction_unchanged=True,
                   supplement_pdf_sha256=sha256(paper / 'supplement.pdf'))
    atomic_json(paper / 'results/median_point_validation.json', receipt)
    atomic_json(ROOT / 'docs/validation/median_point_validation.json', receipt)
    path = ROOT / 'docs/PAPER_EVIDENCE_PLAN.md'
    text = path.read_text()
    note = ('> **中位数点预测补充（V9）**：已对七数据集、五模型、四预测长度、三个种子的 420 个既有最佳检查点补算 MAE、RMSE，'
            '未重新训练。正文新增单栏紧凑表，补充材料保留全部预测长度和种子变异，原始 Pinball 全部复现。'
            '见 `specs/V9-中位数点预测MAE与RMSE补充.md`。\n\n')
    if not text.startswith(note):
        path.write_text(note + text)
    subprocess.run([sys.executable, 'scripts/paper_git_backup.py'], check=True)
    atomic_json(OUT / 'publication_complete.json', dict(status='complete', receipt=receipt,
        backup=json.loads((ROOT / 'outputs/paper_hourly_monitor/git_backup.json').read_text())))
    (OUT / 'publication_failure.json').unlink(missing_ok=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        atomic_json(OUT / 'publication_failure.json', dict(status='failed', error=str(error)))
        raise
