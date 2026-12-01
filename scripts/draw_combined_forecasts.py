"""Combine seven real cached examples into a full-width 4+3 panel figure."""
from pathlib import Path
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.provenance import sha256,atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'outputs/paper_plot_data/combined_forecasts')
    args = parser.parse_args()
    paper=ROOT/'HADT_NQ_ICCRD2027_LaTeX';results=args.data_dir.resolve()
    ett=json.loads((results/'dataset_forecast_selection.json').read_text())
    large=json.loads((results/'large_dataset_forecast_selection.json').read_text())
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(7.15,3.9));grid=fig.add_gridspec(2,8)
    axes=[fig.add_subplot(grid[0,2*i:2*i+2]) for i in range(4)]
    axes += [fig.add_subplot(grid[1,2*i+1:2*i+3]) for i in range(3)]
    examples=[]
    datasets=('ETTh1','ETTh2','ETTm1','ETTm2','Traffic','Weather','Electricity')
    for panel,(ax,dataset) in enumerate(zip(axes,datasets)):
        if dataset.startswith('ETT'):
            best=next(r for r in ett['candidates'] if r['dataset']==dataset and r['selected'])
            h=best['horizon'];path=results/f'forecast_{dataset}_H{h}_seed2024.npz'
            with np.load(path) as data:
                i=best['origin_index'];c=best['channel_index']
                assert int(data['sample_indices'][i])==best['window']
                target=data['target'][i,:,c];q=data['quantiles'][i,:,c,:]
        else:
            best=next(r for r in large['selected'] if r['dataset']==dataset)
            h=best['horizon'];path=results/f'forecast_{dataset}_selected_H96.npz'
            with np.load(path) as data:target=data['target'];q=data['quantiles']
        assert len(target)==h and q.shape==(h,7)
        score=1-float(np.square(target-q[:,3]).sum())/float(np.square(target-target.mean()).sum())
        assert abs(score-best['r2'])<1e-6
        name=best['variable'].split(' (')[0];t=np.arange(h)
        assert np.isfinite(q).all() and np.all(q[:,1:] >= q[:,:-1])
        # All seven quantiles: three nested central bands plus the median.
        for lower, upper, opacity, label in (
            (0, 6, .10, '90% (q05–q95)'),
            (1, 5, .18, '80% (q10–q90)'),
            (2, 4, .28, '50% (q25–q75)'),
        ):
            ax.fill_between(t, q[:,lower], q[:,upper], color='#555555',
                            alpha=opacity, linewidth=0, label=label)
        for index in (0, 1, 2, 4, 5, 6):
            ax.plot(t, q[:,index], color='#555555', lw=.3, alpha=.4)
        ax.plot(t,target,color='#313F4A',lw=.8,label='Observed')
        ax.plot(t,q[:,3],color='#C3752B',lw=.85,label='HDA-NQ q50')
        ax.set(title=f"({chr(97+panel)}) {dataset}: {name}\nH={h}, example R²={score:.3f}",
            xlabel='Future step',ylabel='Original units',xlim=(0,h-1))
        ax.title.set_fontsize(6.8);ax.xaxis.label.set_fontsize(6.5);ax.yaxis.label.set_fontsize(6.5)
        ax.tick_params(labelsize=6);ax.locator_params(axis='x',nbins=3);ax.grid(alpha=.17)
        examples.append(dict(**best,array_source=str(path.relative_to(ROOT)),array_sha256=sha256(path)))
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,fontsize=6.3,loc='upper center',ncol=5,frameon=False,columnspacing=1.1,handlelength=1.5)
    fig.tight_layout(rect=(0,0,1,.92),pad=.6,w_pad=.6,h_pad=1.2)
    for ext in ('pdf','png'):
        fig.savefig(paper/f'figures/combined_dataset_forecasts.{ext}',bbox_inches='tight',dpi=220)
    fig.savefig(results/'combined_dataset_forecasts.svg',bbox_inches='tight')
    plt.close(fig)
    atomic_json(results/'combined_forecast_sources.json',dict(quantile_levels=[.05,.10,.25,.50,.75,.90,.95],central_intervals=[.90,.80,.50],rendering='Nested gray bands, six boundary curves, and q50 median; original values unchanged.',layout='Double-column width; four ETT panels above three centered non-ETT panels.',
        source_examples_unchanged=True,seed=2024,examples=examples))


if __name__=='__main__':main()
