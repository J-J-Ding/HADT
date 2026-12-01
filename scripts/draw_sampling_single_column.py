"""Redraw both sampling diagnostics at single-column width, retaining all settings."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]

def main():
    source=ROOT/'outputs/paper_plot_data/sensitivity/reviewer_aggregates.csv'
    rows=pd.read_csv(source).set_index(['variant','horizon'])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,1,figsize=(3.35,3.75))
    for ax,points,names,title,xlabel in (
        (axes[0],[4,8,12],['points_4','full','points_12'],'(a) Sampling count','Sampling points K'),
        (axes[1],[0,.5,1.5,3],['fixed','offset_0p5','full','offset_3'],'(b) Offset range','Maximum offset a'),
    ):
        for h,color in ((96,'#237CA2'),(720,'#C3752B')):
            reference=rows.loc['full',h]['QuantileLoss_standardized_mean']
            means=[100*(rows.loc[n,h]['QuantileLoss_standardized_mean']/reference-1) for n in names]
            spread=[100*rows.loc[n,h]['QuantileLoss_standardized_std']/reference for n in names]
            ax.errorbar(points,means,yerr=spread,marker='o',markersize=3,linewidth=1,capsize=2,color=color,label=f'H={h}')
        ax.set(title=title,xlabel=xlabel,ylabel='Pinball change (%)',xticks=points)
        ax.axhline(0,color='#73818A',ls='--',lw=.7)
        ax.grid(alpha=.18);ax.legend(fontsize=6,loc='best');ax.tick_params(labelsize=6)
    fig.tight_layout(pad=.6,h_pad=1.0)
    fig.savefig(ROOT/'HADT_NQ_ICCRD2027_LaTeX/figures/main_sampling_sensitivity.pdf',bbox_inches='tight')
    fig.savefig(source.parent/'main_sampling_sensitivity.png',bbox_inches='tight',dpi=220)
    plt.close(fig)

if __name__=='__main__':
    main()
