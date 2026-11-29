"""Bring complete component/sensitivity evidence into the main paper as tables and plots."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.provenance import sha256,atomic_json
P=ROOT/'HADT_NQ_ICCRD2027_LaTeX';R=P/'results';F=P/'figures'


def table(filename,caption,label,header,rows,columns,wide=False):
    env='table*' if wide else 'table'
    (R/filename).write_text('\n'.join([rf'\begin{{{env}}}[t]',r'\centering\small',
        r'\caption{'+caption+'}',r'\label{'+label+'}',
        r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+columns+'@{}}',r'\toprule',
        ' & '.join(header)+r' \\',r'\midrule',*rows,r'\bottomrule',r'\end{tabular*}',rf'\end{{{env}}}'])+'\n')


def pm(row,key,d=5,scale=1,bold=False):
    value=f'{row[key+"_mean"]*scale:.{d}f}'+r'\pm'+f'{row[key+"_std"]*scale:.{d}f}'
    return '$'+(r'\boldsymbol{'+value+'}' if bold else value)+'$'


def main():
    ab_frame=pd.read_csv(R/'completion_ablation_aggregates.csv')
    if (R/'no_revin_aggregates.csv').exists():ab_frame=pd.concat([ab_frame,pd.read_csv(R/'no_revin_aggregates.csv')],ignore_index=True)
    ab=ab_frame.set_index(['variant','horizon'])
    rev=pd.read_csv(R/'reviewer_aggregates.csv').set_index(['variant','horizon'])
    assert len(ab) in (14,16) and len(rev)==16
    labels={'full':'HDA-NQ (Ours)','fixed':'Fixed offsets','shared':'Shared embedding','dense':'Dense attention',
        'no_skip':'No correction','fixed_no_skip':'Fixed + no corr.','independent':'Independent head'}
    if 'no_revin' in ab.index.get_level_values(0):labels['no_revin']='Without RevIN'
    rows=[]
    for n,label in labels.items():
        cells=[label]
        for h in (96,720):
            row=ab.loc[n,h];best=min(ab.loc[v,h]['QuantileLoss_standardized_mean'] for v in labels)
            cells.append(pm(row,'QuantileLoss_standardized',bold=row['QuantileLoss_standardized_mean']==best))
        rows.append(' & '.join(cells)+r' \\')
    table('main_component_ablation.tex','ETTh1 component ablations.','tab:final-ablation',
        ['Variant','Pinball 96','Pinball 720'],rows,'lrr')
    rows=[]
    for h in (96,720):
        for n,label in [('full','HDA-NQ (Ours)'),('interior_grid','Interior grid')]:
            row=rev.loc[n,h]
            rows.append(' & '.join([str(h),label,pm(row,'QuantileLoss_standardized',bold=n=='interior_grid'),pm(row,'boundary_rate',2,100)])+r' \\')
    table('main_boundary_ablation.tex','Reference-grid boundary comparison.','tab:boundary-main',
        ['$H$','Reference grid','Pinball',r'Boundary (\%)'],rows,'llrr')
    rows=[]
    for h in (96,720):
        for n,label in [('full','HDA-NQ (Ours)'),('calibration','Calibration loss')]:
            row=rev.loc[n,h]
            win=lambda key:row[key+'_mean']==min(rev.loc[v,h][key+'_mean'] for v in ('full','calibration'))
            closest=abs(row['PICP90_mean']-.9)==min(abs(rev.loc[v,h]['PICP90_mean']-.9) for v in ('full','calibration'))
            rows.append(' & '.join([str(h),label,pm(row,'QuantileLoss_standardized',bold=win('QuantileLoss_standardized')),
                pm(row,'ACE',4,bold=win('ACE')),pm(row,'PICP90',2,100,bold=closest),pm(row,'PINAW90',4),
                pm(row,'NormalizedWinkler90',4,bold=win('NormalizedWinkler90'))])+r' \\')
    table('main_calibration_ablation.tex','Calibration-loss ablation on ETTh1.','tab:calibration-main',
        ['$H$','Variant','Pinball','ACE',r'PICP90 (\%)','PINAW90','Norm. IS90'],rows,'llrrrrr',wide=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none'})
    variants=list(labels)[1:];short=['Fixed','Shared','Dense','No correction','Fixed + no corr.','Independent']
    colors=['#3E7EA1','#69A49B','#A28BC0','#D48A56','#BBA74F','#8A9DAA']
    if 'no_revin' in variants:short.append('Without RevIN');colors.append('#B56B84')
    fig,axes=plt.subplots(2,2,figsize=(7.15,4.1));plot_rows=[]
    for row,(metric,description) in enumerate([('delta_mae','First-difference MAE'),('jump_mae','Event MAE')]):
        for col,h in enumerate((96,720)):
            ax=axes[row,col];reference=ab.loc['full',h][metric+'_mean']
            means=[100*(ab.loc[n,h][metric+'_mean']/reference-1) for n in variants]
            spread=[100*ab.loc[n,h][metric+'_std']/reference for n in variants]
            ax.barh(np.arange(len(variants)),means,xerr=spread,color=colors,alpha=.85,error_kw=dict(ecolor='#52636F',capsize=2,lw=.8))
            ax.set(yticks=np.arange(len(variants)),yticklabels=short,title=f'({chr(97+row*2+col)}) {description}, H={h}',xlabel='Change from HDA-NQ (%)')
            ax.invert_yaxis();ax.axvline(0,color='#4D5C66',lw=.8);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
            ax.tick_params(labelsize=7);ax.title.set_fontsize(8)
            for n,mean,sd in zip(variants,means,spread):
                plot_rows.append(dict(study='local_variation',horizon=h,variant=n,metric=metric,relative_mean_percent=mean,relative_sd_percent=sd,reference_mean=reference))
    fig.tight_layout()
    for ext in ('pdf','svg','png'):fig.savefig(F/f'main_local_ablation.{ext}',bbox_inches='tight',dpi=220)
    plt.close(fig)
    # Focused main-text panel; retain the complete four-panel figure in supplement.
    reference=ab.loc['full',96]['jump_mae_mean']
    means=[100*(ab.loc[n,96]['jump_mae_mean']/reference-1) for n in variants]
    spread=[100*ab.loc[n,96]['jump_mae_std']/reference for n in variants]
    fig,ax=plt.subplots(figsize=(3.35,2.65))
    ax.barh(np.arange(len(variants)),means,xerr=spread,color=colors,alpha=.85,error_kw=dict(ecolor='#52636F',capsize=2,lw=.8))
    ax.set(yticks=np.arange(len(variants)),yticklabels=short,title='Event MAE, H=96',xlabel='Change from HDA-NQ (%)')
    ax.invert_yaxis();ax.axvline(0,color='#4D5C66',lw=.8);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
    ax.tick_params(labelsize=6.5);ax.title.set_fontsize(7.5);ax.xaxis.label.set_fontsize(6.5)
    fig.tight_layout()
    for ext in ('pdf','svg','png'):fig.savefig(F/f'main_event_ablation96.{ext}',bbox_inches='tight',dpi=220)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.15,2.9))
    for ax,points,names,title,xlabel in [
        (axes[0],[4,8,12],['points_4','full','points_12'],'(a) Sampling count','Sampling points K'),
        (axes[1],[0,.5,1.5,3],['fixed','offset_0p5','full','offset_3'],'(b) Offset range','Maximum offset a')]:
        for h,color in [(96,'#237CA2'),(720,'#C3752B')]:
            reference=rev.loc['full',h]['QuantileLoss_standardized_mean']
            means=[100*(rev.loc[n,h]['QuantileLoss_standardized_mean']/reference-1) for n in names]
            spread=[100*rev.loc[n,h]['QuantileLoss_standardized_std']/reference for n in names]
            ax.errorbar(points,means,yerr=spread,marker='o',capsize=2,color=color,label=f'H={h}')
            for n,value,mean,sd in zip(names,points,means,spread):
                plot_rows.append(dict(study=xlabel,horizon=h,variant=n,setting=value,metric='pinball',relative_mean_percent=mean,relative_sd_percent=sd,reference_mean=reference))
        ax.set(title=title,xlabel=xlabel,ylabel='Pinball change from default (%)',xticks=points)
        ax.axhline(0,color='#73818A',ls='--',lw=.8);ax.grid(alpha=.18);ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ('pdf','svg','png'):fig.savefig(F/f'main_sampling_sensitivity.{ext}',bbox_inches='tight',dpi=220)
    plt.close(fig)
    pd.DataFrame(plot_rows).to_csv(R/'main_ablation_plot_data.csv',index=False)
    atomic_json(R/'main_evidence_sources.json',dict(
        source_sha256={str(R/f):sha256(R/f) for f in ['completion_ablation_aggregates.csv','reviewer_aggregates.csv']},
        all_studied_horizons_reported=True,seeds_per_setting=3,
        plot_policy='Means and seed SD normalized by the corresponding full-model mean. Reference uncertainty is not propagated; plots are descriptive, not significance tests.',
        component_variants=len(labels),component_horizons=[96,720],sampling_K=[4,8,12],offset_bounds=[0,.5,1.5,3]))
    print('Main-text ablation tables, local-effect plots and sensitivity plots generated from completed aggregates.')


if __name__=='__main__':main()
