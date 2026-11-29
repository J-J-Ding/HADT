"""A grouped, complete index of all final-architecture ablations and settings."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.provenance import sha256,atomic_json
P=ROOT/'HADT_NQ_ICCRD2027_LaTeX';R=P/'results';FOLLOW=ROOT/'outputs/followup_no_revin_20261129'


def main():
    component=pd.read_csv(R/'completion_ablation_aggregates.csv')
    review=pd.read_csv(R/'reviewer_aggregates.csv')
    # Full and fixed references are shared by both studies, not extra trials.
    frame=component.set_index(['variant','horizon']).combine_first(
        review.set_index(['variant','horizon'])).reset_index()
    no_revin=False
    if (FOLLOW/'records.json').exists():
        records=json.loads((FOLLOW/'records.json').read_text());assert len(records)==6
        trials=[]
        for r in records:
            j=r['job'];run=FOLLOW/f"H{j['horizon']}"/f"seed{j['seed']}"
            for f,digest in r['artifacts'].items():assert sha256(run/f)==digest
            trials.append(dict(horizon=j['horizon'],seed=j['seed'],**{**r['details'],**r['metrics'],
                **{k:v for k,v in r['diagnostics'].items() if isinstance(v,(float,int))}}))
        rows=[]
        for h in (96,720):
            g=pd.DataFrame([r for r in trials if r['horizon']==h]);assert len(g)==3 and set(g.seed)=={2024,2025,2026}
            row=dict(variant='no_revin',horizon=h)
            row.update({k+s:float(g[k].mean() if s=='_mean' else g[k].std(ddof=1)) for k in g.select_dtypes(include='number') if k not in ('horizon','seed') for s in ('_mean','_std')})
            rows.append(row)
        follow=pd.DataFrame(rows);follow.to_csv(R/'no_revin_aggregates.csv',index=False)
        frame=pd.concat([frame,follow],ignore_index=True);no_revin=True
    assert not frame.duplicated(['variant','horizon']).any()
    indexed=frame.set_index(['variant','horizon'])
    groups=[('Reference',[('full','HDA-NQ (Ours)')]),
        ('Component controls',[('fixed','Fixed offsets'),('shared','Shared embedding'),('dense','Dense attention'),
            ('no_skip','No correction'),('fixed_no_skip','Fixed + no corr.'),('independent','Independent head')]),
        ('Sampling configurations',[('points_4','K=4'),('points_12','K=12'),('offset_0p5','Offset=0.5'),('offset_3','Offset=3')]),
        ('Reference grid',[('interior_grid','Interior grid')]),('Training objective',[('calibration','Calibration loss')])]
    if no_revin:groups[1][1].append(('no_revin','Without RevIN'))
    variants=[n for _,items in groups for n,_ in items]
    assert len(frame)==2*len(variants)
    body=[]
    for h in (96,720):
        if body:body.append(r'\midrule')
        body.append(r'\multicolumn{4}{l}{\textbf{'+f'$H={h}$'+'}}'+r' \\')
        best=min(indexed.loc[n,h]['QuantileLoss_standardized_mean'] for n in variants)
        for group,items in groups:
            if group!='Reference':body.append(r'\multicolumn{4}{l}{\emph{'+group+'}}'+r' \\')
            for n,label in items:
                row=indexed.loc[n,h]
                value=f'{row.QuantileLoss_standardized_mean:.5f}'+r'\pm'+f'{row.QuantileLoss_standardized_std:.5f}'
                if row.QuantileLoss_standardized_mean==best:value=r'\boldsymbol{'+value+'}'
                crossing=row.CrossingRate_mean*100
                if crossing==0:cross='$0$'
                else:
                    a,b=f'{crossing:.2e}'.split('e');cross='$'+a+r'\times10^{'+str(int(b))+'}$'
                body.append(' & '.join([label,'$'+value+'$',cross,'$'+f'{row.delta_mae_mean:.3f}'+'$'])+r' \\')
    text='\n'.join([r'\begin{table}[t]',r'\centering\small',
        r'\caption{Grouped ETTh1 ablations and configuration studies.}',r'\label{tab:final-ablation}',
        r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrr@{}}',r'\toprule',
        r'Variant & Pinball & Cross. (\%) & $\Delta$MAE \\',r'\midrule',*body,r'\bottomrule',r'\end{tabular*}',r'\end{table}'])+'\n'
    (R/'main_component_ablation.tex').write_text(text)
    frame.to_csv(R/'unified_ablation_aggregates.csv',index=False)
    # Complete component-only statistics remain available in the supplement.
    core=groups[0][1]+groups[1][1]
    full_rows=[];detail_rows=[]
    def cell(row,key,d=5):return '$'+f'{row[key+"_mean"]:.{d}f}'+r'\pm'+f'{row[key+"_std"]:.{d}f}'+'$'
    def crossing(row):
        value=row['CrossingRate_mean']*100
        if value==0:return '$0$'
        a,b=f'{value:.2e}'.split('e');return '$'+a+r'\times10^{'+str(int(b))+'}$'
    for n,label in core:
        full_rows.append(' & '.join([label,*[v for h in (96,720) for v in [cell(indexed.loc[n,h],'QuantileLoss_standardized'),crossing(indexed.loc[n,h])]]])+r' \\')
        detail_rows.append(' & '.join([label,cell(indexed.loc[n,96],'delta_mae',4),cell(indexed.loc[n,720],'delta_mae',4),
            cell(indexed.loc[n,96],'jump_mae',4),cell(indexed.loc[n,720],'jump_mae',4)])+r' \\')
    def supplement_table(name,caption,label,header,rows):
        (R/name).write_text('\n'.join([r'\begin{table}[htbp]',r'\centering\small',r'\caption{'+caption+'}',r'\label{'+label+'}',
            r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}',r'\toprule',' & '.join(header)+r' \\',r'\midrule',*rows,r'\bottomrule',r'\end{tabular*}',r'\end{table}'])+'\n')
    supplement_table('supplement_full_ablation.tex','Complete component pinball and crossing rates.','tab:full-ablation',
        ['Variant','Pinball 96',r'Crossing 96 (\%)','Pinball 720',r'Crossing 720 (\%)'],full_rows)
    supplement_table('supplement_detail_ablation.tex','Complete local-variation errors, mean $\\pm$ sample SD.','tab:detail-ablation',
        ['Variant',r'$\Delta$MAE 96',r'$\Delta$MAE 720','Event MAE 96','Event MAE 720'],detail_rows)
    note=('Table~\\ref{tab:final-ablation} brings the component controls, sampling settings, reference-grid variant, and calibration-loss variant into one grouped comparison at both prediction lengths. '
        'Each pinball value is mean $\\pm$ sample SD over three seeds; crossing and first-difference error are seed means. '
        'Bold marks the lowest mean pinball among the displayed settings at the same prediction length. '
        'The full-model and fixed-offset references are reused across studies rather than counted as new experiments. '
        'Sampling defaults are $K=8$ and $a=1.5$ unless the row specifies otherwise. '
        'This broader diagnostic comparison does not replace the frozen primary configuration with the best test setting.\n')
    if no_revin:
        note+='The without-RevIN control is retrained on the final architecture, bypassing both window normalization and its inverse while retaining the training-only global scaler. It is not copied from the earlier Transformer model.\n'
    (R/'unified_ablation_scope.tex').write_text(note)
    atomic_json(R/'unified_ablation_audit.json',dict(status='passed',distinct_configurations=len(variants),horizons=[96,720],
        seeds_per_configuration=3,unique_trained_references=len(frame)*3,no_revin_retrained=no_revin,
        source_sha256={str(R/f):sha256(R/f) for f in ['completion_ablation_aggregates.csv','reviewer_aggregates.csv']},
        legacy_transformer_scores_used=False,full_and_fixed_deduplicated=True,
        no_revin_record_sha256=sha256(FOLLOW/'records.json') if no_revin else None))
    print(json.dumps(dict(configurations=len(variants),groups=len(frame),unique_runs=len(frame)*3,no_revin=no_revin)))


if __name__=='__main__':main()
