"""CPU, channel-chunked qualitative examples from three completed checkpoints."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.model_registry import build_model
from utils.provenance import sha256,atomic_json
from data_provider.data_factory import build_data_bundle
from engine.checkpoint import load_checkpoint


def main():
    torch.set_num_threads(3)
    paper=ROOT/'HADT_NQ_ICCRD2027_LaTeX'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':6.5,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(3.35,3.15));grid=fig.add_gridspec(2,4)
    axes=[fig.add_subplot(grid[0,:2]),fig.add_subplot(grid[0,2:]),fig.add_subplot(grid[1,1:3])]
    sources={};candidates=[];selected=[]
    for ax,dataset in zip(axes,('Traffic','Weather','Electricity')):
        h=96;seed=2024
        run=ROOT/f'outputs/paper_seven_datasets_20261126/{dataset}/hadt/H{h}/seed{seed}'
        record=json.loads((run/'complete.json').read_text())
        for f in ('best_checkpoint.pt','resolved_config.json'):assert sha256(run/f)==record['artifacts'][f]
        resolved=json.loads((run/'resolved_config.json').read_text());cfg=resolved['config']
        bundle=build_data_bundle(cfg,dataset,h)
        assert bundle.scaler.state_dict()==resolved['scaler']
        model=build_model(cfg,h,bundle.n_vars).cpu().eval()
        checkpoint=load_checkpoint(run/'best_checkpoint.pt',model,map_location='cpu')
        assert checkpoint['config']==cfg
        ds=bundle.test_loader.dataset;origins=np.linspace(0,len(ds)-1,21,dtype=int).tolist()
        best=None;best_target=best_quantiles=None
        for start in range(0,len(origins),3):
            indices=origins[start:start+3];items=[ds[i] for i in indices]
            x=torch.stack([v[0] for v in items]);y=torch.stack([v[1] for v in items]).numpy()
            for c0 in range(0,bundle.n_vars,32):
                c1=min(c0+32,bundle.n_vars)
                with torch.inference_mode():q=model(x[:,:,c0:c1]).numpy()
                scale=bundle.scaler.scale_[c0:c1];mean=bundle.scaler.mean_[c0:c1]
                target=y[:,:,c0:c1]*scale[None,None,:]+mean[None,None,:]
                prediction=q*scale[None,None,:,None]+mean[None,None,:,None]
                denominator=np.square(target-target.mean(1,keepdims=True)).sum(1)
                eligible=(target.std(1)>=.01*scale[None,:])&(denominator>1e-8)
                scores=1-np.square(target-prediction[...,3]).sum(1)/np.maximum(denominator,1e-30)
                for b,origin in enumerate(indices):
                    for c in np.flatnonzero(eligible[b]):
                        row=dict(dataset=dataset,horizon=h,seed=seed,window=int(origin),channel_index=int(c0+c),
                            variable=bundle.feature_columns[c0+c],r2=float(scores[b,c]))
                        candidates.append(row)
                        if best is None or (row['r2'],-row['window'],-row['channel_index'])>(best['r2'],-best['window'],-best['channel_index']):
                            best=row.copy();best_target=target[b,:,c].copy();best_quantiles=prediction[b,:,c,:].copy()
        assert best is not None
        selected.append(best);t=np.arange(h)
        ax.fill_between(t,best_quantiles[:,0],best_quantiles[:,-1],color='#237CA2',alpha=.18,label='90% interval')
        ax.plot(t,best_target,color='#313F4A',lw=.8,label='Observed')
        ax.plot(t,best_quantiles[:,3],color='#C3752B',lw=.85,label='HDA-NQ median')
        display_name=best['variable'].split(' (')[0]
        ax.set(title=f"{dataset}: {display_name}\nH=96, example R²={best['r2']:.3f}",xlabel='Future step',ylabel='Original units',xlim=(0,h-1))
        ax.title.set_fontsize(6.2);ax.xaxis.label.set_fontsize(6);ax.yaxis.label.set_fontsize(6)
        ax.tick_params(labelsize=5.5);ax.locator_params(axis='x',nbins=3);ax.grid(alpha=.17)
        sources[dataset]=dict(checkpoint=str(run/'best_checkpoint.pt'),checkpoint_sha256=sha256(run/'best_checkpoint.pt'),
            record_sha256=sha256(run/'complete.json'),n_variables=bundle.n_vars,test_windows=len(ds),
            candidate_origins=origins,selected=best)
        np.savez_compressed(paper/f'results/forecast_{dataset}_selected_H96.npz',target=best_target,quantiles=best_quantiles)
        print(json.dumps(best),flush=True)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,fontsize=5.2,loc='upper center',ncol=3,frameon=False,columnspacing=.8,handlelength=1.5)
    fig.tight_layout(rect=(0,0,1,.92),pad=.6,w_pad=.5,h_pad=1)
    for ext in ('pdf','svg','png'):fig.savefig(paper/f'figures/large_dataset_forecasts.{ext}',bbox_inches='tight',dpi=220)
    plt.close(fig)
    atomic_json(paper/'results/large_dataset_forecast_selection.json',dict(
        policy='Fixed H96/seed2024. Highest within-window R2 among all variables at 21 uniformly spaced eligible test origins per dataset. Windows with SD below 1% of the variable training SD or negligible variance are ineligible. Favorable illustrations, not population-average performance.',
        sources=sources,selected=selected,candidates=candidates))


def redraw_cached():
    paper=ROOT/'HADT_NQ_ICCRD2027_LaTeX'
    selected=json.loads((paper/'results/large_dataset_forecast_selection.json').read_text())['selected']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':6.5,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(3.35,3.15));grid=fig.add_gridspec(2,4)
    axes=[fig.add_subplot(grid[0,:2]),fig.add_subplot(grid[0,2:]),fig.add_subplot(grid[1,1:3])]
    for ax,best in zip(axes,selected):
        dataset=best['dataset'];h=best['horizon']
        with np.load(paper/f'results/forecast_{dataset}_selected_H96.npz') as data:
            target=data['target'];q=data['quantiles']
        t=np.arange(h)
        ax.fill_between(t,q[:,0],q[:,-1],color='#237CA2',alpha=.18,label='90% interval')
        ax.plot(t,target,color='#313F4A',lw=.8,label='Observed')
        ax.plot(t,q[:,3],color='#C3752B',lw=.85,label='HDA-NQ median')
        name=best['variable'].split(' (')[0]
        ax.set(title=f"{dataset}: {name}\nH=96, example R²={best['r2']:.3f}",xlabel='Future step',ylabel='Original units',xlim=(0,h-1))
        ax.title.set_fontsize(6.2);ax.xaxis.label.set_fontsize(6);ax.yaxis.label.set_fontsize(6)
        ax.tick_params(labelsize=5.5);ax.locator_params(axis='x',nbins=3);ax.grid(alpha=.17)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,fontsize=5.2,loc='upper center',ncol=3,frameon=False,columnspacing=.8,handlelength=1.5)
    fig.tight_layout(rect=(0,0,1,.92),pad=.6,w_pad=.5,h_pad=1)
    for ext in ('pdf','svg','png'):fig.savefig(paper/f'figures/large_dataset_forecasts.{ext}',bbox_inches='tight',dpi=220)
    plt.close(fig)


if __name__=='__main__':
    if '--cached' in sys.argv:redraw_cached()
    else:main()
