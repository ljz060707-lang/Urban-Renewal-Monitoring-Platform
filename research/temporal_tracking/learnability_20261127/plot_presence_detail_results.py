"""Plot completed observations only; no synthetic/extrapolated training scores."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'docs/validation/stable_tiny_20261129'


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    OUT.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(7,4))
    for folder,label in [('temporal_presence_subset_fit_20261129_v1','Native'),('temporal_presence_subset_detail_20261129_v1','Full-resolution detail')]:
        r=read(ROOT/'work'/folder/'RESULTS.json');assert r['complete']
        rows=[dict(step=0,evaluation=r['initial'])]+r['history']
        y=[100*sum(x['evaluation']['metrics'][k]['f1'] for k in ('presence1','presence2'))/2 for x in rows]
        ax.plot([x['step'] for x in rows],y,marker='o',label=label)
    ax.axhline(95,color='gray',linestyle='--',label='Preset fit diagnostic (95%)')
    ax.set(xlabel='Updates',ylabel='Mean per-date building F1 (%)',title='Four fixed TRAIN windows only; not generalization')
    ax.legend(fontsize=8);ax.grid(alpha=.25);fig.tight_layout();fig.savefig(OUT/'FIXED_TRAIN_FIT.png',dpi=160);plt.close(fig)

    folder=ROOT/'work/temporal_presence_detail_matched_20261129_v1'
    result=read(folder/'RESULTS.json');assert result['complete']
    bn_folder=ROOT/'work/temporal_presence_adaptive_bn_20261129_v1'
    result['adaptive_bn']=read(bn_folder/'RESULTS.json');assert result['adaptive_bn']['complete']
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for arm,label in [('native','Native'),('detail','Full-resolution detail'),('adaptive_bn','Adaptive BN')]:
        rows=[dict(step=0,evaluation=result[arm]['initial'])]+read((bn_folder if arm=='adaptive_bn' else folder/arm)/'history.json')
        x=[r['step'] for r in rows]
        for ax,key,title in zip(axes.flat,('presence1','stable','dem','tiny','false_positive','new'),
                ('Before-date building F1 (%)','Presence-composed stable F1 (%)','Presence-composed demolition F1 (%)',
                 'Tiny-demolition GT pixels hit / 849','Demolition false-positive pixels','Presence-composed new-building F1 (%)')):
            if key=='tiny':y=[r['evaluation']['tiny_dem']['tp'] for r in rows]
            elif key=='false_positive':y=[r['evaluation']['metrics']['dem']['fp'] for r in rows]
            else:y=[100*r['evaluation']['metrics'][key]['f1'] for r in rows]
            ax.plot(x,y,marker='o',label=label);ax.set(title=title,xlabel='Updates');ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Full internal validation (896 windows); fixed endpoint; composed events are diagnostic',fontsize=11)
    fig.tight_layout();fig.savefig(OUT/'MATCHED_VALIDATION.png',dpi=160);plt.close(fig)
    audit=read(ROOT/'work/temporal_presence_detail_audit_20261129_v1/RESULTS.json');assert audit['complete']
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,key,title in zip(axes,('flicker_rate','persistent_missing_rate'),('Persistent building flicker (%)','Persistent building observations missed (%)')):
        labels=['Baseline','Native','Detail','Adaptive BN'];values=[100*audit['arms'][k][key] for k in ('baseline','native','detail','adaptive_bn')]
        bars=ax.bar(labels,values,color=['#929292','#4385b5','#e49b35','#35926d']);ax.bar_label(bars,fmt='%.2f');ax.set(title=title,ylim=(0,max(values)*1.2));ax.grid(axis='y',alpha=.2)
    fig.suptitle('36 GT-persistent chains; lower flicker alone does not establish stability',fontsize=10)
    fig.tight_layout();fig.savefig(OUT/'PERSISTENT_CHAINS.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
