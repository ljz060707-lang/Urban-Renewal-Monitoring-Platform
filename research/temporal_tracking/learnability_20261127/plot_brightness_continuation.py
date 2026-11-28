"""Export actual completed-checkpoint learning curves without selecting a best model."""
from pathlib import Path
import hashlib,json,time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT=Path(__file__).resolve().parents[3]
WORK=ROOT/'work/temporal_brightness_long_20261128_v1'

def main():
    hashes={}
    def read(path):
        raw=path.read_bytes();hashes[str(path.relative_to(ROOT))]=hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    source=read(ROOT/'work/temporal_brightness_20261128_v1/trainable_fpn/RESULTS.json')['final']
    history=read(WORK/'history.json') if (WORK/'history.json').exists() else []
    parent=read(ROOT/'work/temporal_presence_features_20261128_v1/PARENT.json')['metrics']
    rows=[source]+history;steps=[v['updates'] for v in rows]
    assert steps==sorted(set(steps))
    fig,axes=plt.subplots(2,3,figsize=(13,7.5),layout='constrained')
    for ax,task in zip(axes[0],('new','dem','stable')):
        for split,color in [('train','#8497b0'),('validation','#137a78')]:
            ax.plot(steps,[100*v[split]['metrics']['sn7/'+task]['f1'] for v in rows],'.-',color=color,label=split)
        ax.axhline(100*parent['sn7/'+task]['f1'],color='#b45b35',ls='--',label='retained parent validation')
        ax.set(title=task.upper()+' F1',ylabel='F1 (%)');ax.legend(fontsize=7)
    for ax,key,title in [(axes[1,0],'temporal_stable_missing','Persistent-building missing'),(axes[1,1],'temporal_presence_flicker','Persistent-building flicker')]:
        ax.plot(steps,[100*v['validation']['metrics']['sn7/'+key]['false_positive_rate'] for v in rows],'.-',color='#137a78')
        ax.axhline(100*parent['sn7/'+key]['false_positive_rate'],color='#b45b35',ls='--')
        ax.set(title=title+' (lower is better)',ylabel='Rate (%)')
    ax=axes[1,2];key='sn7/stable_event_false_alarm'
    ax.plot(steps,[v['validation']['metrics'][key]['fp'] for v in rows],'.-',color='#137a78')
    ax.axhline(parent[key]['fp'],color='#b45b35',ls='--');ax.set_yscale('log')
    ax.set(title='Event false pixels on stable GT',ylabel='Pixels (log scale; lower is better)')
    for ax in axes.flat:
        ax.set_xlabel('Cumulative optimizer updates');ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=5));ax.grid(alpha=.2)
    fig.suptitle('Fixed-protocol continuation: completed checkpoints only\nSame repeatedly-used internal validation; no production promotion',fontsize=13)
    folder=WORK/'report';folder.mkdir(exist_ok=True)
    for ext in ('png','svg'):
        tmp=folder/('learning_curves.tmp.'+ext);fig.savefig(tmp,dpi=160);tmp.replace(folder/('learning_curves.'+ext))
    plt.close(fig)
    (folder/'CURVE_RECEIPT.json').write_text(json.dumps(dict(generated=time.time(),steps=steps,input_sha256=hashes,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),checkpoint_selection=False),indent=2),encoding='utf8')
    print('Exported completed steps',steps)

if __name__=='__main__':main()
