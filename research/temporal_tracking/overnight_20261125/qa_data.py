"""Inspect real GT overlays before the main comparison starts."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train import WORK

def main():
    panels=[];checks=[]
    for ds,bucket in [('SECOND','second'),('SN7','sn7_maskv2'),('BANDON','bandon')]:
        paths=sorted((WORK/'cache'/bucket).rglob('*.npz'))
        if not paths:continue
        # First prepared pair with nonzero stable / change GT, a deterministic data QA example.
        target='cd' if ds=='SECOND' else 'stable'
        chosen=None
        for p in paths[:128]:
            with np.load(p) as z:
                if (z[target]>0).sum()>100:
                    chosen=p;break
        if chosen is None:chosen=paths[0]
        with np.load(chosen) as z:
            a=z['a'];b=z['b'];mask=z[target]>0
            valid=z['valid'] if target=='cd' else z['sv']
            panels.append((ds,a,b,mask))
            checks.append(dict(dataset=ds,cache=str(chosen),target=target,positive=int(mask.sum()),supervised_positive=int((mask&(valid>0)).sum())))
    fig,axes=plt.subplots(len(panels),3,figsize=(12,4*len(panels)),squeeze=False)
    for row,(ds,a,b,mask) in enumerate(panels):
        axes[row,0].imshow(a);axes[row,1].imshow(b);axes[row,2].imshow(b)
        overlay=np.zeros((*mask.shape,4));overlay[mask]=(0.1,1.,.2,.45)
        axes[row,2].imshow(overlay)
        for ax,title in zip(axes[row],[ds+' T1',ds+' T2',ds+' GT overlay']):ax.set_title(title);ax.axis('off')
    fig.tight_layout();dest=WORK/'qa';dest.mkdir(exist_ok=True);fig.savefig(dest/'real_gt_overlays.png',dpi=150);plt.close(fig)
    (dest/'DATA_QA.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')

if __name__=='__main__':main()
