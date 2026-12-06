import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *


def plots():
    d=read(OUT/'analysis.json');rows=d['grid_rows'];ss=specs()
    fig,ax=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for s,a in zip(ss,ax.flat):
        z=np.load(OUT/(s['id']+'_training_q.npz'));q=z['q'].astype(float);mask=z['mask']
        for i,name in [(1,'WAIT'),(2,'REFINE')]:
            values=q[mask[:,i],i]-q[mask[:,i],0];values=np.sort(values[values>0])
            if len(values):
                ix=np.unique(np.linspace(0,len(values)-1,min(1000,len(values))).astype(int))
                a.plot(values[ix],(ix+1)/len(values),label=f'{name} (n={len(values):,})')
        a.set(title=f"c={s['coefficient']}, seed {s['seed']}",xlabel='Positive legal Q advantage over REPORT',ylabel='Training empirical CDF')
        a.legend(fontsize=8);a.grid(alpha=.2)
    fig.savefig(OUT/'training_advantages.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for i,c in enumerate((.02,.005)):
        for j,metric in enumerate(('timely_f1','mean_delay_ms','p95_delay_ms')):
            a=ax[i,j]
            for s in (s for s in ss if s['coefficient']==c):
                rr=[next(r for r in rows if r['model']==s['id'] and r['wait_label']==w and r['refine_label']=='off') for w in LABELS]
                a.plot(range(7),[r[metric]*(100 if j==0 else 1) for r in rr],'-o',label=str(s['seed']))
            a.set_xticks(range(7),LABELS);a.set(title=f'c={c}: '+['Timely boundary F1 (%)','Mean delay (ms)','p95 delay (ms)'][j],xlabel='WAIT margin; REFINE disabled')
            if j:a.axhline(850 if j==1 else 1400,ls='--',color='black',lw=1,label='Proposed limit')
            a.legend(fontsize=8);a.grid(alpha=.2)
    fig.savefig(OUT/'wait_sweep.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for s,a in zip(ss,ax.flat):
        rr=[r for r in rows if r['model']==s['id']]
        a.scatter([r['mean_delay_ms'] for r in rr],[r['timely_f1']*100 for r in rr],c=[r['pcm_bytes']/137 for r in rr],cmap='viridis',vmin=0,vmax=800,s=32)
        old=d['selected_rows'][s['id']]['zero_full'];chosen=d['selected_rows'][s['id']]['B_constrained']
        a.scatter([old['mean_delay_ms']],[old['timely_f1']*100],marker='x',s=90,c='red',label='Zero control')
        a.scatter([chosen['mean_delay_ms']],[chosen['timely_f1']*100],marker='*',s=180,edgecolors='black',c='gold',label='Feasible selection')
        a.axvline(850,ls='--',c='black',lw=1);a.set(title=f"c={s['coefficient']}, seed {s['seed']}",xlabel='Mean frame delay (ms)',ylabel='Timely boundary F1 (%)')
        a.legend(fontsize=8);a.grid(alpha=.2)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,800),cmap='viridis'),ax=ax,label='Additional PCM bytes per recording')
    fig.savefig(OUT/'validation_tradeoff.png',dpi=160);plt.close(fig)
    # The only checkpoints with positive training REFINE advantages.
    fig,ax=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for i,s in enumerate(ss[-2:]):
        anchors=list(dict.fromkeys(c['wait_label'] for c in read(OUT/'stage_B_plan.json')['configurations'] if c['model']['id']==s['id']))
        for j,metric in enumerate(('timely_f1','mean_delay_ms','pcm_bytes_per_recording')):
            a=ax[i,j]
            for w in anchors:
                rr=[next(r for r in rows if r['model']==s['id'] and r['wait_label']==w and r['refine_label']==rlabel) for rlabel in LABELS]
                a.plot(range(7),[r[metric]*(100 if j==0 else 1) for r in rr],'-o',label='WAIT '+w)
            a.set_xticks(range(7),LABELS);a.set(title=f"c={s['coefficient']}, seed {s['seed']}: "+['Timely F1 (%)','Mean delay (ms)','PCM bytes/recording'][j],xlabel='Independent REFINE margin')
            if j==1:a.axhline(850,ls='--',c='black',lw=1)
            a.legend(fontsize=8);a.grid(alpha=.2)
    fig.savefig(OUT/'refine_sweep.png',dpi=160);plt.close(fig)


if __name__=='__main__':plots()
