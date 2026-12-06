import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *


def plots():
    d=read(OUT/'comparison.json');completed=read(OUT/'complete.json');audit=read(OUT/'audit.json')
    fig,ax=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for rnd in (1,2):
        scope=completed[f'round{rnd}_scope']
        for seed in SEEDS:
            path=OUT/f'round{rnd}/{scope}/{seed}/training.json'
            if not path.exists():continue
            rows=read(path);epochs=[r['epoch'] for r in rows]
            ax[rnd-1,0].plot(epochs,[r['supervised_loss'] for r in rows],'-o',label=str(seed))
            ax[rnd-1,1].plot(epochs,[100*r['validation']['timely_boundary']['micro_f1'] for r in rows],'-o',label=str(seed))
            ax[rnd-1,2].plot(epochs,[r['validation']['mean_frame_delay_ms'] for r in rows],'-o',label=str(seed))
        for j,title in enumerate(('Supervised advantage loss','Validation timely F1 (%)','Validation mean delay (ms)')):
            a=ax[rnd-1,j];a.set(title=f'Round {rnd}: {title}',xlabel='Epoch');a.legend(fontsize=8);a.grid(alpha=.2)
        ax[rnd-1,1].axhline(100*read(OUT/'original_validation.json')['summary']['timely_boundary']['micro_f1'],ls='--',c='black')
        ax[rnd-1,2].axhline(850,ls='--',c='black')
    fig.savefig(OUT/'learning_curves.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(14,4.4),layout='constrained');rows=d['rows']
    for name,color,marker in [('R1','tab:blue','o'),('R2','tab:orange','s')]:
        rr=[r for r in rows if r['id'].startswith(name) and r['id'].endswith('constrained/on') and not r['id'].endswith('unconstrained/on')]
        for j,k in enumerate(('mean_delay_ms','p95_delay_ms','pcm_bytes_per_recording')):
            ax[j].scatter([r[k] for r in rr],[100*r['timely_f1'] for r in rr],c=color,marker=marker,s=65,label=name)
    for name,marker,color in [('V1-2000','*','black'),('Guarded-no-PCM','D','green')]:
        r=next(r for r in rows if r['id']==name)
        for j,k in enumerate(('mean_delay_ms','p95_delay_ms','pcm_bytes_per_recording')):
            ax[j].scatter(r[k],100*r['timely_f1'],marker=marker,color=color,s=100,label=name)
    for family,marker,color in [('V5-mean','v','purple'),('V6-3-mean','^','brown')]:
        m=d['families'][family]['metrics']
        for j,k in enumerate(('mean_delay_ms','p95_delay_ms','pcm_bytes_per_recording')):
            ax[j].scatter(m[k]['mean'],100*m['timely_f1']['mean'],marker=marker,color=color,s=85,label=family)
    for j,title in enumerate(('Mean delay (ms)','p95 delay (ms)','Additional PCM bytes/recording')):
        ax[j].set(xlabel=title,ylabel='Timely boundary F1 (%)');ax[j].grid(alpha=.2);ax[j].legend(fontsize=7)
    ax[0].axvline(850,ls='--',c='gray');ax[1].axvline(1400,ls='--',c='gray')
    fig.savefig(OUT/'validation_tradeoff.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained');coverage=audit['coverage']
    labels=list(coverage);n=np.arange(len(labels));total=np.array([coverage[k]['states'] for k in labels]);post=np.array([coverage[k]['post_refinement'] for k in labels])
    ax[0].bar(n,total,label='All sampled histories');ax[0].bar(n,post,label='Post-refinement subset')
    ax[0].set_xticks(n,[x.replace('targets/','') for x in labels],rotation=15);ax[0].set(ylabel='State count',title='Complete-return target coverage');ax[0].legend()
    rr=[(k,v) for k,v in d['decision_diagnostics'].items() if k.endswith('-constrained')]
    pos=np.arange(len(rr));ax[1].bar(pos,[v['improved_changes'] for k,v in rr],label='Return-improving changes')
    ax[1].bar(pos,[-v['harmful_changes'] for k,v in rr],label='Return-harming changes')
    ax[1].set_xticks(pos,[k.replace('-constrained','') for k,v in rr],rotation=30);ax[1].axhline(0,c='black',lw=1)
    ax[1].set(title='Actual-policy sampled states: changed vs parent',ylabel='Changed actions (16 validation recordings)');ax[1].legend(fontsize=8)
    fig.savefig(OUT/'coverage_and_decisions.png',dpi=170);plt.close(fig)


if __name__=='__main__':plots()
