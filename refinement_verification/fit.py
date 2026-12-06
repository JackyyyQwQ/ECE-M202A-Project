import time
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score,log_loss
from sklearn.exceptions import ConvergenceWarning
from .core import *


def examples(part):
    states=[];labels=[];gains=[];meta=[]
    for record in partitions()[part]:
        d=load_gzip(OUT/'charged_pairs'/part/(record['filename']+'.json.gz'))
        for frame,pair in d['pairs'].items():
            gain=train_reference_gain(pair['accept'],pair['reject'])
            states.append(pair['post_retrieval']['feature_vector']);gains.append(gain)
            labels.append(1 if gain>1e-12 else 0 if gain< -1e-12 else -1)
            meta.append({'filename':record['filename'],'frame':int(frame),'triggers':[n for n,f in d['triggers'].items() if f==int(frame)]})
    return np.array(states,np.float64),np.array(labels),np.array(gains),meta


def prediction_metrics(x,y,model):
    score=(x-model['mean'])/model['std'] @ model['weight']+model['bias']
    prob=1/(1+np.exp(-np.clip(score,-700,700)));keep=y>=0;chosen=score>0
    def ratio(a,b):return float(a/b) if b else None
    return {'examples':len(y),'informative':int(keep.sum()),'positive':int((y==1).sum()),'negative':int((y==0).sum()),'neutral':int((y==-1).sum()),
       'informative_pr_auc':float(average_precision_score(y[keep],prob[keep])),
       'informative_roc_auc':float(roc_auc_score(y[keep],prob[keep])),
       'informative_log_loss':float(log_loss(y[keep],prob[keep],labels=[0,1])),
       'acceptance_fraction':float(chosen.mean()),
       'positive_acceptance_precision_including_neutral':ratio(((y==1)&chosen).sum(),chosen.sum()),
       'positive_recall':ratio(((y==1)&chosen).sum(),(y==1).sum())}


def fit():
    if (OUT/'fit.json').exists():
        assert sha(OUT/'verifier.npz')==read(OUT/'fit.json')['model_sha256']
        print('Reusing frozen fitted verifier',flush=True);return
    assert (OUT/'train_charged_complete.json').exists()
    x,y,gain,meta=examples('train');keep=y>=0
    with np.load(OUT/'training_scaler.npz') as s:mean,std=s['mean'],s['std']
    assert np.allclose(mean,x.mean(0),rtol=0,atol=1e-12)
    assert len(np.unique(y[keep]))==2
    started=time.monotonic()
    estimator=LogisticRegression(C=1.,max_iter=2000,random_state=2026,solver='lbfgs',class_weight=None,tol=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        estimator.fit(((x-mean)/std)[keep],y[keep])
    model={'mean':mean,'std':std,'weight':estimator.coef_[0],'bias':float(estimator.intercept_[0])}
    np.savez(OUT/'verifier.npz',**model)
    np.savez_compressed(OUT/'training_targets.npz',x=x,y=y,gain=gain,informative=keep)
    write(OUT/'training_examples.json',meta)
    write(OUT/'fit.json',{'model':'standardized 347->1 sigmoid; L2 logistic C=1; intercept unpenalized',
        'selection':'single predeclared model and threshold 0.5; validation does not select weights or thresholds',
        'parameters':348,'solver':'lbfgs','iterations':int(estimator.n_iter_[0]),'seconds':time.monotonic()-started,
        'neutral_examples':'excluded from fitting; included in normalization, policy evaluation and acceptance reporting',
        'train':prediction_metrics(x,y,model),'model_sha256':sha(OUT/'verifier.npz')})
    print(read(OUT/'fit.json'),flush=True)


if __name__=='__main__':fit()
