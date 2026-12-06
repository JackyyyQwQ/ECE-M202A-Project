from .common import *
from sklearn.metrics import average_precision_score,precision_recall_curve,auc
from scipy.stats import spearmanr

def prediction_metrics(labels,scores,gains=None):
 y=np.concatenate(labels).astype(int);p=np.concatenate(scores).astype(float);pred=p>.5;truth=y.astype(bool)
 precision,recall,threshold=precision_recall_curve(y,p)
 result={'candidates':len(y),'positives':int(y.sum()),'prevalence':float(y.mean()),
  'average_precision':float(average_precision_score(y,p)),
  'pr_auc_trapezoid':float(auc(recall,precision)),
  'precision_at_half':float(truth[pred].mean()) if pred.any() else None,
  'recall_at_half':float(pred[truth].mean()),'predicted_positive_at_half':int(pred.sum()),
  'bce':float(-(y*np.log(np.clip(p,1e-12,1))+(1-y)*np.log(np.clip(1-p,1e-12,1))).mean())}
 if gains is not None:
  ap=[];top_positive=[];top_gain=[];regrets=[];ndcg=[];ranks=[];all_top=[]
  for yy,pp,gg in zip(labels,scores,gains):
   chosen=int(np.argmax(pp));all_top.append(bool(yy[chosen]));regrets.append(float(max(0.,gg.max())-gg[chosen]))
   if yy.any():
    ap.append(float(average_precision_score(yy,pp)));top_positive.append(bool(yy[chosen]));top_gain.append(max(0.,float(gg[chosen]))/float(gg.max()))
    order=np.argsort(-pp,kind='stable')[:5];ideal=np.sort(np.maximum(gg,0))[::-1][:5];discount=1/np.log2(np.arange(len(order))+2)
    ndcg.append(float((np.maximum(gg[order],0)*discount).sum()/(ideal*discount).sum()))
   if np.ptp(gg)>0 and np.ptp(pp)>0:ranks.append(float(spearmanr(gg,pp).statistic))
  result['retrospective_recording_rank']={'positive_recordings':len(ap),'macro_ap_on_positive_recordings':float(np.mean(ap)),
   'top1_positive_fraction_positive_recordings':float(np.mean(top_positive)),
   'top1_positive_fraction_all_recordings':float(np.mean(all_top)),
   'mean_fraction_positive_gain_recovered':float(np.mean(top_gain)),'mean_ndcg5_positive_recordings':float(np.mean(ndcg)),
   'mean_top1_gain_regret':float(np.mean(regrets)),'mean_spearman_nonconstant':float(np.mean(ranks)),
   'deployable':False}
 return result

def gate_diagnostics(items,labels,scores,choices,threshold):
 positive_requests=sum(bool(y[j-1]) for y,j in zip(labels,choices) if j)
 requests=sum(j>0 for j in choices);possible=sum(bool(y.any()) for y in labels)
 all_y=np.concatenate(labels).astype(bool);pred=np.zeros(len(all_y),bool) if threshold is None else np.concatenate(scores)>threshold
 return {'requests':requests,'positive_requests_training_reference':int(positive_requests),
  'positive_request_precision_training_reference':positive_requests/requests if requests else None,
  'recording_opportunity_recall':positive_requests/possible if possible else None,'recordings_with_positive_option':possible,
  'candidate_precision_at_threshold':float(all_y[pred].mean()) if pred.any() else None,
  'candidate_recall_at_threshold':float(pred[all_y].mean()),'realized':useful(items,choices)}

def match_threshold(items,scores,target):
 # Midpoints between recording maxima make the requested-recording count
 # stable to float32 kernel roundoff; no labels or F1 enter calibration.
 maxima=sorted(set(float(p.max()) for p in scores if len(p)))
 thresholds=[None]+[(a+b)/2 for a,b in zip(maxima[:-1],maxima[1:])]+[-1.]
 candidates=[]
 for t in thresholds:
  js=choices_for(scores,t);wire=sum(d['wire'][j] for d,j in zip(items,js))
  key=(abs(wire-target),wire,-(2. if t is None else t));candidates.append((key,t,js))
 _,t,js=min(candidates,key=lambda z:z[0]);return t,js

@torch.inference_mode()
def score_model(model,x,exact=False):
 if exact:
  return np.array([float(torch.sigmoid(model(torch.from_numpy(row))).squeeze()) for row in x],dtype=float)
 values=[]
 for start in range(0,len(x),4096):values.append(torch.sigmoid(model(torch.from_numpy(x[start:start+4096]))).squeeze(-1).double().numpy())
 return np.concatenate(values)
