"""Scientific tables and plots for the completed V6 observation experiment."""
from pathlib import Path
import sys,csv,os,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from learned_controller_v6.common import *
from learned_controller_v6.data import load_features
from sklearn.metrics import precision_recall_curve

def pct(v):return '—' if v is None else f'{100*v:.2f}%'
def meanstd(v,scale=100):return f'{scale*np.mean(v):.2f} ± {scale*np.std(v,ddof=1):.2f}'
def link(p,label):return f'[{label}](ECE-M202A-Project/{p.relative_to(ROOT)})'
def ci(v):return f'{100*v["point"]:+.2f} [{100*v["low"]:+.2f}, {100*v["high"]:+.2f}]'

def main():
 result=read(OUT/'comparison.json');rows=result['controllers'];variants=list(result['variants']);baselines=read(OUT/'baseline_comparison.json')
 data=read(OUT/'data_complete.json');audit=read(OUT/'acceptance_audit.json');decision=read(OUT/'stage4_decision.json')
 combination=read(OUT/'combination_decision.json');reference=read(OUT/'label_reference.json');seeds=CONFIG['seeds'];rates=CONFIG['rates']
 def points(v,rate):return [rows[f'{v}/{s}']['traffic'][f'{rate:g}'] for s in seeds]
 fieldnames=['policy','seed','target_request_fraction','actual_request_fraction','target_wire_bytes','wire_bytes','timely_F1','ordinary_F1','mean_delay_ms','p95_delay_ms','positive_request_precision_training_reference','recording_opportunity_recall','candidate_precision','candidate_recall','realized_useful_request_precision','REPORT','WAIT','REFINE','latency_feasible','threshold']
 def csvrow(name,seed,rate,r):
  g=r['diagnostics'];return [name,seed,rate,g['requests']/137,r['target_wire_bytes'],r['pcm_bytes'],r['timely_boundary']['micro_f1'],r['boundary']['micro_f1'],r['mean_frame_delay_ms'],r['p95_frame_delay_ms'],g['positive_request_precision_training_reference'],g['recording_opportunity_recall'],g['candidate_precision_at_threshold'],g['candidate_recall_at_threshold'],g['realized']['useful_request_precision'],*[r['actions'].get(k,0) for k in ['REPORT','LOOKAHEAD','REFINE']],feasible(r),r.get('threshold',r.get('threshold_sigmoid_score'))]
 with (OUT/'controller_comparison.csv').open('w') as f:
  w=csv.writer(f);w.writerow(fieldnames)
  for name,r in rows.items():
   v,s=name.split('/')
   for rate,z in r['traffic'].items():w.writerow(csvrow(v,s,rate,z))
  for name,r in baselines['matched'].items():
   v,s=name.split('/')
   for rate,z in r['traffic'].items():w.writerow(csvrow(v,s,rate,z))
 with (OUT/'prediction_comparison.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['variant','seed','dimension','epoch','AP','trapezoid_PR_AUC','BCE','precision_at_0.5','recall_at_0.5','macro_within_record_AP','top1_positive_on_positive_records','ndcg5','mean_top1_gain_regret'])
  for name,r in rows.items():
   v,s=name.split('/');p=r['prediction'];q=p['retrospective_recording_rank']
   w.writerow([v,s,dimension(v),r['selected_epoch'],p['average_precision'],p['pr_auc_trapezoid'],p['bce'],p['precision_at_half'],p['recall_at_half'],q['macro_ap_on_positive_recordings'],q['top1_positive_fraction_positive_recordings'],q['mean_ndcg5_positive_recordings'],q['mean_top1_gain_regret']])
 with (OUT/'matched_controls.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['variant','seed','rate','control','timely_F1','ordinary_F1','wire_bytes','mean_delay_ms','p95_delay_ms','realized_useful_precision','absolute_byte_mismatch'])
  for name,r in rows.items():
   v,s=name.split('/')
   for rate,z in r['traffic'].items():
    for kind,c in z['matched_comparators'].items():
     a=c['summary'];w.writerow([v,s,rate,kind,a['timely_boundary']['micro_f1'],a['boundary']['micro_f1'],a['pcm_bytes'],a['mean_frame_delay_ms'],a['p95_frame_delay_ms'],c['realized_useful']['useful_request_precision'],c['absolute_byte_mismatch']])
 # Matched paired comparisons against the corresponding seed of V6-0.
 paired={}
 for v in variants[1:]:
  paired[v]={}
  for s in seeds:
   paired[v][str(s)]={f'{rate:g}':paired_bootstrap(read(OUT/'V6-0'/str(s)/f'validation_{rate:g}.json'),read(OUT/v/str(s)/f'validation_{rate:g}.json')) for rate in rates}
 write_json(OUT/'paired_vs_v6_0.json',paired)
 os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,3,figsize=(14,4.2),layout='constrained')
 for ax,metric,title in [(axes[0],'average_precision','Candidate average precision (%)'),(axes[1],'top1_positive_fraction_positive_recordings','Retrospective top-one useful (%)'),(axes[2],'mean_ndcg5_positive_recordings','Retrospective NDCG@5 (%)')]:
  values=[]
  for v in variants:
   values.append([rows[f'{v}/{s}']['prediction'][metric] if metric=='average_precision' else rows[f'{v}/{s}']['prediction']['retrospective_recording_rank'][metric] for s in seeds])
  ax.bar(variants,[100*np.mean(x) for x in values],yerr=[100*np.std(x,ddof=1) for x in values],capsize=3,color=[f'C{i}' for i in range(len(variants))]);ax.set_ylabel(title);ax.grid(axis='y',alpha=.2)
 axes[0].axhline(100*data['partitions']['validation']['positive_fraction'],linestyle='--',color='gray',label='Positive prevalence');axes[0].legend(fontsize=7)
 fig.savefig(OUT/'prediction_quality.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(7,5),layout='constrained')
 _,_,labels,_=load_features('validation','V6-0');truth=np.concatenate(labels)
 for v in variants:
  with np.load(OUT/v/'2026/validation_scores.npz') as z:p=z['score']
  precision,recall,_=precision_recall_curve(truth,p);ax.plot(recall,precision,label=v)
 ax.axhline(truth.mean(),linestyle='--',color='gray');ax.set(xlabel='Candidate recall',ylabel='Candidate precision',title='Validation PR curves, fixed seed 2026');ax.legend();ax.grid(alpha=.2)
 fig.savefig(OUT/'precision_recall.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
 for i,v in enumerate(variants):
  rr=[[r['timely_boundary']['micro_f1'] for r in points(v,rate)] for rate in rates]
  axes[0].errorbar(np.array(rates)*100,[100*np.mean(x) for x in rr],yerr=[100*np.std(x,ddof=1) for x in rr],marker='o',capsize=3,label=v)
  axes[1].plot([np.mean([r['pcm_bytes'] for r in points(v,rate)])/137 for rate in rates],[100*np.mean(x) for x in rr],marker='o',label=v)
 for name in ['V2-B-190','V5-accuracy']:
  means=[np.mean([baselines['matched'][f'{name}/{s}']['traffic'][f'{r:g}']['timely_boundary']['micro_f1'] for s in seeds])*100 for r in rates]
  axes[0].plot(np.array(rates)*100,means,linestyle='--',marker='s',label=name)
 for ax in axes:
  for name,style in [('V1',':'),('guarded','--')]:ax.axhline(100*baselines['fixed'][name]['timely_boundary']['micro_f1'],color='gray',linestyle=style,label=name)
  ax.set_ylabel('Timely boundary F1 (%)');ax.grid(alpha=.2)
 axes[0].set_xlabel('Target requesting-recording percentage');axes[1].set_xlabel('Actual PCM wire bytes per recording')
 axes[0].legend(fontsize=7,ncol=2);axes[1].legend(fontsize=7,ncol=2)
 fig.savefig(OUT/'causal_tradeoff.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(12,4.2),layout='constrained')
 for v in variants:
  axes[0].plot(np.array(rates)*100,[100*np.mean([r['diagnostics']['positive_request_precision_training_reference'] for r in points(v,rate)]) for rate in rates],marker='o',label=v)
  axes[1].plot(np.array(rates)*100,[100*np.mean([r['diagnostics']['recording_opportunity_recall'] for r in points(v,rate)]) for rate in rates],marker='o',label=v)
 for ax,label in zip(axes,['Positive-request precision (%)','Recording opportunity recall (%)']):ax.set(xlabel='Target requesting-recording percentage',ylabel=label);ax.grid(alpha=.2);ax.legend(fontsize=8)
 fig.savefig(OUT/'request_quality.png',dpi=180);plt.close(fig)

 lines=['# Controller V6 results','', 'Causal observation study · frozen REPORT/WAIT backbone · 2,000 ms · 9,000 bytes','',
  '**Completed:** five input configurations, three seeds each, training-only labels/scalers, causal feature reconstruction and perturbation checks, 15 BCE classifier fits, 60 complete validation controller operating points, matched V2/V5/uncertainty/random controls, an exploratory combination, and preservation audit. No internal-test or reserved public-evaluation recording was accessed.','',
  '**Decision: do not proceed to full policy optimization yet.** No richer representation consistently improves both prediction quality and actual causal performance across the three seeds under the declared gate. The five-frame history does not justify a three-/nine-frame extension, so those fits were not launched. No architecture or reward-coefficient sweep was performed.','',
  'The findings are mixed rather than uniformly negative. V6-2 (already-arrived subsequent compact features) improves traffic-averaged timely F1 by **0.50 percentage points** relative to V6-0, but lowers candidate average precision in all three seeds. V6-3 (temporal predictions) raises mean average precision from **14.80% to 15.25%** and helps at low traffic, but loses F1 at 90% requesting traffic and does not improve AP in every seed. The combined V6-4 inputs do not resolve this mismatch.',
  '', '**Context from V2–V5**','',
  'V2 found substantial single-refinement oracle headroom but weak regression-based acquisition. V3’s unified ranker favored REPORT under a delay-heavy reward. V4 corrected that reward ordering without establishing robust refinement improvements. V5 optimized recording-level expected counts directly; its accuracy-only gate reached 38.41% validation F1 with high traffic, roughly matching uncertainty retrieval at similar traffic and remaining below guarded no-PCM. V6 isolates whether better causal observations make the useful opportunities easier to identify, using one shared BCE protocol rather than another reward change.',
  '', '**Input definitions and available information**','',
  'Every configuration retains the original 190 inputs: 61 environment/hysteresis/probability/timing values, 128 standardized current compact CNN features, and current frame-start time divided by fixed ten seconds. Additional inputs are appended; the 190 values and their original training-only scaler are unchanged. Frame spacing is 64 ms. Masks are binary, and unavailable normalized feature values are zero.',
  '', '| Variant | Dimensions | Added inputs | Parameters |','|---|---:|---|---:|']
 descriptions={'V6-0':'None; existing 190-dimensional observation.',
  'V6-1':'Compact vectors at offsets −1, −2, −3, −4, each with a mask. Together with current compact input this is a five-frame window.',
  'V6-2':'Compact vectors at offsets +1, +2, +3, +4, each with a mask requiring frame+offset < 5×received_batches at this decision.',
  'V6-3':'Same-frame probabilities and current-minus-old differences at the previous three observed prefixes (3×[10+10+mask]); probabilities of four preceding and four subsequent frames at the current observed prefix (8×[10+mask]).',
  'V6-4':'Temporal prediction additions from V6-3 plus five-frame compact history from V6-1, selected after independent comparison.'}
 for v in variants:lines.append(f'| {v} | {dimension(v)} | {descriptions.get(v,str(specs(v)))} | {sum(p.numel() for p in network(dimension(v)).parameters()):,} |')
 lines+=['', 'The laptop caches retain original compact vectors and unrefined Model 2 predictions keyed by received-prefix count. V2 saved each exact decision frame, received prefix, clock and history identity. Those values reconstruct the observations without regenerating any refinement outcome or invoking new audio inference. Runtime accessors reject unreceived frames/prefixes and never read large-CNN replacements. All full controller replays build their features from the actual environment state, rather than looking up an input by a future request decision.',
  '', 'A later audio frame is admissible only when its compact packet has already arrived at the current reporting decision. It is not a future unreceived feature. Similarly, a prior same-frame probability is available only if that frame already existed in an earlier received prefix. No labels, branch outcomes, candidate count, remaining recording duration or new Nano messages enter the MLP.',
  '', '| Added information | Training availability | Validation availability |','|---|---:|---:|']
 for kind,idx,label in [('past',3,'Compact at frame−4'),('next',0,'Compact at frame+1'),('next',1,'Compact at frame+2'),('next',2,'Compact at frame+3'),('next',3,'Compact at frame+4'),('temporal',0,'Same-frame probability at previous prefix'),('temporal',1,'Same-frame probability two prefixes earlier'),('temporal',2,'Same-frame probability three prefixes earlier')]:
  values=[data['partitions'][p]['availability_counts'][kind][idx]/data['partitions'][p]['candidates'] for p in ['train','validation']]
  lines.append('| '+label+' | '+' | '.join(pct(x) for x in values)+' |')
 lines+=['', 'The frozen backbone exposes at most one earlier same-frame revision at these decision states. The two older revision blocks are entirely masked, not synthesized using future or replacement predictions. Their zero-valued slots are retained in the declared schema; they add no information in this dataset.',
  '', 'For each appended numeric dimension, mean and standard deviation are fit only on training candidates where its group is available, with standard-deviation floor 1e−6. Missing entries do not influence the fit. Masks remain 0/1, and unavailable normalized values are reset to zero. Combined inputs reuse the independently fitted component scalers. The audit recomputes these statistics and confirms exact equality. Constant/unavailable blocks are documented rather than treated as observed data.',
  '', '**Training labels and shared classifier protocol**','',
  f'The no-refinement training baseline has TP/FP/FN = **{reference["counts"][0]}/{reference["counts"][1]}/{reference["counts"][2]}**, pooled timely F1 **{pct(reference["timely_f1"])}**. For a candidate, let δ=(δTP,δFP,δFN) be its saved complete REFINE outcome minus its never-REFINE outcome. The binary label is positive exactly when F1(Ctrain+δ)>F1(Ctrain). The same training reference defines validation labels; validation totals do not calibrate the target.',
  '', 'The implementation uses the exact integer sign:',
  '', '```text','Dtrain = 2 TP_train + FP_train + FN_train','positive iff 2 δTP Dtrain − 2 TP_train (2 δTP + δFP + δFN) > 0','```',
  '', 'The unchanged source-group partitions contain 639 training and 137 validation recordings from the existing real development corpus; synthetic recordings are not added. There are 6,197 positives among 91,695 training candidates (6.76%), and 1,531 among 19,580 validation candidates (7.82%). These are accuracy labels, not positive old-reward labels. Byte charges and complete reporting delays remain in the outcome tables for evaluation but do not enter the loss, label or input. Neither validation nor test outcomes enter the training buffer.',
  '', 'All variants use input→128→128→1, ReLU hidden activations, unweighted binary cross-entropy with logits, Adam 1e−4, batch 256, at most 30 epochs and five stale validation-AP epochs. Each unique legal candidate appears once per shuffled epoch; there is no oversampling or positive-class weight. Seeds are 2026/2027/2028. Input dimensions change the first-layer parameter count, but the hidden architecture and optimization protocol stay fixed.',
  '', 'Checkpoint selection uses pooled validation **average precision**, the step-integral form of PR-AUC, then lower BCE and earlier epoch. Trapezoidal PR area is also reported. It does not select a checkpoint by causal F1 or by a favorable request threshold. Small pilots used 12 training/four validation recordings and two epochs for each independent input configuration.',
  '', '| Variant | Seed | Epochs / selected | AP | Trapezoidal PR-AUC | Precision / recall at 0.5 |','|---|---:|---:|---:|---:|---:|']
 for v in variants:
  for s in seeds:
   r=rows[f'{v}/{s}'];p=r['prediction'];n=read(OUT/v/str(s)/'complete.json')['epochs']
   lines.append(f'| {v} | {s} | {n} / {r["selected_epoch"]} | {pct(p["average_precision"])} | {pct(p["pr_auc_trapezoid"])} | {pct(p["precision_at_half"])} / {pct(p["recall_at_half"])} |')
 lines+=['', '**Prediction quality versus retrospective recording ranking**','',
  'The following ranking measures inspect all eligible positions of a recording after it has finished. They are diagnostics of the score representation, not deployable selection rules. Macro AP, top-one hit rate and NDCG@5 are calculated on the 91 validation recordings containing a positive option. Continuous relevance is the nonnegative marginal F1 gain against the fixed training reference. Regret and rank correlations are retained in the machine-readable files.',
  '', '| Variant | Candidate AP mean ± SD | Within-positive-record AP mean | Top-one positive hit rate | NDCG@5 |','|---|---:|---:|---:|---:|']
 for v in variants:
  ps=[rows[f'{v}/{s}']['prediction'] for s in seeds];q=[p['retrospective_recording_rank'] for p in ps]
  lines.append(f'| {v} | {meanstd([p["average_precision"] for p in ps])}% | {pct(np.mean([p["macro_ap_on_positive_recordings"] for p in q]))} | {pct(np.mean([p["top1_positive_fraction_positive_recordings"] for p in q]))} | {pct(np.mean([p["mean_ndcg5_positive_recordings"] for p in q]))} |')
 lines+=['', 'The five-frame history and the combination improve retrospective within-recording ranking, despite lowering global AP. The subsequent-feature variant improves causal F1 despite lower AP and weaker top-one ranking. These differences show why candidate ranking, eventual best-position selection and the first-threshold-crossing policy must be evaluated separately.',
  '', '![Prediction quality](ECE-M202A-Project/output/controller_v6/prediction_quality.png)',
  '', '![Precision recall](ECE-M202A-Project/output/controller_v6/precision_recall.png)',
  '', '**Causal gates and traffic calibration**','',
  'At deployment the gate chooses the first legal opportunity with sigmoid score strictly above one global threshold. Otherwise the frozen V1 backbone chooses REPORT/WAIT. After the single request, REFINE is unavailable and the same backbone completes the recording. No recording-wide argmax or future score is used online.',
  '', 'For each model and desired rate r∈{25%,50%,75%,90%}, the target is r×137×8,555 wire bytes, using the median single-request charge from training only. Calibration considers midpoints between validation recording-maximum scores and chooses the threshold with closest total wire traffic; ties prefer fewer bytes and a larger threshold. F1, labels and gains are not consulted. Recording maxima are used only to choose this fixed validation operating point; they are not model inputs or per-recording runtime decisions. Integer requests and framing differences prevent exact byte equality, so actual totals are reported.',
  '', '| Policy | 25% timely F1 mean ± SD | 50% | 75% | 90% |','|---|---:|---:|---:|---:|']
 for v in variants:
  lines.append('| '+v+' | '+' | '.join(meanstd([r['timely_boundary']['micro_f1'] for r in points(v,rate)]) for rate in rates)+' |')
 for family in ['V2-A-190','V2-B-190','V5-accuracy','V5-communication']:
  lines.append('| '+family+' | '+' | '.join(meanstd([baselines['matched'][f'{family}/{s}']['traffic'][f'{rate:g}']['timely_boundary']['micro_f1'] for s in seeds]) for rate in rates)+' |')
 lines+=['', 'F1 entries are percentages; SD is the sample standard deviation across the three training seeds. V2/V5 curves use their frozen selected checkpoints with thresholds recalibrated by the same traffic rule, not retraining. V2 regression scores receive a monotonic sigmoid for a common threshold representation, preserving score order and first crossing. The originally selected baseline policies are listed separately below.',
  '', '| Fixed policy / diagnostic | Timely / ordinary F1 | Mean / p95 ms | Wire bytes | Requests |','|---|---:|---:|---:|---:|']
 for name in ['V1','guarded','V2-A-190','V2-B-190','V5-accuracy-2026','V5-communication-2026']:
  r=baselines['fixed'][name];lines.append(f'| {name} | {pct(r["timely_boundary"]["micro_f1"])} / {pct(r["boundary"]["micro_f1"])} | {r["mean_frame_delay_ms"]:.1f} / {r["p95_frame_delay_ms"]:.1f} | {r["pcm_bytes"]:,} | {r["actions"].get("REFINE",0)} |')
 o=baselines['privileged_oracle'];lines.append(f'| Privileged pooled-F1 oracle | {pct(o["timely_boundary"]["micro_f1"])} / {pct(o["boundary"]["micro_f1"])} | {o["mean_frame_delay_ms"]:.1f} / {o["p95_frame_delay_ms"]:.1f} | {o["pcm_bytes"]:,} | {o["actions"].get("REFINE",0)} |')
 lines+=['', 'The oracle is V5’s exact pooled-F1 maximization over every saved single-refinement/never outcome. It respects deadline and per-recording byte legality, but uses labels and complete outcomes and is not a matched-traffic deployable baseline. Its large gap is diagnostic headroom, not a claim that these inputs can predict the optimal request.',
  '', '| Variant | Target requests | Achieved requests range | Actual bytes range | Mean / p95 delay, averaged across seeds | Positive-request precision | Recording opportunity recall |','|---|---:|---:|---:|---:|---:|---:|']
 for v in variants:
  for rate in rates:
   rr=points(v,rate);requests=[r['diagnostics']['requests'] for r in rr];wire=[r['pcm_bytes'] for r in rr]
   lines.append(f'| {v} | {100*rate:g}% | {min(requests)}–{max(requests)} / 137 | {min(wire):,}–{max(wire):,} | {np.mean([r["mean_frame_delay_ms"] for r in rr]):.1f} / {np.mean([r["p95_frame_delay_ms"] for r in rr]):.1f} | {pct(np.mean([r["diagnostics"]["positive_request_precision_training_reference"] for r in rr]))} | {pct(np.mean([r["diagnostics"]["recording_opportunity_recall"] for r in rr]))} |')
 ordinary_equal=all(r['timely_boundary']['micro_f1']==r['boundary']['micro_f1'] for x in rows.values() for r in x['traffic'].values())
 lines+=['', f'Ordinary F1 equals timely F1 at all selected V6 operating points: **{ordinary_equal}**. Both metrics, each seed, exact thresholds, action counts, candidate-level threshold precision/recall and achieved request fractions are retained in controller_comparison.csv. The 850 ms mean and 1,400 ms p95 limits were checked after traffic-only calibration; no threshold was moved to obtain favorable F1. All 60 nominal operating points meet both limits.',
  '', 'Positive-request precision uses the fixed training-reference binary labels. Recording opportunity recall is the number of recordings receiving a positive request divided by the 91 recordings with at least one positive option. It is distinct from candidate-level recall, because the budget allows only one request per recording. A separate realized-useful precision follows V5: remove one actual request while holding the other recordings fixed and check whether pooled validation timely F1 decreases. Both definitions are saved and should not be mixed.',
  '', '![Causal trade-off](ECE-M202A-Project/output/controller_v6/causal_tradeoff.png)',
  '', '![Request quality](ECE-M202A-Project/output/controller_v6/request_quality.png)',
  '', '**Matched uncertainty and random retrieval controls**','',
  'Each V6 operating point is compared to an uncertainty gate and five random hazards (seeds 8101–8105), matched to that policy’s achieved wire total without F1-based calibration. The uncertainty score is the minimum absolute signed hysteresis margin; this control requests when that margin falls below its calibrated threshold. Random draws depend only on a fixed seed, recording identity and current frame; there is no remaining-length input. Every unique control is causally replayed and checked against the saved outcomes. Identical controls share a cache.',
  '', '| Variant | Target | V6 mean timely F1 | Matched uncertainty mean F1 | Random mean F1 | V6 realized-useful precision | Max control byte mismatch |','|---|---:|---:|---:|---:|---:|---:|']
 for v in variants:
  for rate in rates:
   rr=points(v,rate);unc=[r['matched_comparators']['uncertainty']['summary']['timely_boundary']['micro_f1'] for r in rr]
   random=[c['summary']['timely_boundary']['micro_f1'] for r in rr for k,c in r['matched_comparators'].items() if k.startswith('random')]
   mismatch=max(c['absolute_byte_mismatch'] for r in rr for c in r['matched_comparators'].values())
   lines.append(f'| {v} | {100*rate:g}% | {pct(np.mean([r["timely_boundary"]["micro_f1"] for r in rr]))} | {pct(np.mean(unc))} | {pct(np.mean(random))} | {pct(np.mean([r["diagnostics"]["realized"]["useful_request_precision"] for r in rr]))} | {mismatch:,} |')
 lines+=['', 'Random means above average the five random seeds at each of the three learned-seed traffic targets. Per-random-seed results and paired source-group bootstrap comparisons are retained. The table does not present all candidates as independent examples or treat repeated validation tuning as a confirmatory test. matched_controls.csv also includes ordinary F1, delay and actual bytes for every control.',
  '', '**Combination, optional windows and Stage 4 decision**','',
  'The pre-fit protocol requires AP improvement in all three seeds, a mean AP gain of at least 0.005, positive traffic-averaged F1 gain in every seed, at least 0.002 mean F1 gain, positive mean F1 gain at three of four traffic levels, and compliance with latency limits, relative to V6-0. These are development-screen criteria, not significance tests. The same conservative screen governs the optional three-/nine-frame history extensions.',
  '', 'V6-1 fails that screen: candidate AP decreases in every seed, and causal performance is not consistently better. No three- or nine-frame classifier was fitted. The caches were inspected with up to eight past slots to support a possible extension; preparing those raw vectors is not a trained nine-frame experiment.',
  '', 'V6-4 combines temporal predictions and five-frame compact history, the top two independent addition families by mean validation AP. This is an exploratory combination selected after independent results; neither family had passed the Stage 4 gate. The combined model is not evidence from an independent holdout, and no alternative combination search was launched.',
  '', '| Variant | Mean AP difference vs V6-0, pp | Mean F1 difference across rates, pp | AP improves in all seeds? | F1 average improves in all seeds? | Proceed? |','|---|---:|---:|---|---|---|']
 for v,a in decision['assessments'].items():
  c=a['conditions'];lines.append(f'| {v} | {100*a["mean_ap_gain"]:+.3f} | {100*a["mean_f1_gain"]:+.3f} | {c["all_seed_ap_improves"]} | {c["all_seed_average_f1_improves"]} | {a["pass"]} |')
 lines+=['', 'No representation passes. In particular, V6-2 has the strongest average causal improvement but uniformly worse AP; V6-3 has the highest mean AP but its primary seed is slightly below V6-0 and its high-traffic causal performance deteriorates. Full policy optimization was therefore not launched.',
  '', '**Checks, overhead and limitations**','',
  f'The audit verified all **{audit["candidate_labels_masks_verified"]:,} labels and availability masks**, recomputed training-only scaler statistics, verified **{audit["selected_classifiers_verified"]} selected checkpoints** against their AP logs, and checked **{audit["complete_validation_operating_points"]} full validation operating points**. Original backbone clocks/history identities and reconstructed feature arrays agree exactly in causal checks, including the combined representation. Perturbing ground truth, unreceived compact features, future-prefix predictions and large-CNN replacement tensors leaves the model input unchanged.',
  '', 'Selected lookup and replay agree on complete event/action/request traces, counts, reporting times and wire charges. Observation-plus-gate CPU time is measured and a separate replay charges its p95 per frame. The frozen hardware timing model is unchanged; no Nano communication or physical hardware run was added.',
  '', '| Variant | Observed controller p95 range, ms | Overhead mean-delay range, ms | Overhead p95-delay range, ms | All overhead points feasible? |','|---|---:|---:|---:|---|']
 for v in variants:
  rr=[r for rate in rates for r in points(v,rate)];times=[r['charged_controller_ms'] for r in rr];means=[r['overhead']['mean_frame_delay_ms'] for r in rr];tails=[r['overhead']['p95_frame_delay_ms'] for r in rr]
  lines.append(f'| {v} | {min(times):.4f}–{max(times):.4f} | {min(means):.1f}–{max(means):.1f} | {min(tails):.1f}–{max(tails):.1f} | {all(feasible(r["overhead"]) for r in rr)} |')
 lines+=['', '- These findings apply to this fixed classifier/training protocol. A lower AP does not prove that the added observations contain no useful information. More input dimensions increase first-layer parameters, and several runs select early checkpoints before AP declines; capacity and fitting behavior remain possible explanations.',
  '- Binary labels discard gain magnitude and future opportunity cost. Global candidate AP weights every eligible position, whereas the deployable gate stops at the first threshold crossing. Better retrospective ranking need not improve that stopping rule.',
  '- Same-frame probability history is sparse: one prior revision exists at about 18% of states; older revisions are unavailable. A different backbone could expose different history, but would invalidate direct reuse of these exact outcomes.',
  '- Traffic calibration uses validation score distributions. A fixed threshold need not yield the same request rate on a new population. Byte matching is approximate because requests are indivisible and framing varies.',
  '- The oracle has access to labels and all positions; it is not a realizable future-aware gate. All reported causal controllers and controls use current information only.',
  '- The same development corpus and validation recordings have informed several project versions. Seed spread is optimization variability; it does not establish generalization. No internal-test or reserved public-evaluation recording was used.',
  '- Frozen models, deterministic hardware calibration, per-recording resets, finite coverage and a single request remain simulator assumptions. Full policy optimization, extra windows and architecture sweeps were deliberately not launched after the failed gate.',
  '', '**Recommended next steps**','',
  'Keep V6-2 and V6-3 as candidates for targeted diagnosis, while retaining V6-0 as the controlled reference. Inspect early false crossings and missed later positives at fixed traffic, and separate states with/without an observed same-frame revision. The current evidence points to a mismatch between global classification ranking and causal stopping quality; it does not yet justify another full policy optimizer or a larger network. Any next protocol should be frozen before additional validation-driven changes, with eventual confirmation on a separately authorized untouched partition.',
  '', '**Artifacts and reproduction**','',
  '- '+link(ROOT/'learned_controller_v6/README.md','Implementation')+', '+link(OUT/'protocol.json','pre-fit protocol')+', '+link(OUT/'label_reference.json','training-only label reference')+'.',
  '- '+link(OUT/'data_complete.json','feature availability and scaler provenance')+', '+link(OUT/'correctness.json','pilot causal checks')+', '+link(OUT/'acceptance_audit.json','final audit')+'.',
  '- '+link(OUT/'comparison.json','all V6 metrics')+', '+link(OUT/'baseline_comparison.json','frozen baseline comparisons')+', '+link(OUT/'controller_comparison.csv','controller CSV')+', '+link(OUT/'prediction_comparison.csv','prediction CSV')+', '+link(OUT/'matched_controls.csv','matched controls CSV')+'.',
  '- '+link(OUT/'history_extension_decision.json','history extension decision')+', '+link(OUT/'combination_decision.json','combination selection')+', '+link(OUT/'stage4_decision.json','Stage 4 decision')+', '+link(OUT/'paired_vs_v6_0.json','paired V6-0 differences')+'.',
  '- `raw/{train,validation}` contains masked raw feature groups, labels, marginal F1 differences and saved causal-state identities; `scalers` contains training-only statistics. Original complete outcomes remain in V2/V5 and are referenced by hashes.',
  '- Each `V6-*/{seed}` directory retains configuration, all epoch logs, best/last optimizer checkpoints, train/validation prediction metrics and scores, exact inference scores, thresholds, full recording traces, overhead traces, and matched-control results. `baselines` and `comparators` retain the corresponding complete control traces.',
  '', '```bash',f'cd {ROOT}','export MPLCONFIGDIR="$PWD/cache/matplotlib"','export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1',
  './.conda/bin/python -u -m learned_controller_v6.run --stage prepare',
  './.conda/bin/python -u -m learned_controller_v6.run --stage pilot',
  './.conda/bin/python -u -m learned_controller_v6.run --stage all',
  './.conda/bin/python scripts/evaluate_controller_v6_baselines.py',
  './.conda/bin/python scripts/audit_controller_v6.py',
  './.conda/bin/python scripts/report_controller_v6.py','```','',
  'Completed stages are reused. Archive only V6 output under a new name for a fresh reproduction; keep every prior version and prepared resource. Previous sources, results and checkpoints pass preservation hashes. No commit or push was performed.']
 p=ROOT.parent/'Controller_V6_Results.md';p.write_text('\n'.join(lines)+'\n')
 write_json(OUT/'complete.json',{'status':'pass','classifiers':15,'causal_operating_points':60,
  'history_extensions_executed':False,'full_policy_optimization_executed':False,'stage4_pass':bool(decision['eligible']),
  'internal_test_accessed':False,'public_evaluation_accessed':False,'report':str(p)})
 print('Saved',p)

if __name__=='__main__':main()
