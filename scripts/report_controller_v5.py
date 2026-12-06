"""Render V5 results from audited saved outcomes; no further model selection."""
from pathlib import Path
import sys,csv,os,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from learned_controller_v5.common import *

def pct(v):return '—' if v is None else f'{100*v:.2f}%'
def ci(v):return f'{100*v["point"]:+.2f} [{100*v["low"]:+.2f}, {100*v["high"]:+.2f}]'
def link(p,label):return f'[{label}](ECE-M202A-Project/{p.relative_to(ROOT)})'
def action_text(r):return '/'.join(str(r['actions'].get(k,0)) for k in ['REPORT','LOOKAHEAD','REFINE'])

def main():
 d=read(OUT/'comparison.json');rows=d['controllers'];refs=d['baselines'];variants=d['variants']
 diagnostic=read(OUT/'communication_diagnostic.json');audit=read(OUT/'acceptance_audit.json');preserved=read(OUT/'preservation_audit.json')
 accuracy=[rows[f'accuracy/{s}/constrained'] for s in CONFIG['seeds']]
 grid=[];training={}
 for variant in CONFIG['variants']:
  for seed in CONFIG['seeds']:
   name=f'{variant}/{seed}';folder=OUT/variant/str(seed)
   history=[json.loads(s) for s in (folder/'training.jsonl').read_text().splitlines()];training[name]=history
   for r in history:
    for item in r.get('grid',[]):grid.append({'variant':variant,'seed':seed,'epoch':r['epoch'],**item})
 fields=['name','timely_F1','ordinary_F1','mean_delay_ms','p95_delay_ms','wire_bytes','REPORT','WAIT','REFINE','feasible','late_frames','useful_precision']
 def csvrow(name,r,precision=None):return [name,r['timely_boundary']['micro_f1'],r['boundary']['micro_f1'],r['mean_frame_delay_ms'],r['p95_frame_delay_ms'],r['pcm_bytes'],*[r['actions'].get(k,0) for k in ['REPORT','LOOKAHEAD','REFINE']],feasible(r),r['late_frames'],precision]
 with (OUT/'comparison.csv').open('w') as f:
  w=csv.writer(f);w.writerow(fields)
  for k,r in refs.items():w.writerow(csvrow(k,r))
  for k,r in rows.items():
   w.writerow(csvrow(k,r,r['useful']['useful_request_precision']))
   for suffix in ['no_refine','overhead']:w.writerow(csvrow(k+'/'+suffix,r[suffix]))
   for name,v in r['matched_comparators'].items():w.writerow(csvrow(k+'/'+name,v['summary'],v['useful']['useful_request_precision']))
 with (OUT/'validation_grid.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['variant','seed','epoch','threshold',*fields[1:]])
  for r in grid:w.writerow([r['variant'],r['seed'],r['epoch'],r['threshold'],*csvrow('',r['summary'])[1:]])
 with (OUT/'communication_diagnostic.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['partition','communication_coefficient','positive_candidates','mean_positive_gain','oracle_timely_F1','oracle_ordinary_F1','oracle_wire_bytes','oracle_requests'])
  for part,dg in diagnostic['partitions'].items():
   for c,r in dg['communication_coefficients'].items():
    o=r['reward_oracle'];w.writerow([part,c,r['beneficial_refine_vs_never'],r['mean_positive_gain'],o['timely_boundary']['micro_f1'],o['boundary']['micro_f1'],o['pcm_bytes'],o['actions'].get('REFINE',0)])
 os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
 for part,dg in diagnostic['partitions'].items():
  coeff=[float(k) for k in dg['communication_coefficients']];rs=list(dg['communication_coefficients'].values())
  axes[0].plot(coeff,[r['beneficial_refine_vs_never']/r['candidate_count']*100 for r in rs],marker='o',label=part)
  axes[1].plot(coeff,[100*r['reward_oracle']['timely_boundary']['micro_f1'] for r in rs],marker='o',label=part)
  axes[2].plot(coeff,[r['reward_oracle']['pcm_bytes']/dg['baseline']['recordings'] for r in rs],marker='o',label=part)
 for ax,label in zip(axes,['Beneficial single-refinement candidates (%)','Reward-oracle timely F1 (%)','Oracle wire bytes per recording']):
  ax.set(xlabel='Communication reward coefficient',ylabel=label);ax.grid(alpha=.2);ax.legend()
 fig.savefig(OUT/'communication_sensitivity.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(14,4.2),layout='constrained')
 for ax,field,label,scale in zip(axes,['mean_frame_delay_ms','p95_frame_delay_ms','pcm_bytes'],['Mean frame delay (ms)','p95 frame delay (ms)','Wire bytes per recording'],[1,1,1/137]):
  for i,variant in enumerate(CONFIG['variants']):
   candidates=[r['summary'] for r in grid if r['variant']==variant]
   ax.scatter([r[field]*scale for r in candidates],[100*r['timely_boundary']['micro_f1'] for r in candidates],alpha=.1,s=8,color=f'C{i}')
   rr=[rows[f'{variant}/{s}/constrained'] for s in CONFIG['seeds']]
   ax.scatter([r[field]*scale for r in rr],[100*r['timely_boundary']['micro_f1'] for r in rr],s=60,color=f'C{i}',label=variant)
  for name in ['REPORT','V1','V2-B-190','guarded','uncertainty-0.15']:
   r=refs[name];ax.scatter(r[field]*scale,100*r['timely_boundary']['micro_f1'],marker='D',color='black',s=24)
   ax.annotate(name,(r[field]*scale,100*r['timely_boundary']['micro_f1']),xytext=(4,4),textcoords='offset points',fontsize=7)
  if field!='pcm_bytes':ax.axvline(850 if field=='mean_frame_delay_ms' else 1400,color='gray',linestyle='--')
  ax.set(xlabel=label,ylabel='Timely F1 (%)');ax.grid(alpha=.2)
 axes[-1].legend(fontsize=8);fig.savefig(OUT/'validation_tradeoff.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
 for variant in CONFIG['variants']:
  for seed in CONFIG['seeds']:
   h=[r for r in training[f'{variant}/{seed}'] if 'stochastic_train' in r];label=f'{variant}/{seed}'
   axes[0,0].plot([r['epoch'] for r in h],[100*r['stochastic_train']['expected_timely_f1'] for r in h],label=label)
   axes[0,1].plot([r['epoch'] for r in h],[100*r['choices']['constrained']['summary']['timely_boundary']['micro_f1'] for r in h],label=label)
   axes[1,0].plot([r['epoch'] for r in h],[r['stochastic_train']['mean_never_probability'] for r in h],label=label)
   axes[1,1].plot([r['epoch'] for r in h],[100*r['stochastic_train']['saturated_hazard_fraction'] for r in h],label=label)
 for ax,title in zip(axes.flat,['Training ratio of expected timely counts (%)','Best validation threshold timely F1 (%)','Mean training never-request probability','Hazards below 1e−6 or above 1−1e−6 (%)']):
  ax.set(xlabel='Epoch',ylabel=title);ax.grid(alpha=.2)
 axes[0,0].legend(fontsize=7);fig.savefig(OUT/'training_probabilities.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
 x=np.arange(3)
 for offset,kind in [(-.25,'V5'),(0,'uncertainty'),(.25,'random')]:
  means=[];errs=[]
  for r in accuracy:
   if kind=='V5':values=[r['timely_boundary']['micro_f1']]
   elif kind=='uncertainty':values=[r['matched_comparators']['uncertainty']['summary']['timely_boundary']['micro_f1']]
   else:values=[v['summary']['timely_boundary']['micro_f1'] for k,v in r['matched_comparators'].items() if k.startswith('random')]
   means.append(100*np.mean(values));errs.append(100*np.std(values,ddof=1) if len(values)>1 else 0)
  ax.bar(x+offset,means,width=.24,yerr=errs,label=kind,capsize=3)
 ax.axhline(100*refs['guarded']['timely_boundary']['micro_f1'],color='black',linestyle='--',label='guarded, zero PCM')
 ax.set(xticks=x,xticklabels=[str(s) for s in CONFIG['seeds']],xlabel='V5 training seed / its matched traffic target',ylabel='Validation timely F1 (%)',ylim=(36,39.2));ax.legend();ax.grid(axis='y',alpha=.2)
 fig.savefig(OUT/'matched_traffic.png',dpi=180);plt.close(fig)

 lines=['# Controller V5 results','', 'Direct recording-level policy optimization · frozen V1 REPORT/WAIT backbone · validation only','',
  '**Completed:** saved-outcome communication diagnostic; six full training runs (two objectives × three seeds); probability, gradient and causal-input checks; a small pilot; complete validation replay and lookup equivalence; matched-traffic uncertainty/random controls; REFINE-disabled and overhead evaluations; preservation audit. No internal-test or public-evaluation recordings were loaded or evaluated.','',
  f'Accuracy-only V5 achieves **{pct(variants["accuracy"]["timely_f1_mean"])} ± {100*variants["accuracy"]["timely_f1_sample_std"]:.3f} percentage points** across three seeds, versus {pct(refs["V1"]["timely_boundary"]["micro_f1"])} for V1, {pct(refs["V2-B-190"]["timely_boundary"]["micro_f1"])} for V2-B-190, and {pct(refs["guarded"]["timely_boundary"]["micro_f1"])} for guarded no-PCM. All selected policies satisfy the proposed 850/1,400 ms limits.','',
  'This is a repeatable validation gain over the frozen backbone, with substantial retrieval traffic. It does not establish superiority over guarded no-PCM or traffic-matched uncertainty retrieval. Source-group confidence intervals versus V1 include zero. Useful-request precision is approximately 22–23% for accuracy-only V5.','',
  f'The communication-regularized variant averages **{pct(variants["communication"]["timely_f1_mean"])}**. Two seeds select the no-refinement backbone; the third selects a high-traffic policy with only a small accuracy gain. The regularizer reduces stochastic acquisition strongly but does not reliably produce an intermediate deterministic traffic operating point.',
  '', '**Design and preserved resources**','',
  'V5 uses one 190→128→128→1 MLP with ReLU hidden layers and a sigmoid output. At an eligible state before any request, hθ(s) is the conditional probability of issuing REFINE now. If a deterministic gate declines, the frozen V1 model chooses REPORT or WAIT. After a request, the same frozen backbone handles every subsequent decision. The original 2,000 ms deadline masks, PCM availability/expiry, 9,000-byte wire budget, hardware timings, audio models, DSP and firmware are unchanged.',
  '', 'The sole request payload is 8,192 bytes before framing; a second request cannot fit. Consequently, every no-request prefix follows the saved V1 backbone exactly, and every possible request has a complete V2 branch outcome with the correct refined continuation. This makes recording-level expectation exact within this policy family and simulator. It avoids V3/V4’s mismatch between a new REPORT/WAIT policy and a frozen-backbone continuation target.',
  '', 'Inputs preserve the 61 causal environment values, 128 current dequantized compact features normalized by the existing training-only scaler, and current frame time divided by fixed ten seconds. The model never receives annotations, TP/FP/FN, branch returns, future unreceived features, candidate count or remaining recording length. Candidate lengths are used only by the offline expectation calculation, not by the deployed model.',
  '', '| Partition | Recordings | Eligible request positions | Complete outcomes including never |','|---|---:|---:|---:|',
  '| train | 639 | 91,695 | 92,334 |','| validation | 137 | 19,580 | 19,717 |',
  '', 'The existing source-group partitions and 190-input scaler are reused unchanged. V2 arrays, features and full outcomes are hashed; V5 inputs are also checked for exact equality against the V3 backbone-path observations. No new training inference trajectory was generated. Synthetic audio is not added. Historical reuse of this real development corpus remains a limitation.',
  '', '**Cheap communication-cost diagnostic, before fitting**','',
  'This diagnostic keeps delay price 0.005, training rho 0.3499098716997137 and all simulator constraints. For each saved complete outcome it evaluates G = ΔU − 0.005 D − cB/9000, where U=2TP−rho(2TP+FP+FN) and D sums extra per-frame reporting delay relative to immediate REPORT in units of 320 ms. Only c varies over 0.05, 0.025, 0.01 and 0. No communication-coefficient training sweep was launched.',
  '', 'A beneficial refinement here beats the saved never-refine backbone outcome for that recording. The reward oracle selects the highest-return legal complete outcome, abstaining on a tie with no request. It is privileged, label-dependent and not deployable. These oracle F1 values are measured from the selected complete outcomes; reward maximization is not generally the same as maximizing pooled F1.',
  '', '| Partition | c | Positive candidates | Mean positive gain | Reward-oracle timely / ordinary F1 | Oracle bytes / requests | Mean / p95 ms |','|---|---:|---:|---:|---:|---:|---:|']
 for part,dg in diagnostic['partitions'].items():
  for c,r in dg['communication_coefficients'].items():
   o=r['reward_oracle'];lines.append(f'| {part} | {c} | {r["beneficial_refine_vs_never"]:,} | {r["mean_positive_gain"]:.4f} | {pct(o["timely_boundary"]["micro_f1"])} / {pct(o["boundary"]["micro_f1"])} | {o["pcm_bytes"]:,} / {o["actions"].get("REFINE",0)} | {o["mean_frame_delay_ms"]:.1f} / {o["p95_frame_delay_ms"]:.1f} |')
 lines+=['', 'Training beneficial candidates increase from 6,245 to 11,020 as the communication price goes to zero. The mean positive gain decreases because many newly positive candidates have small benefits. Reward-oracle timely F1 is unchanged at 43.77% on training and 46.67% on validation across all four prices, while traffic grows. Thus reducing the communication price primarily admits more weak or delay-saving requests within these saved outcomes, rather than raising this measured accuracy ceiling.',
  '', 'For comparison with V4, the same price change is also applied to its saved three-action returns, using the actual single-request wire charge for every history. These state preferences include the alternative REPORT/WAIT continuation and are distinct from the V2 never-refine comparison above.',
  '', '| c | Training best REPORT / WAIT / REFINE | Validation best REPORT / WAIT / REFINE | Training beneficial REFINE vs best REPORT/WAIT |','|---|---:|---:|---:|']
 for c in CONFIG['diagnostic_communication_coefficients']:
  t=diagnostic['partitions']['train']['communication_coefficients'][f'{c:g}']['three_action_preferences'];v=diagnostic['partitions']['validation']['communication_coefficients'][f'{c:g}']['three_action_preferences']
  lines.append(f'| {c:g} | '+ ' / '.join(f'{t["best_action_counts"][str(i)]:,}' for i in range(3))+' | '+' / '.join(f'{v["best_action_counts"][str(i)]:,}' for i in range(3))+f' | {t["REFINE_vs_best_RW"]["positive"]:,} |')
 lines+=['', 'An additional exact pooled-F1 oracle uses Dinkelbach iteration over the finite saved choice sets: at each iteration choose one outcome per recording maximizing 2TP−q(2TP+FP+FN), then update q to pooled F1. It reaches 43.77% training and 46.71% validation. Deadline and per-recording byte constraints apply; the aggregate latency limits are reported rather than included in this oracle search. Both oracle selections happen to meet the aggregate limits. They are diagnostic bounds for the frozen-backbone, single-request family, not predictions of attainable generalization.',
  '', '![Communication sensitivity](ECE-M202A-Project/output/controller_v5/communication_sensitivity.png)',
  '', '**Mathematical training objective**','',
  'For recording r, index its eligible positions by i=1,…,Kr and let hri=σ(fθ(sri)). The conditional model defines:',
  '', '```text','P_r(first request at i) = h_ri × product_{j<i}(1 − h_rj)','P_r(never request)     = product_{j=1..Kr}(1 − h_rj)','sum_i P_r(i) + P_r(never) = 1','```',
  '', 'The never outcome is the saved no-refinement trajectory. All other outcomes execute REFINE at the chosen position and then the frozen backbone to EOF. If Kr=0, the never probability is exactly one. With saved complete counts T_ri, F_ri, N_ri and wire bytes B_ri, sum expected counts across the entire training partition:',
  '', '```text','Tbar = sum_r sum_choice P_r(choice) × TP_r,choice','Fbar = sum_r sum_choice P_r(choice) × FP_r,choice','Nbar = sum_r sum_choice P_r(choice) × FN_r,choice','Bbar = sum_r sum_choice P_r(choice) × wire_bytes_r,choice','','J_lambda = 2 Tbar / (2 Tbar + Fbar + Nbar) − lambda × Bbar / (9000 × recordings)','loss = −J_lambda','accuracy-only: lambda = 0','communication-regularized: lambda = 0.005','```',
  '', 'The two lambda values were declared in protocol.json and in the progress update before fitting. A full 9,000-byte request per recording would cost 0.005 F1, or half a percentage point. This coefficient is in F1 units and is not the 0.005 delay coefficient or any communication coefficient from the diagnostic reward. The primary training objective has no additive delay or fixed-rho utility term; deadline and byte legality remain hard constraints, and mean/p95 latency are constrained during validation selection.',
  '', 'This is the ratio of expected pooled counts, as requested. It is not the expectation of per-recording F1, an average of minibatch ratios, or generally the expectation of a finite-sample F1 ratio. No individual benefit regression, pairwise ranking loss, TD bootstrap or forced refinement quota is used.',
  '', 'Training makes one optimizer update per full-partition pass. A no-gradient pass obtains the pooled expected counts. The exact derivatives of the global ratio and byte term with respect to those four totals are then held fixed while each chunk of 64 complete recordings backpropagates its contribution. Parameters remain unchanged until every chunk has contributed. This chain-rule computation is mathematically equivalent to one full pooled computation graph and was checked against it with zero observed gradient difference on the pilot.',
  '', '**Numerical behavior and training protocol**','',
  'First-request probabilities use float64 log survival: log P(i)=log h_i+Σj<i log(1−h_j), implemented through log-sigmoid and cumulative sums. Padding contributes no hazard. The model itself remains float32. The output weights start with standard deviation 0.001 and bias logit(0.01), so it initially explores a long no-request prefix instead of requesting immediately with probability 0.5 at every frame. The initial 1% hazard is per eligible position, not per recording.',
  '', 'Adam uses LR 0.001, full pooled gradients and norm clipping at 1. Runs allow up to 200 updates, evaluate validation every five updates plus the first, require at least 50 updates, and stop after eight stale validation checks. Seeds 2026/2027/2028 vary initialization; there is no minibatch sampling noise. Probability mass, never-request mass, hazard quantiles, near-saturation fraction, expected F1 and expected traffic are logged.',
  '', 'Tests cover the hand example h=(0.2,0.3), giving probabilities (never=0.56, first=0.20, second=0.24), empty and padded candidate lists, logits ±1,000, probability gradients, full-pool versus chunked gradients, original causal feature equality, annotation invisibility and unreceived-feature perturbations. No NaN or probability-mass failure occurred.',
  '', 'The initialization and log-space computation prevent immediate numerical collapse, but they do not guarantee non-saturated learned hazards. Late training does drive many probabilities near zero, particularly for the communication objective. That behavior is recorded as an optimization limitation rather than hidden by clipping probabilities, adding entropy bonuses or forcing requests.',
  '', '**Validation selection and actual replay**','',
  'The fixed deterministic threshold grid is {0, .001, .0025, .005, .0075, .01, .015, .02, .03, .05, .075, .1, .2, .35, .5, .75, .9, .99, never}. The gate takes the first legal state with h>threshold; equality abstains. All 137 validation recordings are evaluated at every checkpoint/grid evaluation. Saved lookup is exact in this fixed-backbone policy family and is used for efficient selection. Every threshold of each selected checkpoint is then checked with actual full causal replay on all 137 recordings. Selected full event/action/time traces are also compared with the corresponding original V2 outcome, not only aggregate F1.',
  '', 'Constrained selection maximizes timely F1 subject to mean frame reporting delay ≤850 ms and p95 ≤1,400 ms. Ties prefer lower mean delay, fewer bytes, larger threshold and the earliest epoch. An unconstrained selector is saved over the same observed training run. Both selectors chose identical checkpoints and thresholds for all six runs: the proposed latency limits did not bind the selected V5 policies. All evaluated operating points, including unconstrained choices, are retained in validation_grid.csv.',
  '', '| Variant | Seed | Updates / selected | Threshold | Timely / ordinary F1 | Mean / p95 ms | Wire bytes / requests | Useful request precision |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for variant in CONFIG['variants']:
  for seed in CONFIG['seeds']:
   r=rows[f'{variant}/{seed}/constrained'];epochs=read(OUT/variant/str(seed)/'complete.json')['epochs'];t='never' if r['threshold'] is None else r['threshold']
   lines.append(f'| {variant} | {seed} | {epochs} / {r["epoch"]} | {t} | {pct(r["timely_boundary"]["micro_f1"])} / {pct(r["boundary"]["micro_f1"])} | {r["mean_frame_delay_ms"]:.1f} / {r["p95_frame_delay_ms"]:.1f} | {r["pcm_bytes"]:,} / {r["useful"]["requests"]} | {pct(r["useful"]["useful_request_precision"])} |')
 lines+=['', '| Variant | Three-seed mean timely F1 ± sample SD | Mean bytes per recording | Mean frame delay across seeds ms |','|---|---:|---:|---:|']
 for v,g in variants.items():
  rs=[rows[f'{v}/{s}/constrained'] for s in CONFIG['seeds']]
  lines.append(f'| {v} | {pct(g["timely_f1_mean"])} ± {100*g["timely_f1_sample_std"]:.3f} pp | {np.mean([r["pcm_bytes"] for r in rs])/137:.1f} | {np.mean([r["mean_frame_delay_ms"] for r in rs]):.1f} |')
 lines+=['', '**Equivalent-mechanics baselines and REFINE isolation**','', '| Policy | Timely / ordinary F1 | Mean / p95 ms | Wire bytes | REPORT / WAIT / REFINE |','|---|---:|---:|---:|---:|']
 for n,r in refs.items():lines.append(f'| {n} | {pct(r["timely_boundary"]["micro_f1"])} / {pct(r["boundary"]["micro_f1"])} | {r["mean_frame_delay_ms"]:.1f} / {r["p95_frame_delay_ms"]:.1f} | {r["pcm_bytes"]:,} | {action_text(r)} |')
 lines+=['', 'These are matched V1-environment mechanics, including V2’s separately verified REPORT and guarded-no-PCM traces, not the older legacy simulator. The standard uncertainty gate requests when min absolute signed hysteresis margin <0.15 and otherwise uses the frozen backbone. V2 rows retain their existing seed-2026 selections. All comparisons use the same 137 recordings.',
  '', 'REFINE-disabled V5 uses the same gate checkpoint but masks acquisition, and exactly recovers the frozen V1 backbone for every seed: 37.85% timely/ordinary F1, 792.3 ms mean, 1,020 ms p95 and zero PCM. Thus any V5 difference below is caused by allowing its learned acquisition schedule and the resulting backbone continuation, not by changing REPORT/WAIT logic.',
  '', '| Variant | Seed | REFINE on/off F1 difference [95% interval], pp | vs V2-B-190 | vs guarded |','|---|---:|---:|---:|---:|']
 for variant in CONFIG['variants']:
  for seed in CONFIG['seeds']:
   r=rows[f'{variant}/{seed}/constrained'];lines.append(f'| {variant} | {seed} | {ci(r["paired_vs_no_refine"]["timely_boundary"])} | {ci(r["paired_vs_V2-B-190"]["timely_boundary"])} | {ci(r["paired_vs_guarded"]["timely_boundary"])} |')
 lines+=['', 'Intervals use 2,000 paired source-group bootstrap resamples, seed 2026. They describe the repeatedly used validation partition after model selection; they are not independent confirmation of a generalization gain. Ordinary-F1 intervals and full action frequencies are retained in JSON/CSV.',
  '', '![Validation trade-off](ECE-M202A-Project/output/controller_v5/validation_tradeoff.png)',
  '', '**Retrieval at comparable traffic**','',
  'For each selected V5 policy, the uncertainty threshold is calibrated solely to its validation wire-byte total. Random retrieval uses a constant causal request hazard until the first request, with five fixed random seeds (8101–8105); its hazard is calibrated to the same traffic target. Calibration sweeps score breakpoints and minimizes absolute byte difference, then lower traffic. It uses no F1, annotation or branch-benefit criterion. Random numbers are reproducible from recording identity and current frame, with no future length input. Actual comparator policies are replayed on every validation recording and checked against saved outcomes.',
  '', '| Variant / seed | V5 F1 / bytes | Matched uncertainty F1 / bytes | Random F1 mean ± SD | Random byte range | Maximum absolute byte mismatch |','|---|---:|---:|---:|---:|---:|']
 for variant in CONFIG['variants']:
  for seed in CONFIG['seeds']:
   r=rows[f'{variant}/{seed}/constrained'];u=r['matched_comparators']['uncertainty']['summary'];random=[v['summary'] for k,v in r['matched_comparators'].items() if k.startswith('random')]
   rv=[x['timely_boundary']['micro_f1'] for x in random];bytes_=[x['pcm_bytes'] for x in random]
   mismatch=max(x['absolute_wire_difference'] for x in r['matched_comparators'].values())
   lines.append(f'| {variant}/{seed} | {pct(r["timely_boundary"]["micro_f1"])} / {r["pcm_bytes"]:,} | {pct(u["timely_boundary"]["micro_f1"])} / {u["pcm_bytes"]:,} | {pct(np.mean(rv))} ± {100*np.std(rv,ddof=1):.3f} pp | {min(bytes_):,}–{max(bytes_):,} | {mismatch:,} |')
 lines+=['', 'Accuracy-only V5 exceeds the five-seed random mean at each matched traffic target. It is effectively tied with matched uncertainty for seeds 2027 and 2028; seed 2026 is better than its matched uncertainty operating point. Therefore the results do not establish a consistent advantage over the simple uncertainty heuristic at comparable traffic. Detailed paired comparisons, ordinary F1, latency, useful-request precision and each random seed are preserved in comparison.json/csv.',
  '', '![Matched traffic](ECE-M202A-Project/output/controller_v5/matched_traffic.png)',
  '', '**Useful requests and stochastic/deterministic mismatch**','',
  'A request is called useful when removing that single request, replacing that recording with its no-refinement backbone outcome while keeping every other recording unchanged, lowers pooled timely F1. This definition directly follows the V5 accuracy objective and is used only for retrospective diagnostics. Precision is useful requests divided by selected requests; it is undefined when no request is made. This is different from positive fixed-rho reward. Each request’s marginal pooled-F1 effect and net reward gain at delay=0.005, communication=0.05 are saved.',
  '', 'For accuracy-only seeds 2026/2027/2028, 30/131, 27/123 and 29/125 requests are useful by this definition. Retrieval usage is high, but most requests are neutral or harmful to pooled F1. REFINE is not forced by the loss or a quota; the low selected deterministic threshold produces this traffic.',
  '', '| Variant / seed | Selected stochastic train / validation F1 | Selected train never probability | Selected train near-saturation fraction | Last-update train never probability / near-saturation fraction |','|---|---:|---:|---:|---:|']
 for variant in CONFIG['variants']:
  for seed in CONFIG['seeds']:
   st=audit['selected_probability_metrics'][f'{variant}/{seed}/constrained'];h=[r for r in training[f'{variant}/{seed}'] if 'stochastic_train' in r][-1]['stochastic_train']
   lines.append(f'| {variant}/{seed} | {pct(st["train"]["expected_timely_f1"])} / {pct(st["validation"]["expected_timely_f1"])} | {pct(st["train"]["mean_never_probability"])} | {pct(st["train"]["saturated_hazard_fraction"])} | {pct(h["mean_never_probability"])} / {pct(h["saturated_hazard_fraction"])} |')
 lines+=['', 'At the selected accuracy-only checkpoints, mean stochastic training never-request probability is high, while threshold 0.001 yields requests on most validation recordings. Training optimizes the stochastic distribution; a deterministic threshold changes that distribution. The validation threshold is therefore an operating-point selection, not proof that the stochastic objective and deployed policy are identical.',
  '', 'Late accuracy-only training reaches approximately 62–67% near-zero hazards; regularized runs reach roughly 94–98%, and mean never-request probability is above 99.99%. These are finite probabilities, not NaNs or missing probability mass. Selected accuracy-only checkpoints occur earlier, with only a few percent of hazards below 1e−6. Still, vanishing-gradient/abstention behavior and the fixed threshold grid limit what can be concluded about convergence. No post hoc entropy bonus, probability floor, forced quota, regularization sweep or architecture change was applied.',
  '', '![Training and probability behavior](ECE-M202A-Project/output/controller_v5/training_probabilities.png)',
  '', '**Latency, equivalence and preservation checks**','', '| Variant / seed | Measured observation/selection p95 ms | Overhead timely F1 | Overhead mean / p95 ms | Fits 850/1400? |','|---|---:|---:|---:|---|']
 for variant in CONFIG['variants']:
  for seed in CONFIG['seeds']:
   r=rows[f'{variant}/{seed}/constrained'];o=r['overhead']
   lines.append(f'| {variant}/{seed} | {r["charged_controller_ms"]:.4f} | {pct(o["timely_boundary"]["micro_f1"])} | {o["mean_frame_delay_ms"]:.1f} / {o["p95_frame_delay_ms"]:.1f} | {"yes" if feasible(o) else "no"} |')
 mass=max(v[part]['max_probability_mass_error'] for v in audit['selected_probability_metrics'].values() for part in ['train','validation'])
 lines+=['', f'The audit verified {audit["saved_outcomes_verified"]:,} saved complete outcomes and {audit["all_threshold_checks"]} selected-checkpoint threshold settings on complete validation recordings. Maximum probability-sum error across selected models and both allowed partitions was {mass:.3g}. Selected replay preserves exact events, requests, action sequences, scorer counts and finalization times (MAE-only comparison allows 1e−9 ms summation-order tolerance). No invalid requests or per-recording budget violations occurred. Mean/p95 latency and wire costs are measured from complete traces.',
  '', f'Preservation hashes passed for {preserved["previous_files_verified"]:,} previous-version files, plus frozen model/DSP/firmware provenance checks. No prior code, result or checkpoint was changed. The only implementation repair after training cast two diagnostic NumPy integer counts to Python integers for JSON output. It changed no input, target, gradient, policy or trained weight. The original source file and before/after hashes are saved; evaluation resumed without retraining.',
  '', '**Limitations and decision on extra feature history**','',
  '- This exact optimization covers only the fixed V1 REPORT/WAIT backbone with at most one request. It does not optimize future WAIT decisions, multiple requests, or a different continuation policy.',
  '- The frozen audio models, deterministic timing, finite coverage and ordered EOF assumptions remain. No new physical Nano calibration or deployment was performed.',
  '- The stochastic objective and deterministic threshold policy can differ greatly in traffic. A smaller training cost is not guaranteed to select a lower-traffic deterministic controller when validation prioritizes F1.',
  '- Low-probability saturation emerges later in optimization. Initialization, log-space arithmetic and exact gradients solve numerical/probability errors, but do not prove escape from local abstention solutions. The selected models are not claimed to be globally optimal.',
  '- High request rates and approximately 22–23% useful-request precision leave a large gap to the privileged oracle. Validation results are competitive with a simple uncertainty threshold rather than consistently better.',
  '- Both selection modes are reported, but all selected policies satisfy the latency limits. Their equality does not imply the limits never matter outside this restricted backbone family.',
  '- The same development corpus and validation partition have been reused across versions. Seed variation measures initialization variability, not unseen-domain generalization. Internal-test and public-evaluation recordings were not accessed.',
  '', 'No recent-feature-history ablation was added. The current inputs already produce a consistent validation gain over V1, while the more immediate limitations are stochastic-to-deterministic conversion, acquisition cost, saturation and weak superiority over matched uncertainty. These results do not isolate missing recent history as the cause. The primary experiment is kept intact rather than adding representation changes after inspecting validation.',
  '', '**Artifacts and reproduction**','',
  '- '+link(ROOT/'learned_controller_v5/README.md','Implementation and usage')+', '+link(OUT/'protocol.json','pre-fit protocol')+'.',
  '- '+link(OUT/'communication_diagnostic.json','communication sensitivity and oracle selections')+', '+link(OUT/'communication_diagnostic.csv','diagnostic CSV')+'.',
  '- '+link(OUT/'comparison.json','all metrics, matched controls and paired intervals')+', '+link(OUT/'comparison.csv','comparison CSV')+', '+link(OUT/'validation_grid.csv','all epoch/threshold candidates')+'.',
  '- '+link(OUT/'correctness.json','probability/gradient/causality checks')+', '+link(OUT/'acceptance_audit.json','full audit and selected probability metrics')+', '+link(OUT/'preservation_audit.json','preservation audit')+'.',
  '- `data/{train,validation}` stores verified eligible 190-vectors, candidate frames and every complete outcome’s timely/ordinary counts, wire bytes, delays, actions and reward components. Original full event traces remain in the hashed V2 sidecars.',
  '- `{accuracy,communication}/{2026,2027,2028}` stores configurations, training logs, initial probability diagnostics, best constrained/unconstrained and last optimizer checkpoints, complete replay/no-refinement/overhead traces, per-request diagnostics and all matched random/uncertainty outcomes.',
  '- `epoch*_threshold_replay_checks.json` records actual-replay verification for every threshold of the selected checkpoint. Source manifests and the isolated serialization repair are retained. `pilot.log`, `worker_*.log`, `pipeline.log` and `audit.log` retain execution logs.',
  '', '```bash',f'cd {ROOT}','export MPLCONFIGDIR="$PWD/cache/matplotlib"','export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1',
  './.conda/bin/python -u -m learned_controller_v5.run --stage prepare',
  './.conda/bin/python -u -m learned_controller_v5.run --stage pilot',
  './.conda/bin/python -u -m learned_controller_v5.run --stage all',
  './.conda/bin/python scripts/audit_controller_v5.py',
  './.conda/bin/python scripts/report_controller_v5.py','```','',
  'Completed stages are reused. Evaluation can resume with `--stage evaluate` without fitting again. To reproduce from scratch, archive only the V5 output directory under a new name and rerun using the same prepared resources; preserve all previous versions. No commit or push was performed.']
 p=ROOT.parent/'Controller_V5_Results.md';p.write_text('\n'.join(lines)+'\n');print('Saved',p)

if __name__=='__main__':main()
