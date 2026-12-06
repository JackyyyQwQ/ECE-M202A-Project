"""Render V4 validation results and scientific figures without further selection."""
from pathlib import Path
import sys,csv,os,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from learned_controller_v4.common import *

def pct(x):return f'{100*x:.2f}%'
def ci(v):return f'{100*v["point"]:+.2f} [{100*v["low"]:+.2f}, {100*v["high"]:+.2f}]'
def link(p,label):return f'[{label}](ECE-M202A-Project/{p.relative_to(ROOT)})'
def actions(r):return '/'.join(str(r['actions'].get(k,0)) for k in ['REPORT','LOOKAHEAD','REFINE'])
def csvrow(name,r):return [name,r['timely_boundary']['micro_f1'],r['boundary']['micro_f1'],
 r['mean_frame_delay_ms'],r['p95_frame_delay_ms'],r['pcm_bytes'],*[r['actions'].get(k,0) for k in ['REPORT','LOOKAHEAD','REFINE']],
 r.get('mean_reward'),r.get('mean_original_reward'),feasible(r),r['late_frames'],r['invalid_requests']]
FIELDS=['policy','timely_F1','ordinary_F1','mean_frame_delay_ms','p95_frame_delay_ms','pcm_wire_bytes','REPORT','WAIT','REFINE',
 'mean_reward_at_configuration_coefficient','mean_reward_at_0.02','latency_feasible','late_frames','invalid_requests']

def main():
 d=read(OUT/'comparison.json');rows=d['controllers'];refs=d['baselines'];groups=d['coefficient_summary']
 analysis=read(OUT/'pretraining_analysis.json');audit=read(OUT/'acceptance_audit.json');reconstruction=read(OUT/'reconstruction_audit.json')
 preferred=d['highest_mean_constrained_f1_coefficient'];primary=rows[f'{preferred}/2026/constrained']
 grid=[]
 for c in COEFFICIENTS:
  for seed in CONFIG['seeds']:
   folder=OUT/tag(c)/str(seed)
   for row in (json.loads(line) for line in (folder/'training.jsonl').read_text().splitlines()):
    for item in row['grid']:grid.append({'coefficient':c,'seed':seed,'epoch':row['epoch'],'margin':item['margin'],'summary':item['summary']})
 with (OUT/'all_validation_candidates.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['coefficient','seed','epoch','margin',*FIELDS[1:]])
  for item in grid:w.writerow([item['coefficient'],item['seed'],item['epoch'],item['margin'],*csvrow('',item['summary'])[1:]])
 with (OUT/'comparison.csv').open('w') as f:
  w=csv.writer(f);w.writerow(FIELDS)
  for n,r in refs.items():w.writerow(csvrow(n,{**r,'mean_original_reward':r['rewards']['0.02']}))
  for n,r in rows.items():
   w.writerow(csvrow(n,r));w.writerow(csvrow(n+'/no_refine',r['no_refine']));w.writerow(csvrow(n+'/overhead',r['overhead']))
 with (OUT/'baseline_rewards.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['partition','policy',*map(tag,COEFFICIENTS)])
  for n,r in analysis['available_training_baseline_rewards'].items():w.writerow(['train',n,*[r[tag(c)] for c in COEFFICIENTS]])
  for n,r in analysis['validation_baselines'].items():w.writerow(['validation',n,*[r['mean_rewards'][tag(c)] for c in COEFFICIENTS]])
 # Pareto frontier in timely F1, mean/p95 delay, and wire bytes, among evaluated candidates only.
 unique={tuple([x['summary']['timely_boundary']['micro_f1'],x['summary']['mean_frame_delay_ms'],x['summary']['p95_frame_delay_ms'],x['summary']['pcm_bytes']]):x for x in grid}
 candidates=list(unique.values());values=np.array([[-x['summary']['timely_boundary']['micro_f1'],x['summary']['mean_frame_delay_ms'],x['summary']['p95_frame_delay_ms'],x['summary']['pcm_bytes']] for x in candidates])
 pareto=[x for i,x in enumerate(candidates) if not ((values<=values[i]).all(1)&(values<values[i]).any(1)).any()]
 write_json(OUT/'pareto_frontier.json',{'definition':'maximize timely F1; minimize mean delay, p95 delay, wire bytes; evaluated V4 grid only','candidates':pareto})
 os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 colors={tag(c):f'C{i}' for i,c in enumerate(COEFFICIENTS)}
 fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
 for n in ['REPORT','V1','guarded','V2-B-190','V3-2026']:
  ax.plot(COEFFICIENTS,[refs[n]['rewards'][tag(c)] for c in COEFFICIENTS],marker='o',label=n)
 ax.set(xlabel='Delay penalty coefficient',ylabel='Mean validation reward',title='The baseline reward ordering changes');ax.legend();ax.grid(alpha=.2)
 fig.savefig(OUT/'reward_alignment.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(15,4.6),layout='constrained')
 fields=['mean_frame_delay_ms','p95_frame_delay_ms','pcm_bytes'];labels=['Mean frame delay (ms)','p95 frame delay (ms)','PCM wire bytes per recording']
 for ax,field,label in zip(axes,fields,labels):
  scale=1/137 if field=='pcm_bytes' else 1
  for c in COEFFICIENTS:
   allrows=[x for x in grid if x['coefficient']==c]
   ax.scatter([x['summary'][field]*scale for x in allrows],[100*x['summary']['timely_boundary']['micro_f1'] for x in allrows],s=4,color=colors[tag(c)],alpha=.08)
   for mode,marker in [('constrained','o'),('unconstrained','x')]:
    rr=[rows[f'{tag(c)}/{s}/{mode}'] for s in CONFIG['seeds']]
    ax.scatter([r[field]*scale for r in rr],[100*r['timely_boundary']['micro_f1'] for r in rr],marker=marker,s=48,color=colors[tag(c)],label=f'{tag(c)} {mode}')
  for n in ['REPORT','V1','guarded','V2-B-190']:
   r=refs[n];ax.scatter(r[field]*scale,100*r['timely_boundary']['micro_f1'],marker='D',color='black',s=20)
   ax.annotate(n,(r[field]*scale,100*r['timely_boundary']['micro_f1']),fontsize=7,xytext=(3,3),textcoords='offset points')
  if field!='pcm_bytes':ax.axvline(850 if field=='mean_frame_delay_ms' else 1400,color='gray',linestyle='--')
  ax.set(xlabel=label,ylabel='Timely boundary F1 (%)');ax.grid(alpha=.15)
 axes[2].legend(fontsize=6,loc='lower right');fig.savefig(OUT/'validation_tradeoff.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
 for ax,c in zip(axes.flat,COEFFICIENTS):
  for seed in CONFIG['seeds']:
   h=[json.loads(x) for x in (OUT/tag(c)/str(seed)/'training.jsonl').read_text().splitlines()]
   ax.plot([v['epoch'] for v in h],[100*v['choices']['constrained']['summary']['timely_boundary']['micro_f1'] for v in h],label=str(seed))
  ax.axhline(100*refs['V1']['timely_boundary']['micro_f1'],color='black',linestyle='--',label='V1')
  ax.set(title=f'Delay coefficient {tag(c)}',xlabel='Epoch',ylabel='Best feasible margin F1 (%)');ax.grid(alpha=.2);ax.legend(fontsize=8)
 fig.savefig(OUT/'training_curves.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
 for i,c in enumerate(COEFFICIENTS):
  rr=[rows[f'{tag(c)}/{s}/constrained'] for s in CONFIG['seeds']]
  point=np.array([r['paired_vs_no_refine']['timely_boundary']['point'] for r in rr])*100
  lows=np.array([r['paired_vs_no_refine']['timely_boundary']['low'] for r in rr])*100
  highs=np.array([r['paired_vs_no_refine']['timely_boundary']['high'] for r in rr])*100
  ax.errorbar(np.arange(3)+i*4,point,yerr=[point-lows,highs-point],fmt='o',capsize=3,label=tag(c))
 ax.axhline(0,color='gray');ax.set(xticks=[j+i*4 for i in range(4) for j in range(3)],xticklabels=[str(s) for _ in COEFFICIENTS for s in CONFIG['seeds']],ylabel='REFINE-enabled minus masked F1 (pp)',title='Refinement ablation: selected constrained policies');ax.legend(title='Delay coefficient');ax.grid(axis='y',alpha=.2)
 fig.savefig(OUT/'refinement_ablation.png',dpi=180);plt.close(fig)
 # Document factual results; interpretation is reviewed after rendering.
 lines=['# Controller V4 results','', 'Objective alignment · 2,000 ms deadline · 9,000-byte budget · validation only','',
  '**Completed:** independent reconstruction of saved V3 outcomes, four reward coefficients, pretraining analysis, correctness checks, a two-epoch pilot, 12 full training runs, constrained and unconstrained checkpoint selection, full-recording REFINE on/off and overhead evaluations, and preservation audit. No internal-test or public-evaluation data was evaluated.','',
  f'The highest three-seed mean constrained timely F1 is **{pct(groups[preferred]["timely_f1"]["mean"])}**, at delay coefficient **{preferred}**. V1 achieves {pct(refs["V1"]["timely_boundary"]["micro_f1"])}, V2-B-190 {pct(refs["V2-B-190"]["timely_boundary"]["micro_f1"])}, and guarded no-PCM {pct(refs["guarded"]["timely_boundary"]["micro_f1"])}. The coefficient is compared using all three seeds; the best individual seed is not substituted for the mean.',
  '', '**Interpretation**','',
  'Reducing the accumulated delay price corrects the measured baseline reward ordering: at 0, 0.0025 and 0.005, V1 and guarded no-PCM earn more validation reward than immediate REPORT. This does not make the fixed-rho surrogate identical to pooled F1, nor guarantee that conditional action ranking will produce a better closed-loop policy. The tables below distinguish reward alignment from actual recording performance.',
  '', f'At the best mean-performing coefficient ({preferred}), the three-seed mean improves by {100*(groups[preferred]["timely_f1"]["mean"]-groups["0.02"]["timely_f1"]["mean"]):+.2f} percentage points over the original-coefficient control. Its seed-2026 controller reaches {pct(primary["timely_boundary"]["micro_f1"])}, with mean/p95 delay {primary["mean_frame_delay_ms"]:.1f}/{primary["p95_frame_delay_ms"]:.1f} ms. The best individual constrained V4 run reaches {pct(max(r["timely_boundary"]["micro_f1"] for r in rows.values() if r["mode"]=="constrained"))}; this is a selected validation result, not the three-seed headline.',
  '', f'Zero delay penalty gives a lower constrained three-seed mean ({pct(groups["0"]["timely_f1"]["mean"])}) than the original control ({pct(groups["0.02"]["timely_f1"]["mean"])}). Thus removing the penalty completely is not supported by this experiment. The intermediate coefficient improves the mean, but the existing higher-accuracy baselines still lead. This is evidence that reward misalignment is real and only part of the current limitation.',
  '', '**What is preserved**','',
  'V4 imports the existing V3 causal feature builder, exact training-only scaler, 190→128→128→3 ReLU MLP, action policy, pairwise logistic loss, frozen audio runtime and hardware-calibrated replay. No new architecture, class weighting, acquisition quota or REFINE bonus is introduced. The same 639 training and 137 validation recordings, masks, 2,000 ms deadline, 9,000-byte cap, training rho 0.3499098716997137 and byte coefficient 0.05 remain fixed. V1, V2, V3, the deadline sweep, models, DSP and firmware are unchanged.',
  '', 'The 190 inputs are the existing 61 causal environment features, 128 standardized current compact features and normalized current frame position. The recordings are the preserved source-group partitions of the real validation corpus; synthetic audio is not added. Historical development reuse of this corpus remains a limitation. The internal-test split is only covered by preservation hashes, never loaded for V4 rollout, target generation or metric selection.',
  '', '**Independent reconstruction and target reuse**','',
  f'All {reconstruction["legal_entries_verified"]:,} legal V3 branch entries were verified, including {reconstruction["unique_outcomes_reconstructed"]:,} unique complete outcomes within recordings. Original return reconstruction maximum absolute error was {reconstruction["max_original_return_error"]}. The verifier re-scores saved events against annotations, reconstructs the initial empty-event utility, derives absolute finalization times from frame delays and frame indices, and independently counts wire bytes using the USB framing function. It compares stored finalization times, utility, cost and scorer counts. This is independent reward arithmetic around the unchanged project boundary scorer; it is not a second independently implemented matching algorithm.',
  '', 'For a complete rollout, let U = 2TP − rho(2TP+FP+FN), D = Σ max(0, t_report(i) − t_immediate(i))/320, and B = PCM wire bytes. The recalculated return is:',
  '', '```text','G_c = U_final − U_initial − c D − 0.05 B/9000','    = G_0.02 + (0.02 − c) D','```',
  '', 'The immediate reference time is first-arrival 1,146 ms + batch-index × 320 ms + head cost (14 ms for the first batch, otherwise 2 ms). The delay term sums extra delay over frames; it is neither mean reporting delay nor raw event latency. Full prefix costs are included in saved returns but cancel in same-state pairwise differences. Masks and float64 targets are retained.',
  '', 'No training target required new audio inference or a newly generated counterfactual trajectory. V4 stores independent reward components and four sets of new target arrays; observations and complete traces remain referenced to the hashed V3 files. Actual policy selection/evaluation still uses full replay, because new policies can visit new histories. Shared deterministic inference caches are reused and may be extended by these evaluations.',
  '', '| Partition | Recordings | States | Post-refinement states |', '|---|---:|---:|---:|',
  '| train | 639 | 103,678 | 11,983 |','| validation | 137 | 22,140 | 2,560 |',
  '', '**Baseline reward alignment, measured before training**','',
  'V3’s headline reward comparison was on validation recordings. The same mismatch also occurs on the available training REPORT/V1 traces. The following training rows and matched-mechanics validation rows are kept separate; training guarded/V2/V3 trajectories were not regenerated merely to fill this table.',
  '', '| Partition / policy | c=0 | c=0.0025 | c=0.005 | c=0.02 |','|---|---:|---:|---:|---:|']
 for n,r in analysis['available_training_baseline_rewards'].items():lines.append('| train / '+n+' | '+' | '.join(f'{r[tag(c)]:.5f}' for c in COEFFICIENTS)+' |')
 for n,r in analysis['validation_baselines'].items():lines.append('| validation / '+n+' | '+' | '.join(f'{r["mean_rewards"][tag(c)]:.5f}' for c in COEFFICIENTS)+' |')
 lines+=['', 'On these validation traces the reward crossover against REPORT is approximately c=0.00639 for V1 and c=0.00568 for guarded no-PCM. Guarded has higher F1 than V1, yet at c=0.005 its reward is still slightly lower than V1’s: reducing this one cost does not completely align every policy ordering with F1. These are descriptive intersections of saved reward lines, not newly tuned coefficients.',
  '', '**Action preferences and opportunity magnitude, measured before training**','',
  'Counts below cover the same 103,678 training states. A beneficial WAIT beats REPORT; a beneficial REFINE beats the best legal REPORT/WAIT alternative. There are 97,430 legal WAIT comparisons and 91,695 legal REFINE comparisons. Counts are state opportunities under the frozen V1 REPORT/WAIT continuation, not independent recordings or realized request precision. The complete JSON also contains validation, backbone-path-only and REFINE-versus-REPORT statistics.',
  '', '| c | Best REPORT / WAIT / REFINE | Beneficial WAIT count / mean gain | Beneficial REFINE count / mean gain | Sum positive WAIT / REFINE gains |','|---|---:|---:|---:|---:|']
 for c in COEFFICIENTS:
  r=analysis['action_preferences']['train'][tag(c)]['all'];w=r['WAIT_vs_REPORT'];f=r['REFINE_vs_best_RW'];counts=r['best_action_counts']
  lines.append(f'| {tag(c)} | {counts["0"]:,} / {counts["1"]:,} / {counts["2"]:,} | {w["positive"]:,} / {w["positive_mean"]:.4f} | {f["positive"]:,} / {f["positive_mean"]:.4f} | {w["positive_sum"]:.2f} / {f["positive_sum"]:.2f} |')
 lines+=['', 'Target preference ties use the same 1e−10 tolerance as the unchanged loss, followed by REPORT→WAIT→REFINE priority. This avoids floating-point residuals at c=0 creating false WAIT preferences. It changes descriptive counts only; model action-score tie-breaking is unchanged.',
  '', 'Reducing the coefficient increases the magnitude of accuracy-improving opportunities but does not monotonically increase their count. Some REFINE branches reduce later WAIT delay under the frozen continuation, so part of their positive original return came from delay savings. At c=0, 94,826 legal REPORT/WAIT pairs have equal returns and are ignored by the ranking loss. This removes many small negative WAIT examples; the remaining comparisons and relative gap weights differ substantially even though the network and loss formula are fixed.',
  '', '| c | Unequal / ignored equal legal pairs | Sum gap weights | REPORT/WAIT weight | WAIT-winning weight |','|---|---:|---:|---:|---:|']
 for c in COEFFICIENTS:
  r=audit['pair_statistics']['train'][tag(c)]
  lines.append(f'| {tag(c)} | {r["unequal_pairs"]:,} / {r["equal_pairs"]:,} | {r["sum_weights"]:.2f} | {r["report_wait_weights"]:.2f} | {r["wait_winning_weight"]:.2f} |')
 lines+=['','![Baseline reward alignment](ECE-M202A-Project/output/controller_v4/reward_alignment.png)',
  '', '**Training and validation-only selection**','',
  'Every coefficient uses seeds 2026, 2027 and 2028, Adam at 1e−4, batch size 256, a maximum of 30 epochs and five epochs without improvement in constrained validation timely F1. The unchanged loss is Σ |Ga−Gb| softplus(−sign(Ga−Gb)(sa−sb)) / Σ |Ga−Gb| over legal unequal pairs. No equal or illegal pair contributes a gradient. Reward labels remain float64; features and network remain float32.',
  '', 'At each epoch, all 137 validation recordings are replayed for the unchanged common score-margin grid {0, 0.05, 0.1, 0.2, 0.4, 1.0, REPORT-only}. A margin is subtracted from WAIT and REFINE scores before legal argmax. Constrained selection maximizes pooled timely F1 among candidates with pooled mean frame delay ≤850 ms and p95 ≤1,400 ms. Ties prefer lower mean delay, fewer bytes, larger margin, then the earliest checkpoint. A parallel unconstrained selector uses the same observed epochs and tie-breaks without the two validation limits. REPORT-only is always a feasible fallback.',
  '', 'The two selectors do not train different networks within a coefficient/seed run. Unconstrained results are the best over the same constrained-stopped run, not over a separate unrestricted-length training search. Both selected checkpoints and all candidate summaries are saved. Identical selections share evaluated outcomes. No coefficient, seed, epoch or margin is chosen using test data.',
  '', '**Constrained complete-recording results**','',
  '| c | Seed | Epochs / selected | Margin | Timely / ordinary F1 | Mean / p95 ms | Wire bytes | REPORT / WAIT / REFINE | Reward at c / at 0.02 |',
  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for c in COEFFICIENTS:
  for seed in CONFIG['seeds']:
   r=rows[f'{tag(c)}/{seed}/constrained'];sel=r['selected'];epochs=read(OUT/tag(c)/str(seed)/'complete.json')['epochs']
   lines.append(f'| {tag(c)} | {seed} | {epochs} / {sel["epoch"]} | {sel["margin"]} | {pct(r["timely_boundary"]["micro_f1"])} / {pct(r["boundary"]["micro_f1"])} | {r["mean_frame_delay_ms"]:.1f} / {r["p95_frame_delay_ms"]:.1f} | {r["pcm_bytes"]:,} | {actions(r)} | {r["mean_reward"]:.5f} / {r["mean_original_reward"]:.5f} |')
 lines+=['', '| c | Three-seed timely F1 mean ± sample SD | Mean delay across seeds (ms) | Mean bytes per recording | Mean REFINE on/off F1 gain (pp) |','|---|---:|---:|---:|---:|']
 for c in COEFFICIENTS:
  r=groups[tag(c)];lines.append(f'| {tag(c)} | {pct(r["timely_f1"]["mean"])} ± {100*r["timely_f1"]["std"]:.2f} pp | {r["mean_delay_ms"]["mean"]:.1f} | {r["pcm_bytes"]["mean"]/137:.1f} | {100*r["refine_f1_gain"]["mean"]:+.3f} |')
 lines+=['','**Unconstrained complete-recording results**','',
  '| c | Seed | Epoch / margin | Timely / ordinary F1 | Mean / p95 ms | Fits 850 / 1400 limits? | Bytes | WAIT / REFINE | Reward at c |','|---|---:|---:|---:|---:|---|---:|---:|---:|']
 for c in COEFFICIENTS:
  for seed in CONFIG['seeds']:
   r=rows[f'{tag(c)}/{seed}/unconstrained'];s=r['selected']
   lines.append(f'| {tag(c)} | {seed} | {s["epoch"]} / {s["margin"]} | {pct(r["timely_boundary"]["micro_f1"])} / {pct(r["boundary"]["micro_f1"])} | {r["mean_frame_delay_ms"]:.1f} / {r["p95_frame_delay_ms"]:.1f} | {"yes" if feasible(r) else "no"} | {r["pcm_bytes"]:,} | {r["actions"].get("LOOKAHEAD",0)} / {r["actions"].get("REFINE",0)} | {r["mean_reward"]:.5f} |')
 lines+=['', 'Raw rewards from different coefficients should not be compared as if they were the same objective. The constrained table includes a common c=0.02 anchor, and the JSON/CSV retain both values for every evaluated policy. The all-candidate CSV and four-metric Pareto frontier expose accuracy, mean delay, p95 delay and traffic jointly. The plotted cloud includes infeasible candidates; selected constrained and unconstrained policies have different markers.',
  '', '![Validation accuracy, latency and traffic](ECE-M202A-Project/output/controller_v4/validation_tradeoff.png)',
  '', '**Equivalent-mechanics baseline comparison**','',
  '| Policy | Timely / ordinary F1 | Mean / p95 delay ms | Bytes | REPORT / WAIT / REFINE |','|---|---:|---:|---:|---:|']
 for n,r in refs.items():lines.append(f'| {n} | {pct(r["timely_boundary"]["micro_f1"])} / {pct(r["boundary"]["micro_f1"])} | {r["mean_frame_delay_ms"]:.1f} / {r["p95_frame_delay_ms"]:.1f} | {r["pcm_bytes"]:,} | {actions(r)} |')
 lines+=['', 'Existing matched-environment baseline traces are reused, including V2’s verified REPORT and guarded-no-PCM runs. All rows use the same 137 recordings, boundary scorer and V1 environment mechanics; the older legacy simulator is not mixed into the comparison. V2 rows use their previously frozen seed-2026 policies; all three V3 seeds are retained. Frame delay is pooled over 19,580 reporting frames. Traffic includes PCM protocol framing but excludes the unchanged feature stream.',
  '', '| c | Seed | Δ timely F1 vs V1 [95% interval], pp | vs guarded | vs V2-B-190 | vs same-seed V3 |','|---|---:|---:|---:|---:|---:|']
 for c in COEFFICIENTS:
  for seed in CONFIG['seeds']:
   r=rows[f'{tag(c)}/{seed}/constrained'];lines.append(f'| {tag(c)} | {seed} | '+' | '.join(ci(r['paired_vs_'+n]['timely_boundary']) for n in ['V1','guarded','V2-B-190',f'V3-{seed}'])+' |')
 lines+=['', 'Intervals use 2,000 paired source-group bootstrap samples, seed 2026. These are descriptive validation intervals after repeated development and selection, not independent confirmatory significance tests. REPORT comparisons and ordinary-F1 intervals are saved in JSON.',
  '', '**REFINE isolation for every selected controller**','',
  'Each selected model is replayed again with action 2 masked. The weights, checkpoint, score margin and REPORT/WAIT ranking stay fixed. This measures the complete-policy effect of allowing retrieval, including its downstream state and timing effects. It does not attribute each individual request’s counterfactual benefit, and no new expensive three-way diagnostic branches were generated for V4.',
  '', '| c | Seed | Selector | Full / masked timely F1 | Δ [95% interval], pp | Full / masked mean delay ms | Full / masked reward at c |','|---|---:|---|---:|---:|---:|---:|']
 for c in COEFFICIENTS:
  for seed in CONFIG['seeds']:
   for mode in ['constrained','unconstrained']:
    r=rows[f'{tag(c)}/{seed}/{mode}'];n=r['no_refine']
    lines.append(f'| {tag(c)} | {seed} | {mode} | {pct(r["timely_boundary"]["micro_f1"])} / {pct(n["timely_boundary"]["micro_f1"])} | {ci(r["paired_vs_no_refine"]["timely_boundary"])} | {r["mean_frame_delay_ms"]:.1f} / {n["mean_frame_delay_ms"]:.1f} | {r["mean_reward"]:.5f} / {n["mean_reward"]:.5f} |')
 lines+=['', 'At c=0.005, allowing REFINE changes timely F1 by −0.158, +0.039 and +0.521 percentage points across seeds 2026/2027/2028; all three paired intervals include zero. The mean gain is +0.134 pp, versus +0.317 pp for the original-coefficient control. Lowering the delay cost therefore does not establish a stronger or consistently positive refinement contribution. More requests alone are not treated as success.',
  '', 'Every masked policy sends zero PCM bytes. Masked p95 delay, ordinary F1, action frequencies and constraints are retained in comparison.json and comparison.csv. Ablations are reported without reselecting checkpoints or margins.',
  '', '![Refinement ablation](ECE-M202A-Project/output/controller_v4/refinement_ablation.png)',
  '', '**Correctness, original-coefficient control and overhead**','',
  f'The final audit checked {audit["recalculated_legal_targets_checked"]:,} recalculated legal targets across the four coefficients and {audit["complete_recording_outcomes_checked"]:,} saved recording outcomes, including no-REFINE and overhead runs. It verified input/scaler and split identity, original source/outcome hashes, every selected checkpoint against the full logged validation grid, per-recording byte caps, request counts, chronological finalization and independent outcome reward reconstruction. The 0.02 targets are bitwise identical to V3.',
  '', '| Seed | V3 epoch / V4 c=0.02 epoch | V3 / V4 margin | Max weight difference |','|---|---:|---:|---:|']
 for r in audit['original_coefficient_reproduction']:lines.append(f'| {r["seed"]} | {r["v3_epoch"]} / {r["v4_epoch"]} | {r["v3_margin"]} / {r["v4_margin"]} | {r["max_abs_weight_difference"]} |')
 lines+=['', '| c | Seed | Measured controller p95 ms | Nominal / overhead timely F1 | Overhead mean / p95 ms | Feasible with overhead? |','|---|---:|---:|---:|---:|---|']
 for c in COEFFICIENTS:
  for seed in CONFIG['seeds']:
   r=rows[f'{tag(c)}/{seed}/constrained'];o=r['overhead']
   lines.append(f'| {tag(c)} | {seed} | {r["charged_controller_ms"]:.4f} | {pct(r["timely_boundary"]["micro_f1"])} / {pct(o["timely_boundary"]["micro_f1"])} | {o["mean_frame_delay_ms"]:.1f} / {o["p95_frame_delay_ms"]:.1f} | {"yes" if feasible(o) else "no"} |')
 allfinal=list(rows.values());late=sum(r['late_frames'] for r in allfinal);invalid=sum(r['invalid_requests'] for r in allfinal)
 lines+=['', f'Selected nominal full-policy evaluations contain {late} late frames and {invalid} invalid requests across the 24 selector entries (identical selections can appear twice). Each recording remains within 9,000 wire bytes. Selection uses the unchanged nominal hardware timing; the separate overhead replay adds measured observation-plus-choice p95 time per decision without retuning. Measurements were made during concurrent laptop training and are environment-specific, not a new hardware calibration.',
  '', '**Limitations and next decisions**','',
  '- The fixed-rho linear utility is a surrogate for pooled boundary F1. Removing the delay price corrects one mismatch without eliminating false-positive/false-negative weighting, ratio-metric or traffic trade-offs.',
  '- At c=0, equal-return WAIT pairs disappear from the loss. This changes the supervision density and the relative weights of remaining pairs, so the experiment changes more than a deployment latency preference.',
  '- Labels still use the frozen V1 REPORT/WAIT continuation and its state distribution, plus two sampled post-refinement histories. A newly learned policy may visit states not represented by these tables. No policy-improvement iteration or new teacher was introduced.',
  '- The common margin grid is deliberately unchanged. An infeasible high-F1 policy and a much faster feasible policy can bracket the limits; no finer margin search was added after inspecting results.',
  '- Early stopping follows constrained validation F1. Unconstrained checkpoints are best only over the same observed epochs. Runs stopped at different epochs, so these results are not a convergence guarantee.',
  '- Validation has been reused for several project versions and now for coefficient/checkpoint/margin comparison. Three seeds describe training variability. Generalization and final coefficient choice still require a later frozen evaluation protocol; neither held-out test partition was accessed here.',
  '- All experiments retain deterministic desktop timing, finite recording coverage, ordered EOF and one usable PCM request per recording. No physical Nano validation was possible or needed for this objective-alignment experiment.',
  '', '![Training curves](ECE-M202A-Project/output/controller_v4/training_curves.png)',
  '', '**Artifacts and reproduction**','',
  '- '+link(ROOT/'learned_controller_v4/README.md','Implementation and usage')+'.',
  '- '+link(OUT/'protocol.json','Frozen configuration')+', '+link(OUT/'pretraining_analysis.json','pretraining reward and opportunity analysis')+', '+link(OUT/'reconstruction_audit.json','independent reconstruction audit')+'.',
  '- '+link(OUT/'comparison.json','complete comparisons and intervals')+', '+link(OUT/'comparison.csv','metrics CSV')+', '+link(OUT/'all_validation_candidates.csv','all epoch/margin candidates')+', '+link(OUT/'pareto_frontier.json','evaluated Pareto frontier')+'.',
  '- '+link(OUT/'acceptance_audit.json','final correctness audit')+', '+link(OUT/'preservation_audit.json','previous-version preservation audit')+'.',
  '- `components/{train,validation}` stores independently reconstructed utility/byte terms and delay units with V3 source hashes; `targets/{coefficient}/{partition}` stores recalculated returns. V3 retains the unchanged observations, masks and complete trajectories.',
  '- `{coefficient}/{seed}` stores configuration, every epoch/margin metric in `training.jsonl`, best constrained/unconstrained and last optimizer checkpoints, selected ranking metrics, selection identities, and full/no-REFINE/overhead recording traces. `worker_*.log`, `pilot.log`, `pipeline.log` retain run logs.',
  '', '```bash',f'cd {ROOT}','export MPLCONFIGDIR="$PWD/cache/matplotlib"','export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1',
  './.conda/bin/python -u -m learned_controller_v4.run --stage prepare',
  './.conda/bin/python -u -m learned_controller_v4.run --stage pilot',
  './.conda/bin/python -u -m learned_controller_v4.run --stage all',
  './.conda/bin/python scripts/audit_controller_v4.py',
  './.conda/bin/python scripts/report_controller_v4.py','```','',
  'Completed stages are reused. Full training uses four coefficient workers, each training its three seeds sequentially. For a fresh reproduction, archive the V4 output directory to a new sibling name before rerunning; keep all prior versions and prepared resources. An interrupted training log is preserved rather than silently overwritten or resumed with a new shuffle order. No commit or push was performed.']
 path=ROOT.parent/'Controller_V4_Results.md';path.write_text('\n'.join(lines)+'\n');print('Saved',path)

if __name__=='__main__':main()
