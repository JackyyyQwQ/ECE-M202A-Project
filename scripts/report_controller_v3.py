"""Render V3 results, all validation-only, without changing selection."""
from pathlib import Path
import sys,csv,os
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from learned_controller_v3.core import OUT,CONFIG,read,write_json

def pct(v):return f'{100*v:.2f}%'
def ci(v):return f'{100*v["point"]:+.2f} [{100*v["low"]:+.2f}, {100*v["high"]:+.2f}]'
def link(p,label):return f'[{label}](ECE-M202A-Project/{p.relative_to(ROOT)})'
def main():
 rows=read(OUT/'comparison.json');settings=read(OUT/'selected_settings.json');audit=read(OUT/'target_audit.json')
 diagnostics={seed:read(OUT/seed/'on_policy_diagnostic.json')['summary'] for seed in settings}
 os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 names=['REPORT','guarded','V1','V2-A-190','V2-B-190','V3-2026','V3-2027','V3-2028']
 fig,axes=plt.subplots(1,3,figsize=(13,4.5),layout='constrained')
 for ax,field,title,scale in [(axes[0],'timely_boundary','Timely F1 (%)',100),(axes[1],'mean_frame_delay_ms','Mean frame delay (ms)',1),(axes[2],'pcm_bytes','PCM bytes per recording',1/137)]:
  ax.bar(names,[rows[n][field]['micro_f1']*scale if field=='timely_boundary' else rows[n][field]*scale for n in names])
  ax.set_title(title);ax.tick_params(axis='x',rotation=55);ax.grid(axis='y',alpha=.2)
 fig.savefig(OUT/'validation_tradeoff.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for seed in settings:
  h=read(OUT/seed/'complete.json')['history']
  axes[0].plot([r['epoch'] for r in h],[r['loss'] for r in h],label=seed)
  axes[1].plot([r['epoch'] for r in h],[100*r['validation']['timely_boundary']['micro_f1'] for r in h],label=seed)
 axes[0].set(xlabel='Epoch',ylabel='Weighted pairwise logistic loss')
 axes[1].set(xlabel='Epoch',ylabel='Best margin validation timely F1 (%)')
 for ax in axes:ax.legend();ax.grid(alpha=.2)
 fig.savefig(OUT/'training_curves.png',dpi=180);plt.close(fig)
 with (OUT/'comparison.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['policy','timely_F1','ordinary_F1','TP','FP','FN','mean_frame_delay_ms','p95_frame_delay_ms','pcm_bytes','wire_bytes','requests','REPORT','WAIT','REFINE','mean_reward','late_frames','boundary_lost_TP','invalid_requests'])
  for n,r in rows.items():w.writerow([n,r['timely_boundary']['micro_f1'],r['boundary']['micro_f1'],*[r['timely_boundary'][k] for k in ['tp','fp','fn']],r['mean_frame_delay_ms'],r['p95_frame_delay_ms'],r['pcm_bytes'],r['pcm_wire_bytes'],r['requests'],r['actions'].get('REPORT',0),r['actions'].get('LOOKAHEAD',0),r['actions'].get('REFINE',0),r['mean_reward'],r['late_frames'],r['boundary_matches_lost_to_deadline'],r['invalid_requests']])
 primary=rows['V3-2026'];values=[rows['V3-'+s]['timely_boundary']['micro_f1'] for s in settings]
 assessment=read(OUT/'iteration_assessment.json')
 decision=('Not run: the initial primary policy fails the predeclared promising-result screen. Additional V3-continuation fitting is deferred rather than expanding validation tuning after a negative primary result.' if not assessment['promising_gate'] else 'The promising-result screen passed; a further iteration needs an explicitly recorded robustness decision before execution.')
 write_json(OUT/'iteration_decision.json',{'screen':assessment,'decision':decision,'additional_iteration_executed':False})
 lines=['# Controller V3 results','', 'December 4, 2026 · Unified supervised action ranking · 2,000 ms · 9,000 bytes','',
  '**Completed:** separate implementation, correctness checks, pilot generation and two-epoch smoke fit, full complete-return targets, three training seeds, validation-only margin/checkpoint selection, complete-recording evaluations, on-policy counterfactual diagnostics and preservation audit. No internal-test or public-evaluation recording was evaluated.','',
  f'Primary seed 2026 achieves **{pct(primary["timely_boundary"]["micro_f1"])} timely boundary F1**, compared with {pct(rows["V1"]["timely_boundary"]["micro_f1"])} for V1 and {pct(rows["guarded"]["timely_boundary"]["micro_f1"])} for guarded no-PCM. The difference versus V1 is {ci(primary["paired_vs_V1"]["timely_boundary"])} percentage points (paired descriptive 95% interval).',
  '', '**Main conclusion:** V3 does not improve detection accuracy over V1, V2 or guarded no-PCM in this development round. It shifts toward immediate REPORT: the primary policy uses only 3 WAIT actions versus V1’s 2,036, reducing mean frame delay from 792.3 to 704.3 ms while lowering timely F1 from 37.85% to 35.85%. The other seeds learn more WAITs but also remain below V1. Retrieval produces small improvements relative to each V3 model with REFINE masked, with paired intervals including zero.',
  '', '**Reward versus accuracy matters here.** Mean surrogate reward is 1.419 for V1, 1.947/1.884/1.774 for the three V3 seeds, and 1.977 for immediate REPORT. Thus the ranking learner’s tendency toward REPORT is compatible with the preserved reward, even though the higher-F1 policies use more WAIT. This is evidence of a measured objective trade-off, not proof that the reward alone explains the result. No reward coefficient was changed. V3 does not beat immediate REPORT on mean reward either, and incurs PCM traffic.',
  '', f'Across all three seeds, validation timely F1 is {pct(np.mean(values))} ± {100*np.std(values):.2f} percentage points (population standard deviation), range {pct(min(values))}–{pct(max(values))}. Seed 2026 remains primary; the highest-scoring seed is not substituted as the headline model.',
  '', '**Implementation and frozen assumptions**','',
  'Code is isolated in '+link(ROOT/'learned_controller_v3/README.md','learned_controller_v3')+'. The single 190→128→128→3 MLP has ReLU hidden layers and unconstrained REPORT/WAIT/REFINE scores. There is no DDQN target network, bootstrap return, or separate refinement gate. The frozen V1 REPORT/WAIT model is used only for initial target continuation and comparison, not as the deployed V3 decision rule.',
  '', 'The input exactly preserves V2’s original 61 causal features, 128 current dequantized compact features standardized with the existing training-only scaler, and current audio-frame start divided by fixed ten seconds. The scaler is reused unchanged, including for post-refinement states. No teacher replacement feature is supplied before retrieval, no remaining duration is supplied, and current compact features are read only for an already-arrived frame.',
  '', 'The same frozen audio models, DSP, firmware, original baseline logic, scorer, deadline, byte cap, masks, 639/137 source-group partitions, ring expiry and deterministic timing remain unchanged. The original V1 environment drains already-arrived packets. The REFINE crop still consumes one request opportunity; its payload alone is 8,192 bytes. Rewards use the precise training rho 0.3499098716997137, incremental timely utility 2TP − rho(2TP+FP+FN), minus delay coefficient 0.02/320 ms and byte coefficient 0.05/9,000 bytes.',
  '', '**Target generation and exact V2 reuse**','',
  'For every decision on the no-refinement backbone path, the backbone-selected action’s complete return is reused from V2’s no-request outcome, and a legal REFINE return is reused from the matching V2 candidate. State vectors, history IDs, prefixes and full baseline outcomes are verified before reuse. The other legal REPORT/WAIT return is generated by restoring the identical snapshot, executing that action and following the frozen REPORT/WAIT backbone to EOF.',
  '', 'Post-refinement coverage uses two request positions per recording, at the 25th and 75th percentiles of legal backbone candidate positions. These histories are chosen without labels or benefits. States after each request are sampled every tenth frame, including the first post-request state and final state. The known continuation outcome is reused only after its complete history is reproduced; other legal actions receive fresh full rollouts. REFINE is unavailable in these states. This is representative coverage, not exhaustive enumeration of all refined histories.',
  '', '| Partition | States | Post-refinement states | REFINE unavailable | Reused / newly simulated outcomes | Unequal legal pairs |', '|---|---:|---:|---:|---:|---:|']
 for part,d in audit['partitions'].items():
  lines.append(f'| {part} | {d["states"]:,} | {d["post_states"]:,} | {d["refine_unavailable"]:,} | {d["reused_outcomes"]:,} / {d["new_outcomes"]:,} | {sum(d.get("pairs_"+k,0) for k in ["01","02","12"]):,} |')
 d=audit['partitions']['train']
 lines += ['', f'Training-state best-return actions (REPORT tie-break) are REPORT {d["best_action_0"]:,}, WAIT {d["best_action_1"]:,}, REFINE {d["best_action_2"]:,}. For unequal REPORT/WAIT pairs, REPORT wins {d["pair_01_prefers_0"]:,} and WAIT wins {d["pair_01_prefers_1"]:,}. These are conditional B-continuation labels, not evidence that an always-REPORT policy maximizes complete-recording F1.']
 lines += ['', 'Each resumable NPZ shard saves the 190-vector, legal mask, three complete returns, frame/history/refinement identity, budget, timestamp, state stratum and reuse flags. Compressed JSON sidecars retain the complete outcomes: counts, events, per-frame times/actions, reward and costs. Illegal action returns are placeholder zeros and are always masked out. Training and validation tables are separate. No V2 table is used as a lookup for an arbitrary V3 trajectory.',
  '', '**Ranking objective and selection**','',
  'For each unordered legal pair (a,b), let Δ=G(a)−G(b). The loss contribution is |Δ| × softplus(−sign(Δ) × (score(a)−score(b))). Batch loss divides the summed contributions by summed nonzero gap weights. Equal-return pairs within 1e−10 numerical tolerance and illegal pairs contribute no gradient. Complete target returns stay float64 during full training to avoid manufacturing ties by rounding. No class weights, positive oversampling, retrieval quota or learned reward coefficient is used.',
  '', 'Adam uses LR 1e−4, batch 256, at most 30 epochs and five stale validation-F1 evaluations. All three seeds (2026/2027/2028) are evaluated. A common conservative margin in {0, 0.05, 0.10, 0.20, 0.40, 1.0} is subtracted from WAIT and REFINE scores before masked argmax; REPORT wins ties, then WAIT, then REFINE. A REPORT-only option is also in the frozen grid. Margins are score units, not calibrated reward or probability units.',
  '', 'Every checkpoint/margin candidate is evaluated by a real complete-recording rollout on all 137 validation clips. Selection prioritizes pooled timely F1, then lower mean frame delay, fewer bytes and larger margin. All candidates are logged. The final selected checkpoints are replayed again and compared exactly with their selection outcomes. Validation reuse means all intervals and configuration comparisons are exploratory, not independent confirmation.',
  '', '| Seed | Epochs / selected | Margin | Timely / ordinary F1 | Mean / p95 frame delay (ms) | Bytes / requests | Mean reward |', '|---|---:|---:|---:|---:|---:|---:|']
 for s,setting in settings.items():
  r=rows['V3-'+s];tr=read(OUT/s/'complete.json');margin='REPORT-only' if setting['margin'] is None else setting['margin']
  lines.append(f'| {s} | {tr["epochs"]} / {setting["epoch"]} | {margin} | {pct(r["timely_boundary"]["micro_f1"])} / {pct(r["boundary"]["micro_f1"])} | {r["mean_frame_delay_ms"]:.1f} / {r["p95_frame_delay_ms"]:.1f} | {r["pcm_bytes"]:,} / {r["requests"]} | {r["mean_reward"]:.5f} |')
 lines += ['', '**Equivalent-mechanics validation comparisons**','', '| Policy | Timely / ordinary F1 | TP / FP / FN | Mean / p95 delay (ms) | PCM bytes | REPORT / WAIT / REFINE | Mean reward |', '|---|---:|---:|---:|---:|---:|---:|']
 for n in ['REPORT','guarded','V1','V2-A-61','V2-B-61','V2-A-190','V2-B-190',*['V3-'+s for s in settings]]:
  r=rows[n];c=r['timely_boundary'];a=r['actions']
  lines.append(f'| {n} | {pct(c["micro_f1"])} / {pct(r["boundary"]["micro_f1"])} | {c["tp"]}/{c["fp"]}/{c["fn"]} | {r["mean_frame_delay_ms"]:.1f}/{r["p95_frame_delay_ms"]:.1f} | {r["pcm_bytes"]:,} | {a.get("REPORT",0)}/{a.get("LOOKAHEAD",0)}/{a.get("REFINE",0)} | {r["mean_reward"]:.5f} |')
 lines += ['', 'All comparison traces use the same V1 simulator mechanics and 137 validation recordings. REPORT and guarded references are V2’s separately verified matched-environment runs, rather than silently mixing the older runner. V2 rows use their fixed seed-2026 selected models. Existing traces are read without overwriting them. Latency is pooled frame reporting delay, not event-onset detection latency. PCM includes framing and excludes the fixed feature stream.',
  '', '| Seed | Versus V1, timely difference [95% interval] pp | Versus guarded | Versus V2-B-190 |', '|---|---:|---:|---:|']
 for s in settings:
  r=rows['V3-'+s];lines.append('| '+s+' | '+' | '.join(ci(r['paired_vs_'+ref]['timely_boundary']) for ref in ['V1','guarded','V2-B-190'])+' |')
 lines += ['', 'Paired bootstrap uses 2,000 source-group resamples and seed 2026. Ordinary-F1 differences, REPORT comparisons, late-frame counts, deadline-lost boundary matches, invalid requests and wire traffic are retained in JSON/CSV.',
  '', '**Does refinement itself help?**','',
  'Each final V3 model is also replayed with REFINE masked, keeping its learned REPORT/WAIT scores and selected margin. This isolates the contribution of permitting retrieval within that model; it does not retrain or replace its checkpoint.',
  '', '| Seed | Full / REFINE-masked timely F1 | Paired difference, pp | Full / masked mean reward |', '|---|---:|---:|---:|']
 for s in settings:
  r=rows['V3-'+s];b=rows['V3-'+s+'-no-refine']
  lines.append(f'| {s} | {pct(r["timely_boundary"]["micro_f1"])} / {pct(b["timely_boundary"]["micro_f1"])} | {ci(r["paired_vs_own_no_refine"]["timely_boundary"])} | {r["mean_reward"]:.5f} / {b["mean_reward"]:.5f} |')
 lines += ['', '**Action ranking and actual-policy request diagnostics**','',
  '| Seed | Target-table pair accuracy / gap-weighted accuracy | Actual-policy pair accuracy / weighted accuracy | Beneficial requests / all requests | Sampled missed / available refinement opportunities |', '|---|---:|---:|---:|---:|']
 for s in settings:
  t=read(OUT/s/'selected_ranking.json')['validation'];d=diagnostics[s]
  lines.append(f'| {s} | {pct(t["accuracy"])} / {pct(t["return_gap_weighted_accuracy"])} | {pct(d["pair_accuracy"])} / {pct(d["return_gap_weighted_accuracy"])} | {d["beneficial_requests"]}/{d["requests"]} | {d["sampled_missed_refinements"]}/{d["sampled_refinement_opportunities"]} |')
 lines += ['', 'Actual-policy diagnostics branch from the selected V3’s own states and finish each action using that same frozen V3 policy. Every selected REFINE is tested; additional states are sampled every tenth decision, including post-refinement states. A beneficial request has higher complete return than both feasible REPORT/WAIT alternatives, including any later retrieval those alternatives cause. Missed opportunities use the same definition, but their counts apply only to sampled decision states, not every frame or a per-recording oracle. These outcomes are diagnostic only and were not fed back into initial training or checkpoint selection.',
  '', 'Target-table ranking accuracy uses B-continuation returns on the generation distribution; actual-policy accuracy uses V3-continuation returns on visited states. A difference can reflect both continuation effects and state-distribution shift. Scores are relative preferences, not calibrated Q-values. Mean regret and full diagnostic branch outcomes are saved.',
  '', 'Beneficial-request precision is 20.0%, 20.6% and 18.8% across seeds. Most requests therefore do not beat the best same-state REPORT/WAIT alternative under realized return. High pair accuracy (roughly 89–93% on sampled actual-policy states) is not enough to recover V1’s full-recording F1. The remaining missed-opportunity counts are sampled-state counts; they do not imply an exhaustive hindsight bound.',
  '', '**Overhead and checks**','', '| Seed | Observation/selection p95 (ms) | Nominal / overhead timely F1 | Overhead mean delay (ms) |', '|---|---:|---:|---:|']
 for s,setting in settings.items():
  r=rows['V3-'+s];o=rows['V3-'+s+'-overhead']
  lines.append(f'| {s} | {setting["overhead_ms"]:.4f} | {pct(r["timely_boundary"]["micro_f1"])} / {pct(o["timely_boundary"]["micro_f1"])} | {o["mean_frame_delay_ms"]:.1f} |')
 lines += ['', 'The separate overhead run charges each selected model’s measured validation p95 observation-plus-selection time on every frame. The primary timing model remains unchanged. Checks cover pair loss direction, zero gradients for illegal/tied pairs, score-shift invariance, masks/margins/ties, exact 190-input/scaler reuse, label invisibility, snapshots, EOF and one-request accounting. Generated branches verify chronology, original scorer counts and complete-return/step-reward equality. The final audit reconstructs every stored return and checks checkpoint, source, split and previous-artifact hashes.',
  '', '**Policy-improvement iteration and limits**','',
  'The initial protocol defines a promising-result screen: seed-2026 timely gain at least 0.5 percentage point over V1, a paired lower bound above zero, and mean reward no lower than V1; seed robustness must then be inspected. '+decision,
  '', '- B continuation cannot choose future REFINE, so initial action-return labels do not represent the best possible future acquisition strategy. Post-refinement histories improve coverage without eliminating this limitation.',
  '- A unified policy can leave B’s state distribution. Two sampled refined histories and B-path labels do not cover every possible queue, hysteresis or acquisition history. Diagnostics expose this limitation; it is not repaired by pretending V2 lookup values apply to new states.',
  '- Seed 2026 stopped after 10 epochs; the other two reached the 30-epoch cap and selected later checkpoints. This is meaningful seed/training-duration sensitivity under the same frozen selection protocol, not a convergence claim. No epoch extension was chosen after observing these results.',
  '- Return weighting and validation F1 optimize different quantities. Better ranking accuracy, more REFINE actions or higher F1 alone need not improve the accuracy/latency/traffic trade-off.',
  '- Validation informed model selection in multiple project rounds. Three seeds measure optimizer variability, not external generalization. Neither internal-test nor reserved public-evaluation audio was used for V3.',
  '- Deterministic hardware calibration, finite coverage, per-recording reset and ordered EOF remain assumptions. No Nano run or new hardware calibration occurred.',
  '', '![Validation trade-off](ECE-M202A-Project/output/controller_v3/validation_tradeoff.png)',
  '', '![Training curves](ECE-M202A-Project/output/controller_v3/training_curves.png)',
  '', '**Artifacts and reproduction**','',
  '- '+link(OUT/'protocol.json','Frozen protocol')+', '+link(OUT/'acceptance_checks.json','pilot checks')+', '+link(OUT/'target_audit.json','target audit')+', '+link(OUT/'preservation_audit.json','preservation audit')+'.',
  '- '+link(OUT/'comparison.json','comparisons and paired intervals')+', '+link(OUT/'comparison.csv','metrics CSV')+', '+link(OUT/'selected_settings.json','frozen selected checkpoints')+', '+link(OUT/'pipeline.log','pipeline log')+'.',
  '- `targets/{train,validation}`: compressed state/action returns and full outcomes. `generation/`: worker logs. Per-seed folders retain all epoch/margin evaluations, best/last model and optimizer checkpoints, ranking metrics, direct/overhead/no-refinement validation rollouts, and complete on-policy diagnostic branches.']
 for s in settings:lines.append('- Seed '+s+': '+link(OUT/s/'best.pt','selected model')+', '+link(OUT/s/'training.jsonl','all validation configurations')+', '+link(OUT/s/'on_policy_diagnostic.json','request/ranking diagnostics')+'.')
 lines += ['', '```bash','cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project','export MPLCONFIGDIR="$PWD/cache/matplotlib"',
  './.conda/bin/python -u -m learned_controller_v3.run --stage pilot',
  './.conda/bin/python -u -m learned_controller_v3.run --stage all --workers 4',
  './.conda/bin/python scripts/audit_controller_v3.py','./.conda/bin/python scripts/report_controller_v3.py','```','',
  'Completed stages are reused. Existing code, results, checkpoints and frozen audio models are preserved. Shared exact inference caches may be extended. No commit or push was performed.']
 path=ROOT.parent/'Controller_V3_Results.md';path.write_text('\n'.join(lines)+'\n');print('Saved',path)

if __name__=='__main__':main()
