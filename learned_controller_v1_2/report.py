"""Render the saved validation experiment without running or selecting new policies."""
from .common import *


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(map(str,r))+' |' for r in rows])+'\n'


def ci(x,scale=100):return f"{scale*x['point']:+.3f} [{scale*x['low']:+.3f}, {scale*x['high']:+.3f}]"
def n(x):return 'off' if x is None else f'{x:.9g}'


def report():
    d=read(OUT/'analysis.json');audit=read(OUT/'audit.json');protocol=read(OUT/'protocol.json');stats=read(OUT/'training_q_statistics.json')
    grid=read(OUT/'grids.json');ss=specs();parts=[]
    parts.append('''# Controller V1.2 results

Completed a frozen-checkpoint action-margin experiment on training and validation data only. **No DDQN retraining, reward changes, architecture changes or held-out evaluation.** All six V1.1 primary checkpoints are preserved and reused.

The original-penalty models do not improve with positive WAIT margins: their best accuracy settings retain zero WAIT margin. Their three-seed validation timely boundary F1 remains **37.603% ± 0.249 pp**, with mean delay **787.4 ms** and no PCM requests.

Margins make all three reduced-delay models latency-feasible, but their selected three-seed timely F1 falls from **37.971% to 37.114%**, while mean delay falls from **943.8 to 808.0 ms**. This does not establish a stronger feasible replacement for original V1. The unconstrained margin selections reach **38.028% ± 0.351 pp**, at **907.1 ms** mean delay; all three still exceed the proposed 850 ms limit.

REFINE margins offer a narrow traffic improvement for reduced-delay seed 2028: at zero WAIT margin, q90 preserves its 38.340% F1 while reducing requests from 12 to 6. That policy remains latency-infeasible. No seed is discarded or promoted as a new primary controller.

**Frozen settings and action rule**

The 61-dimensional causal observation, 61→128→128→3 ReLU DDQN, six selected weight sets, 2,000 ms reporting deadline, 9,000-byte additional PCM protocol cap, original legality masks, one-request constraint, frozen audio models, DSP, firmware, source-group splits and hardware-calibrated arrival-draining environment are unchanged. Neither the original DDQN nor baseline implementation is edited. The wrapper lives in `learned_controller_v1_2`.

At each actual decision state:

```text
eligible(REPORT) = original_mask(REPORT)
eligible(WAIT)   = original_mask(WAIT)   AND Q_WAIT   − Q_REPORT >= m_WAIT
eligible(REFINE) = original_mask(REFINE) AND Q_REFINE − Q_REPORT >= m_REFINE
action = argmax of the original Q scores over eligible actions
```

`off` disables that optional action. Margins only gate eligibility; they are not subtracted from Q scores. REPORT/WAIT/REFINE tie order stays unchanged. REPORT is always legal. With both margins zero, every excluded optional action has Q below REPORT and cannot have been the original argmax; this yields exact original behavior, including ties. Separate REFINE masking controls reproduce the saved no-REFINE policies.

**Training-only grid and predefined sequence**

The existing 2,000 ms experience buffer contains 2,934,098 transitions on 639 training recordings. We deduplicate by `(recording, history)` to avoid counting repeated behavior visits and counterfactual action rows multiple times. This yields 708,698 distinct stored states per checkpoint. All saved source-buffer hashes are checked. No validation state contributes to the grid.

For each checkpoint and optional action, the predefined grid is **zero, q10, q25, q50, q75, q90, off**, where quantiles refer to strictly positive legal training-state advantages. Different learned Q scales justify separate numeric grids. If a model has no positive REFINE advantage, its diagnostic grid uses the pooled positive legal REFINE advantages of all six frozen models; no validation fallback is used. Only two models have any such positive training advantages, and one has only seven; these REFINE estimates are sparse.
''')
    rows=[]
    for s in ss:
        x=stats[s['id']]
        rows.append([s['coefficient'],s['seed'],x['WAIT']['legal']['n'],x['WAIT']['positive']['n'],x['REFINE']['legal']['n'],x['REFINE']['positive']['n']])
    parts.append(table(['Delay c','Seed','Legal WAIT states','Positive WAIT','Legal REFINE states','Positive REFINE'],rows))
    rows=[]
    for s in ss:
        for action in ('WAIT','REFINE'):
            rows.append([s['coefficient'],s['seed'],action,*[n(grid[s['id']][action][label]) for label in LABELS[1:-1]]])
    parts.append(table(['c','Seed','Action','q10','q25','q50','q75','q90'],rows))
    parts.append('''Exact unrounded thresholds and checkpoint hashes are in `output/controller_v1_2/grids.json` and `protocol.json`, sealed before validation replay. `training_state_manifest.json` retains recording identities, source hashes and sample counts; six saved NPZ files retain the Q distributions.

![Training advantages](ECE-M202A-Project/output/controller_v1_2/training_advantages.png)

Stage A evaluates all seven WAIT settings with REFINE off, completing all six models before Stage B. Stage B tests all seven REFINE settings at WAIT=0 and at the model's Stage-A feasible optimum (one anchor if identical). These are **42 Stage-A and 63 Stage-B configurations, 96 distinct configurations after shared controls**, each replayed causally over all 137 validation recordings. This is a bounded two-anchor REFINE sweep, not a full 7×7 search.

Selection first filters for pooled mean frame delay ≤850 ms and pooled p95 ≤1,400 ms, then maximizes pooled timely boundary F1. Ties favor lower mean delay, fewer PCM bytes, larger WAIT margin and then larger REFINE margin (`off` is most conservative). Unconstrained selection uses the same ordering without the latency filter. Final reported selections consider the union of both completed stages; the Stage-A unconstrained winner is retained even when it was not a Stage-B anchor. No threshold interpolation, extra grid points, seed selection, reward-based selection or additional model fitting follows the results.

**Correctness and population isolation**
''')
    parts.append(f'''Five action-selection fixtures test legality, independent gating, raw-Q ranking, ties and disabled actions. Zero-margin argmax equivalence is checked on {protocol['training_histories']*6:,} saved Q vectors. A three-training-recording pilot covers all six checkpoints, both zero controls, positive margins and complete legal replay.

All **{audit['zero_control_recordings']:,} zero-control recording comparisons** reproduce saved V1.1 events, request positions, finalization times, delays, action sequences, integer scoring counts and communication exactly. In-memory request tuples are normalized to the equivalent JSON lists for this comparison; the initial serialization mismatch was diagnosed without changing any policy or simulator behavior. Wall-clock selection timings are measured anew and are not expected to match.

All **{audit['complete_recording_rollouts']:,} complete validation rollouts / {audit['complete_frame_decisions']:,} decisions** pass original-mask checks, ordered-report checks, request-count/byte constraints and selection-rule audits. Every configuration uses the same 19,580 validation frames. There are **{audit['late_frames_across_grid']} late frames across the grid**, zero invalid requests and no boundary matches lost to deadlines. Timely and ordinary boundary F1 coincide for every tested policy.

The runtime permits only existing training/validation record identities. Original shared annotation TSV and split/provenance metadata are parsed; only allowlisted labels are used. No internal-test or public audio, inference-cache shard or outcome file is loaded. The public corpus is not used. Original artifacts are checked by size/mtime metadata without opening held-out outcome contents; model/source/report hashes are checked separately. New inference-cache entries are written only under the V1.2 output directory.
''')
    parts.append('''**Validation selections: all six checkpoints**

F1 values are pooled percentages, not averages of recording F1. Mean/p95 pool frame reporting delays. The native reward uses each checkpoint's original training coefficient. `zero` below means both margins zero; `feasible` means the final latency-constrained selection.
''')
    rows=[]
    for s in ss:
        for category,label in [('zero_full','zero'),('final_constrained','feasible')]:
            r=d['selected_rows'][s['id']][category]
            rows.append([s['coefficient'],s['seed'],label,r['wait_label']+'/'+r['refine_label'],f"{100*r['timely_f1']:.3f}",f"{100*r['event_f1']:.3f}",
                f"{r['mean_delay_ms']:.1f} / {r['p95_delay_ms']:.1f}",f"{r['REPORT']} / {r['WAIT']} / {r['REFINE']}",f"{r['pcm_bytes']:,} / {r['total_wire_bytes_estimate']:,}",f"{r['mean_reward_native']:.6f}",r['latency_feasible']])
    parts.append(table(['c','Seed','Mode','WAIT / REFINE','Timely = ordinary F1 %','Event F1 %','Mean / p95 ms','REPORT / WAIT / REFINE','PCM / total wire bytes','Native mean return','Limits'],rows))
    parts.append('''The larger-margin tie-break may disable REFINE when the entire observed trajectory is identical; this does not establish superiority to the zero-margin controller. For original-penalty models the selected `zero/off` policy is exactly the original observed behavior. Reduced-delay seed 2028 retains five requests in the feasible selection solely because they lower mean delay by about 1.05 ms at the same F1; the declared selector prioritizes delay before traffic. Its no-request alternative is retained below rather than presented as an accuracy gain from refinement.

**Unconstrained selections from all tested configurations**
''')
    rows=[]
    for s in ss:
        r=d['selected_rows'][s['id']]['final_unconstrained']
        rows.append([s['coefficient'],s['seed'],r['wait_label']+'/'+r['refine_label'],f"{100*r['timely_f1']:.3f}",f"{r['mean_delay_ms']:.1f} / {r['p95_delay_ms']:.1f}",r['REFINE'],f"{r['pcm_bytes']:,}",r['latency_feasible']])
    parts.append(table(['c','Seed','WAIT / REFINE','Timely = ordinary F1 %','Mean / p95 ms','Requests','PCM bytes','Limits'],rows))
    parts.append('''Reduced-delay seed 2026's unconstrained winner is its Stage-A q50 WAIT setting. It was not used as a new Stage-B anchor; no extra search was launched after seeing that result.

**Three-seed comparisons**

Values are means ± sample standard deviations of three separate policies, not an ensemble. A reported mean p95 is the mean of three policy p95 values; feasibility is enforced separately on every seed.
''')
    rows=[]
    for c in (.02,.005):
        for cat in ('zero_full','A_constrained','final_constrained','final_unconstrained'):
            f=d['families'][f'{c}/{cat}'];m=f['metrics']
            def mean(k,scale=1):return f"{m[k]['mean']*scale:.3f} ± {m[k]['sample_sd']*scale:.3f}"
            rows.append([c,cat,mean('timely_f1',100),mean('event_f1',100),mean('mean_delay_ms'),mean('p95_delay_ms'),mean('pcm_bytes_per_recording'),mean('mean_reward_native'),f['feasible_seeds']])
    parts.append(table(['c','Selection','Timely/ordinary F1 %','Event F1 %','Mean ms','p95 ms','PCM B/recording','Native return','Feasible seeds / 3'],rows))
    rows=[]
    for c in (.02,.005):
        for cat in ('zero_full','final_constrained','final_unconstrained'):
            m=d['families'][f'{c}/{cat}']['metrics'];cells=[]
            for action in ('report_fraction','wait_fraction','refine_fraction'):
                cells.append(f"{100*m[action]['mean']:.3f} ± {100*m[action]['sample_sd']:.3f}")
            rows.append([c,cat,*cells])
    parts.append(table(['c','Selection','REPORT %','WAIT %','REFINE %'],rows))
    rows=[]
    for c in (.02,.005):
        for cat in ('final_constrained','final_unconstrained'):
            f=d['families'][f'{c}/{cat}']
            rows.append([c,cat,ci(f['vs_zero']['timely_f1']),ci(f['vs_zero']['mean_delay_ms'],1),ci(f['vs_guarded']['timely_f1']),ci(f['vs_original']['timely_f1'])])
    parts.append(table(['c','Selection','Vs own zero: F1 pp [95% CI]','Vs own zero: mean ms [95% CI]','Vs guarded F1 pp','Vs original V1 seed 2026 F1 pp'],rows))
    parts.append('''Intervals use 2,000 paired source-video-group bootstrap draws, seed 2026, with the same recording resamples across policies and seeds. Seed means average separate pooled policy metrics within each resample. They are descriptive validation intervals after model and margin selection, without multiplicity or selection correction; they are not evidence from an untouched test set. All per-seed intervals and seven bootstrap metrics are saved in `analysis.json` / `bootstrap_statistics.npz`.

**Stage A: REPORT/WAIT isolation**

Each cell below is timely F1 % / mean delay ms, with REFINE disabled. The full grid also records ordinary/event F1, p95, actions, bytes and returns.
''')
    rows=[]
    for s in ss:
        rr=[next(r for r in d['grid_rows'] if r['model']==s['id'] and r['wait_label']==w and r['refine_label']=='off') for w in LABELS]
        rows.append([s['coefficient'],s['seed'],*[f"{100*r['timely_f1']:.3f} / {r['mean_delay_ms']:.1f}" for r in rr]])
    parts.append(table(['c','Seed',*LABELS],rows))
    parts.append('''![WAIT sweep](ECE-M202A-Project/output/controller_v1_2/wait_sweep.png)

Suppressing marginal WAIT decisions improves latency but mostly removes useful context. The original-penalty models already meet the proposed limits, and none has a positive WAIT-margin accuracy improvement. Reduced-delay models cross the mean-delay limit only at settings that cost accuracy. Disabling both optional actions reproduces immediate REPORT exactly for all six checkpoints.

**Stage B: independent REFINE margin**

Four checkpoints make no requests throughout either applicable anchor. Reduced-delay seed 2027 makes one request after WAIT is constrained, although it makes none at WAIT=0. Changing WAIT can therefore expose a different refinement state. The full REFINE sweeps for the two checkpoints with positive training REFINE advantages are below; each cell is F1 % / requests / mean delay ms.
''')
    rows=[]
    for s in ss[-2:]:
        anchors=list(dict.fromkeys(c['wait_label'] for c in read(OUT/'stage_B_plan.json')['configurations'] if c['model']['id']==s['id']))
        for w in anchors:
            rr=[next(r for r in d['grid_rows'] if r['model']==s['id'] and r['wait_label']==w and r['refine_label']==label) for label in LABELS]
            rows.append([s['seed'],w,*[f"{100*r['timely_f1']:.3f} / {r['REFINE']} / {r['mean_delay_ms']:.2f}" for r in rr]])
    parts.append(table(['Seed (c=.005)','Fixed WAIT',*LABELS],rows))
    rows=[]
    for s in ss:
        chosen=d['selected_rows'][s['id']]['B_constrained'];off=next(r for r in d['grid_rows'] if r['model']==s['id'] and r['wait_label']==chosen['wait_label'] and r['refine_label']=='off')
        diff=d['comparisons'][s['id']]['B_constrained']['same_WAIT_REFINE_off']
        rows.append([s['coefficient'],s['seed'],chosen['wait_label'],chosen['refine_label'],f"{100*chosen['timely_f1']:.3f} / {100*off['timely_f1']:.3f}",ci(diff['timely_f1']),f"{chosen['mean_delay_ms']:.2f} / {off['mean_delay_ms']:.2f}",chosen['REFINE']])
    parts.append(table(['c','Seed','WAIT','Selected REFINE','Selected / disabled F1 %','Difference pp [95% CI]','Selected / disabled mean ms','Requests'],rows))
    parts.append('''Seed 2027 gains about 0.041 pp from its one feasible-setting request; seed 2028 gains no feasible-setting F1 from its five requests. This is weak, sparse refinement evidence. At the infeasible WAIT=0 operating point, seed 2028's q90 REFINE margin cuts PCM protocol traffic from 102,737 to 51,312 bytes with unchanged boundary F1. That is a validation-specific traffic saving, not a demonstrated deployable accuracy improvement across seeds.

![Independent REFINE margins](ECE-M202A-Project/output/controller_v1_2/refine_sweep.png)

**Latency is not assumed monotone**
''')
    for action in ('WAIT','REFINE'):
        rr=[r for r in d['margin_successive_differences'] if r['action']==action]
        parts.append(f"Across {len(rr)} adjacent {action}-margin comparisons, pooled mean delay increases in {sum(r['mean_delay_change_ms']>1e-8 for r in rr)} and pooled p95 increases in {sum(r['p95_delay_change_ms']>1e-8 for r in rr)}. At least one recording's mean delay increases in {sum(r['recordings_mean_delay_increased']>0 for r in rr)} comparisons.\n")
    parts.append('''For seed 2028, raising REFINE from q90 to off increases mean delay by **1.694 ms at WAIT=0** and **1.051 ms at WAIT=q50**. Removing a retrieval changes later context and WAIT decisions, outweighing its direct cost on those trajectories. Even when the pooled WAIT curve decreases, individual recordings can reverse. Every point was replayed; no monotonic pruning, binary search or fixed-trajectory rescaling was used.

**Frozen baselines and reward accounting**
''')
    rows=[]
    for name,r in d['comparators'].items():
        rows.append([name,f"{100*r['timely_f1']:.3f}",f"{100*r['event_f1']:.3f}",f"{r['mean_delay_ms']:.1f} / {r['p95_delay_ms']:.1f}",f"{r['REPORT']} / {r['WAIT']} / {r['REFINE']}",f"{r['pcm_bytes']:,} / {r['total_wire_bytes_estimate']:,}",f"{r['mean_reward_002']:.6f} / {r['mean_reward_0005']:.6f}"])
    parts.append(table(['Policy','Timely/ordinary F1 %','Event F1 %','Mean / p95 ms','REPORT / WAIT / REFINE','PCM / total bytes','Return c=.02 / .005'],rows))
    parts.append(f'''These are the saved V1.1 **validation** replays under identical simulator mechanics. No held-out comparisons are used. Native returns are reconstructed with the unchanged formula:

```text
U = 2 TP − rho (2 TP + FP + FN)
rho = {RHO}
G_c = U_final − U_empty
      − c * sum_frame(max(0, finalization_ms − immediate_report_ms) / 320)
      − 0.05 * PCM_protocol_bytes / 9000
```

`c` is 0.02 for original models and 0.005 for reduced-delay models; no rewards are refitted. The previously verified V1.1 complete-trajectory reconstruction is reused. Both fixed common-coefficient returns are also saved for every configuration so differently defined native rewards need not be compared as if they were the same objective. The original environment's reward computation is unmodified; evaluation uses complete outcome reconstruction only. The increased reduced-model return after margining does not imply improved F1.

Boundary scoring uses the original onset/offset matching collars; an event-level match requires both collars after coverage clipping and the existing offline closure of active predictions. The latter adds no online report. The 2,000 ms deadline and proposed 850/1,400 ms limits are distinct. PCM traffic includes existing bidirectional framing; total wire traffic also includes the fixed **2,615,215 bytes** of compact payload, modeled feature headers and stream control over validation. USB link-layer overhead is excluded. Controller compute time is measured per decision and retained in every result; as in the V1.1 primary comparison, nominal replay charges the fixed hardware model, not noisy measured Python action-selection time.

![Accuracy, delay and PCM trade-off](ECE-M202A-Project/output/controller_v1_2/validation_tradeoff.png)

**Limitations and conclusion**

This lightweight wrapper can trade some WAIT-derived accuracy for lower latency and sometimes remove unnecessary retrievals. It does not solve the original models' sparse offline successor-state support or align Q scores perfectly with recording-level F1. Nonnegative margins cannot promote an action below REPORT on the same state; they can nevertheless expose different future states. Only a bounded training-derived grid and two REFINE anchors were evaluated, so this is not proof that all possible margins fail.

All checkpoints and margins share the repeatedly used development validation partition. Per-seed calibration adds selection flexibility; small single-seed changes, bootstrap intervals and request savings require independent confirmation before deployment. There are no new hardware measurements or held-out claims. The original V1 remains intact; the experiment does **not** justify replacing it with a reduced-delay, margin-constrained controller on accuracy grounds. No further sweep or training was started.

**Artifacts, preservation and reproduction**

Implementation: `ECE-M202A-Project/learned_controller_v1_2/`. Results: `ECE-M202A-Project/output/controller_v1_2/`. Saved artifacts include frozen protocol/grids, six training-Q arrays, state manifest, pilot, exact controls, per-recording traces for all 96 configurations, both stage selections, all-grid CSV, paired bootstrap draws/statistics, action/reward summaries, plots, logs and preservation audit. No model checkpoint is created or overwritten.

The final audit verifies **{audit['previous_artifact_metadata_verified']:,} prior artifact metadata entries**, **{audit['previous_source_report_model_hashes_verified']} prior source/report/model hashes**, all six DDQN hashes, original split hash and all rollout invariants. Existing tracked files remain unchanged. No commit or push is performed.

From `ECE-M202A-Project`, using the prepared environment:

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/cache/matplotlib"
.conda/bin/python -m learned_controller_v1_2.prepare
.conda/bin/python -m learned_controller_v1_2.run --stage all
.conda/bin/python -m learned_controller_v1_2.analyze
.conda/bin/python -m learned_controller_v1_2.plots
.conda/bin/python -m learned_controller_v1_2.audit
.conda/bin/python -m learned_controller_v1_2.report
```

`--stage pilot`, `--stage controls`, `--stage A` and `--stage B` expose the ordered stages; each enforces preceding checks. Commands reuse completed V1.2 artifacts and verify configuration identities. For a clean independent reproduction, copy the repository/resources to a separate output workspace instead of deleting previous results. [Full 96-configuration table](ECE-M202A-Project/output/controller_v1_2/grid_results.csv), [analysis and paired comparisons](ECE-M202A-Project/output/controller_v1_2/analysis.json), [audit](ECE-M202A-Project/output/controller_v1_2/audit.json).
''')
    path=ROOT.parent/'Controller_V1_2_Results.md';path.write_text('\n'.join(parts));print(path)


if __name__=='__main__':report()
