from .common import *


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,row))+' |' for row in rows])+'\n'
def ci(x,scale=100):return f"{scale*x['point']:+.3f} [{scale*x['low']:+.3f}, {scale*x['high']:+.3f}]"
def pct(x):return '—' if x is None else f'{100*x:.2f}%'


def report():
    done=read(OUT/'complete.json');d=read(OUT/'comparison.json');audit=read(OUT/'audit.json');checks=read(OUT/'correctness.json')
    manifest=read(OUT/'evaluation_manifest.json');byid={r['id']:r for r in d['rows']};p=[]
    p.append('# Controller V1.3 results\n\n**Completed: bounded conservative rollout-based policy iteration.** Original V1 is preserved. No additional architecture, reward coefficient or action-threshold sweep was run; no internal-test or public recording was used.\n')
    p.append('**Finding: '+d['recommendation']+'**\n')
    base=byid['V1-2000'];rows=[]
    for rnd in (1,2):
        name=f'R{rnd}/constrained/on'
        if name not in d['families']:continue
        f=d['families'][name];m=f['metrics'];diff=d['comparisons'][name]['V1-2000']
        rows.append([rnd,done[f'round{rnd}_scope'],f"{100*m['timely_f1']['mean']:.3f} ± {100*m['timely_f1']['sample_sd']:.3f}",
            f"{m['mean_delay_ms']['mean']:.1f} / {m['p95_delay_ms']['mean']:.1f}",f"{m['pcm_bytes_per_recording']['mean']:.1f}",ci(diff['timely_f1']),d['convincing'][str(rnd)]['pass']])
    p.append(table(['Round','Fitting population','Timely F1 % mean ± SD','Mean / p95 ms, seed means','PCM B/recording','Vs original V1 pp [95% CI]','Evidence screen'],rows))
    p.append(f"Original V1 validation timely F1 is **{100*base['timely_f1']:.3f}%**, mean/p95 **{base['mean_delay_ms']:.1f}/{base['p95_delay_ms']:.1f} ms**, with **zero PCM requests**. A gain that requires additional traffic is an accuracy–communication trade-off, not Pareto dominance. All intervals below are descriptive after repeated validation use and checkpoint selection.\n")
    if 'R2/constrained/on' in d['families']:
        f1=d['families']['R1/constrained/on']['metrics'];f2=d['families']['R2/constrained/on']['metrics'];diff=d['comparisons']['R2/constrained/on']['R2_minus_R1']
        p.append(f"Refreshing experiences adds **{ci(diff['timely_f1'])} pp** over Round 1, with mean delay **{f2['mean_delay_ms']['mean']-f1['mean_delay_ms']['mean']:+.1f} ms** and additional PCM **{f2['pcm_bytes_per_recording']['mean']-f1['pcm_bytes_per_recording']['mean']:+.1f} bytes/recording**. Requests rise from {f1['requests']['mean']:.1f} to {f2['requests']['mean']:.1f} per 137-recording evaluation. Supplementary event F1 changes by **{ci(diff['event_f1'])} pp**. The refresh therefore does not establish a convincing overall improvement: its boundary-F1 increment is uncertain, it uses more traffic, and its event score is lower. Both rounds meet latency limits but fail the declared paired-boundary-F1 evidence requirement.\n")
    p.append('''**Why this experiment differs from the previous work**

V1 and the deadline sweep exposed sparse exact successor-history coverage and moving DDQN bootstrap targets. V3/V4 showed that fitting conditional action returns from a fixed continuation need not yield a good complete policy; reduced delay cost improved reward ordering but did not fully align it with pooled F1. V1.1 reproduced the original model exactly and found that retraining DDQN with lower delay cost failed the proposed mean-delay limit. V1.2 traded WAIT-derived accuracy for latency and showed nonmonotone effects from later state changes. V2/V5/V6 and the batch-selection, blending and verification reports also showed that privileged refinement headroom alone is insufficient evidence of deployable benefit.

V1.3 starts from the existing **2,000 ms seed-2026 epoch-2 V1**. It replaces bootstrapped target fitting with complete terminal-rollout advantages, then refreshes both states and continuation policy once. No third iteration follows the results. Previous reports were reviewed as historical context; no held-out outcome file, waveform or inference-cache shard was loaded for this experiment.

**Frozen implementation and deployment**

The original **61→128→128→3 ReLU MLP, 24,835 parameters** is retained, with its existing 61D causal observation and scaling. All layers are fine-tuned; there is no additional feature encoder, retrieval gate, score margin, policy mixture or ensemble at deployment. The controller chooses the largest score under the original legal-action mask, with REPORT→WAIT→REFINE tie order. One current network is deployed; the frozen anchor network is used only during fitting.

Audio models, DSP, firmware, large-CNN replacement operation, 4,096-sample/256 ms crop, ordered reporting, arrival draining, head/refinement timings, PCM expiry, 2,000 ms deadline and 9,000-byte additional PCM protocol cap are unchanged. REFINE remains subject to actual simulator availability, slack and one-request eligibility. No labels, rollout outcomes, unreceived future features or remaining duration enter the input.

Implementation is isolated in `learned_controller_v1_3`; all artifacts and cache extensions live in `output/controller_v1_3`. The three seeds **2026/2027/2028 start with exactly the same original weights**. They measure minibatch-order fine-tuning variability, not three independent original DDQN training runs. Each Round-2 seed starts from its own selected Round-1 weights.

**Protocol declared before fitting**

`protocol.json` and `started.json` freeze the method, safety thresholds and original checkpoint hash before target generation or fitting. Each round uses a four-epoch pilot on the existing stratified 96-recording training diagnostic subset. A qualifying full fit restarts from that round's initial checkpoint and uses all 639 training recordings; pilot updates are not silently carried into full training. All 137 validation recordings are replayed after each epoch.

The expansion screen requires all three finite/legal pilots, mean validation F1 no more than 0.5 pp below original V1, no seed more than 1 pp below it, each seed mean/p95 ≤900/1,450 ms, and each diagnostic-training F1 no more than 1 pp below original. These are degradation screens, deliberately looser than final operating limits. If Round 1 fails expansion, a bounded 96-recording Round 2 is still allowed unless any selected updated model loses more than 2 pp or exceeds 1,000/1,600 ms. Both decisions are saved; no threshold was changed after observing results.

Full fits use **Adam, learning rate 1e−5, batch 256, no weight decay, gradient norm clipping at 1, maximum 12 epochs, and four epochs without strict feasible validation-F1 improvement**. There is one fixed recipe, not a search. Updated checkpoints are selected by highest pooled timely F1 subject to mean ≤850 and p95 ≤1,400 ms; ties favor lower mean delay, fewer PCM bytes and earlier epoch. An unconstrained selector uses the same visited epochs without those two limits. Epoch-zero original/parent performance is retained separately, so falling back to it is not mislabeled as learned improvement. Missing feasible updated checkpoints would be reported explicitly.

**Complete-return advantages and loss**

At state history h, let b = π(h) be the frozen round-start policy's action. Every legal first action a is followed by that same frozen policy to recording end. The target is:

```text
U = 2 TP − rho (2 TP + FP + FN)
G(h,a;π) = U_final − U_empty
           − 0.005 * Σ_frame additional_delay_ms / 320
           − 0.05 * total_PCM_protocol_bytes / 9000
A(h,a;π) = G(h,a;π) − G(h,b;π)
rho = 0.3499098716997137
```

Common prefix utility and costs cancel in the difference. TP/FP/FN use the unchanged timely boundary scorer. Delay is accumulated relative to the original immediate-report frame time, not simply mean reporting latency. Rho remains the training-only immediate-REPORT reference; it is not recalibrated from validation. Complete outcomes, raw counts, costs, histories, masks and return differences are saved.

The model predicts relative advantages through `d_a = Qθ(s,a) − Qθ(s,b)`. For each state, the supervised term averages Smooth L1 with beta=0.1 over legal non-base actions; those state losses are averaged. States with no alternative contribute zero supervised loss. The preservation term is:

```text
L = mean_state mean_legal_a≠b SmoothL1_beta=.1(d_a − A_a)
    + 0.02 * mean_state KL(p_anchor || p_theta)
p = softmax(Q / 0.05), over legal actions only
```

The anchor is the frozen policy at the start of that round. Illegal actions have zero gradient; the loss is invariant to a common score shift. There is **no DDQN target network, Bellman bootstrap, discount bootstrap, positive-action reweighting or forced request quota**. The network retains arbitrary common score offsets; only relative scores define decisions. The KL is a conservative training regularizer, not a second deployed controller or a guarantee of monotonic policy improvement.

**State sampling, exact reuse and refreshed history coverage**

On each current-policy trajectory, states are sampled every fifth frame, at every selected WAIT/REFINE, and at the first/last frame. Additional histories follow one legal forced WAIT at the middle eligible position and forced REFINE at the 25th/75th eligible-position quantiles, then the frozen current policy. These exploration branches contribute the first subsequent state, every tenth frame and last state. Forced actions are only dataset exploration; evaluation policies never have a forced retrieval.

Round 1 checks V3's saved 61D prefix of the observation, mask, history ID, clock, refined frame and complete prefix against the reconstructed state. V3 includes V2-derived refinement outcomes. Because V3's continuation masks REFINE while original V1 permits all legal actions, their equality is **not assumed globally**: cheap full causal replay verifies every suffix action, event, request, report time and count before an old outcome is marked equivalent. Otherwise the actual full-policy outcome is retained. Cached frozen inference is reused throughout. The reported exact-reuse count therefore denotes fully verified saved-outcome equivalence, not that all corresponding simulator steps were skipped.

Round 2 never uses V1-continuation lookups. It executes the selected updated Round-1 policy and generates every legal branch with that same updated frozen continuation. It also retains every fourth sampled Round-1 history per recording: the earlier prefix is replayed exactly, and **all its targets are recomputed with the updated continuation**. Duplicate fresh/retained histories are removed. Mini-batches mix approximately 75% fresh and 25% retained states when both exist, with replacement for retained rows. No stale Round-1 return is presented as a Round-2 target.

The stronger new history fingerprint includes reporting times, events, requests, action prefix, clock, received prefix, refined index, hysteresis and EOF state. The legacy 64-bit V1 history ID omits parts of that prefix; its overlap statistic below is reported separately and is not used alone to authorize reuse.
''')
    rows=[]
    for name,c in audit['coverage'].items():
        rows.append([name.replace('targets/',''),c['recordings'],c['states'],c['visited'],c['post_refinement'],c['retained'],
            f"{c.get('legal_0',0)} / {c.get('legal_1',0)} / {c.get('legal_2',0)}",c.get('exact_V3_outcomes_reused',0),c.get('new_complete_histories_vs_round1','—'),c.get('visited_states_new_vs_round1','—'),c['legacy_history_ID_new']])
    p.append(table(['Targets','Recordings','States','Current-path sampled','Post-refinement','Retained','REPORT / WAIT / REFINE complete targets','Exact V3 matches','New full histories vs R1','New current-path histories vs R1','Absent legacy history IDs'],rows))
    new_rates=[100*c['visited_states_new_vs_round1']/c['visited'] for k,c in audit['coverage'].items() if 'round2' in k]
    if new_rates:p.append(f"Between **{min(new_rates):.1f}% and {max(new_rates):.1f}%** of sampled Round-2 current-path histories are absent from the Round-1 target set under the complete fingerprint. This confirms substantial state-distribution change, rather than simply relabeling the same V1 trajectory. It is new history coverage on existing recordings, not additional independent audio.\n")
    p.append('All legal alternatives at each sampled state have complete outcomes, including WAIT and REFINE where available. This removes bootstrap dependence at those states; it does not establish exhaustive history coverage or solve aliasing in the 61D observation. Two histories with identical inputs may still have different returns.\n')
    rows=[]
    for rnd in (1,2):
        gate=read(OUT/f'round{rnd}_expansion.json')
        for seed in SEEDS:
            file=OUT/f'round{rnd}/pilot/{seed}/complete.json'
            if not file.exists():continue
            c=read(file);s=c['selected_updated']['summary']
            rows.append([rnd,seed,c['selected_updated']['epoch'],f"{100*s['timely_boundary']['micro_f1']:.3f}",
                f"{s['mean_frame_delay_ms']:.1f}/{s['p95_frame_delay_ms']:.1f}",s['requests'],gate['expand']])
    p.append('**Pilot and expansion results**\n\n'+table(['Round','Seed','Pilot selected epoch','Validation timely F1 %','Mean/p95 ms','Requests','Family expanded'],rows))
    p.append('Pilot results remain visible even if a full fit performs worse. Full fitting does not select between pilot and full weights using validation; the predeclared expansion determines the final population.\n')
    p.append('**Selected complete-recording validation policies**\n\nEach row is an updated model; all seeds are shown. Boundary and supplementary event F1 are percentages. Communication includes the compact feature stream in total wire bytes.\n')
    rows=[]
    for e in manifest:
        name=f"R{e['round']}-{e['seed']}-{e['selector']}";r=byid[name+'/on']
        rows.append([e['round'],e['seed'],e['selector'],e['epoch'],f"{100*r['timely_f1']:.3f} / {100*r['boundary_f1']:.3f}",f"{100*r['event_f1']:.3f}",
            f"{r['mean_delay_ms']:.1f} / {r['p95_delay_ms']:.1f}",f"{r['REPORT']} / {r['WAIT']} / {r['REFINE']}",
            f"{r['pcm_bytes']:,} / {r['total_wire_bytes_estimate']:,}",pct(r['useful_request_precision']),f"{r['mean_return']:.6f}",r['latency_feasible']])
    p.append(table(['Round','Seed','Selector','Epoch','Timely / ordinary F1','Event F1','Mean / p95 ms','REPORT / WAIT / REFINE','PCM / total wire bytes','Useful-request precision','Mean return','Limits'],rows))
    p.append('Constrained and unconstrained selectors can choose the same epoch and share behavior; both are retained. An unconstrained row is selected from the same stopped run, not from an extended independent fit. Action counts sum to 19,580 validation frame decisions; REFINE frame frequency is requests/19,580, while retrieval recording frequency is requests/137.\n')
    selected=[r for r in d['rows'] if r['id'].startswith('R') and r['id'].endswith('/on')]
    p.append(f"Across the selected updated policies, the maximum nominal late-frame count is {max(r['late_frames'] for r in selected)}, maximum deadline-lost boundary matches {max(r['deadline_lost_boundary_matches'] for r in selected)}, and maximum invalid requests {max(r['invalid_requests'] for r in selected)}.\n")
    p.append('**Three-seed means and frozen comparators**\n\nMeans ± sample SD describe separate policies, not an ensemble. The average p95 below averages three policy p95 values; feasibility is enforced separately for each seed.\n')
    rows=[]
    for name,f in d['families'].items():
        if name.endswith('/off'):continue
        m=f['metrics']
        def cell(k,scale=1):return f"{scale*m[k]['mean']:.3f} ± {scale*m[k]['sample_sd']:.3f}"
        rows.append([name,cell('timely_f1',100),cell('boundary_f1',100),cell('event_f1',100),cell('mean_delay_ms'),cell('p95_delay_ms'),cell('pcm_bytes_per_recording'),cell('mean_return'),f['feasible_seeds']])
    p.append(table(['Family','Timely F1 %','Ordinary F1 %','Event F1 %','Mean ms','p95 ms','PCM B/recording','Mean return','Feasible / 3'],rows))
    rows=[]
    for name in ('V1-2000','REPORT','Guarded-no-PCM'):
        r=byid[name];rows.append([name,f"{100*r['timely_f1']:.3f}",f"{100*r['event_f1']:.3f}",f"{r['mean_delay_ms']:.1f}/{r['p95_delay_ms']:.1f}",r['REFINE'],f"{r['total_wire_bytes_estimate']:,}",f"{r['mean_return']:.6f}"])
    p.append(table(['Single policy','Timely/ordinary F1 %','Event F1 %','Mean/p95 ms','Requests','Total wire bytes','Return at .005'],rows))
    p.append('Original V1 means the single historical seed-2026 model. V1.1/c0.02 is the later three-seed original-penalty reproduction; V1.1/c0.005 is its reduced-delay counterpart. V1.2 uses the six previously selected feasible margin configurations. V5 uses all three frozen accuracy-only checkpoints, and V6-3 all three frozen 25% operating-point checkpoints. No comparator checkpoint or threshold is reselected here. Their saved **validation** replays use identical V1 arrival-draining and final-scoring mechanics. Individual comparator rows and useful-request precision are in the full CSV/JSON.\n')
    rows=[]
    for rnd in (1,2):
        name=f'R{rnd}/constrained/on'
        if name not in d['comparisons']:continue
        c=d['comparisons'][name]
        rows.append([rnd,ci(c['V1-2000']['timely_f1']),ci(c['V1-2000']['mean_delay_ms'],1),ci(c['Guarded-no-PCM']['timely_f1']),
            ci(c['V5-mean']['timely_f1']),ci(c['V6-3-mean']['timely_f1']),ci(c['R2_minus_R1']['timely_f1']) if 'R2_minus_R1' in c else '—'])
    p.append(table(['Round','Vs V1 F1 pp [95% CI]','Vs V1 mean ms [95% CI]','Vs guarded F1 pp','Vs V5 mean F1 pp','Vs V6-3 mean F1 pp','Refreshed minus R1 F1 pp'],rows))
    p.append('Paired percentile intervals use 2,000 source-video-group resamples, seed 2026. Counts are pooled and frame quantiles recomputed within each resample. Seed-mean differences average three separately scored policies on the same draws. They are not adjusted for checkpoint selection, multiple comparisons or extensive prior validation reuse. They must not be treated as untouched-test confidence intervals.\n')
    p.append('**REFINE-enabled versus disabled**\n\nThe disabled run masks REFINE in the same selected network, retaining its learned REPORT/WAIT scores. It is a full causal replay, so downstream WAIT histories may change. No separate gate or backbone substitution is used.\n')
    rows=[]
    for e in manifest:
        if e['selector']!='constrained':continue
        name=f"R{e['round']}-{e['seed']}-{e['selector']}";on=byid[name+'/on'];off=byid[name+'/off'];u=d['useful_requests'][name]
        c=d['comparisons'][name+'/on']['REFINE_on_minus_off']
        rows.append([e['round'],e['seed'],f"{100*on['timely_f1']:.3f} / {100*off['timely_f1']:.3f}",ci(c['timely_f1']),
            f"{on['mean_delay_ms']:.1f} / {off['mean_delay_ms']:.1f}",f"{on['mean_return']:.6f} / {off['mean_return']:.6f}",
            f"{u['useful']} / {u['harmful']} / {u['neutral']}",pct(u['precision'])])
    p.append(table(['Round','Seed','On / off timely F1 %','On − off pp [95% CI]','On / off mean ms','On / off return','Useful / harmful / neutral requests','Precision'],rows))
    p.append('Primary useful-request precision counts retrieved recordings whose substitution with their own REFINE-disabled outcome reduces pooled validation timely F1. It holds all other recordings fixed. This is a complete-policy ablation, not an assertion that each request independently causes the gain; it includes downstream decision changes. No-request policies have undefined precision, not zero precision.\n')
    p.append('**Do the updated actions improve actual decisions?**\n\nSeparate diagnostics sample every tenth actually visited frame plus every selected REFINE on the first 16 immutable validation records. Every legal action is then completed using that selected controller, including post-refinement states. These diagnostic targets never enter fitting or checkpoint selection. The parent action is queried on exactly the same current history; both alternatives share the new controller as continuation.\n')
    rows=[]
    for name,s in d['decision_diagnostics'].items():
        rows.append([name,s['states'],s['post_refinement_states'],s['changed_actions'],s['improved_changes'],s['harmful_changes'],
            f"{s['mean_complete_return_advantage']:.6f}",f"{s['mean_regret']:.6f}",f"{s['beneficial_requests']}/{s['requests']}",s['sampled_missed_refinement']])
    p.append(table(['Controller','States','Post-refinement','Changed vs parent','Improving changes','Harming changes','Mean gain vs parent action','Mean regret vs best action','Return-beneficial requests','Sampled missed REFINE'],rows))
    p.append('On this bounded actual-policy diagnostic, more changed decisions lose return than gain it for every seed and round. The magnitude of a few gains can outweigh many small losses, so action counts alone are insufficient; mean return differences are shown. Round 2 does not show consistent positive sampled advantage over its parent despite much greater training-history coverage. This is a diagnostic limitation of the learned decisions, not evidence that the simulator lacks refinement headroom.\n')
    p.append('Return-beneficial requests in this diagnostic must beat both legal REPORT/WAIT alternatives, which may themselves lead to a later retrieval. This differs from the whole-validation F1-based on/off precision above. Counts apply only to sampled states in 16 recordings; they are not an exhaustive oracle or representative population estimate. Complete recording metrics, rather than this retrospective action diagnostic or training loss, determine the policy comparison.\n')
    p.append('![Coverage and changed decisions](ECE-M202A-Project/output/controller_v1_3/coverage_and_decisions.png)\n\n**Training stability and correctness**\n')
    rows=[]
    for rnd in (1,2):
        scope=done[f'round{rnd}_scope']
        for seed in SEEDS:
            f=OUT/f'round{rnd}/{scope}/{seed}/training.json'
            if not f.exists():continue
            h=read(f);last=h[-1];diag=last['training_diagnostics']
            rows.append([rnd,seed,len(h),f"{h[0]['loss']:.6f} → {last['loss']:.6f}",f"{last['KL']:.6f}",f"{diag['weight_L2_from_round_start']:.5f}",
                f"{diag['max_abs_score']:.5f}",f"{100*diag['state_change_fraction']:.2f}%",f"{diag['mean_target_advantage_of_choice']:.6f}"])
    p.append(table(['Round','Seed','Epochs','First → last total loss','Last KL','Weight L2 from round start','Last max |score|','Training state decisions changed','Mean selected target advantage'],rows))
    refresh=read(OUT/'refresh_checks.json')
    p.append(f'''All losses, scores and gradient norms remained finite. A reduction in supervised error is not proof of better complete-recording F1; the curves expose any divergence. Every epoch checkpoint, optimizer state, validation trace, supervised/KL loss and action-change diagnostic is saved.

The small correctness pilot independently reconstructs **{checks['independently_reconstructed_outcomes']}** complete outcomes with maximum return error **{checks['max_return_reconstruction_error']:.3g}**, and verifies complete-trajectory telescoping for six training rollouts, including retrieved paths. Loss tests check shift invariance, gradient direction and zero illegal-action gradients. Original V1 reproduces all **137** saved validation event/request/action/timing/count traces exactly. Labels are inaccessible to action selection; the original observation/masks and frozen inference remain unchanged.

An independent refreshed-target check replays **{refresh['complete_target_replays']}** complete branches from visited, post-retrieval and retained states using the actual updated continuation for all three seeds. It matches saved actions/events/times/counts and stepwise reward telescoping, with maximum error **{refresh['max_step_telescoping_error']:.3g}**.

The final audit checks **{audit['unique_outcome_entries_checked']:,} unique-outcome entries within recording shards** and **{audit['legal_complete_return_targets']:,} legal complete-return targets**, prefix actions, source/checkpoint hashes, per-recording request/budget/ordering constraints and target arithmetic. Every target shard is training-only; validation provides full-policy selection and post-selection diagnostics only. Shared annotation/split manifests are parsed and restricted to the train/validation allowlist; no internal-test/public waveform, cache shard or result is used.

![Learning and rollout curves](ECE-M202A-Project/output/controller_v1_3/learning_curves.png)

![Validation trade-offs](ECE-M202A-Project/output/controller_v1_3/validation_tradeoff.png)

**Scoring, timing and remaining limitations**

Ordinary/timely boundary F1 pool TP/FP/FN with the original onset and offset collars. Timely matching requires reporting within 2,000 ms of the reference boundary. Supplementary event F1 requires both collars after coverage clipping and the existing offline closure convention; no online report is added. Mean/p95 pool finalization minus frame-end delays. Nominal late frames, lost boundary matches and invalid requests remain separate metrics in the CSV. The proposed 850/1,400 ms operating limits are stricter summary constraints, not changed action deadlines.

Total communication includes the compact payload, modeled feature headers/stream control, and PCM protocol traffic. USB link-layer overhead is excluded. Primary replay preserves the fixed calibrated hardware timing; measured Python policy computation is saved separately and is not fed back as noisy per-run latency. No physical Nano measurements were made. Per-recording resets, ordered EOF approximation, deterministic arrivals/contention and finite PCM availability remain simulator limitations.

Complete-rollout supervision removes bootstrapping at sampled state/action pairs and the refresh adds histories visited by the updated policy. It does not remove observation aliasing, sampling gaps, surrogate-reward/F1 mismatch or the next distribution shift caused by the final update. Round 2 still evaluates actions with its frozen Round-1 continuation; the final Round-2 policy can make different later choices. No unbounded iteration was attempted to chase that shift.

The 96-recording diagnostic subset and 137-recording validation partition have been reused throughout development. Three fine-tuning seeds do not supply new data or independent DDQN initializations. The declared evidence screen requires all seeds feasible, at least two nonnegative, seed-mean gain ≥0.1 pp and a paired lower bound above zero; passing it would still be development evidence with an explicit traffic cost, not external confirmation.

**Final decision:** {d['recommendation']} Both rounds and unsuccessful epochs are preserved. No further reward, threshold, architecture or policy-iteration sweep is launched.

**Artifacts and reproduction**

The new implementation is `ECE-M202A-Project/learned_controller_v1_3/`. Artifacts are `ECE-M202A-Project/output/controller_v1_3/`: frozen protocol/start time, correctness tests, exact 96-recording list, full state/target arrays, compressed complete outcomes and prefix identities, both expansion decisions, per-epoch checkpoints/optimizer states and traces, selected REFINE-on/off evaluations, sampled actual-policy diagnostics, CSV/JSON comparisons, paired bootstrap draws/statistics, plots, logs and the preservation audit.

The audit verifies **{audit['previous_metadata']:,} prior artifact metadata entries** and **{audit['previous_source_model_report_hashes']} previous source/model/report hashes**, plus the original checkpoint and split hash. No previous implementation, result or checkpoint is overwritten. No commit or push is performed.

From `ECE-M202A-Project`:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/cache/matplotlib"
.conda/bin/python -u -m learned_controller_v1_3.run
.conda/bin/python -u -m learned_controller_v1_3.check_refresh
.conda/bin/python -u -m learned_controller_v1_3.evaluate
.conda/bin/python -u -m learned_controller_v1_3.analyze
.conda/bin/python -u -m learned_controller_v1_3.audit
.conda/bin/python -u -m learned_controller_v1_3.plots
.conda/bin/python -u -m learned_controller_v1_3.report
```

Commands reuse completed shards/checkpoints and enforce their frozen protocol identities. Full fitting is conditional on the saved safety screens. For an independent clean reproduction use a separate output workspace and preserve this run. [All selected models and comparators](ECE-M202A-Project/output/controller_v1_3/comparison.csv), [paired comparisons and request diagnostics](ECE-M202A-Project/output/controller_v1_3/comparison.json), [history coverage and preservation audit](ECE-M202A-Project/output/controller_v1_3/audit.json).
''')
    path=ROOT.parent/'Controller_V1_3_Results.md';path.write_text('\n'.join(p));print(path,flush=True)


if __name__=='__main__':report()
