"""Render completed V2 validation experiments without changing model selection."""
from pathlib import Path
import csv
import json
import os
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from learned_controller_v2.config import OUT, CONFIG, read, write_json, sha


def link(path,label):return f'[{label}](ECE-M202A-Project/{path.relative_to(ROOT)})'
def percent(x):return f'{100*x:.2f}%'
def interval(x):return f'{100*x["point"]:+.2f} [{100*x["low"]:+.2f}, {100*x["high"]:+.2f}]'
def threshold(t):return 'never' if t is None else f'{t:g}'
def number(x):return '—' if x is None else f'{x:.4f}'


def main():
    complete=read(OUT/'complete.json'); rows=read(OUT/'validation_comparison.json')
    selected=read(OUT/'selected_settings.json')['models']; repeat=read(OUT/'repeat_seed_decisions.json')
    h96=read(OUT/'training_headroom_96.json'); full=read(OUT/'training_headroom_full.json')
    pilot=read(OUT/'pilot_generation.json'); audit=read(OUT/'final_artifact_audit.json')
    matched=read(OUT/'validation_matched_comparison.json')
    ablation=OUT/'ablations/input190'
    ab_rows=read(ablation/'comparison.json')
    ab_selected=read(ablation/'selected_settings.json')
    write_json(OUT/'experiment_index.json',{'status':'complete','primary_61_input_stage':complete,
        'primary_selected_settings_sha256':sha(OUT/'selected_settings.json'),
        'later_input190_ablation':read(ablation/'complete.json'),
        'input190_settings_sha256':sha(ablation/'selected_settings.json'),
        'primary_gate_checkpoints':len(selected),'input190_gate_checkpoints':len(ab_selected),
        'primary_settings_scope':'frozen before the separately declared 190-input ablation; its optional_ablations field records the primary phase only',
        'primary_audit':read(OUT/'final_artifact_audit.json')['status'],
        'input190_audit':read(ablation/'final_artifact_audit.json')['status'],
        'internal_test_evaluated':False,'public_evaluation_downloaded':False})
    base=rows['backbone']
    primary=['V2-A-seed2026','V2-B-seed2026']
    cols=['policy','timely_f1','ordinary_f1','tp','fp','fn','mean_frame_delay_ms','p95_frame_delay_ms',
          'pcm_bytes','wire_bytes','requests_per_clip','fraction_clips_requesting','report','wait','refine',
          'late_frames','late_frame_rate','boundary_matches_lost_to_deadline','invalid_requests',
          'observation_selection_mean_ms','observation_selection_p95_ms']
    with (OUT/'validation_metrics.csv').open('w') as f:
        writer=csv.writer(f); writer.writerow(cols)
        for name,r in rows.items():
            wait=r['actions'].get('LOOKAHEAD',0);refine=r['actions'].get('REFINE',0)
            writer.writerow([name,r['timely_boundary']['micro_f1'],r['boundary']['micro_f1'],
                *[r['timely_boundary'][k] for k in ('tp','fp','fn')],r['mean_frame_delay_ms'],r['p95_frame_delay_ms'],
                r['pcm_bytes'],r['pcm_wire_bytes'],r['requests_per_clip'],r['fraction_clips_requesting'],
                r['frames']-wait-refine,wait,refine,r['late_frames'],r['late_frame_rate'],
                r['boundary_matches_lost_to_deadline'],r['invalid_requests'],r['controller_mean_ms'],r['controller_p95_ms']])
        for name,r in ab_rows.items():
            wait=r['actions'].get('LOOKAHEAD',0);refine=r['actions'].get('REFINE',0)
            writer.writerow([name,r['timely_boundary']['micro_f1'],r['boundary']['micro_f1'],
                *[r['timely_boundary'][k] for k in ('tp','fp','fn')],r['mean_frame_delay_ms'],r['p95_frame_delay_ms'],
                r['pcm_bytes'],r['pcm_wire_bytes'],refine/137,refine/137,r['frames']-wait-refine,wait,refine,
                r['late_frames'],r['late_frame_rate'],r['boundary_matches_lost_to_deadline'],r['invalid_requests'],
                r['controller_mean_ms'],r['controller_p95_ms']])
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['report','guarded-no-pcm','backbone','backbone-uncertainty',*primary,'V2-A-190-seed2026','V2-B-190-seed2026']
    labels=['REPORT','Guarded','Backbone B','B + uncertainty','V2-A (61)','V2-B (61)','V2-A (190)','V2-B (190)']
    plotted={**rows,**ab_rows}
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,field,title,scale in [(axes[0],'timely_boundary','Timely boundary F1 (%)',100),
                                 (axes[1],'mean_frame_delay_ms','Mean frame delay (ms)',1),
                                 (axes[2],'pcm_bytes','PCM bytes per recording',1/137)]:
        values=[plotted[n][field]['micro_f1']*scale if field=='timely_boundary' else plotted[n][field]*scale for n in names]
        ax.bar(labels,values,color=['grey','grey','steelblue','grey','darkorange','seagreen','orange','green'])
        ax.set_title(title);ax.tick_params(axis='x',rotation=55);ax.grid(axis='y',alpha=.2)
    fig.savefig(OUT/'validation_tradeoff.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for kind,ax in zip(('A','B'),axes):
        train=read(OUT/kind/'2026/complete.json')['history']
        ax.plot([r['epoch'] for r in train],[r['train_mse'] for r in train],label='Training MSE')
        ax.plot([r['epoch'] for r in train],[r['validation_regression']['mse'] for r in train],label='Validation MSE')
        ax.axvline(selected[f'V2-{kind}-seed2026']['epoch'],color='black',linestyle=':',label='Selected epoch')
        ax.set(title=f'V2-{kind}',xlabel='Epoch',ylabel='Mean squared error');ax.legend();ax.grid(alpha=.2)
    fig.savefig(OUT/'regression_training.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3.5),layout='constrained')
    compare=primary+['V2-A-190-seed2026','V2-B-190-seed2026']
    for i,name in enumerate(compare):
        ci=plotted[name]['paired_vs_backbone']['timely_boundary']
        ax.errorbar(100*ci['point'],i,xerr=[[100*(ci['point']-ci['low'])],[100*(ci['high']-ci['point'])]],fmt='o',capsize=4)
    ax.axvline(0,color='grey',linestyle='--');ax.set_yticks(range(4),['A (61)','B (61)','A (190)','B (190)'])
    ax.set(xlabel='Timely F1 difference vs backbone (percentage points)',title='Validation-selected gates: paired descriptive 95% intervals')
    ax.grid(axis='x',alpha=.2);fig.savefig(OUT/'validation_paired_differences.png',dpi=180);plt.close(fig)

    lines=['# Controller V2 results','',
        'December 4, 2026 · 2,000 ms deadline · 9,000-byte budget · training and validation only','',
        '**Completed:** frozen REPORT/WAIT backbone, all-position complete-rollout targets, correctness and smoke tests, V2-A regression, V2-B causal-continuation regression, a justified 190-input representation ablation, validation checkpoint/threshold selection, direct replay verification, overhead replay and preservation audits. No internal-test or public-evaluation rollout was performed.','',
        '**Main findings**','',
        f'The frozen no-refinement backbone B scores **{percent(base["timely_boundary"]["micro_f1"])}** timely boundary micro-F1 on all 137 validation recordings. Mean/p95 frame reporting delay is {base["mean_frame_delay_ms"]:.1f}/{base["p95_frame_delay_ms"]:.1f} ms.','']
    for name in primary:
        r=rows[name];settings=selected[name];ci=r['paired_vs_backbone']['timely_boundary']
        diag=read(OUT/name.split('-')[1]/'2026/selected_diagnostics.json')['decisions']
        verdict='positive interval' if ci['low']>0 else 'negative interval' if ci['high']<0 else 'interval includes zero'
        lines.append(f'- **{name}:** {percent(r["timely_boundary"]["micro_f1"])} timely F1; difference versus B {interval(ci)} percentage points ({verdict}); threshold `{threshold(settings["threshold"])}`, {diag["requests"]}/137 recordings request, {diag["positive_net_requests"]} beneficial and {diag["negative_net_requests"]} harmful requests by realized net return.')
    lines += ['', '**Primary 61-input conclusion:** neither A nor B improves detection F1 over the identical selective-WAIT backbone. A abstains entirely. B’s single request is retained only by the exact mean-delay tie-break: about 0.00195 ms less mean frame delay, at a cost of 8,574 bytes and negative net return. This is not meaningful refinement success, and no retrieval quota was imposed.','',
        '**190-input finding:** the design-approved feature/time extension improves primary-seed A to **37.96%** and B to **38.04%**, versus backbone B’s **37.85%**. The respective gains are only +0.11 and +0.19 percentage points, with paired intervals [0.00, +0.25] and [−0.20, +0.69]. A makes 16 requests (3 positive-net); B makes 59 (4 positive-net). Both were repeated at the two predeclared seeds. This is weak, validation-only evidence of accuracy improvement, not an established improvement in the overall accuracy/latency/communication trade-off. Guarded no-PCM remains stronger at 38.56%.','',
        'These are development/selection results on validation, not independent generalization evidence. Bootstrap intervals are descriptive after checkpoint/threshold selection. A positive validation difference alone does not establish that refinement reliably helps unseen recordings.','',
        '**Frozen system and exact policy definition**','',
        'The primary specification is [Controller_V2_Design.md](Controller_V2_Design.md). Implementation is isolated in '+link(ROOT/'learned_controller_v2/README.md','learned_controller_v2')+'. Existing V1 code, checkpoints/results, baseline controller, scorer, frozen CNNs/BiGRU, DSP and firmware remain unchanged.',
        '', 'B is the validation-selected V1 2,000 ms checkpoint with REFINE explicitly masked, including after a refinement changes the feature history. REPORT wins equal Q-values. The gate either executes REFINE now or executes B’s legal REPORT/WAIT choice. Each physical action finalizes one frame; after the single request, B handles every remaining frame.',
        '', 'The 4,096-sample PCM crop has 8,192 payload bytes before framing. Two such requests exceed 9,000 bytes; additionally the unchanged REFINE mask requires 9,000 bytes remaining. The single-request invariant is checked in generation and acceptance tests. There is no forced EOF retrieval.',
        '', f'Training rho remains **{CONFIG["rho"]:.15f}**, loaded from the precise training-only 2,000 ms calibration. Full return is U_final − U_initial − 0.02 × summed additional frame delay/320 ms − 0.05 × charged bytes/9,000, with U = 2TP − rho(2TP+FP+FN). The g target is the complete refined-branch return minus complete no-refinement B return. Every branch uses the unchanged scorer and validates equality with accumulated V1 step rewards.',
        '', '**Backbone establishment, including unmasked V1**','',
        '| Partition | B timely F1 | Unmasked V1 timely F1 | B / unmasked REFINE counts |',
        '|---|---:|---:|---:|']
    for part in ('train','validation'):
        b=read(OUT/f'{part}_backbone.json')['summary'];v=read(OUT/f'{part}_original_v1.json')['summary']
        lines.append(f'| {part} | {percent(b["timely_boundary"]["micro_f1"])} | {percent(v["timely_boundary"]["micro_f1"])} | {b["actions"].get("REFINE",0)} / {v["actions"].get("REFINE",0)} |')
    lines += ['', 'Both policies were rerun on training and validation; equivalence was not inferred from the previous internal-test action counts. No-refinement gate fallback and complete B replay match the stored B trajectory exactly.','',
        '**Target generation and integrated training diagnostic**','',
        f'All {complete["train_recordings"]} training and {complete["validation_recordings"]} validation recordings retain the original source-group split. The tables contain **{complete["train_candidates"]:,} training** and **{complete["validation_candidates"]:,} validation** eligible candidate positions. There is one unique no-request B path per recording and one complete continuation for every eligible REFINE position. No candidate subsampling or uncomputed-zero approximation was used.',
        '', f'The initial 12-training/four-validation pilot required {pilot["train"]["generation_seconds"]:.1f}/{pilot["validation"]["generation_seconds"]:.1f} seconds of generation. Full generation used four processes on disjoint recordings, reusable exact inference caches, shared snapshots within each recording, and atomic resumable shards. Training/validation tables and B targets are in separate directories.',
        '', 'The diagnostic reuses the pre-existing 96-source event-count-stratified training subset and evaluates every eligible frame along B. It does not use the old every-tenth-frame REPORT-path oracle. The full-training diagnostic is descriptive and uses training data only.',
        '', '| Training subset | Candidates | Clips with positive net option | Positive / zero / negative candidates | B / net-oracle timely F1 | Boundary-only oracle F1 |',
        '|---|---:|---:|---:|---:|---:|']
    for name,h in [('12 pilot',read(OUT/'pilot_headroom.json')),('96 diagnostic',h96),('639 full',full)]:
        d=h['net_gain'];n=h['candidates']
        lines.append(f'| {name} | {n:,} | {percent(h["fraction_clips_with_positive_net_option"])} | '+ ' / '.join(percent(d[k]/n) for k in ('positive','zero','negative'))+f' | {percent(h["baseline"]["timely_boundary"]["micro_f1"])} / {percent(h["net_oracle"]["timely_boundary"]["micro_f1"])} | {percent(h["boundary_only_oracle"]["timely_boundary"]["micro_f1"])} |')
    lines += ['', '| Training diagnostic | Timely / ordinary F1 | Mean / p95 frame delay (ms) | PCM bytes |', '|---|---:|---:|---:|']
    for subset,h in [('96-source',h96),('full training',full)]:
        for key,label in [('baseline','B'),('net_oracle','net oracle'),('boundary_only_oracle','boundary-only oracle')]:
            r=h[key]
            lines.append(f'| {subset}, {label} | {percent(r["timely_boundary"]["micro_f1"])} / {percent(r["boundary"]["micro_f1"])} | {r["mean_frame_delay_ms"]:.1f} / {r["p95_frame_delay_ms"]:.1f} | {r["pcm_bytes"]:,} |')
    lines += ['', f'On the 96-source subset, net-oracle minus B timely F1 is {interval(h96["net_paired_vs_backbone"]["timely_boundary"])} percentage points. The oracle chooses the best complete net return per clip, retaining no-refinement when the gain is nonpositive. The separately labeled boundary-only oracle maximizes timely boundary utility with real timing still enforced. Neither selection globally optimizes pooled F1, and neither is deployable.',
        '', '| Full-training quantity | Mean | p10 / median / p90 / p99 |','|---|---:|---:|']
    for key,label in [('net_gain','Net marginal gain'),('raw_boundary_gain','Raw boundary-utility gain'),('incremental_delay_cost','Incremental delay cost'),('byte_cost','Byte cost')]:
        d=full[key];q=d['quantiles'];lines.append(f'| {label} | {d["mean"]:.5f} | {q[2]:.5f} / {q[4]:.5f} / {q[6]:.5f} / {q[7]:.5f} |')
    lines += ['', f'Of {full["raw_boundary_gain"]["positive"]:,} candidates with positive raw boundary gain, {full["raw_positive_but_net_nonpositive"]:,} become nonpositive after costs. Conversely, {full["raw_nonpositive_but_net_positive"]:,} candidates have positive net return without positive boundary gain because refinement can change later B choices and reduce delay costs. Thus positive net return and improved F1 are distinct diagnostics. {full["branches_changing_later_backbone_actions"]:,} branches change at least one subsequent REPORT/WAIT decision.',
        '', 'Primary fitting gives each unique legal candidate equal weight, with naturally occurring negative cases retained and no positive oversampling. Candidate-count distributions and all cost components are saved; no duplicated V1 behavior histories enter this dataset.','',
        '**Supervised training and continuation targets**','',
        'V2-A uses 61→128→128→1 with ReLU and MSE on g_now. V2-B uses 61→128→128→2 and equal-output MSE on g_now and g_defer. Both use Adam 1e−4, batch 256, at most 30 epochs, and five stale validation-primary evaluations. The unchanged 61 features are the only inference input; no label, future horizon, branch outcome or large-CNN replacement feature enters the gate.',
        '', 'For B, the selected A seed-2026 gate is frozen as the causal continuation for every B training seed. A reverse scan finds its first selected position strictly after each candidate. g_defer is that branch’s realized g, or zero if it never requests. It is not the future oracle maximum. Saved next-candidate indices are checked against a forward causal-choice scan. **In this run A selects never, so all B defer targets are zero.** The implementation supports a requesting continuation, but the measured B run does not establish learned opportunity-cost control. Its aggregate two-output MSE also averages a nontrivial now target with a trivial zero defer target; do not directly interpret its smaller MSE as better benefit prediction than A.',
        '', 'The grid was frozen before results: 0, 0.02, 0.05, 0.10, 0.20, 0.40, and never. Pooled validation timely F1 selects checkpoint and threshold, then lower mean delay, fewer bytes and a more conservative threshold. Every epoch/grid result is retained. Seed 2026 remains primary; 2027/2028 repeat only configurations meeting the predeclared gain >=0.001 over B with at least one request. B repeats keep the same frozen A continuation to isolate B fitting variability.',
        '', '| Run | Epochs / selected | Threshold | Validation timely F1 | Requests |',
        '|---|---:|---:|---:|---:|']
    for name,setting in selected.items():
        kind=name.split('-')[1];seed=name.split('seed')[1];training=read(OUT/kind/seed/'complete.json');r=rows[name]
        lines.append(f'| {name} | {training["epochs"]} / {setting["epoch"]} | {threshold(setting["threshold"])} | {percent(r["timely_boundary"]["micro_f1"])} | {r["actions"].get("REFINE",0)} |')
    for kind in ('A','B'):
        values=[rows[n]['timely_boundary']['micro_f1'] for n in selected if n.startswith(f'V2-{kind}-')]
        if len(values)>1:
            lines += ['', f'V2-{kind} across {len(values)} seeds: validation F1 mean {percent(np.mean(values))}, population standard deviation {100*np.std(values):.2f} percentage points, range {percent(min(values))}–{percent(max(values))}. Seeds were not ranked using internal-test results.']
        else:
            lines += ['', f'V2-{kind} did not meet the predeclared promising-configuration repeat rule; only the primary seed was run.']
    lines += ['', '**Selected primary regressors and request quality**','',
        '| Gate | Train / validation MSE | Validation MAE | Positive precision / recall | Sign accuracy | Spearman |',
        '|---|---:|---:|---:|---:|---:|']
    for kind in ('A','B'):
        tr=read(OUT/kind/'2026/training_diagnostics.json')['regression'];v=read(OUT/kind/'2026/selected_diagnostics.json')['regression']
        lines.append(f'| {kind} | {tr["mse"]:.4f} / {v["mse"]:.4f} | {v["mae"]:.4f} | {number(v["positive_precision"])} / {number(v["positive_recall"])} | {v["sign_accuracy"]:.4f} | {number(v["spearman"])} |')
    lines += ['', 'Sign/rank statistics use predicted net gain for A and predicted now-minus-defer advantage for B, at zero, not the selected operating threshold. A high sign accuracy can merely reflect many negative targets. Calibration deciles and per-output errors are retained in the diagnostics.','',
        '| Gate | Positive / negative / neutral selected net returns | Clips with a positive option but no positive request | Total realized gain over B |',
        '|---|---:|---:|---:|']
    for kind in ('A','B'):
        d=read(OUT/kind/'2026/selected_diagnostics.json')['decisions']
        lines.append(f'| {kind} | {d["positive_net_requests"]} / {d["negative_net_requests"]} / {d["neutral_net_requests"]} | {d["clips_missing_positive_request"]} / {d["clips_with_positive_option"]} | {d["selected_total_net_gain"]:.4f} |')
    lines += ['', 'Useful/harmful here refers to realized complete net return, not necessarily F1. Candidate rank and chosen frame positions are also saved. No reward ablation, extra policy-improvement iteration or forced-request rule was added.','',
        '**Justified representation ablation: 190 causal inputs**','',
        'The primary 61-input regressors fail to realize the substantial training headroom. A predicts no positive gains at its selected checkpoint, and its validation Spearman correlation is only about 0.21. This justified the design’s single predeclared input extension: the 128-D current dequantized compact feature plus current audio-frame start time divided by a fixed ten seconds. The original 61 features remain unchanged; appended compact values are standardized using training eligible candidates only, with epsilon 1e−6. No full-CNN feature, remaining recording duration or future label is supplied.',
        '', 'A and B keep exactly the same primary targets, including B’s frozen primary-A continuation and zero defer targets. Hidden widths, reward, sampling, optimizer, threshold grid and selection remain fixed. Thus this is an input comparison, not a silently changed continuation-policy iteration. The protocol was saved after inspecting primary results and before fitting the ablation. No byte-penalty sweep was justified: very few positive raw-utility opportunities were eliminated by the existing costs.',
        '', '| Ablation | Epochs / selected | Threshold | Timely / ordinary F1 | Difference vs B, pp [95% interval] | PCM bytes / requests | Mean / p95 frame delay (ms) |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,s in ab_selected.items():
        kind=name.split('-')[1];seed=name.split('seed')[1];r=ab_rows[name]
        tr=read(ablation/kind/seed/'complete.json')
        lines.append(f'| {name} | {tr["epochs"]} / {s["epoch"]} | {threshold(s["threshold"])} | {percent(r["timely_boundary"]["micro_f1"])} / {percent(r["boundary"]["micro_f1"])} | {interval(r["paired_vs_backbone"]["timely_boundary"])} | {r["pcm_bytes"]:,} / {r["actions"].get("REFINE",0)} | {r["mean_frame_delay_ms"]:.1f} / {r["p95_frame_delay_ms"]:.1f} |')
    for kind in ('A','B'):
        values=[ab_rows[n]['timely_boundary']['micro_f1'] for n in ab_selected if n.startswith(f'V2-{kind}-190-')]
        d=read(ablation/kind/'2026/selected_diagnostics.json')
        lines += ['', f'190-input {kind}, primary seed: validation MSE {d["regression"]["mse"]:.4f}, Spearman {number(d["regression"]["spearman"])}, {d["decisions"]["positive_net_requests"]} positive-net and {d["decisions"]["negative_net_requests"]} negative-net requests.']
        if len(values)>1:
            lines += [f'Across {len(values)} seeds, validation F1 mean {percent(np.mean(values))}, population standard deviation {100*np.std(values):.2f} percentage points, range {percent(min(values))}–{percent(max(values))}. Seed 2026 remains the primary result.']
        else:
            lines += ['This configuration did not pass the original promising-result seed-repeat criterion.']
    lines += ['', 'Every selected 190-input checkpoint also passed lookup-versus-full-validation replay. Separate observation/feature-assembly/selection overhead replays, scaler provenance, all thresholds and all checkpoints are saved in the ablation directory. This additional validation experiment is exploratory and does not change the preserved 61-input results.','',
        'For primary seed 2026, 190-input A has total realized net gain +0.223 over all 137 clips, while 190-input B has −3.241 despite its higher F1. The seed-repeat runs also illustrate substantial variation in request counts. Threshold selection follows the specified F1-first rule, so it need not maximize aggregate reward. The richer input raises rank correlation to about 0.37–0.38, but useful requests remain rare among those selected. Because compact features and elapsed time were added together, this run does not isolate their individual contributions.','',
        '**Validation comparisons: all recordings, unchanged deadline and cap**','',
        '| Policy | Timely / ordinary F1 | Timely TP / FP / FN | Mean / p95 frame delay (ms) | PCM bytes | Requesting clips | REPORT / WAIT / REFINE |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,r in rows.items():
        if name.endswith('-overhead'):continue
        c=r['timely_boundary'];wait=r['actions'].get('LOOKAHEAD',0);refine=r['actions'].get('REFINE',0)
        lines.append(f'| {name} | {percent(c["micro_f1"])} / {percent(r["boundary"]["micro_f1"])} | {c["tp"]} / {c["fp"]} / {c["fn"]} | {r["mean_frame_delay_ms"]:.1f} / {r["p95_frame_delay_ms"]:.1f} | {r["pcm_bytes"]:,} | {percent(r["fraction_clips_requesting"])} | {r["frames"]-wait-refine} / {wait} / {refine} |')
    lines += ['', 'Legacy policies retain the original replay runner and its packet-consumption behavior. B, V2, unmasked V1 and B+uncertainty use the unchanged V1 environment’s arrival draining. The direct incremental B-to-V2 comparison shares identical mechanics. B+uncertainty uses the predeclared legal REFINE plus minimum absolute hysteresis margin <0.15 rule, otherwise B. Legacy WAIT also increments its raw REPORT counter; the table normalizes to exclusive frame-finalizing actions.',
        '', '| Primary gate | Versus B, timely F1 difference [95% interval], pp | Versus REPORT | Versus guarded no-PCM |',
        '|---|---:|---:|---:|']
    for name in primary:
        r=rows[name];lines.append('| '+name+' | '+' | '.join(interval(r['paired_vs_'+ref]['timely_boundary']) for ref in ('backbone','report','guarded-no-pcm'))+' |')
    lines += ['', 'Separate, predeclared matched-environment checks use the existing baseline policy function in the V1 environment; no legal-action fallback or controller change was introduced. These are additional comparators and do not replace the legacy rows or change learned checkpoint selection.', '',
        '| Matched policy | Timely / ordinary F1 | Mean / p95 frame delay (ms) | Change from legacy same policy, timely pp |',
        '|---|---:|---:|---:|']
    for name in ('report','guarded-no-pcm'):
        r=matched[name]
        lines.append(f'| {name} | {percent(r["timely_boundary"]["micro_f1"])} / {percent(r["boundary"]["micro_f1"])} | {r["mean_frame_delay_ms"]:.1f} / {r["p95_frame_delay_ms"]:.1f} | {interval(r["paired_vs_legacy_same_policy"]["timely_boundary"])} |')
    for name in primary:
        lines += ['',f'{name} versus matched guarded no-PCM: {interval(matched[name]["paired_vs_matched_guarded"]["timely_boundary"])} percentage points.']
    lines += ['', 'Intervals use 2,000 paired source-group bootstrap draws with seed 2026. These validation comparisons are exploratory, selected on the same partition, and not multiplicity-adjusted. Ordinary-F1 intervals, nominal late-frame counts/rates, boundary matches lost to deadlines and invalid-request counts are saved in JSON/CSV. PCM metrics include protocol framing and exclude the identical fixed feature stream; wire and budget-accounted bytes coincide.',
        '', '![Validation trade-off](ECE-M202A-Project/output/controller_v2/validation_tradeoff.png)',
        '', '![Regression training](ECE-M202A-Project/output/controller_v2/regression_training.png)',
        '', '![Paired validation differences](ECE-M202A-Project/output/controller_v2/validation_paired_differences.png)',
        '', '**Direct replay, overhead and correctness**','',
        '| Policy | Observation + selection mean / p95 (ms) | Nominal / overhead timely F1 | Overhead mean frame delay (ms) |',
        '|---|---:|---:|---:|']
    for name in ['backbone',*selected.keys()]:
        r=rows[name];o=rows[name+'-overhead']
        lines.append(f'| {name} | {r["controller_mean_ms"]:.4f} / {r["controller_p95_ms"]:.4f} | {percent(r["timely_boundary"]["micro_f1"])} / {percent(o["timely_boundary"]["micro_f1"])} | {o["mean_frame_delay_ms"]:.1f} |')
    for name in ab_selected:
        r=ab_rows[name];o=ab_rows[name+'-overhead']
        lines.append(f'| {name} | {r["controller_mean_ms"]:.4f} / {r["controller_p95_ms"]:.4f} | {percent(r["timely_boundary"]["micro_f1"])} / {percent(o["timely_boundary"]["micro_f1"])} | {o["mean_frame_delay_ms"]:.1f} |')
    lines += ['', 'Each selected checkpoint was replayed through the full environment on all 137 validation recordings and checked against its lookup outcomes. Observation assembly plus gate/backbone selection time was measured on that replay; a separate replay charges the fixed validation p95 cost per decision. This does not model long-tail OS/USB jitter or new hardware measurements.',
        '', 'Acceptance tests cover first/last candidates, masks and expiry, budget exhaustion, no eligible candidates, never fallback, ties, EOF, snapshots, labels and unreceived audio/features not affecting inputs, strict-later continuation targets, and branches changing future B decisions. Every generated branch checks chronology, exact timely counts, raw byte accounting and complete-return/step-reward equality. The only smoke adjustment was a 1e−9 ms MAE comparison tolerance after an observed ~1.4e−14 ms cross-process summation-order difference; counts, F1, events and actions remain exact.',
        '', f'The final audit verified {audit["partitions"]["train"]["candidates"]+audit["partitions"]["validation"]["candidates"]:,} saved candidate outcomes, causal defer targets, source separation, hashes and selected settings. Previous V1 and sweep artifacts passed the preservation audit.',
        '', '**Limits and interpretation**','',
        '- Refinement headroom is conditional on B and deterministic replay, with at most one request. It does not describe an unrestricted joint REPORT/WAIT/REFINE policy.',
        '- A models refinement versus never retrieving. B models it against a particular frozen causal continuation, not an optimal future value. In-sample A predictions on training sources may influence B targets; no out-of-fold ablation was run.',
        '- MSE, sign accuracy and positive oracle headroom do not ensure a better deployed gate. The complete-recording validation metrics and request-quality diagnostics are the relevant measured evidence.',
        '- Validation has been used for checkpoint/threshold selection and earlier project decisions. Prior internal-test results influenced this research direction, but those recordings were not reopened for V2 development. Public evaluation remains reserved; pretrained-model source exposure is still a separate caveat.',
        '- Calibration, persistent contention, finite recording coverage, ring-buffer rules and ordered EOF are inherited assumptions. No physical Nano was connected and no timing model was retuned.','',
        '**Artifacts and reproduction**','',
        '- '+link(OUT/'experiment_index.json','Complete experiment index')+', '+link(OUT/'protocol.json','frozen protocol')+', '+link(OUT/'implementation_hashes.json','source hashes')+', '+link(OUT/'selected_settings.json','primary-stage checkpoints/thresholds')+', '+link(OUT/'repeat_seed_decisions.json','seed-repeat decisions')+'.',
        '- '+link(OUT/'training_headroom_96.json','96-source headroom')+', '+link(OUT/'training_headroom_full.json','full-training diagnostic')+', '+link(OUT/'validation_comparison.json','all validation comparisons/intervals')+', '+link(OUT/'validation_metrics.csv','metrics CSV')+', '+link(OUT/'validation_matched_comparison.json','separate matched-environment baselines')+'.',
        '- '+link(OUT/'pipeline.log','Pipeline log')+', '+link(OUT/'acceptance_checks.json','acceptance checks')+', '+link(OUT/'final_artifact_audit.json','final data/target audit')+', '+link(OUT/'preservation_audit.json','preservation audit')+'.',
        '- Tables: `output/controller_v2/tables/{train,validation}`; continuation labels: `targets_B/{train,validation}`; per-worker generation logs: `generation/`.',
        '- 190-input ablation: '+link(ablation/'protocol.json','declared rationale/protocol')+', '+link(ablation/'comparison.json','metrics/intervals/overhead')+', '+link(ablation/'selected_settings.json','checkpoints/thresholds')+', '+link(ablation/'scaler_provenance.json','training-only scaler provenance')+', '+link(ablation/'final_artifact_audit.json','independent input/scaler audit')+'.']
    for name in selected:
        kind=name.split('-')[1];seed=name.split('seed')[1];folder=OUT/kind/seed
        lines.append(f'- **{name}:** '+link(folder/'best.pt','selected checkpoint')+', '+link(folder/'last.pt','last/optimizer checkpoint')+', '+link(folder/'training.jsonl','all epoch/threshold evaluations')+', '+link(folder/'selected_diagnostics.json','validation regression/requests')+', '+link(folder/'validation_direct.json','direct replay')+', '+link(folder/'validation_overhead.json','overhead replay')+'.')
    lines += ['', '```bash','cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project',
        'export MPLCONFIGDIR="$PWD/cache/matplotlib"','./.conda/bin/python -u -m learned_controller_v2.run --stage all --workers 4',
        './.conda/bin/python scripts/audit_controller_v2.py','./.conda/bin/python scripts/validate_controller_v2_matched.py',
        './.conda/bin/python scripts/controller_v2_input_ablation.py',
        './.conda/bin/python scripts/audit_controller_v2_input_ablation.py',
        './.conda/bin/python scripts/report_controller_v2.py','```','',
        'Completed stages are reused. All requested configurations, full targets, checkpoints, logs and comparative results are retained. No existing model, DSP, firmware or baseline/controller implementation was modified. No commit or push was performed.']
    path=ROOT.parent/'Controller_V2_Results.md';path.write_text('\n'.join(lines)+'\n')
    print('Saved',path)


if __name__=='__main__':main()
