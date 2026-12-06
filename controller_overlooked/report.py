"""Static figures and complete diagnostics; no parameter selection."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *
from .experiment import family
from learned_controller_v1.evaluate import paired_bootstrap


def pct(x):return '—' if x is None else f'{100*x:.3f}%'
def paired(row):
    r=row['timely_boundary'];return f'{100*r["point"]:+.3f} [{100*r["low"]:+.3f}, {100*r["high"]:+.3f}]'
def mean_summary(rows,key):return float(np.mean([r['summary'][key] for r in rows]))
def mean_f1(rows,metric='timely_boundary'):return float(np.mean([r['summary'][metric]['micro_f1'] for r in rows]))


def figures(part,data):
    names=sorted(data['A']);fig,axes=plt.subplots(1,2,figsize=(13,5))
    for n in names:
        points=[(r,data['A'][n][r]['summary']) for r in RULES if r in data['A'][n]]
        axes[0].plot([r for r,s in points],[100*s['timely_boundary']['micro_f1'] for r,s in points],marker='o',label=n)
        axes[1].scatter([s['pcm_bytes']/len(records(part)) for r,s in points],[100*s['timely_boundary']['micro_f1'] for r,s in points],label=n)
    axes[0].set(xlabel='Batch selection rule',ylabel='Timely boundary F1 (%)')
    axes[1].set(xlabel='PCM protocol bytes per recording',ylabel='Timely boundary F1 (%)')
    for ax in axes:ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/f'{part}_batch_selection.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for n,by_alpha in data['B'].items():
        if not by_alpha:continue
        alphas=sorted(by_alpha,key=float)
        axes[0].plot([float(a) for a in alphas],[100*by_alpha[a]['summary']['timely_boundary']['micro_f1'] for a in alphas],marker='o',label=n)
    base=data['baseline']['summary']['timely_boundary']['micro_f1']
    axes[0].axhline(100*base,ls='--',color='black',label='No-request backbone')
    axes[0].set(xlabel='Alpha (0 is still a charged request)',ylabel='Timely boundary F1 (%)');axes[0].legend(fontsize=7)
    h=data['B_headroom'];alphas=sorted(h,key=float)
    if alphas:
        axes[1].plot([float(a) for a in alphas],[100*h[a]['positive']/max(1,h[a]['candidates']) for a in alphas],marker='o')
    axes[1].set(xlabel='Alpha',ylabel='Positive training-reference F1 opportunities (%)')
    for ax in axes:ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/f'{part}_blending.png',dpi=170);plt.close(fig)
    if part=='train':
        fig,ax=plt.subplots(figsize=(7,4))
        ax.plot([float(a) for a in alphas],[100*h[a]['oracle']['summary']['timely_boundary']['micro_f1'] for a in alphas],marker='o',label='Privileged all-position oracle')
        ax.axhline(100*base,ls='--',color='black',label='No-request backbone')
        ax.set(xlabel='Alpha',ylabel='Timely boundary F1 (%)');ax.grid(alpha=.2);ax.legend()
        fig.tight_layout();fig.savefig(OUT/'train_blend_oracle.png',dpi=170);plt.close(fig)


def csv_results(part,data):
    rows=[]
    for experiment in ('A','B'):
        for name,variants in data[experiment].items():
            for variant,r in variants.items():
                s=r['summary']
                rows.append({'partition':part,'experiment':experiment,'trigger':name,'variant':variant,
                    'timely_f1':s['timely_boundary']['micro_f1'],'ordinary_f1':s['boundary']['micro_f1'],
                    **{k:s[k] for k in ('requests','pcm_bytes','mean_frame_delay_ms','p95_frame_delay_ms','late_frames','boundary_matches_lost_to_deadline','useful_request_precision','boundary_utility_gain','net_return_gain')},
                    'positive_training_reference_requests':s['positive_training_reference_requests']})
    with (OUT/f'{part}_comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def additional_diagnostics(parts):
    output={}
    for part in parts:
        d=load_gzip(OUT/f'{part}_analysis.json.gz');extra={'A':{},'B':{},'families':{}}
        for name,v in d['A'].items():
            extra['A'][name]={k:paired_bootstrap(v['first'],v[k]) for k in ('oracle_fixed_requests','oracle_optional')}
        for name,v in d['B'].items():
            if '0' in v:extra['B'][name]={a:paired_bootstrap(v['0'],r) for a,r in v.items()}
        for experiment in ('A','B'):
            extra['families'][experiment]={}
            for fam in ('Uncertainty-REFINE','V5','V6-3'):
                names=[n for n in d[experiment] if family(n)==fam]
                if not names:continue
                variants=set.intersection(*(set(d[experiment][n]) for n in names))
                extra['families'][experiment][fam]={}
                for variant in sorted(variants):
                    rows=[d[experiment][n][variant]['summary'] for n in names]
                    values=[r['timely_boundary']['micro_f1'] for r in rows]
                    extra['families'][experiment][fam][variant]={'seeds_or_triggers':names,'timely_f1_mean':float(np.mean(values)),
                        'timely_f1_sample_sd':float(np.std(values,ddof=1)) if len(values)>1 else 0.,
                        'requests':[r['requests'] for r in rows],'pcm_bytes':[r['pcm_bytes'] for r in rows]}
        output[part]=extra
    write_json(OUT/'additional_diagnostics.json',output)
    return output


def main():
    train=read(OUT/'train_summary.json');selection=read(OUT/'validation_selection.json');audit=read(OUT/'acceptance_audit.json')
    parts={'train':train}
    if (OUT/'validation_summary.json').exists():parts['validation']=read(OUT/'validation_summary.json')
    assert sha(OUT/'train_summary.json')==selection['training_summary_sha256']
    extra=additional_diagnostics(parts)
    for part,d in parts.items():figures(part,d);csv_results(part,d)
    link='ECE-M202A-Project/output/controller_overlooked/'
    lines=['# Controller overlooked directions: batch selection and partial feature refinement','',
        '**Completed: training-first diagnostics with frozen models and controllers; no new controller training.** Results are exploratory development evidence. Internal-test recordings/outcomes were not reevaluated or used for selection, and the public corpus remains reserved. The requested filename was truncated; this report uses `Controller_Overlooked_Directions.md`.','',
        '## What had and had not been tried','',
        'The review covered [P13-handoff.md](P13-handoff.md), [the December 3 progress report](Project_Progress_feasibility-checkpoint_2026-12-03.md), [V2](Controller_V2_Results.md), [V6](Controller_V6_Results.md), and [the final evaluation](Controller_Final_Evaluation.md), then searched executable code and experiment documentation.','',
        '| Existing work | Why it does not implement this experiment |','|---|---|',
        '| `scripts/refine_sim.py` | Sorts recording-wide uncertainty scores in an older offline experiment with different normalization/budget/timing assumptions. Despite its historical “online-feasible” label, that complete-recording ordering is not a frozen-trigger, already-arrived five-frame choice. |',
        '| `scripts/controller_sim.py` | Older tick-based simulator scans expiring positions and can retrieve multiple spans; it does not implement the requested batch-local choice on the current frozen V1 backbone. |',
        '| `receiver/replay_controller_eval.py` | Implements first uncertainty crossing, replacement-span/context ablations and a label-based recording-wide position oracle. It does not implement the handoff’s deployable batch-local selection. |',
        '| V2/V5 complete outcomes and V6 ranking | Supply all-position outcomes and retrospective ranking diagnostics; deployed gates still stop at the first legal threshold crossing. |',
        '| Partial blending | No compact/large feature convex-mixture experiment was found. Existing replacement-width and longer-crop tests change different quantities. |','',
        'Both requested directions therefore required separate experiment adapters. Existing sources, results and checkpoints were preserved. New implementation: [controller_overlooked](ECE-M202A-Project/controller_overlooked/README.md).','',
        '## Frozen protocol and population','',
        f'The pre-result [protocol]({link}protocol.json) retains the 2,000 ms deadline, 9,000-byte additional PCM budget, 4,096-sample/256 ms crop, 2-second ring, exact frozen hardware timing, causal DSP, chunk-local large-CNN normalization, feature coverage, source-group partitions, all model weights and training-only scalers. Training rho is **{RHO:.15g}**. The original reward is reconstructed for diagnosis only; no reward coefficient was changed.','',
        'Training uses the exact pre-existing **96-source, event-count-stratified diagnostic subset**. It has **13,770 eligible single-request positions**. V1’s frozen REPORT/WAIT backbone governs all other decisions both before and after retrieval. Seven existing triggers are tested: uncertainty <0.15, V5 accuracy-only seeds 2026/2027/2028 at 0.001, and V6-3 seeds 2026/2027/2028 at their original 25% validation-traffic thresholds. No trigger is recalibrated. Family means average three separate policy metrics, never predictions or favorable seeds.','',
        'The training screen was recorded before fitting or inspecting these results: at least 0.001 mean timely-F1 gain over the corresponding first-crossing/alpha=1 comparison; at least two of three learned seeds nonnegative; all mean/p95 delays ≤850/1,400 ms. Batch selection also requires request counts within max(1, 5% of the reference); partial blending must additionally match or beat the actual no-request backbone on average. The three partial alphas can qualify; alpha=0 and 1 are controls. Only qualifying family/configuration pairs expand to all 137 validation recordings, keeping every family seed. No validation-driven second pass or retuning is permitted. These are pragmatic screening criteria, not significance tests.','',
        '## Experiment A: one trigger snapshot, up to five candidates','',
        'At the original gate’s first legal crossing, candidates are frames i through i+4 intersected with already-arrived, unreported frames and current request legality. The set may cross a packet boundary if a backlog already exists; it never exceeds five frames. All candidate scores are computed **at this one instant** using the currently committed active-event flags. No later frame’s saved decision-state score or future hysteresis state is substituted.','',
        '- **Distance:** max(0, 1 − min_class |p − current hysteresis threshold| / 0.15). Thresholds are 0.5 when inactive and 0.3 when active.',
        '- **Temporal:** the maximum absolute class probability change from the preceding frame at the current received prefix, or from the same frame at the immediately previous received prefix if it already existed there. Missing comparisons contribute zero.',
        '- **Combined:** 0.5 × distance + 0.5 × temporal. These weights and scaling are fixed, not tuned. Ties choose the earliest frame.','',
        'If the selected frame is later, the frozen backbone finalizes intervening frames in order. At the selected frame, request legality is checked again. Expired requests are canceled without selecting a new target or retriggering; previously committed reports are immutable. Waiting can expose another packet before execution, which legitimately changes the execution state, but cannot change the already-selected target.','',
        'Every actual batch policy is replayed in full and compared with the exact corresponding V2 outcome. Reuse is accepted only when baseline histories/observations/masks/actions match and the complete events, requests, actions, times, counts and bytes agree. The restricted oracle chooses only from the original trigger-visible candidate set that remains legal when reached. A fixed-request version preserves each triggering recording’s request, while an optional version may abstain. Both use complete outcomes/labels and are diagnostic, never deployable scores.','',
        '## Experiment B: change only the feature contribution','',
        '`f_new = (1 − alpha) f_small + alpha f_large`, with alpha ∈ {0, 0.25, 0.5, 0.75, 1}. The mixture is applied to the original dequantized compact 128-vector and the existing normalized-chunk large-CNN 128-vector at exactly one selected frame. No second normalization, replacement-span change, crop change, model-weight change or DSP change is introduced. The unchanged BiGRU and backbone then complete the recording.','',
        'All five alphas use the same pre-request trajectory, legal frame, PCM crop, wire bytes, retrieval delay and contention model. Post-request REPORT/WAIT decisions may differ because probabilities differ; freezing those later actions would test a different controller. Alpha=1 uses the original prediction path and saved V2 outcomes exactly. The three intermediate settings require new BiGRU predictions only; cached compact/large features are reused.','',
        '**Alpha=0 is a charged retrieval control, not no retrieval.** It retains the compact vector but still charges the request and changes the arrival schedule. It can change later backbone decisions and boundary scores through timing alone. The genuine no-request backbone is separately reported everywhere.','',
        'The charged action also takes the place of whichever REPORT/WAIT action V1 would otherwise choose for that frame. Thus alpha=0 can change both immediate waiting and later context availability, even though no feature value changes. Its oracle headroom is scheduling headroom, not evidence of useful retrieved feature content.','',
        '## Scoring and oracle interpretation','',
        'Primary timely and ordinary boundary F1 retain the exact scorer: class/type-matched onset tolerance 200 ms and offset tolerance max(200 ms, 20% event duration), optimal one-to-one matching; timely reports must also arrive by the reference boundary plus 2,000 ms. Counts pool across recordings. Mean/p95 delay pools finalized frames. PCM bytes include request/data/end framing; the unchanged compact payload is 128 bytes per covered frame and is excluded from the additional-PCM columns.','',
        'Detection utility uses U=2TP−rho(2TP+FP+FN) with unchanged training rho. A beneficial opportunity means its complete count delta strictly increases pooled timely F1 against the fixed 639-training-recording no-request reference (1601/3507/2018 TP/FP/FN). Positive utility and positive training-reference F1 are both retained. Realized useful-request precision instead removes one selected request from the evaluated population while holding other recordings fixed. These definitions are not mixed.','',
        'The oracle maximizes the ratio of pooled timely counts exactly over each finite choice set using Dinkelbach iteration. This differs from V2’s per-recording fixed-rho utility oracle, so small differences from V2’s previously printed headroom are not model changes. Deadline and byte constraints remain enforced; 850/1,400 ms aggregate latency limits are reported, not constraints of the privileged oracle search. Paired F1 intervals use 2,000 source-group bootstrap draws, seed 2026, and are descriptive after development selection.','']
    for part,d in parts.items():
        b=d['baseline']['summary'];lines += [f'## {part.capitalize()} results ({b["recordings"]} recordings)','',
            f'Actual no-request backbone: **{pct(b["timely_boundary"]["micro_f1"])}** timely / **{pct(b["boundary"]["micro_f1"])}** ordinary F1; **{b["mean_frame_delay_ms"]:.1f}/{b["p95_frame_delay_ms"]:.1f} ms** mean/p95; zero PCM.','',
            '### A: causal policies, exact achieved traffic','',
            '| Trigger | Rule | Timely / ordinary F1 | Δ vs first, pp [95% CI] | Requests; moved / canceled | PCM bytes | Mean / p95 ms | Useful precision |','|---|---|---|---|---:|---:|---:|---:|']
        for n,variants in d['A'].items():
            for rule,r in variants.items():
                if rule not in RULES:continue
                s=r['summary']
                lines.append(f'| {n} | {rule} | {pct(s["timely_boundary"]["micro_f1"])} / {pct(s["boundary"]["micro_f1"])} | {paired(r["paired_vs_first"])} | {s["requests"]}; {r["relocated"]} / {r["canceled"]} | {s["pcm_bytes"]:,} | {s["mean_frame_delay_ms"]:.1f} / {s["p95_frame_delay_ms"]:.1f} | {pct(s["useful_request_precision"])} |')
        lines += ['', '### A: restricted oracle, diagnostic only','',
            '| Trigger | First-crossing F1 | Fixed-request oracle F1; requests / bytes | Optional oracle F1; requests / bytes |','|---|---:|---|---|']
        for n,v in d['A'].items():
            a=v['oracle_fixed_requests']['summary'];o=v['oracle_optional']['summary']
            lines.append(f'| {n} | {pct(v["first"]["summary"]["timely_boundary"]["micro_f1"])} | {pct(a["timely_boundary"]["micro_f1"])}; {a["requests"]} / {a["pcm_bytes"]:,} | {pct(o["timely_boundary"]["micro_f1"])}; {o["requests"]} / {o["pcm_bytes"]:,} |')
        lines += ['',f'![Batch-selection trade-off]({link}{part}_batch_selection.png)','',
            '### B: identical first-crossing positions across alpha','',
            '| Trigger | Alpha | Timely / ordinary F1 | Δ vs alpha=1, pp [95% CI] | Requests / PCM bytes | Mean / p95 ms | Δ detection utility | Useful precision |','|---|---:|---|---|---:|---:|---:|---:|']
        for n,variants in d['B'].items():
            for alpha,r in variants.items():
                s=r['summary']
                lines.append(f'| {n} | {alpha} | {pct(s["timely_boundary"]["micro_f1"])} / {pct(s["boundary"]["micro_f1"])} | {paired(r["paired_vs_alpha1"])} | {s["requests"]} / {s["pcm_bytes"]:,} | {s["mean_frame_delay_ms"]:.1f} / {s["p95_frame_delay_ms"]:.1f} | {s["boundary_utility_gain"]:+.3f} | {pct(s["useful_request_precision"])} |')
        if part=='train':
            lines += ['', '### B: all-position opportunities and oracle headroom','',
                '| Alpha | Positive / neutral / negative opportunities | Positive utility | Recordings with positive option | Oracle timely / ordinary F1 | Oracle requests / bytes | Oracle mean / p95 ms |','|---|---:|---:|---:|---|---:|---:|']
            for a,h in d['B_headroom'].items():
                s=h['oracle']['summary'];lines.append(f'| {a} | {h["positive"]:,} / {h["neutral"]:,} / {h["negative"]:,} | {h["positive_utility"]:,} | {h["clips_with_positive_option"]} / 96 | {pct(s["timely_boundary"]["micro_f1"])} / {pct(s["boundary"]["micro_f1"])} | {s["requests"]} / {s["pcm_bytes"]:,} | {s["mean_frame_delay_ms"]:.1f} / {s["p95_frame_delay_ms"]:.1f} |')
            lines += ['',f'![Oracle headroom]({link}train_blend_oracle.png)','']
        lines += ['',f'![Blending comparison]({link}{part}_blending.png)','',
            f'[Complete metrics CSV]({link}{part}_comparison.csv), [summaries including counts, actions, deadline losses and utilities]({link}{part}_summary.json). All individual seeds are retained.','']
        if part=='validation':lines += ['Only alpha=0, 0.25 and 1 were evaluated on validation. Lines in the figure connect measured points; intermediate validation values were not computed.','']
    lines += ['## Training-only expansion decisions','',
        '| Experiment | Trigger family | Configuration | Mean training F1 gain (pp) | Expand? |','|---|---|---|---:|---|']
    for r in selection['decisions']:
        lines.append(f'| {r["experiment"]} | {r["family"]} | {r.get("rule",r.get("alpha"))} | {100*np.mean(r["gains"]):+.3f} | {r["expand"]} |')
    lines += ['',f'The [selection manifest]({link}validation_selection.json) hashes the completed training summary and declares that no validation metrics entered selection. No coefficients or thresholds were adjusted after this screen.','',
        f'[Additional diagnostics]({link}additional_diagnostics.json) contain family means and seed sample SD, paired oracle contrasts and each blend’s comparison with the charged alpha=0 control.','',
        '## Correctness, preservation and limitations','',
        f'The audit passed **{audit["outcomes_recounted"]:,}** outcome recounts, **{audit["alpha1_saved_equivalence"]:,}** alpha=1 saved-outcome comparisons and **{audit["causal_candidate_sets_reconstructed"]:,}** independently reconstructed trigger-time candidate sets. Five focused tests cover received-information bounds, observed temporal revisions, fixed committed thresholds, tie order, pending-target execution and legality cancellation without retargeting. The two-recording pilot passed 56 complete A lookup/replay comparisons before the full diagnostic.','',
        'Every generated recording verifies exact V2 no-request history identities, observations, masks and backbone actions. Every A policy runs through full causal replay and agrees with the selected saved outcome. B preserves pre-request actions/times/committed events and rechecks exact positions, crops, byte accounting and scorer counts. Prediction caches for intermediate alphas are isolated and include the protocol/audio identity; original caches and models are not overwritten.','',
        'Twenty pilot complete rollouts were independently rerun with the original step-by-step rewards enabled; their accumulated returns and boundary utilities match reconstruction. Four fresh large-CNN crop computations match cached features exactly. The pooled-F1 oracle also agrees with an exhaustive 16-combination joint search on a small fixture.','',
        f'Preservation hashes passed for **{read(OUT/"preservation_audit.json")["previous_files"]:,}** prior files. No commit or push was performed.','',
        '- These are small, stratified training diagnostics and repeatedly used development-validation comparisons, not independent evidence from an untouched population. Existing internal-test findings motivated the questions only; no new test or public evaluation was run.',
        '- Batch selection deliberately preserves trigger timing and limits candidates to the first five currently unreported received frames. It does not search arbitrary future opportunities, revise committed reports, or request multiple crops. An oracle gap does not establish that these simple scores can predict the better target.',
        '- The combined score uses a classwise minimum margin and maximum change, potentially from different classes. Only this fixed simple combination was tested; its result does not rule out other causal candidate scores. No follow-up score tuning was performed.',
        '- Blending tests whether damping the replacement helps this frozen BiGRU. It does not identify whether any disruption originates in compact-model distortion, chunk-local teacher normalization, limited crop context, or backbone response. Alpha=0 separates some scheduling effects from new feature content.',
        '- All nominal runs use unchanged deterministic hardware calibration. The few extra blend arithmetic operations and batch scoring are not newly charged to simulated time. Physical USB jitter, continuous microphone streams, long-run state/budget handling and timing-model uncertainty remain outside these diagnostics.',
        '- Optional and all-position oracles can spend less/more traffic than deployable triggers. Only the fixed-request batch oracle shares the original triggering population. Do not interpret privileged oracle improvements as a causal controller result.',
        '- Family averages summarize separate fixed seeds. Per-seed counts, traffic and paired intervals remain available; no favorable seed replaces a family result. Validation screening and multiple comparisons limit the inferential force of the intervals.','',
        '## Artifacts and reproduction','',
        'Run from the prepared repository/environment. The CLI’s `train` stage generates diagnostics; it does **not** fit a network. Completed recording shards and intermediate-alpha prediction caches are reused.','',
        '```bash','cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project',
        'export MPLCONFIGDIR="$PWD/cache/matplotlib"',
        'export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1',
        './.conda/bin/python -m controller_overlooked.tests',
        './.conda/bin/python -u -m controller_overlooked.experiment --stage pilot --workers 2',
        './.conda/bin/python -u -m controller_overlooked.check_reconstruction',
        './.conda/bin/python -u -m controller_overlooked.experiment --stage train --workers 4',
        './.conda/bin/python -u -m controller_overlooked.experiment --stage analyze-train',
        './.conda/bin/python -u -m controller_overlooked.experiment --stage select',
        '# Only if validation_selection.json contains qualifying configurations:',
        './.conda/bin/python -u -m controller_overlooked.experiment --stage validation --workers 4',
        './.conda/bin/python -u -m controller_overlooked.experiment --stage analyze-validation',
        './.conda/bin/python -u -m controller_overlooked.audit',
        './.conda/bin/python -u -m controller_overlooked.report','```','',
        f'- [Protocol]({link}protocol.json), [pilot log]({link}pilot.log), [generation log]({link}train_generation.log), [unit tests]({link}unit_tests.json), [acceptance audit]({link}acceptance_audit.json), [preservation audit]({link}preservation_audit.json).',
        '- `recordings/{train,validation}/*.json.gz`: full outcomes, all trigger-time candidate scores, chosen targets, execution legality/history, and checks.',
        '- `blend_inference/{train,validation}/*.pkl`: new intermediate-alpha prefix predictions. These are locally generated trusted caches.',
        '- `{train,validation}_analysis.json.gz`: selected full trajectories, request diagnostics, oracle selections and paired comparisons; corresponding summaries/CSV/PNG are human-readable views.','']
    if 'validation' in parts:
        v=parts['validation'];a=v['A']['Uncertainty-REFINE'];b=v['B']['Uncertainty-REFINE']
        first=a['first']['summary'];combined=a['combined']['summary'];temporal=a['temporal']['summary'];quarter=b['0.25']['summary'];zero=b['0']['summary']
        headroom=train['B_headroom'];oracle_=a['oracle_fixed_requests']['summary']
        findings=['## Main findings and decision','',
            '**Neither direction establishes a robust improvement that warrants changing the frozen controller or refinement operation.** The two gaps in prior experimentation are now tested, with all unsuccessful settings retained.','',
            f'**A — available positions contain useful headroom, but these simple scores do not reliably recover it.** On validation, combined selection achieves **{pct(combined["timely_boundary"]["micro_f1"])}** versus first crossing **{pct(first["timely_boundary"]["micro_f1"])}**, a difference of **{paired(a["combined"]["paired_vs_first"])} pp**. Temporal selection reaches **{pct(temporal["timely_boundary"]["micro_f1"])}**. All make **132 requests**. Combined selection adds only **{combined["pcm_bytes"]-first["pcm_bytes"]} bytes** of framing and **{combined["mean_frame_delay_ms"]-first["mean_frame_delay_ms"]:.2f} ms** mean delay, so traffic does not explain the small difference. The paired interval includes zero; the no-request backbone is **{pct(v["baseline"]["summary"]["timely_boundary"]["micro_f1"])}**.','',
            f'The restricted fixed-request oracle reaches **{pct(oracle_["timely_boundary"]["micro_f1"])}** over all 137 validation recordings while requesting on the same 132 recordings: **{paired(extra["validation"]["A"]["Uncertainty-REFINE"]["oracle_fixed_requests"])} pp** over first crossing. It only chooses among up to five already-received candidates, while still enforcing ordered continuation and execution-time legality. This is a bounded opportunity gap. No A rule passed the training screen for the V5 or V6-3 families, so those families were not expanded to validation.','',
            f'**B — damping reduced some training harm but did not generalize in the qualifying comparison.** Alpha=0.25 on the uncertainty trigger improved training F1 from **{pct(train["B"]["Uncertainty-REFINE"]["1"]["summary"]["timely_boundary"]["micro_f1"])}** to **{pct(train["B"]["Uncertainty-REFINE"]["0.25"]["summary"]["timely_boundary"]["micro_f1"])}**. Validation reversed that ordering: **{pct(quarter["timely_boundary"]["micro_f1"])}** versus alpha=1 **{pct(first["timely_boundary"]["micro_f1"])}**, **{paired(b["0.25"]["paired_vs_alpha1"])} pp**. Both use identical positions and **{first["pcm_bytes"]:,} PCM protocol bytes**. Charged alpha=0 reaches **{pct(zero["timely_boundary"]["micro_f1"])}**, distinct from the zero-traffic backbone.','',
            f'Across every training candidate, alpha=1 has **{headroom["1"]["positive"]:,}** beneficial opportunities and **{pct(headroom["1"]["oracle"]["summary"]["timely_boundary"]["micro_f1"])}** oracle F1, versus **{headroom["0.25"]["positive"]:,}** and **{pct(headroom["0.25"]["oracle"]["summary"]["timely_boundary"]["micro_f1"])}** for alpha=0.25. Damping reduces harmful outcomes too, but also removes useful corrections. These results do not support a blanket claim that full replacement is unnecessarily disruptive.','',
            'Retain the existing frozen operation for evaluation. Batch-local candidate predictability remains a possible future research question, but the oracle alone does not justify another training run. No new learned controller, alpha selection based on validation, architecture sweep, or public/test confirmation was launched.','']
        lines[4:4]=findings
    (ROOT.parent/'Controller_Overlooked_Directions.md').write_text('\n'.join(lines))
    print('Wrote Controller_Overlooked_Directions.md')


if __name__=='__main__':main()
