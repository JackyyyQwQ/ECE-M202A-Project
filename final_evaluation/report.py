"""Render the frozen evaluation without choosing new operating points."""
import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .core import *


def pct(x, digits=2):
    return '—' if x is None else f'{100*x:.{digits}f}%'


def ci(row, scale=100, digits=2):
    return f'{scale*row["point"]:+.{digits}f} [{scale*row["low"]:+.{digits}f}, {scale*row["high"]:+.{digits}f}]'


def main():
    protocol = read(OUT / 'protocol.json')
    comparison = read(OUT / 'comparison.json')
    audit = read(OUT / 'acceptance_audit.json')
    public = read(OUT / 'public_readiness.json')
    data = comparison['policies']
    names = [s['id'] for s in protocol['policies']]
    contrasts = comparison['paired_contrasts']
    colors = {name: ('#d62728' if name.startswith('V6') else '#9467bd' if name.startswith('V5') else '#1f77b4') for name in names}
    markers = {'REPORT': 's', 'Fixed-WAIT': 'v', 'Guarded-no-PCM': 'D', 'Uncertainty-REFINE': '^', 'V1-2000': '*'}
    plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': .2})
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    fields = ['mean_frame_delay_ms', 'p95_frame_delay_ms', 'total_wire_bytes_estimate']
    labels = ['Mean frame reporting delay (ms)', 'p95 frame reporting delay (ms)', 'Modeled total protocol traffic (MiB)']
    for ax, field, label in zip(axes, fields, labels):
        for name in names:
            s = data[name]['summary'];x = s[field] / (2**20 if field.startswith('total') else 1)
            marker = markers.get(name, {'2026': 'o', '2027': 's', '2028': '^'}.get(name.split('-')[-1], 'o'))
            ax.scatter(x, 100*s['timely_boundary']['micro_f1'], c=colors[name], marker=marker, s=65,
                       label=name if ax is axes[0] else None)
        if field == fields[0]: ax.axvline(850, color='gray', linestyle='--')
        if field == fields[1]: ax.axvline(1400, color='gray', linestyle='--')
        ax.set(xlabel=label, ylabel='Timely boundary F1 (%)')
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, fontsize=9, loc='lower center', ncol=6)
    fig.tight_layout(rect=(0, .14, 1, 1));fig.savefig(OUT / 'accuracy_latency_communication.png', dpi=170);plt.close(fig)

    labels = [f'V5-{s}' for s in SEEDS] + ['V5-mean'] + [f'V6-3-{s}' for s in SEEDS] + ['V6-3-mean']
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, name in enumerate(labels):
        c = contrasts[name]['Backbone-no-REFINE']['timely_f1']
        ax.errorbar(100*c['point'], i, xerr=[[100*(c['point']-c['low'])], [100*(c['high']-c['point'])]],
                    fmt='D' if name.endswith('mean') else 'o', capsize=4, color='#d62728' if name.startswith('V6') else '#9467bd')
    ax.axvline(0, color='black', linewidth=1);ax.set_yticks(range(len(labels)), labels);ax.invert_yaxis()
    ax.set_xlabel('Timely F1 difference versus REFINE-disabled backbone (percentage points; paired 95% CI)')
    fig.tight_layout();fig.savefig(OUT / 'paired_refinement.png', dpi=170);plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    payload = np.array([data[n]['summary']['compact_payload_bytes'] for n in names])/2**20
    headers = np.array([data[n]['summary']['compact_stream_wire_bytes_estimate'] for n in names])/2**20-payload
    pcm = np.array([data[n]['summary']['pcm_bytes'] for n in names])/2**20
    ax.bar(names, payload, label='Compact int8 payload');ax.bar(names, headers, bottom=payload, label='Modeled feature framing + stream markers')
    ax.bar(names, pcm, bottom=payload+headers, label='Additional PCM including framing')
    ax.set_ylabel('Total application/protocol traffic (MiB)');ax.tick_params(axis='x', rotation=40);ax.legend(fontsize=9)
    fig.tight_layout();fig.savefig(OUT / 'communication_breakdown.png', dpi=170);plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    learned = [f'V5-{s}' for s in SEEDS]+[f'V6-3-{s}' for s in SEEDS]
    val_rates, val_gains = [], []
    for name in learned:
        seed = int(name.split('-')[-1])
        if name.startswith('V5'):
            val = read(ROOT / f'output/controller_v5/accuracy/{seed}/constrained_direct.json')['summary']
            req = val['actions'].get('REFINE', 0)
        else:
            val = read(ROOT / f'output/controller_v6/V6-3/{seed}/controller_results.json')['traffic']['0.25']
            req = val['actions'].get('REFINE', 0)
        val_rates.append(100*req/137)
        val_gains.append(100*(val['timely_boundary']['micro_f1']-.3784994400895857))
    x = np.arange(len(learned));width=.35
    axes[0].bar(x-width/2, val_rates, width, label='Validation');axes[0].bar(x+width/2, [100*data[n]['summary']['request_fraction'] for n in learned], width, label='Internal test')
    axes[1].bar(x-width/2, val_gains, width, label='Validation');axes[1].bar(x+width/2, [100*contrasts[n]['Backbone-no-REFINE']['timely_f1']['point'] for n in learned], width, label='Internal test')
    for ax in axes:
        ax.set_xticks(x, learned, rotation=30);ax.legend()
    axes[0].set_ylabel('Recordings requesting REFINE (%)');axes[1].set_ylabel('Timely F1 gain over backbone (pp)');axes[1].axhline(0,color='black',linewidth=1)
    fig.tight_layout();fig.savefig(OUT / 'validation_to_test.png', dpi=170);plt.close(fig)

    rootlink = 'ECE-M202A-Project/output/final_evaluation/'
    primary = comparison['primary_contrast']['timely_f1']
    v1 = data['V1-2000']['summary'];v5 = data['V5-mean'];v6 = data['V6-3-mean']
    lines = ['# Controller final evaluation', '',
        'Frozen controller comparison · 138 internal-test recordings · 2,000 ms deadline · 9,000-byte PCM cap', '',
        '**Controller development is concluded. No V7, retraining, new threshold calibration, seed selection or hyperparameter tuning was performed.** V6-3 at its original 25% validation retrieval operating point was designated the primary learned refinement candidate before new test results were accessed. All three V6-3 and V5 accuracy-only seeds are reported.', '',
        f'**Primary finding:** V6-3 averages **{pct(v6["confidence_intervals"]["timely_f1"]["point"])}** timely boundary F1, versus **{pct(v1["timely_boundary"]["micro_f1"])}** for V1 without refinement. The paired three-seed-mean difference is **{ci(primary, digits=3)} percentage points**. This evaluation does not establish an accuracy benefit from the primary learned refinement gate.', '',
        f'V5 accuracy-only averages **{pct(v5["confidence_intervals"]["timely_f1"]["point"])}**, below V1. V6-3 uses much less PCM than V5, but adds traffic and about {v6["confidence_intervals"]["mean_delay_ms"]["point"]-v1["mean_frame_delay_ms"]:.1f} ms mean reporting delay relative to the no-refinement backbone without a demonstrated timely-F1 gain. The guarded heuristic exceeds the proposed p95 latency limit on this test population; its configuration is retained unchanged.', '',
        '**Status and interpretation**', '',
        'All 11 frozen policies, eight REFINE-disabled comparisons and 11 overhead sensitivity replays completed: 4,140 full recording-policy runs. The internal test partition was previously evaluated in V1 and the deadline sweep. It is held out from V2–V6 fitting, but it is not a historically untouched project benchmark. The public corpus was inspected for readiness only and was neither downloaded nor evaluated.', '',
        '**Review of development evidence**', '',
        'V1 established the hardware-calibrated causal environment and learned selective WAIT; the deadline sweep selected its 2,000 ms checkpoint using validation. V2 exposed substantial privileged single-request headroom but weak benefit regression. V3 favored REPORT under the original delay-heavy surrogate. V4 improved reward alignment without establishing robust refinement gains. V5 optimized complete-recording expected counts and obtained small high-traffic validation gains. V6 tested richer causal observations; temporal predictions helped at low validation traffic, but no representation passed its joint predictability/performance screen. Those findings motivated this frozen comparison rather than further development.', '',
        '**Freeze and policy identities**', '',
        f'The final protocol was sealed at **{protocol["frozen_at_utc"]}**. New internal-test access began at **{read(OUT/"test_access.json")["started_utc"]}**. Protocol SHA-256: `{sha(OUT/"protocol.json")}`. Checkpoint, scaler, split, inference-model and replay provenance is linked below. Validation preflight verifies exact event/request/action/report-time equivalence for all six selected V5/V6 policies; it does not search thresholds.', '',
        '| Policy | Frozen decision rule / selection |', '|---|---|',
        '| Immediate REPORT | Finalize with currently available Model 2 probabilities. |',
        '| Fixed WAIT | Existing one-batch lookahead; flush the final available batch at observed EOF. |',
        '| Guarded no-PCM | Existing adaptive no-PCM rule with the unchanged 200 ms guard. |',
        '| Uncertainty-based REFINE | First legal minimum absolute hysteresis margin <0.15; otherwise the frozen V1 REPORT/WAIT backbone. This is the established V2/V5 backbone heuristic, not the legacy immediate-REPORT fallback. |',
        '| V1-2000 | Original validation-selected DDQN checkpoint, normal three-action legal masking. Its explicit REFINE-disabled variant is also evaluated. |',
        '| V5 | Original accuracy-only, constrained validation-selected checkpoint and threshold for each seed. No V6 traffic recalibration is used. |',
        '| V6-3 | Original BCE classifier and original 25% validation-traffic threshold for each seed; first legal threshold crossing, then frozen V1 continuation. |', '',
        '| Model | Seed | Selected epoch | Threshold | Checkpoint SHA-256 |', '|---|---:|---:|---:|---|']
    for spec in protocol['policies']:
        if spec['kind'] in ('v5','v6'):
            lines.append(f'| {spec["id"]} | {spec["seed"]} | {spec["epoch"]} | {spec["threshold"]:.17g} | `{spec["checkpoint_sha256"]}` |')
    lines += ['', 'V1 checkpoint SHA-256: `'+next(s['checkpoint_sha256'] for s in protocol['policies'] if s['kind']=='v1')+'`. V5 retains 190 inputs; V6-3 retains 341 inputs, including masked already-observed temporal predictions. Training-only normalization is reused byte-for-byte. Ground truth, unreceived features, branch outcomes and remaining recording length are not inputs.', '',
        'All policies use the unchanged V1 arrival-draining environment, frozen audio models, hysteresis, feature/PCM timing, finite PCM buffer, one-request legality and 9,000-byte cap. Fixed and guarded policies call the existing baseline action function. No older simulator outputs are mixed into the new comparison. The physical Nano remains disconnected.', '',
        '**Population and metrics**', '',
        f'The original source-group split remains 639 training, 137 validation and 138 internal-test recordings. The test partition has **{comparison["groups"]} source-video groups**, **{v1["frames"]:,} finalized frames**, and identical replay coverage for every policy. Audio and annotation hashes and source separation are verified. Source `L3SIlxdLGxI` remains excluded for public-source overlap. Historical use of the real development collection for audio-model and project decisions remains an exposure caveat.', '',
        '- **Boundary F1:** pool TP/FP/FN across recordings and classes. Each onset and offset is independently matched, within 200 ms for onsets and max(200 ms, 20% of reference event duration) for offsets. Ordinary F1 uses audio timestamps. Timely F1 additionally requires host report time ≤ reference boundary time +2,000 ms. Both boundaries need not match for one boundary TP.',
        '- **Supplementary event F1:** pair predicted onset/offset transitions into events and require both collars in an optimal same-class event match. Reference intervals are clipped to the replay coverage; still-active predicted intervals are closed at coverage end offline. These closures never create online offset reports or change the primary boundary metrics. Report event micro F1 and unweighted ten-class macro F1; this coverage-restricted metric is not directly comparable with full-recording public-detector scores. No timely-event claim is made.',
        '- **Latency:** host finalization time minus audio frame end, pooled over all frames. This is frame reporting latency, not event-onset detection latency. Report mean/p95, frames exceeding 2,000 ms, and ordinary boundary TPs lost to the timely matcher separately.',
        '- **Communication:** exact int8 compact payload plus modeled feature headers/stream markers plus exact additional PCM framing. Feature-header timestamps are not saved by the simulator, so total protocol bytes are an estimate. The 9,000-byte per-recording cap applies to optional PCM, not the always-on compact stream.',
        '- **Useful-request precision:** a request is useful when removing it, substituting that recording’s same-controller REFINE-disabled outcome while holding all other recordings fixed, strictly lowers pooled timely F1. This is retrospective evaluation, not an inference input or test-driven selection. A second diagnostic uses V6’s unchanged training-reference count totals.', '',
        '**Internal-test performance**', '',
        '| Policy | Timely F1 | Ordinary F1 | Event micro / macro F1 | Mean / p95 ms | Meets 850/1400? |',
        '|---|---:|---:|---:|---:|---|']
    for name in names:
        s=data[name]['summary']
        lines.append(f'| {name} | {pct(s["timely_boundary"]["micro_f1"])} | {pct(s["boundary"]["micro_f1"])} | {pct(s["event"]["micro_f1"])} / {pct(s["event"]["macro_f1"])} | {s["mean_frame_delay_ms"]:.1f} / {s["p95_frame_delay_ms"]:.1f} | {"yes" if s["latency_feasible"] else "no"} |')
    lines += ['', '| Family | Timely F1 mean ± seed SD | Source-group 95% interval for mean F1 | Mean delay across seeds | Mean PCM bytes / recording |', '|---|---:|---:|---:|---:|']
    for name in ['V5-mean','V6-3-mean']:
        row=data[name];c=row['confidence_intervals'];a=c['timely_f1']
        lines.append(f'| {name} | {pct(a["point"])} ± {100*row["seed_sample_sd"]["timely_f1"]:.3f} pp | [{pct(a["low"])}, {pct(a["high"])}] | {c["mean_delay_ms"]["point"]:.1f} ms | {c["pcm_bytes_per_recording"]["point"]:.1f} |')
    lines += ['', 'Seed SD describes variation across the three fixed trained models. The confidence interval describes resampling of source groups conditional on those models. The family means are not an ensemble, and the same recordings are not counted three times as independent observations.', '',
        f'![Frozen test trade-offs]({rootlink}accuracy_latency_communication.png)', '',
        '**Paired uncertainty and predeclared primary contrast**', '',
        'Intervals use 2,000 paired source-video-group bootstrap draws, seed 2026, with the same draws for every policy. Counts are pooled inside each resample before calculating F1. Frame latency quantiles are recomputed from the full weighted frame distribution. Family comparisons average the three per-seed metrics inside each resample. The primary contrast is V6-3’s equal-weight mean versus the REFINE-disabled backbone. All other contrasts are secondary, unadjusted for multiplicity; intervals should not be read as many independent significance tests.', '',
        '| Policy / family | Δ timely F1 vs backbone, pp [95% CI] | vs immediate REPORT | vs guarded no-PCM | vs uncertainty |', '|---|---:|---:|---:|---:|']
    for name in ['V1-2000']+[f'V5-{s}' for s in SEEDS]+['V5-mean']+[f'V6-3-{s}' for s in SEEDS]+['V6-3-mean']:
        cs=contrasts[name]
        lines.append('| '+name+' | '+' | '.join(ci(cs[k]['timely_f1']) for k in ['Backbone-no-REFINE','REPORT','Guarded-no-PCM','Uncertainty-REFINE'])+' |')
    lines += ['', '| Primary V6-3 mean minus backbone | Difference [paired 95% CI] |', '|---|---:|']
    for m,label,scale in [('timely_f1','Timely F1, pp',100),('boundary_f1','Ordinary F1, pp',100),('event_f1','Supplementary event micro F1, pp',100),('mean_delay_ms','Mean frame delay, ms',1),('p95_delay_ms','p95 frame delay, ms',1),('pcm_bytes_per_recording','Additional PCM bytes / recording',1),('total_wire_bytes_per_recording','Total modeled bytes / recording',1)]:
        lines.append(f'| {label} | {ci(comparison["primary_contrast"][m],scale=scale)} |')
    lines += ['', 'Deterministic replay can give degenerate p95 intervals because many frames share identical calibrated delays. These intervals do not include hardware timing uncertainty, training-data uncertainty or model-selection uncertainty. All ordinary/event F1 and latency/traffic contrasts, including V6-3 mean versus V5 mean, are retained in the machine-readable comparison.', '',
        '**Communication and request quality**', '',
        f'Every policy sends **{v1["compact_payload_bytes"]:,} compact payload bytes** (128 int8 values per frame), **{v1["compact_header_bytes_estimate"]:,} modeled FEAT header bytes**, and **{v1["stream_control_bytes"]:,} PCM STREAM/END marker bytes**, totaling **{v1["compact_stream_wire_bytes_estimate"]:,} baseline protocol bytes**. Each actual request adds 8,192 PCM payload bytes plus the existing READ / PCM DATA / PCM END framing. The table uses bytes, not bits.', '',
        '| Policy | Requests / 138 | Request rate | Additional PCM wire bytes | Total modeled protocol bytes | Useful / requested | Useful precision |', '|---|---:|---:|---:|---:|---:|---:|']
    for name in names:
        row=data[name];s=row['summary'];u=row.get('useful_requests',{});use=f'{u["useful"]}/{u["requests"]}' if u.get('requests') else '—'
        lines.append(f'| {name} | {s["requests"]} | {pct(s["request_fraction"])} | {s["pcm_bytes"]:,} | {s["total_wire_bytes_estimate"]:,} | {use} | {pct(u.get("precision"))} |')
    lines += ['', 'V6-3’s 25% label names its previously calibrated validation operating point. Test requesting rates are allowed to shift; no test traffic matching or threshold adjustment was performed. V5 likewise keeps threshold 0.001 for every seed. Comparisons between V5, V6 and uncertainty therefore represent frozen operating points with different traffic, not newly traffic-matched test policies.', '',
        'Feature header lengths are estimated from the existing first-arrival calibration minus the six-ms transport allowance, 320-ms batch spacing and continuous-capture sample count. No new board timestamp or jitter measurement is available. USB link-layer overhead, startup/debug/model banners and offline fixture WAV upload are excluded. The compact stream is counted for the entire replay even after a request. These accounting additions do not change modeled timing, policies or legality.', '',
        f'![Communication breakdown]({rootlink}communication_breakdown.png)', '',
        '**REFINE-disabled isolation and deadline behavior**', '',
        'Disabling acquisition keeps every checkpoint, threshold and REPORT/WAIT decision rule unchanged. All V5, V6 and uncertainty disabled traces exactly equal the masked V1 backbone. Unmasked V1 also makes no requests on this test partition. Thus the following differences isolate acquisition and its effects on subsequent backbone decisions.', '',
        '| Policy | REFINE on / off timely F1 | On−off difference, pp [95% CI] | Mean delay on / off, ms |', '|---|---:|---:|---:|']
    for name in names:
        row=data[name]
        if 'no_refine' not in row:continue
        on,off=row['summary'],row['no_refine']
        lines.append(f'| {name} | {pct(on["timely_boundary"]["micro_f1"])} / {pct(off["timely_boundary"]["micro_f1"])} | {ci(row["refine_on_minus_off"]["timely_f1"])} | {on["mean_frame_delay_ms"]:.1f} / {off["mean_frame_delay_ms"]:.1f} |')
    lines += ['', f'![Paired refinement contribution]({rootlink}paired_refinement.png)', '',
        '| Policy | REPORT / WAIT / REFINE frames | Nominal late frames | Boundary TPs lost to deadline |', '|---|---:|---:|---:|']
    for name in names:
        s=data[name]['summary'];a=s['actions']
        lines.append(f'| {name} | {a.get("REPORT",0)} / {a.get("LOOKAHEAD",0)} / {a.get("REFINE",0)} | {s["late_frames"]} | {s["boundary_matches_lost_to_deadline"]} |')
    lines += ['', 'All policies have zero nominal frame deadline misses and zero invalid requests. Guarded no-PCM loses one otherwise matched boundary to the reference-based timely deadline, despite zero late frames measured against frame end. Its p95 is 1,404 ms and therefore fails the proposed 1,400-ms aggregate limit; Fixed WAIT fails the 850-ms mean limit. Neither policy is dropped or retuned. Every learned candidate meets both proposed aggregate limits.', '',
        '**Controller overhead**', '',
        'The timed region includes observation/feature construction and action selection, including the gate and backbone when called. It excludes audio-model inference already represented by the frozen hardware timing model and excludes offline scoring. A separate replay charges each policy’s validation-preflight p95 cost on every decision. Those charges were sealed before test; observed test runtimes do not alter them. Costs are laptop-specific and are not USB/OS jitter bounds.', '',
        '| Policy | Test controller mean / p95, ms | Frozen validation p95 charge, ms | Charged mean / p95 delay, ms | Charged timely F1 |', '|---|---:|---:|---:|---:|']
    for name in names:
        row=data[name];s=row['summary'];o=row['overhead']
        lines.append(f'| {name} | {s["controller_mean_ms"]:.4f} / {s["controller_p95_ms"]:.4f} | {row["charged_controller_ms"]:.4f} | {o["mean_frame_delay_ms"]:.1f} / {o["p95_frame_delay_ms"]:.1f} | {pct(o["timely_boundary"]["micro_f1"])} |')
    lines += ['', 'Charging overhead changes no policy’s pooled timely F1 in this run. It does not restore feasibility for the two latency-infeasible fixed baselines. Nominal and charged traces, exact runtimes and invalid-request counts are retained.', '',
        '**Validation-to-test shift and limitations**', '',
        f'![Validation to test shift]({rootlink}validation_to_test.png)', '',
        'V5’s small validation accuracy gain does not carry over to internal test. V6-3’s low-traffic validation gain becomes approximately zero on average; useful-request precision is also lower. The result is reported as evidence against a demonstrated refinement advantage at these frozen settings, not as proof that useful refinement is impossible. Higher supplementary event F1 does not override the declared timely-boundary primary endpoint.', '',
        '- The internal split is small and was used in earlier V1/deadline reports; the real corpus also informed historical detector/feature development. Source-group partitioning protects the current controller split, but does not certify absence of pretrained-model or project-level exposure.',
        '- Repeated validation use selected the families, checkpoints and thresholds before this evaluation. No new test-based selection was made. Three seeds quantify optimization variability conditional on this development process, not full training-data uncertainty.',
        '- Deterministic timing, per-recording resets, ordered EOF, finite observed coverage, one usable PCM request, and frozen audio models limit deployment realism. No physical Nano, packet-loss or sustained-load experiment was performed.',
        '- Event F1 uses an explicitly different offline coverage/closure convention from boundary scoring. It should not be compared directly with the repository’s full-recording public detector event F1.',
        '- Compact-feature headers are modeled, so total traffic is not an exact captured physical-wire count. Additional PCM protocol bytes and compact payload are exact within the replay contract.',
        '- The uncertainty policy uses the same learned REPORT/WAIT backbone as the refinement gates. It is a heuristic acquisition comparator, not an entirely nonlearned end-to-end baseline. Guarded no-PCM and the fixed policies provide the latter comparisons.', '',
        '**Reserved public corpus readiness — no evaluation performed**', '',
        f'Official metadata contains **{public["recordings"]} recordings**, **{public["annotation_rows"]} strong event rows** and **{public["source_groups"]} source-video groups**, pinned to metadata checkout `{public["metadata_commit"]}`. Its SHA-256 is `{public["metadata_sha256"]}`. The [official Zenodo record](https://zenodo.org/records/4560759) lists `DESED_public_eval.tar.gz` (889.7 MB), MD5 `c1bf328257523f7e93244f3c1b160eb4`; the repository downloader records 889,698,336 bytes. The source describes real YouTube clips with Creative Commons licenses. Only the metadata/landing page was inspected in this task.', '',
        'Availability checks found no complete public WAV directory, manifest or archive in the current repo, the two known sibling repositories, or the inspected Audio_Data location. No public waveform was opened. Public-controller evaluation is blocked until the resources and adapter below are prepared.', '',
        '| Provenance check | Finding |', '|---|---|',
        '| Public source overlap with controller train / validation / internal test | None in all three frozen partitions. |',
        '| Public-related source excluded before controller splitting | `L3SIlxdLGxI`; development clip `YL3SIlxdLGxI_340.000_350.000.wav` stays excluded. |',
        '| Published 2019 weak-training overlap | `AaeemnJDijQ` (one public clip). |',
        '| Published 2019 unlabeled-training overlap | `W7GdMZgJy64`, `WP8aI1IXNCQ`, `aBA1eEsIktM` (three public clips). |',
        '| Earlier project use | Official 2019/2023 reference detectors were already compared on this public corpus. It is reserved for frozen controller evaluation, not globally untouched data. |',
        '| Frozen-model training provenance | The available 2019 lists do not fully reconstruct the 2023 checkpoint’s exposure or synthetic-source provenance. No stronger non-overlap claim is justified. |', '',
        'Before public evaluation: obtain and verify the official archive; verify all extracted hashes, audio formats, lengths, annotations and usable coverage; add a separate public data-root/annotation adapter without altering models or controller logic; preserve all 692 clips as the primary population and the predeclared 688-clip no-known-2019-overlap sensitivity population. Source groups, not filenames, must remain the bootstrap unit. The 688-clip view removes known overlaps only and is not proof of unseen pretrained audio.', '',
        'The same checkpoints, thresholds, endpoint definitions and overhead charges are designated for that future public comparison. No public traffic/F1 calibration, seed selection or fallback to an older controller simulator is permitted. This task stops at readiness; it does not authorize or execute public scoring.', '',
        'The existing download command is shown for subsequent resource preparation, but was **not run**:', '',
        '```bash', './.conda/bin/python scripts/fetch_public_eval.py', '```', '',
        '**Checks, artifacts and reproduction**', '',
        f'The final audit passed {audit["recording_policy_runs_recounted"]:,} complete recording-policy recounts, audio/annotation hashes, identical coverage, chronological finalization, exact PCM framing, source separation and protocol-before-test ordering. Event matching was checked against sed_eval on {audit["validation_sed_eval_recording_checks"]:,} validation preflight outcomes. Fifteen explicit resampled-population checks confirm the grouped-bootstrap F1 and latency calculations. Preservation hashes confirm {read(OUT/"preservation_audit.json")["previous_files_verified"]:,} previous files unchanged, including prior inference caches.', '',
        'Two preflight assertions were corrected before the freeze: sed_eval’s overall error-rate FP/FN subtract substitutions, so event-F1 verification must use class-wise counts; in-memory request tuples must be normalized to their saved JSON list representation for exact trace comparison. Neither correction changed scoring, policies, models or thresholds. Both diagnostic logs are retained.', '',
        f'- [Frozen protocol]({rootlink}protocol.json), [protocol checksum]({rootlink}protocol.sha256), [test access and exact population]({rootlink}test_access.json).',
        f'- [Full comparison and paired intervals]({rootlink}comparison.json), [metrics CSV]({rootlink}comparison.csv), [bootstrap draws]({rootlink}bootstrap_draws.npz), [bootstrap statistics]({rootlink}bootstrap_statistics.npz).',
        f'- [Public readiness and overlap audit]({rootlink}public_readiness.json), [correctness audit]({rootlink}acceptance_audit.json), [preservation audit]({rootlink}preservation_audit.json).',
        '- [Implementation and usage](ECE-M202A-Project/final_evaluation/README.md). `output/final_evaluation/test/{policy}/{nominal,nominal_overhead,no_refine}` contains full aggregate and per-recording traces. `request_diagnostics` retains each selected request’s counterfactual count/F1 changes. `cache` contains isolated copies/extensions; original cache files remain unchanged.',
        f'- [Freeze log]({rootlink}freeze.log), [test log]({rootlink}test.log), [analysis log]({rootlink}analysis.log), [audit log]({rootlink}audit.log).', '',
        '```bash', 'cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project',
        'export MPLCONFIGDIR="$PWD/cache/matplotlib"', 'export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1',
        './.conda/bin/python -u -m final_evaluation.run --stage freeze', './.conda/bin/python -u -m final_evaluation.run --stage test',
        './.conda/bin/python -u -m final_evaluation.analyze', './.conda/bin/python -u -m final_evaluation.audit', './.conda/bin/python -u -m final_evaluation.report', '```', '',
        'Completed traces are reused; the sealed protocol rejects changed inputs. Preserve the final output rather than overwriting it for a fresh reproduction. No previous experiment, audio model, DSP, firmware or baseline-controller source was modified. No commit or push was performed.']
    path = ROOT.parent / 'Controller_Final_Evaluation.md'
    path.write_text('\n'.join(lines)+'\n')
    write(OUT / 'final_source_hashes.json', {str(p.relative_to(ROOT)): sha(p) for p in (ROOT/'final_evaluation').glob('*.py')})
    write(OUT / 'complete.json', {'status': 'pass', 'report': str(path), 'protocol_sha256': sha(OUT/'protocol.json'),
                                'primary_candidate': 'V6-3 original 25% validation threshold, all three seeds',
                                'internal_test_recordings': 138, 'public_evaluated': False, 'new_training_or_tuning': False})
    print('Saved', path)


if __name__ == '__main__':
    main()
