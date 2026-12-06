"""Render completed public evaluation, or an explicit resource-blocked report."""
from . import ROOT,OUT
from .run import read,sha,preserve


def pct(value):return '—' if value is None else f'{100*value:.3f}%'
def ci(row):return f'{100*row["point"]:+.3f} [{100*row["low"]:+.3f}, {100*row["high"]:+.3f}]'


def plots(directory,data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(17,6))
    names=[n for n,r in data.items() if 'summary' in r]
    for ax,field,label,scale in zip(axes,['mean_frame_delay_ms','p95_frame_delay_ms','total_wire_bytes_estimate'],
            ['Mean frame delay (ms)','p95 frame delay (ms)','Total protocol traffic (MiB)'],[1,1,2**20]):
        for name in names:
            s=data[name]['summary']
            ax.scatter(s[field]/scale,100*s['timely_boundary']['micro_f1'],label=name,s=40)
        ax.set(xlabel=label,ylabel='Timely boundary F1 (%)');ax.grid(alpha=.2)
    axes[0].axvline(850,color='gray',ls='--');axes[1].axvline(1400,color='gray',ls='--')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=6,fontsize=8)
    fig.tight_layout(rect=(0,.12,1,1));fig.savefig(directory/'tradeoff.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5))
    for i,name in enumerate(names):
        if 'refine_on_minus_off' not in data[name]:continue
        c=data[name]['refine_on_minus_off']['timely_f1']
        ax.plot([100*c['low'],100*c['high']],[i,i],color='tab:blue')
        ax.scatter(100*c['point'],i,color='tab:blue')
    ax.set_yticks(range(len(names)),names);ax.axvline(0,color='gray');ax.invert_yaxis()
    ax.set_xlabel('REFINE-on minus off timely F1 (pp), paired 95% CI')
    fig.tight_layout();fig.savefig(directory/'refinement.png',dpi=170);plt.close(fig)


def main():
    protocol=read(OUT/'protocol.json');ready=read(ROOT/'output/final_evaluation/public_readiness.json')
    complete=(OUT/'acceptance_audit.json').exists()
    if complete:assert read(OUT/'acceptance_audit.json')['status']=='pass'
    lines=['# Controller public evaluation','',
        '**Status: '+('complete.' if complete else 'blocked by the dataset download; no public controller scores have been produced.')+'**','',
        'This experiment preserves the final evaluation freeze. V6-3 at its existing 25% validation-traffic operating point is the primary learned refinement candidate. There is no retraining, threshold calibration, seed selection, reward change or controller development.', '',
        f'Internal protocol SHA-256: `{protocol["internal_protocol_sha256"]}`. The nested frozen protocol and all referenced checkpoint/scaler/model hashes are checked before execution. The primary population is all **692** official recordings; the predeclared sensitivity population contains **688**.','',
        '## Resource status and provenance','',
        'The existing `scripts/fetch_public_eval.py` was executed unchanged. The attempt failed during DNS resolution of `zenodo.org` (`[Errno 8] nodename nor servname provided, or not known`); a separate curl check also failed to resolve the host. The error is retained in `output/public_controller_evaluation/download.log`.','',
        'Official source: [DESED public evaluation archive, Zenodo record 4560759](https://zenodo.org/records/4560759). Expected archive: `DESED_public_eval.tar.gz`, **889,698,336 bytes**, MD5 **`c1bf328257523f7e93244f3c1b160eb4`**. The source describes real Creative Commons YouTube recordings.','',
        f'Locally available official metadata has **692 filenames, 2,765 annotation rows and 677 source-video groups**. Metadata commit: `{ready["metadata_commit"]}`; SHA-256: `{ready["metadata_sha256"]}`. These metadata checks do not establish audio integrity.','',
        'No public source overlaps any frozen controller partition. The source `L3SIlxdLGxI` was removed before controller splitting. The 688-recording sensitivity excludes exactly:','']
    lines += [f'- `{name}`' for name in protocol['excluded_files']]
    lines += ['',
        'These four clips overlap published 2019 weak/unlabeled source lists. The available lists do not establish complete 2023 checkpoint or synthetic-source exposure. Reference audio detectors were previously evaluated on this corpus; it is reserved for frozen controller evaluation, not globally untouched project data. Excluding four known overlaps does not prove unseen pretrained-model exposure.','',
        '## Adapter and integrity checks','',
        'The new `public_controller_evaluation` package changes only audio/annotation/cache locations. It delegates feature extraction, frozen models, controller decisions, full causal rollouts and scoring to the existing final evaluation implementation. All generated caches/results live under `output/public_controller_evaluation`. The adapter smoke test passed **22 exact validation recording-policy comparisons** (two recordings × eleven policies), comparing events, requests, actions, finalization times and PCM bytes with saved final-preflight traces. This is not a public evaluation.','',
        'Before public inference the adapter verifies archive size/MD5; manifest provenance and exact unique 692-file membership; every extracted WAV SHA-256 and byte size; complete finite waveform decoding; sample rates, channel counts and durations; valid event classes/intervals; semantic equality to pinned official annotations; and source separation. An annotation extending ≥50 ms beyond decoded audio causes an explicit stop for diagnosis; shorter duration discrepancies are retained and reported. No clip or annotation is silently discarded.','',
        'The frozen encoder retains its existing channel averaging, 16 kHz resampling, int16 conversion, DSP and incomplete-final-batch convention. Coverage per recording is saved and must agree across every policy. The public source can contain a shorter clip; coverage is determined from actual decoded audio, never a forced ten-second duration.','']
    if not complete:
        lines += ['**Unfinished:** archive/audio/annotation-pair verification, all 692 recording rollouts, the 688 sensitivity, confidence intervals and external-performance plots. No substitute internal or synthetic scores are labeled as public results. The pipeline and its result recount/report generation are prepared, but public-specific execution remains untested until the archive is available.','']
    else:
        audit=read(OUT/'acceptance_audit.json');verified=read(OUT/'dataset_verified.json')
        lines += [f'Archive/audio integrity passed. Archive SHA-256: `{verified["archive_sha256"]}`. The final audit independently recounted **{audit["recording_policy_recounts"]}** recording-policy runs and **{audit["bootstrap_explicit_recounts"]}** explicitly resampled populations.','']
    lines += ['## Fixed evaluation methodology','',
        'All eleven configurations are unchanged: immediate REPORT; one-batch Fixed WAIT; Guarded no-PCM with its 200 ms guard; Uncertainty-REFINE with its <0.15 hysteresis-margin rule on the V1 REPORT/WAIT backbone; V1-2000 with its normal legal actions; V5 accuracy-only seeds 2026/2027/2028; and V6-3 seeds 2026/2027/2028. The deadline remains 2,000 ms and the additional PCM cap is 9,000 protocol bytes per recording.','',
        '| Controller | Seed | Frozen threshold | Checkpoint SHA-256 |','|---|---:|---:|---|']
    for s in protocol['frozen']['policies']:
        if s['kind'] in ('v5','v6'):lines.append(f'| {s["id"]} | {s["seed"]} | {s["threshold"]:.17g} | `{s["checkpoint_sha256"]}` |')
    lines += ['',
        'Each population uses pooled micro timely/ordinary boundary F1. Onsets match within 200 ms; offsets within max(200 ms, 20% reference-event duration). Timely matching additionally requires reporting by the reference boundary plus 2,000 ms. Matching and endpoint treatment are exactly the frozen implementation. Supplemental event F1 requires both collars and uses the frozen offline closure-at-coverage-end convention; no artificial closing boundary is emitted online.','',
        'Frame delay is finalization time minus frame end; mean/p95 pool frames. Deadline misses include late frames and boundary matches lost to deadline. The proposed 850/1,400 ms mean/p95 limits are reported without filtering or retuning. Total communication includes compact int8 payload, modeled feature headers/stream markers and PCM request/data/end framing. USB transaction overhead, operating-system traffic and startup logs are excluded.','',
        'Every policy has a nominal and frozen-validation-p95-overhead replay. Each of the eight REFINE-capable configurations also has a REFINE-disabled replay. Measured controller overhead is reported but never used to change the predeclared charges. Useful-request precision compares each selected request with the same controller disabled, holding other recordings fixed in that population’s pooled counts; a training-reference diagnostic is also retained.','',
        'Paired percentile 95% intervals use 2,000 source-group bootstrap draws with seed 2026 and joint resampling across policies. Seed-family means are equal-weight means of three separate policy metrics, not ensembles or selected seeds. The 688 sensitivity filters the same completed traces and recomputes pooled scores/intervals; it does not change decisions. The reused analyzer calls its population directory `test` and its gain field `pooled_test_f1_gain`; here those refer exclusively to the indicated public population, not the internal test partition.','']
    if complete:
        for population in ('all692','overlap_excluded688'):
            directory=OUT/population;c=read(directory/'comparison.json');data=c['policies'];plots(directory,data)
            link=f'ECE-M202A-Project/output/public_controller_evaluation/{population}'
            lines += [f'## {population}: {c["recordings"]} recordings, {c["groups"]} source groups','',
                f'Primary three-seed mean V6-3 difference versus the REFINE-disabled backbone: **{ci(c["primary_contrast"]["timely_f1"])} percentage points**, paired 95% CI.','',
                '| Policy | Timely / boundary / event micro F1 | Mean / p95 ms | Late frames / lost timely TP | Total / PCM bytes | Requests / useful precision |','|---|---|---:|---:|---:|---|']
            for name,r in data.items():
                if 'summary' not in r:continue
                s=r['summary'];u=r.get('useful_requests',{}).get('precision')
                lines.append(f'| {name} | {pct(s["timely_boundary"]["micro_f1"])} / {pct(s["boundary"]["micro_f1"])} / {pct(s["event"]["micro_f1"])} | {s["mean_frame_delay_ms"]:.1f} / {s["p95_frame_delay_ms"]:.1f} | {s["late_frames"]} / {s["boundary_matches_lost_to_deadline"]} | {s["total_wire_bytes_estimate"]:,} / {s["pcm_bytes"]:,} | {s["requests"]} / {pct(u)} |')
            lines += ['', '| Family | Mean timely F1 | Between-seed sample SD (pp) |','|---|---:|---:|']
            for name in ('V5-mean','V6-3-mean'):
                r=data[name];lines.append(f'| {name} | {pct(r["confidence_intervals"]["timely_f1"]["point"])} | {100*r["seed_sample_sd"]["timely_f1"]:.4f} |')
            lines += ['', '| Policy | REFINE on − off timely F1 (pp), 95% CI | Controller mean / p95 ms | Charged timely F1; mean / p95 delay ms |','|---|---:|---:|---|']
            for name,r in data.items():
                if 'summary' not in r:continue
                s=r['summary'];o=r['overhead'];delta=ci(r['refine_on_minus_off']['timely_f1']) if 'refine_on_minus_off' in r else '—'
                lines.append(f'| {name} | {delta} | {s["controller_mean_ms"]:.4f} / {s["controller_p95_ms"]:.4f} | {pct(o["timely_boundary"]["micro_f1"])}; {o["mean_frame_delay_ms"]:.1f} / {o["p95_frame_delay_ms"]:.1f} |')
            lines += ['',f'![Accuracy, latency and communication]({link}/tradeoff.png)','',f'![Refinement comparison]({link}/refinement.png)','',
                      f'[Complete comparison and all paired metric intervals]({link}/comparison.json), [metrics CSV]({link}/comparison.csv).','']
    preserve()
    audit=read(OUT/'preservation_audit.json')
    lines += ['## Limitations and reproduction','',
        'Public data cannot resolve the prior pretrained-model provenance uncertainty. Replay timing remains hardware-calibrated simulation and does not establish real USB reliability or physical latency. Observation distributions, retrieval fractions and accuracy may shift; frozen thresholds must remain unchanged. No statistically favorable seed or population will replace the predeclared primary result.','',
        f'Preservation audit passed for **{audit["files"]:,}** prior files, including V1–V6 artifacts, final evaluation, frozen models, original firmware and receiver. No commit or push was performed.','',
        'Run in Mac Terminal with working network access, from the repository root. The existing downloader resumes completed range files; the evaluator reuses completed recording traces and isolated inference caches.','',
        '```bash','cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project',
        'export MPLCONFIGDIR="$PWD/cache/matplotlib"',
        'export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1',
        './.conda/bin/python -u scripts/fetch_public_eval.py',
        './.conda/bin/python -u -m public_controller_evaluation.run --stage verify',
        './.conda/bin/python -u -m public_controller_evaluation.run --stage all',
        '```','',
        '`all` runs frozen policies, both population analyses, the independent recount and this report. Individual stages are `seal`, `verify`, `smoke`, `evaluate`, `analyze`, `audit`, `report`. Do not bypass failed integrity checks or substitute a partial population.','',
        'Artifacts: `output/public_controller_evaluation/{protocol.json,adapter_smoke.json,resource_status.json,download.log,preservation_audit.json}`; after successful evaluation also `dataset_verified.json`, `public_access.json`, `coverage.json`, `acceptance_audit.json`, full traces under `public692`, and both population analysis folders.','']
    (ROOT.parent/'Controller_Public_Evaluation.md').write_text('\n'.join(lines))
    print('Wrote Controller_Public_Evaluation.md; complete =',complete)


if __name__=='__main__':main()
