"""Static tables and plots from sealed results; no fitting or evaluation selection."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .core import *
from .protocol import frozen


def interval(value, scale=1., digits=3):
    return f"{value['point']*scale:.{digits}f} [{value['low']*scale:.{digits}f}, {value['high']*scale:.{digits}f}]"


def figures(comparison, folder):
    policies=comparison['policies']
    fig,axes=plt.subplots(2,2,figsize=(14,10),layout='constrained')
    panels=[('mean_frame_delay_ms','Mean frame reporting delay (ms)',850,1),
            ('p95_frame_delay_ms','p95 frame reporting delay (ms)',1400,1),
            ('pcm_bytes','Additional PCM per recording (kB)',None,1000*comparison['recordings']),
            ('total_wire_bytes_estimate','Total modeled protocol per recording (kB)',None,1000*comparison['recordings'])]
    colors=plt.get_cmap('tab20')
    for ax,(field,label,limit,divisor) in zip(axes.ravel(),panels):
        for j,(name,row) in enumerate((x for x in policies.items() if 'summary' in x[1])):
            s=row['summary'];y=100*s['timely_boundary']['micro_f1'];x=s[field]/divisor
            color=colors(j);ax.scatter(x,y,color=color,label=name,marker='*' if name.startswith('V1.3') else 'o',s=95 if name.startswith('V1.3') else 35)
            if name.startswith('V1.3'):
                off=row['no_refine'];ox=off[field]/divisor;oy=100*off['timely_boundary']['micro_f1']
                ax.scatter(ox,oy,color=color,marker='x');ax.plot([ox,x],[oy,y],color=color,alpha=.5)
        if limit is not None:ax.axvline(limit,color='gray',linestyle=':',label='proposed latency reference')
        ax.set_xlabel(label);ax.set_ylabel('Timely boundary F1 (%)');ax.grid(alpha=.2)
    axes[1,1].legend(fontsize=7,loc='upper left',bbox_to_anchor=(1.02,1))
    fig.suptitle(f"{comparison['population']}: frozen operating points; × marks V1.3 REFINE-disabled")
    fig.savefig(folder/'tradeoffs.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    ids=[f'V1.3-R1-{s}' for s in SEEDS]
    for i,name in enumerate(ids):
        d=policies[name]['refine_on_minus_off']['timely_f1']
        ax.errorbar(d['point']*100,i,xerr=np.array([[d['point']-d['low']],[d['high']-d['point']]])*100,fmt='o',capsize=4)
    ax.axvline(0,color='gray',linestyle=':');ax.set_yticks(range(3),ids)
    ax.set_xlabel('REFINE enabled minus disabled timely F1 (percentage points; paired 95% CI)')
    ax.set_title(comparison['population']+': refinement effect at the frozen operating points')
    fig.savefig(folder/'refine_effects.png',dpi=170);plt.close(fig)


def report(population):
    protocol=frozen();root=OUT/population
    assert read(root/'acceptance_audit.json')['status']=='pass'
    title='internal-test' if population=='internal' else 'public'
    lines=[f'# Frozen V1.3 final {title} evaluation', '',
           'Primary controller: **V1.3 Round 1, seed 2026, full-training epoch 1**. All three frozen fine-tuning seeds are reported. No retraining, threshold change, checkpoint reselection or controller redesign occurred.', '',
           f"Protocol SHA-256: `{sha(OUT/'protocol.json')}`. Sealed at `{protocol['frozen_at_utc']}` after development-only correctness checks and before protected-population access at `{read(root/'access.json')['started_utc']}`.", '',
           'This is hardware-calibrated desktop evaluation. It is separate from the completed physical prerecorded Nano demonstration; none of the figures below are direct board measurements. Live microphone acquisition and indefinite continuous operation remain future work.', '',
           '## Method and frozen identities', '',
           'The single V1.3 network is 61→128→128→3 with the original scaling, ReLU layers, legal masked argmax and REPORT/WAIT/REFINE tie order. All three checkpoints strictly load the frozen `online` network. The selected epoch-1 checkpoints, V1/V5/V6 weights/scalers, baseline thresholds and exact source identities are in the sealed protocol.', '',
           'The unchanged calibrated replay uses a 2,000 ms reporting deadline, 9,000-byte optional PCM cap, one 4,096-sample request, alpha=1 replacement, ordered immutable reporting, first arrival 1,146 ms, batch period 320 ms, next-batch contention 61.704 ms, refinement 105.421 ms, and first/later head costs 14/2 ms. Fixed WAIT remains the original next-batch policy. Guarded no-PCM retains its 200 ms guard; uncertainty retains 0.15. V5 thresholds remain 0.001; V6-3 retains the original seed-specific 25%-validation-traffic thresholds.', '',
           'Primary accuracy is pooled timely boundary F1; ordinary boundary F1 uses the same one-to-one class/boundary matching without timeliness. Onset collar is 200 ms; offset collar is max(200 ms, 20% of reference duration). Supplementary event micro/macro F1 requires both collars, clips references to observed coverage and closes active predictions offline only. This closure creates no online boundary. Delay is frame finalization minus frame end; late frames and boundary matches lost to the deadline are distinct.', '',
           'Confidence intervals use 2,000 paired source-video-group bootstrap draws, seed 2026, with identical draws across policies. Counts are pooled before F1 and weighted frame distributions before latency quantiles. All three fine-tuning seeds share the original V1 initialization; their SD is fine-tuning variability, not independent original DDQN training. Family results average per-seed metrics, not predictions.', '',
           'The proposed 850 ms mean / 1,400 ms p95 limits are reported alongside unconstrained performance. They are not new action thresholds. Test request rates are allowed to differ from validation; no traffic recalibration or favorable-seed selection is performed.', '']
    if population=='internal':
        lines += ['The existing internal partition has 138 recordings/source groups. It was previously used in V1, the deadline sweep and the historical final evaluation; it is not a historically untouched confirmatory benchmark. Historical comparator traces were copied with SHA-256 provenance after frozen-protocol and development equivalence checks. They were independently rescored, not silently substituted with different mechanics.', '',
                  'New execution comprises 1,242 V1.3 recording-policy rollouts (three seeds × enabled, disabled and fixed-overhead sensitivity × 138). The 4,140 historical comparator rollouts remain unchanged and are reused explicitly. All 5,382 complete recording-policy results are recounted in the acceptance audit.', '']
    else:
        lines += ['The primary population includes all 692 official recordings; the 688-recording sensitivity filters the same completed traces using only the four predeclared known-source-overlap exclusions. No decisions, thresholds or checkpoints change between populations. Archive size/MD5, extracted SHA-256 values, complete audio decoding, annotation equality, coverage and controller-source separation are verified in `dataset_verified.json`.', '',
                  'Public-source provenance remains limited: reference audio models were previously evaluated on this corpus, and published 2019 overlap lists cannot prove that pretrained 2023/synthetic sources were unseen. The 688 view removes known overlaps, not all possible prior exposure.', '']
    for folder in sorted((root/'analysis').iterdir()):
        c=read(folder/'comparison.json');figures(c,folder);pol=c['policies']
        lines += [f"## {c['population']}: {c['recordings']} recordings, {c['groups']} source groups", '',
                  '| Policy | Timely F1 % | Ordinary F1 % | Event micro / macro % | Mean / p95 / max ms | Meets 850/1400 |',
                  '|---|---:|---:|---:|---:|---|']
        for name,row in pol.items():
            if 'summary' not in row:continue
            s=row['summary']
            lines.append(f"| {name} | {s['timely_boundary']['micro_f1']*100:.3f} | {s['boundary']['micro_f1']*100:.3f} | {s['event']['micro_f1']*100:.3f} / {s['event']['macro_f1']*100:.3f} | {s['mean_frame_delay_ms']:.2f} / {s['p95_frame_delay_ms']:.2f} / {row['maximum_delay_ms']:.2f} | {'yes' if s['latency_feasible'] else 'no'} |")
        lines += ['', '### Predeclared primary contrasts', '', '| Contrast | Timely F1 difference, percentage points [paired 95% CI] | Mean delay difference ms [CI] | Additional PCM bytes/recording difference [CI] |', '|---|---:|---:|---:|']
        for name,d in c['primary_contrasts'].items():
            lines.append(f"| {name} | {interval(d['timely_f1'],100)} | {interval(d['mean_delay_ms'],digits=2)} | {interval(d['pcm_bytes_per_recording'],digits=1)} |")
        lines += ['', 'These intervals describe the frozen comparisons. They do not establish universal superiority or remove historical data-exposure and model-selection limitations. Other contrasts are secondary descriptive comparisons, unadjusted for multiplicity.', '',
                  '### Communication, actions and deadlines', '',
                  '| Policy | Requests / recordings (%) | Useful / requested | PCM bytes | Total modeled bytes | REPORT / WAIT / REFINE | Late frames / deadline-lost TP |', '|---|---:|---:|---:|---:|---:|---:|']
        for name,row in pol.items():
            if 'summary' not in row:continue
            s=row['summary'];u=row.get('useful_requests',{});precision=f"{u['useful']}/{u['requests']} ({100*u['precision']:.1f}%)" if u.get('requests') else 'undefined (no requests)'
            a=' / '.join(str(s['actions'].get(k,0)) for k in ['REPORT','LOOKAHEAD','REFINE'])
            lines.append(f"| {name} | {s['requests']} / {c['recordings']} ({100*s['request_fraction']:.1f}%) | {precision} | {s['pcm_bytes']:,} | {s['total_wire_bytes_estimate']:,} | {a} | {s['late_frames']} / {s['boundary_matches_lost_to_deadline']} |")
        base=pol['REPORT']['summary']
        lines += ['', f"Every policy includes {base['compact_payload_bytes']:,} compact payload bytes and {base['compact_stream_wire_bytes_estimate']:,} modeled compact-stream bytes including headers/markers. PCM bytes include the existing bidirectional protocol framing. USB link-layer traffic, startup banners and offline fixture upload are excluded. Feature-header lengths remain estimates; they are not captured hardware traffic.", '',
                  'Useful-request precision is a retrospective complete-policy counterfactual: replace the requested recording with its same-controller REFINE-disabled outcome, hold all other recording counts fixed, and check whether pooled timely F1 decreases. Training-reference usefulness is also retained in diagnostic JSON. Neither definition is exposed to inference or used for selection.', '',
                  '### REFINE on/off and seed variability', '',
                  '| Policy | Disabled timely F1 % | Disabled mean / p95 ms | On−off timely F1 pp [CI] | On−off mean ms [CI] |', '|---|---:|---:|---:|---:|']
        for name,row in pol.items():
            if 'no_refine' not in row:continue
            off=row['no_refine'];delta=row['refine_on_minus_off']
            lines.append(f"| {name} | {100*off['timely_boundary']['micro_f1']:.3f} | {off['mean_frame_delay_ms']:.2f} / {off['p95_frame_delay_ms']:.2f} | {interval(delta['timely_f1'],100)} | {interval(delta['mean_delay_ms'],digits=2)} |")
        lines += ['', '| Family | Timely F1 mean ± seed SD % | Source-group CI for family F1 % | Mean delay ± seed SD ms | Mean PCM ± seed SD bytes/recording |', '|---|---:|---:|---:|---:|']
        for family in ['V1.3-R1-mean','V5-mean','V6-3-mean']:
            row=pol[family];ci=row['confidence_intervals'];sd=row['seed_sample_sd']
            lines.append(f"| {family} | {100*ci['timely_f1']['point']:.3f} ± {100*sd['timely_f1']:.3f} | {interval(ci['timely_f1'],100)} | {ci['mean_delay_ms']['point']:.2f} ± {sd['mean_delay_ms']:.2f} | {ci['pcm_bytes_per_recording']['point']:.1f} ± {sd['pcm_bytes_per_recording']:.1f} |")
        lines += ['', '### Controller overhead sensitivity', '', '| Policy | Measured mean / p95 CPU ms | Frozen validation-p95 charge ms | Charged timely F1 % | Charged mean / p95 ms |', '|---|---:|---:|---:|---:|']
        for name,row in pol.items():
            if 'summary' not in row:continue
            s=row['summary'];h=row['overhead']
            lines.append(f"| {name} | {s['controller_mean_ms']:.4f} / {s['controller_p95_ms']:.4f} | {row['charged_controller_ms']:.6f} | {100*h['timely_boundary']['micro_f1']:.3f} | {h['mean_frame_delay_ms']:.2f} / {h['p95_frame_delay_ms']:.2f} |")
        lines += ['', 'Measured policy CPU excludes diagnostic trace copying/score verification; charged sensitivity uses the predeclared validation values, not new test timings. Old comparator CPU measurements come from their preserved runs and may reflect different host load. Physical receiver overhead is reported separately.', '',
                  f"![Accuracy latency communication trade-offs](ECE-M202A-Project/{folder.relative_to(ROOT)}/tradeoffs.png)", '',
                  f"![Refinement effects](ECE-M202A-Project/{folder.relative_to(ROOT)}/refine_effects.png)", '']
    check=read(root/'acceptance_audit.json')
    lines += ['## Verification, limitations and reproduction', '',
              f"Independent acceptance audit passed {check['recording_policy_recounts']:,} complete recording-policy recounts, {check['decisions_rechecked']:,} saved decision checks and {check['bootstrap_explicit_recounts']} explicit resampled-population checks. It verifies score counts, event matching, chronology, equal coverage, exact optional-PCM charges, frozen identities, source separation and seal-before-access ordering.", '',
              'The calibrated simulator is finite-recording replay; actual packet jitter, OS scheduling, physical retrieval failures and USB contention variability are not new stochastic models in this evaluation. It preserves the historical EOF, PCM-availability and overhead execution behavior. Full-prefix BiGRU costs are modeled using the frozen calibration, not indefinite-operation scaling. No result repairs these limitations by changing a frozen policy.', '',
              'Accuracy selection occurred during earlier training/validation development. Internal data were previously evaluated, and pretrained-model/source exposure remains incompletely known. The new action-selected physical fixture is a validation demonstration, not a quantitative test sample or evidence of general accuracy improvement. Three seeds quantify conditional fine-tuning variability only. Keep the original reports and confidence intervals intact.', '',
              'Reproduction from `ECE-M202A-Project` uses the existing `.conda` environment. Commands verify the sealed identities and resume new-output recording files; they do not overwrite old experiment directories or select a new checkpoint:', '', '```bash',
              'OMP_NUM_THREADS=1 .conda/bin/python -u -m frozen_v13_evaluation.run --stage seal',
              f'OMP_NUM_THREADS=1 .conda/bin/python -u -m frozen_v13_evaluation.run --stage {"internal" if population=="internal" else "public"}',
              f'OPENBLAS_NUM_THREADS=1 .conda/bin/python -u -m frozen_v13_evaluation.run --stage analyze --population {population}',
              f'OMP_NUM_THREADS=1 .conda/bin/python -u -m frozen_v13_evaluation.run --stage audit --population {population}',
              f'MPLCONFIGDIR="$PWD/output/final_frozen_v13_evaluation/matplotlib" .conda/bin/python -m frozen_v13_evaluation.run --stage report --population {population}',
              '.conda/bin/python -m frozen_v13_evaluation.run --stage preserve', '```', '',
              f"Artifacts are under `output/final_frozen_v13_evaluation/{population}/`: complete replay results and gzipped causal decision traces, copied legacy provenance (internal only), dataset/access verification, comparison CSV/JSON, exact bootstrap draws/statistics, request counterfactuals, plots and `acceptance_audit.json`. The shared protocol, checkpoint hashes and development correctness evidence are in the parent output directory.", '',
              'No models, DSP, firmware, receiver behavior, thresholds or historical results were modified. No commit or push was performed.']
    path=ROOT.parent/('Controller_V1_3_Final_Internal_Evaluation.md' if population=='internal' else 'Controller_V1_3_Public_Evaluation.md')
    path.write_text('\n'.join(lines)+'\n')
    print('Wrote',path,flush=True)
