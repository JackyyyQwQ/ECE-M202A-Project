"""Summarize the completed fixed-design deadline sweep without selecting new models."""
from pathlib import Path
import csv
import json
import os
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'output/controller_deadline_sweep'
V1=ROOT/'output/controller_v1'
D=(1000,1200,1500,2000)
NEW=(1500,2000)
def read(path):return json.loads(Path(path).read_text())
def link(path,label):return f'[{label}](ECE-M202A-Project/{Path(path).relative_to(ROOT)})'
def pct(x):return f'{100*x:.2f}%'
def ci(x):return f'{100*x["point"]:+.2f} [{100*x["low"]:+.2f}, {100*x["high"]:+.2f}]'
def actions(row,policy):
    n=row['frames'];wait=row['actions'].get('LOOKAHEAD',0);refine=row['actions'].get('REFINE',0)
    report=row['actions'].get('REPORT',0) if policy.startswith('learned') else n-wait-refine
    assert report+wait+refine==n
    return [report/n,wait/n,refine/n]


def main():
    test={int(k):v for k,v in read(OUT/'all_deadlines_test_comparison.json').items()}
    validation={d:read(OUT/str(d)/'validation_comparison.json') for d in D}
    head={d:read(OUT/str(d)/'headroom_expanded.json') for d in D}
    gates={d:read(OUT/str(d)/'headroom_gate.json') for d in D}
    sample=read(OUT/'headroom_subset.json');freeze=read(OUT/'pre_test_freeze.json')
    fixed=read(OUT/'validation_fixed_trajectory_rescoring.json')
    new_trained=[d for d in NEW if freeze['deadlines'][str(d)]['trained']]
    training={d:read(OUT/str(d)/'training/complete.json') for d in new_trained}
    buffers={d:read(OUT/str(d)/'experiences/summary.json') for d in new_trained}
    policies=['report','lookahead-one-batch','uncertainty-refine','adaptive-no-pcm','adaptive','guarded-no-pcm','learned','learned-overhead']
    with (OUT/'all_metrics_and_action_frequencies.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['partition','deadline_ms','policy','timely_F1','ordinary_F1','mean_delay_ms','p95_delay_ms','pcm_bytes','wire_bytes','report_fraction','wait_fraction','refine_fraction','late_frame_rate','boundary_matches_lost_to_deadline'])
        for partition,values in [('validation',validation),('internal_test',test)]:
            for d,rows in values.items():
                for p,r in rows.items():w.writerow([partition,d,p,r['timely_boundary']['micro_f1'],r['boundary']['micro_f1'],r['mean_frame_delay_ms'],r['p95_frame_delay_ms'],r['pcm_bytes'],r['pcm_wire_bytes'],*actions(r,p),r['late_frame_rate'],r['boundary_matches_lost_to_deadline']])
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,values,title in zip(axes,(validation,test),('Validation (137 recordings)','Internal test (138 recordings)')):
        for p,label in [('report','REPORT'),('lookahead-one-batch','Fixed WAIT'),('guarded-no-pcm','Guarded no-PCM'),('learned','Learned')]:
            x=[d for d in D if p in values[d]]
            ax.plot(x,[100*values[d][p]['timely_boundary']['micro_f1'] for d in x],marker='o',label=label)
        ax.set(title=title,xlabel='Deadline (ms)',ylabel='Timely boundary micro-F1 (%)',xticks=D)
        ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.savefig(OUT/'deadline_f1.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    x=[d for d in D if 'learned' in test[d]]
    axes[0].plot(x,[test[d]['learned']['mean_frame_delay_ms'] for d in x],marker='o',label='Learned mean')
    axes[0].plot(x,[test[d]['learned']['p95_frame_delay_ms'] for d in x],marker='s',label='Learned p95')
    axes[0].axhline(test[1000]['report']['mean_frame_delay_ms'],color='grey',linestyle='--',label='REPORT mean')
    axes[0].set(xlabel='Deadline (ms)',ylabel='Frame report delay (ms)',xticks=D);axes[0].legend()
    axes[1].plot(x,[test[d]['learned']['pcm_bytes']/138 for d in x],marker='o')
    axes[1].set(xlabel='Deadline (ms)',ylabel='Learned PCM bytes per recording',xticks=D)
    for ax in axes:ax.grid(alpha=.25)
    fig.savefig(OUT/'deadline_costs.png',dpi=180);plt.close(fig)

    lines=['# Controller deadline sensitivity sweep','',
        'December 4, 2026 · `feasibility-checkpoint` · deadlines 1,000, 1,200, 1,500 and 2,000 ms','',
        '**Completed:** baseline evaluation, an expanded training-only headroom diagnostic, deadline-specific reward calibration, gated separate controller training, validation checkpoint selection, and a single final internal-test evaluation for each new deadline. Prior V1 results/checkpoints remain intact.','',
        '**What the experiment shows**','',
        'Extending the deadline substantially reduces the penalty for waiting, but that is distinct from learning a better policy. On validation, fixed one-batch WAIT rises from '+pct(validation[1000]['lookahead-one-batch']['timely_boundary']['micro_f1'])+' at 1,000 ms and '+pct(validation[1200]['lookahead-one-batch']['timely_boundary']['micro_f1'])+' at 1,200 ms to '+pct(validation[1500]['lookahead-one-batch']['timely_boundary']['micro_f1'])+' at 1,500 ms, with '+pct(validation[2000]['lookahead-one-batch']['timely_boundary']['micro_f1'])+' at 2,000 ms. REPORT changes much less.','']
    for d in new_trained:
        r=test[d]['learned'];b=test[d]['report'];interval=r['paired_vs_report']['timely_boundary']
        verdict=('a positive paired interval' if interval['low']>0 else 'a negative paired interval' if interval['high']<0 else 'an interval spanning zero')
        lines.append(f'- **{d} ms learned controller:** test timely F1 {pct(r["timely_boundary"]["micro_f1"])} versus REPORT {pct(b["timely_boundary"]["micro_f1"])}; difference {ci(interval)} percentage points, {verdict}. Mean/p95 delay is {r["mean_frame_delay_ms"]:.1f}/{r["p95_frame_delay_ms"]:.1f} ms; PCM traffic is {r["pcm_bytes"]:,} bytes across 138 clips.')
    for d in NEW:
        if d not in new_trained:lines.append(f'- **{d} ms:** no new controller trained because the preregistered training-only headroom gate was not met.')
    ranking=read(OUT/'validation_deadline_ranking.json')
    lines += ['',f'The highest validation timely F1 among the frozen learned configurations was at **{ranking[0]["deadline"]} ms**. This ranking was fixed before the new test runs. Comparing native-deadline F1 changes the latency requirement as well as the policy; higher F1 at a longer deadline is not automatically a better accuracy/latency trade-off.','',
        '**Answer to the deadline question:** the original deadlines constrain useful waiting, and the 2,000 ms experiment produces a promising learned-policy improvement over immediate REPORT on this internal split. The 1,500 ms difference remains inconclusive. This does not establish that 2,000 ms is an optimal deadline or that deadline restriction explains all V1 limitations.','',
        'The 2,000 ms controller reports sooner than the 1,500 ms controller on average (790.4 versus 847.5 ms), despite having a looser limit. It waits on 10.48% rather than 15.68% of frames. Both use zero REFINE actions and zero PCM bytes on internal test, so the observed improvement comes from selective waiting, not audio retrieval. Relative to immediate REPORT, the 2,000 ms controller adds about 90.0 ms to mean delay and 192.0 ms to p95 delay. Its ordinary F1 also improves from 38.40% to 39.84%; this gain is not merely the removal of deadline penalties from identical predictions.','',
        '**Controlled protocol**','',
        '- Unchanged: 61-dimensional observation/scaling, three actions/masks, 61→128→128→3 DDQN network, optimizer/LR/batch/loss/gamma/tau/early stopping, reward formulation/weights, hardware timing, PCM rules, and 9,000-byte per-recording budget. The exact existing V1 code was imported; no V1 source files were edited.',
        '- Reused the frozen audio models, DSP and caches, plus the exact 639/137/138 train/validation/internal-test split. No new split, synthetic training, public evaluation download or audio-model retraining occurred.',
        '- Only the evaluated deadline and its derived observations/action eligibility, training rho, generated trajectories and learned weights changed. The same thirteen behavior policies and original seed scheme were retained; its exploration seed includes the deadline, so individual stochastic trajectories are not identical across settings.',
        '- Baselines at the new deadlines were evaluated on all 137 validation recordings before new training. Checkpoints were selected by full-validation timely F1, with lower delay/bytes as tie-breakers. Both new experiments were frozen together before opening their test evaluations. Old test results were reused, not rerun for tuning.',
        '- The training gate was specified before looking at headroom outcomes: pooled oracle gain >=1 percentage point over REPORT and a paired source-group 95% lower bound >0. No test outcome controlled training, early stopping or settings.',
        '- New deadline checks covered finite 61-vectors, action legality, deeper queues, branch restoration, budget validity and reward telescoping. The prior baseline-equivalence and DDQN correctness checks were retained.','',
        'Reward remains the change in U = 2TP − rho(2TP+FP+FN), minus 0.02 × additional frame delay/320 ms and 0.05 × newly charged PCM bytes/9,000. Latency statistics throughout this report are pooled **frame reporting delays**, consistent with V1; they are not mean event-onset detection delays.','',
        'Protocol: '+link(OUT/'protocol.json','frozen sweep configuration')+'; '+link(OUT/'pre_test_freeze.json','joint pre-test freeze')+'; '+link(OUT/'preservation_audit.json','previous-result preservation audit')+'; '+link(OUT/'final_artifact_audit.json','serialized-transition and partition audit')+'.','',
        '**Expanded headroom diagnostic: 96 training source groups**','',
        'The subset is twelve times the original eight-clip diagnostic. It was sampled with seed 2026 using proportional event-count strata (0–1, 2–3, 4–6, 7+ annotated events), before evaluating model outcomes. The same records were used at all four deadlines. It contains all ten classes and '+str(sample['sample']['events'])+' events; mean duration is '+f'{sample["sample"]["mean_duration_s"]:.3f}'+' s versus '+f'{sample["population"]["mean_duration_s"]:.3f}'+' s in the full training set. Class frequencies still have sampling variation; this is not an exactly class-balanced sample.','',
        '| Event-count stratum | Full training groups | Sample groups |','|---|---:|---:|']
    for k,label in enumerate(('0–1','2–3','4–6','7+')):
        row=sample['strata'][str(k)];lines.append(f'| {label} | {row["population_groups"]} | {row["sample_groups"]} |')
    lines += ['', 'The search itself is unchanged: one legal WAIT or REFINE at every tenth REPORT-path frame, then REPORT, with the option to skip the action. Modeled retrieval delay, contention, byte cap, buffer availability and deadlines are charged. Labels choose the best candidate per recording. This is privileged, restricted headroom—not a deployable policy, an exhaustive optimum, or proof a learned model can realize the gain. It does not search sequences of multiple optional actions.','',
        '| Deadline | Training rho (639 clips) | Subset REPORT timely F1 | Oracle timely F1 | Oracle − REPORT, paired 95% interval (pp) | New training gate |','|---|---:|---:|---:|---:|---|']
    for d in D:
        rho=read(OUT/str(d)/'rho.json')['rho'];h=head[d]
        lines.append(f'| {d} ms | {rho:.6f} | {pct(h["baseline"]["timely_boundary"]["micro_f1"])} | {pct(h["oracle"]["timely_boundary"]["micro_f1"])} | {ci(gates[d]["paired_ci"]["timely_boundary"])} | {"passed" if gates[d]["train_controller"] else "existing V1" if d<1500 else "not passed"} |')
    lines += ['', 'Rho was recomputed using the original scorer on saved training-only immediate-REPORT trajectories. REPORT decisions are independent of the deadline, so this exactly recalibrates the reward without repeating frozen inference. It is not borrowed from validation or test. The oracle gain is already substantial at 1,200 ms and does not increase materially in this restricted search at 1,500 or 2,000 ms; the old deadline was therefore not the sole obstacle indicated by the training diagnostic.','',
        '**Validation: policy and deadline comparisons**','',
        '| Policy | 1,000 ms timely F1 | 1,200 ms | 1,500 ms | 2,000 ms |','|---|---:|---:|---:|---:|']
    for p in policies[:-1]:
        lines.append('| '+p+' | '+' | '.join(pct(validation[d][p]['timely_boundary']['micro_f1']) if p in validation[d] else 'not trained' for d in D)+' |')
    lines += ['', 'Old learned rows use their saved best-validation rollouts; new learned rows use the separately trained, validation-selected checkpoints. All six baseline policies were evaluated under each native deadline. The complete validation metrics and paired comparisons are saved, including ordinary F1, mean/p95 delay, bytes and action counts.','',
        'Guarded no-PCM still has higher validation timely F1 than learned at both new deadlines: 37.39% versus 37.32% at 1,500 ms, and 38.56% versus 37.85% at 2,000 ms. Thus 2,000 ms is the best validation setting among the learned controllers, while guarded no-PCM remains the validation-preferred policy across all policies. The favorable learned internal-test result is not used to override that selection.','',
        '**Pure deadline relaxation, holding decisions fixed (validation only)**','',
        '| Frozen trajectory | Scored at 1,000 ms | At 1,200 ms | At 1,500 ms | At 2,000 ms | Ordinary F1 |','|---|---:|---:|---:|---:|---:|']
    for name,rows in fixed.items():
        lines.append('| '+name+' | '+' | '.join(pct(rows[str(d)]['timely_boundary']['micro_f1']) for d in D)+' | '+pct(rows['2000']['boundary']['micro_f1'])+' |')
    lines += ['', 'These are rescored recorded reports, not policies rerun with a different observation/slack. Predictions, actions, report times and traffic stay fixed. The table separates removal of deadline penalties from improvements due to different context/refinement decisions or retraining.','',
        '**New training runs**','',
        '| Deadline | Transitions | Epochs / selected epoch | Best validation F1 | First → last TD loss | Maximum absolute Q |','|---|---:|---:|---:|---:|---:|']
    for d in new_trained:
        r=training[d];s=freeze['deadlines'][str(d)];best=r['history'][s['selected_epoch']-1]
        lines.append(f'| {d} ms | {buffers[d]["transitions"]:,} | {r["epochs"]} / {s["selected_epoch"]} | {pct(best["validation"]["timely_boundary"]["micro_f1"])} | {r["history"][0]["loss"]:.5f} → {r["history"][-1]["loss"]:.5f} | {max(h["max_abs_q"] for h in r["history"]):.3f} |')
    lines += ['', 'Each new deadline first passed a two-epoch smoke experiment on 12 training/four validation recordings. Full runs then used all 639 training recordings and all 137 validation recordings after each epoch, maximum 30 epochs and five stale primary-metric evaluations. Q-values/losses were checked for finiteness. No architecture, reward-weight, seed or hyperparameter search was performed after test results.','',
        '| Deadline | REPORT / WAIT / REFINE transitions | Exact successor support: REPORT / WAIT / REFINE |','|---|---:|---:|']
    for d in new_trained:
        b=buffers[d];c=b['coverage']
        lines.append(f'| {d} ms | '+ ' / '.join(f'{b["actions"].get(str(a),0):,}' for a in range(3))+' | '+' / '.join(pct(c[f'successor_action{a}_supported']/c[f'successor_action{a}_total']) for a in range(3))+' |')
    lines += ['', '**Final internal test: learned-controller trade-off**','',
        '| Deadline | Learned timely / ordinary F1 | REPORT timely F1 | Learned − REPORT, 95% interval (pp) | Mean / p95 delay (ms) | Total PCM bytes | REPORT / WAIT / REFINE (%) |','|---|---:|---:|---:|---:|---:|---:|']
    for d in D:
        if 'learned' not in test[d]:continue
        r=test[d]['learned'];frequencies=' / '.join(f'{100*x:.2f}' for x in actions(r,'learned'))
        lines.append(f'| {d} ms | {pct(r["timely_boundary"]["micro_f1"])} / {pct(r["boundary"]["micro_f1"])} | {pct(test[d]["report"]["timely_boundary"]["micro_f1"])} | {ci(r["paired_vs_report"]["timely_boundary"])} | {r["mean_frame_delay_ms"]:.1f} / {r["p95_frame_delay_ms"]:.1f} | {r["pcm_bytes"]:,} | {frequencies} |')
    lines += ['', 'All test rows cover the same 138 recordings and preserve the same scoring coverage. Confidence intervals use 2,000 paired source-group bootstrap resamples, seed 2026. Native-deadline comparisons include both the relaxed criterion and a changed policy; ordinary F1 helps reveal whether the detector decisions themselves improved. This is a previously used internal test partition, not a new external test.','',
        '![Deadline F1 comparisons](ECE-M202A-Project/output/controller_deadline_sweep/deadline_f1.png)','',
        '![Learned controller latency and communication](ECE-M202A-Project/output/controller_deadline_sweep/deadline_costs.png)','']
    for d in NEW:
        lines += [f'**All policies at {d} ms, internal test**','',
            '| Policy | Timely / ordinary F1 | Mean / p95 delay (ms) | PCM bytes | REPORT / WAIT / REFINE (%) |','|---|---:|---:|---:|---:|']
        for p in policies:
            if p not in test[d]:continue
            r=test[d][p];freq=' / '.join(f'{100*x:.2f}' for x in actions(r,p))
            lines.append(f'| {p} | {pct(r["timely_boundary"]["micro_f1"])} / {pct(r["boundary"]["micro_f1"])} | {r["mean_frame_delay_ms"]:.1f} / {r["p95_frame_delay_ms"]:.1f} | {r["pcm_bytes"]:,} | {freq} |')
        lines += ['']
        if d in new_trained:
            best_baseline=freeze['deadlines'][str(d)]['best_validation_baseline']
            r=test[d]['learned']
            lines += [f'The baseline selected by validation was `{best_baseline}`. On internal test, learned minus this baseline is {ci(r["paired_vs_validation_selected_baseline"]["timely_boundary"])} percentage points; learned minus guarded no-PCM is {ci(r["paired_vs_guarded"]["timely_boundary"])} percentage points. These comparisons did not trigger retraining or checkpoint changes.','']
    lines += ['Frequencies are mutually exclusive frame-finalizing choices. Legacy counters count WAIT again inside REPORT, so the derived frequencies subtract that overlap; raw counters remain preserved in JSON. REPLACED_FEATURES is not a separate action. Communication is incremental PCM payload plus protocol framing, with identical charged/wire accounting here; the fixed feature stream is excluded.','',
        'The ordinary `learned` replay does not charge measured neural selection time, matching V1. Separate `learned-overhead` rows charge the selected checkpoint’s validation p95 selection time per frame, frozen before test; baseline timing is unchanged. Observation assembly and long-run transport variability are not included.','',
        '**Interpretation and limits**','',
        '- **Deadline restriction is real for waiting:** a longer deadline turns many otherwise correct delayed boundaries into timely matches. The fixed-WAIT trajectory demonstrates this directly. It is not evidence that waiting improves every recording or that its extra latency is worthwhile.',
        '- **The benefit is not unlimited:** the validation fixed-WAIT curve saturates by 1,500 ms in this run, and restricted training oracle headroom does not grow materially beyond 1,200 ms. The 2,000 ms model must justify any extra latency/traffic through measured gains, rather than being preferred merely because its budget is larger.',
        '- **Learning remains a separate issue:** examine the learned-versus-REPORT intervals and ordinary F1 above. Positive oracle headroom does not guarantee a learned gain. Sparse exact successor support, partial observability, the surrogate reward and gamma=1 bootstrapping remain unchanged risks; finite values alone do not prove convergence.',
        '- **Evidence is comparator-specific:** the 2,000 ms learned-versus-REPORT interval excludes zero, but its interval versus the validation-selected guarded baseline includes zero. The numerical lead over every tested baseline is not a demonstrated improvement over every baseline. Neither new checkpoint exercises REFINE on test, so this sweep does not establish learned benefits from collaborative raw-audio retrieval.',
        '- One seed, a restricted one-action oracle, a finite 96-recording diagnostic sample and historically reused real validation data limit generalization. The oracle uses labels to select candidates, so its bootstrap interval describes diagnostic variation—not deployable-policy performance. Comparisons are exploratory and not multiplicity-adjusted.',
        '- V1 drains already-arrived packets at decision boundaries and after optional work; baseline runs retain the original runner’s packet-consumption behavior. This existing reconciliation was preserved at every deadline, rather than changing baseline logic for this sweep.',
        '- Timing remains the short-hardware-test calibration, including persistent contention, per-recording reset, finite coverage and ordered EOF assumptions. No physical Nano was used. The public evaluation corpus remains reserved. Pretrained audio-model exposure is a separate data-provenance caveat.','',
        '**Saved artifacts and reproduction**','',
        '- '+link(OUT/'protocol.json','Protocol')+', '+link(OUT/'headroom_subset.json','training subset/class distributions')+', '+link(OUT/'new_deadline_checks.json','correctness checks')+', '+link(OUT/'pre_test_freeze.json','joint pre-test freeze')+'.',
        '- '+link(OUT/'validation_deadline_ranking.json','Validation-only ranking')+', '+link(OUT/'validation_fixed_trajectory_rescoring.json','fixed-trajectory rescoring')+', '+link(OUT/'all_deadlines_test_comparison.json','four-deadline test results/intervals')+', '+link(OUT/'all_metrics_and_action_frequencies.csv','all validation/test metrics and normalized action frequencies')+'.',
        '- '+link(OUT/'assessment.log','Assessment log')+', '+link(OUT/'pipeline.log','training/evaluation log')+', '+link(OUT/'preservation_audit.json','prior-artifact preservation')+'.']
    for d in NEW:
        folder=OUT/str(d)
        text=f'- **{d} ms:** '+link(folder/'validation_comparison.json','validation comparison')+', '+link(folder/'headroom_expanded.json','oracle')+', '+link(folder/'rho.json','training-only rho')+', '+link(folder/'test_comparison.json','test comparison')
        if d in new_trained:text+=', '+link(folder/'experiences/metadata.json','experience metadata')+', '+link(folder/'training/training.jsonl','epoch log')+', '+link(folder/'training/best.pt','selected checkpoint')+', '+link(folder/'training/last.pt','last checkpoint')
        lines.append(text+'.')
    lines += ['', 'Experience shards, behavior-return sidecars, training/optimizer configurations, complete validation/test rollouts and overhead results are stored under `output/controller_deadline_sweep/{1500,2000}/`. The original V1 directories, report and checkpoints were not overwritten. Frozen inference caches were extended for reuse.','',
        '```bash','cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project','export MPLCONFIGDIR="$PWD/cache/matplotlib"',
        './.conda/bin/python -u scripts/controller_deadline_sweep.py --stage assess',
        './.conda/bin/python -u scripts/controller_deadline_sweep.py --stage all',
        './.conda/bin/python scripts/audit_controller_deadline_sweep.py',
        './.conda/bin/python scripts/report_controller_deadline_sweep.py','```','',
        'Completed stages are reused and the frozen protocol is checked before reuse. No existing models, DSP, firmware, V1 controller code or original baseline logic was changed. No commit or push was performed.']
    (ROOT.parent/'Controller_Deadline_Sweep.md').write_text('\n'.join(lines)+'\n')
    print('Saved',ROOT.parent/'Controller_Deadline_Sweep.md')


if __name__=='__main__':main()
