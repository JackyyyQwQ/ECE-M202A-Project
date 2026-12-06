"""Generate the development report and standalone scientific figures."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .common import *


def pct(v):return f'{100*v:.3f}%'
def interval(x):return f'{100*x["point"]:+.3f} [{100*x["low"]:+.3f}, {100*x["high"]:+.3f}]'
def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def figures(result):
    colors={.02:'#3568ad',.005:'#c45b25'}
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for c in COEFFICIENTS:
        for i,seed in enumerate(SEEDS):
            h=read(run_folder(c,seed)/'complete.json')['history'];ep=[r['epoch'] for r in h]
            for ax,y in zip(axes.flat,[[100*r['validation']['timely_boundary']['micro_f1'] for r in h],
                [r['loss'] for r in h],[r['validation']['mean_frame_delay_ms'] for r in h],
                [r['max_abs_q'] for r in h]]):
                ax.plot(ep,y,color=colors[c],linestyle=['-','--',':'][i],label=f'c={c}, {seed}')
                ax.set_xlabel('Epoch');ax.grid(alpha=.2)
    for ax,title in zip(axes.flat,['Validation timely boundary F1 (%)','Mean training TD loss (Smooth L1)',
                                   'Validation mean frame delay (ms)','Maximum absolute minibatch Q']):ax.set_title(title)
    axes[1,0].axhline(850,color='black',linestyle=':',linewidth=1)
    axes[0,0].legend(fontsize=8);fig.savefig(OUT/'training_curves.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for c in COEFFICIENTS:
        for seed in SEEDS:
            h=read(run_folder(c,seed)/'complete.json')['history']
            x=[r['validation']['mean_frame_delay_ms'] for r in h];y=[100*r['validation']['timely_boundary']['micro_f1'] for r in h]
            axes[0].scatter(x,y,color=colors[c],alpha=.25,s=15)
    primary=[r for r in result['rows'] if r['partition']=='validation' and r['mode']=='on' and r['selector']=='primary']
    for r in primary:
        axes[0].scatter(r['mean_delay_ms'],100*r['timely_f1'],color=colors[r['coefficient']],s=90,edgecolor='black')
        axes[0].annotate(str(r['seed']), (r['mean_delay_ms'],100*r['timely_f1']),fontsize=8,xytext=(3,4),textcoords='offset points')
        axes[1].scatter(r['pcm_bytes_per_recording'],100*r['timely_f1'],color=colors[r['coefficient']],s=70,edgecolor='black',
                        label=f'DDQN c={r["coefficient"]}' if r['seed']==2026 else None)
    for ident,marker in [('V1-2000','*'),('REPORT','s'),('Guarded-no-PCM','D')]:
        r=next(r for r in result['rows'] if r['partition']=='validation' and r['id']==ident)
        for ax,x in [(axes[0],r['mean_delay_ms']),(axes[1],r['pcm_bytes_per_recording'])]:ax.scatter(x,100*r['timely_f1'],marker=marker,s=110,label=ident)
    for family,marker in [('V5-','^'),('V6-3-','v')]:
        rr=[r for r in result['rows'] if r['partition']=='validation' and r['id'].startswith(family)]
        for ax,xkey in [(axes[0],'mean_delay_ms'),(axes[1],'pcm_bytes_per_recording')]:
            ax.scatter([r[xkey] for r in rr],[100*r['timely_f1'] for r in rr],marker=marker,label=family+'all seeds',s=55)
    axes[0].axvline(850,color='black',linestyle=':',linewidth=1)
    for ax,xlabel in zip(axes,['Mean frame reporting delay (ms)','Additional PCM protocol bytes / recording']):
        ax.set_xlabel(xlabel);ax.set_ylabel('Timely boundary F1 (%)');ax.grid(alpha=.2)
    axes[0].set_title('All visited epochs; outlined circles = primary selections')
    axes[1].set_title('Frozen comparator and selected-controller traffic')
    axes[1].legend(fontsize=7);fig.savefig(OUT/'validation_tradeoff.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    names=[];on=[];off=[]
    for r in primary:
        other=next(x for x in result['rows'] if x['partition']=='validation' and x['id']==r['id'] and x['selector']=='primary' and x['mode']=='off')
        names.append(f'{r["coefficient"]}\n{r["seed"]}');on.append(100*r['timely_f1']);off.append(100*other['timely_f1'])
    x=np.arange(len(names));axes[0].bar(x-.18,on,.36,label='REFINE enabled');axes[0].bar(x+.18,off,.36,label='REFINE disabled')
    axes[0].set_xticks(x,names);axes[0].set_ylabel('Timely boundary F1 (%)');axes[0].legend(fontsize=8)
    audit=read(OUT/'reconstruction_audit.json')['successor_coverage']
    axes[1].bar(['REPORT','WAIT','REFINE'],[100*audit[f'{a}_supported']/audit[f'{a}_nonterminal'] for a in range(3)],color=['#3568ad','#c45b25','#777777'])
    axes[1].set_ylim(0,105);axes[1].set_ylabel('Nonterminal next histories found in buffer (%)')
    axes[1].set_title('Behavior-weighted exact-history coverage')
    fig.savefig(OUT/'refinement_and_coverage.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
    for i,r in enumerate(primary):
        h=read(run_folder(r['coefficient'],r['seed'])/'complete.json')['history']
        d=h[r['epoch']-1]['diagnostics']['by_action']
        for action,color in enumerate(['#3568ad','#c45b25','#777777']):
            q=d[str(action)]['legal_q']['quantiles'];x=i+(action-1)*.22
            ax.plot([x,x],[q['p01'],q['p99']],color=color,linewidth=2)
            ax.scatter(x,q['p50'],color=color,s=30,label=['REPORT','WAIT','REFINE'][action] if i==0 else None)
    ax.set_xticks(np.arange(len(primary)),[f'{r["coefficient"]}\n{r["seed"]}' for r in primary])
    ax.set_ylabel('Q value: point = median, line = p01–p99')
    ax.set_title('Selected-checkpoint legal action scores on fixed buffer sample')
    ax.legend();ax.grid(axis='y',alpha=.2);fig.savefig(OUT/'selected_q_distributions.png',dpi=180);plt.close(fig)


def report():
    result=read(OUT/'comparison.json');figures(result);rows=result['rows']
    selected=read(OUT/'selections.json');audit=read(OUT/'reconstruction_audit.json')
    primary=[r for r in rows if r['partition']=='validation' and r['selector']=='primary' and r['mode']=='on']
    constrained=[r for r in rows if r['partition']=='validation' and r['selector']=='constrained' and r['mode']=='on']
    a=result['families']['0.02/primary/on']['metrics'];b=result['families']['0.005/primary/on']['metrics']
    diff=result['paired_coefficient_differences']['primary/mean']['timely_f1']
    reduced_constrained=result['families']['0.005/constrained/on']['seeds']
    latency_conclusion=(f'None of the three reduced-penalty runs produced any visited checkpoint satisfying both proposed latency limits.'
                        if not reduced_constrained else f'Latency-feasible reduced-penalty checkpoints exist for seeds {reduced_constrained}.')
    text=['# Controller V1.1 results','',
      '**Completed:** reward reconstruction, trajectory checks, pilot, original-seed reproduction, six full DDQN runs, validation-selected complete-recording comparisons, REFINE on/off ablations and preservation audit. Training and validation only.','',
      f'The reduced-delay DDQN achieves **{pct(b["timely_f1"]["mean"])} ± {100*b["timely_f1"]["sample_sd"]:.3f} pp** validation timely boundary F1 across seeds 2026–2028. The original-penalty three-seed reproduction achieves **{pct(a["timely_f1"]["mean"])} ± {100*a["timely_f1"]["sample_sd"]:.3f} pp**. The paired seed-mean difference is **{interval(diff)} pp** (95% descriptive source-group bootstrap interval).','',
      f'The mean reporting delay across seeds rises from **{a["mean_delay_ms"]["mean"]:.1f} ms to {b["mean_delay_ms"]["mean"]:.1f} ms**. {latency_conclusion} The modest unconstrained accuracy change therefore does not establish a replacement meeting the proposed 850/1,400 ms operating limits.','',
      'Seed 2026 exactly reproduces the original seven-epoch run and epoch-2 selection: zero difference in saved best/last online and target weights, per-epoch loss and Q maxima; identical validation counts, actions, delays and bytes. Wall-clock runtimes and checkpoint container hashes are not expected to match. The original checkpoint is also replayed on training recordings and checked against its previously saved V2 backbone traces.','',
      'The new seed-2026 checkpoint also matches every historical training event, action, request and report delay. Cross-process boundary-MAE summation differs by at most 2.85e−14 ms, within the 1e−9 ms audit tolerance; integer counts and F1 agree exactly. This numerical summation tolerance changes neither scoring nor selection.','',
      '**Experiment and isolation**','',
      table(['Setting','Preserved value'],[
      ['A / B delay coefficient','0.02 / 0.005; communication coefficient 0.05 in both'],
      ['Network / observation','Original 61→128→128→3 ReLU DDQN; original 61D causal scaling, no new normalization'],
      ['Optimizer / targets','Adam 1e−4, batch 256, Smooth L1 beta=1, gamma=1, target Polyak tau=0.003'],
      ['Training / stopping','Maximum 30 epochs; five epochs without strict validation timely-F1 improvement'],
      ['Seeds','2026, 2027, 2028; initializer and shuffle seed vary, experience data remain identical'],
      ['Resources','2,000 ms deadline; 9,000-byte additional PCM protocol budget; one usable request'],
      ['Populations','639 training and 137 validation recordings, original source-group partitions'],
      ['Frozen mechanics','Original masks, arrivals, timing, ordered EOF, CNNs, BiGRU, DSP, firmware and baseline logic']]),'',
      'The reports motivated this controlled return to the original DDQN: V4 corrected part of the reward ordering but used a different supervised controller; V6 and the overlooked-direction diagnostics did not establish robust refinement improvements. No blending, batch selection, added feature history, reward sweep or new architecture enters V1.1. Prior internal-test findings motivated the question only; no held-out waveform, inference-cache shard or result file was loaded for this development round. The explicitly requested historical reports were reviewed.','',
      '**Reward reconstruction and experience reuse**','',
      'For each saved transition, with U = 2TP − rho(2TP+FP+FN):','',
      '```text\nr_c = U_after − U_before − c * extra_delay_ms / 320 − 0.05 * PCM_wire_charge / 9000\nrho = 0.3499098716997137  (original training-only immediate-REPORT reference)\nΣ r_c = U_final − U_initial − c Σ(extra_delay_ms/320) − 0.05 * total_PCM_wire_bytes/9000\n```','',
      f'All **{audit["transitions"]:,} transitions** and **{audit["complete_trajectories"]:,} behavior trajectories** pass reconstruction. Integer scorer-count differences and float64 timing/charge components reproduce every original float32 reward bit-for-bit. The largest pre-rounding reward difference is {audit["max_component_float32_error"]["reward"]:.3g}. Complete-trajectory telescoping tolerance is 1e−9. Reduced rewards are computed in float64 and cast once to float32. A deliberately uses the original reward bytes to isolate seed reproducibility.','',
      'The 13 original behavior policies and all legal one-step counterfactual branches are retained in their original order. Actual behavior chains are recovered using saved behavior seeds and verified against successor history/state/mask identities and episode sidecars; summing every counterfactual branch would be incorrect. REPORT and WAIT can share a successor at a batch boundary despite different delay charges, so successor identity alone is insufficient to choose the followed transition. Twenty-six complete trajectories on two training recordings were replayed independently, matching saved states, masks, histories, rewards and charged bytes. No experiences or expensive audio trajectories were regenerated.','',
      'Exact nonterminal successor-history support is '+', '.join(f'{name} {100*audit["successor_coverage"][f"{i}_supported"]/audit["successor_coverage"][f"{i}_nonterminal"]:.2f}%' for i,name in enumerate(['REPORT','WAIT','REFINE']))+'. These are behavior-duplicated transition frequencies, not unique-state percentages. A history includes report timing/events and received/refined prefixes; different histories can alias in the 61D observation. Sparse WAIT/REFINE successor support means offline DDQN can bootstrap through poorly supported states. Reweighting the same data does not repair that limitation.','',
      '**Pilot, checkpoint selection and evaluation definitions**','',
      'Both coefficients ran two epochs on the first 12 training / four validation recordings before full training. The original-coefficient pilot matches the unmodified original trainer exactly. Correctness tests cover online-choice/target-value Double DQN, illegal-action masking, empty terminal masks/no bootstrap and REPORT tie-breaking. No pilot hyperparameter tuning was performed.','',
      'Primary selection is unchanged: maximize validation pooled timely boundary F1, break ties by lower pooled mean frame delay then fewer PCM bytes, retain the earliest exact tie. Early stopping counts epochs without a strict primary-F1 increase. The secondary constrained selector considers only these same visited epochs, with mean ≤850 ms and p95 ≤1,400 ms. It does not alter early stopping or train another model; an unavailable feasible checkpoint would be reported rather than replaced with a tuned fallback.','',
      'Every selected checkpoint is replayed with REFINE legal and with REFINE masked, on all 639 training and 137 validation recordings. These ablations do not reselect checkpoints. Frozen comparators use the identical V1 arrival-draining environment. V5 uses all three original accuracy-only constrained checkpoints (threshold 0.001); V6-3 uses all three original 25%-traffic checkpoints/thresholds. No threshold is recalibrated.','',
      'Timely and ordinary boundary F1 pool TP/FP/FN; onset tolerance is 200 ms, offset tolerance max(200 ms, 20% of reference duration). Timeliness requires report time within 2,000 ms of the reference boundary. Supplementary event F1 requires both event collars after coverage clipping and offline closure of active predictions, as in final evaluation; it adds no online reports. Mean/p95 delay pool frame finalization minus frame end. Deadline-lost boundary matches and late frames are distinct. PCM bytes include existing bidirectional framing; total traffic also includes compact payload, modeled feature headers and stream markers, excluding USB link-layer overhead.','',
      '**Primary validation results**','']
    def metrics_table(rr):
        return table(['Policy / c / seed','Epoch','Timely / ordinary F1','Event micro / macro F1','Mean / p95 ms','REPORT / WAIT / REFINE','PCM / total wire bytes','Late / lost TP','Limits'],[
          [r['id'] if r['coefficient'] is None else f'{r["coefficient"]} / {r["seed"]}',r['epoch'] or '—',
           f'{pct(r["timely_f1"])} / {pct(r["boundary_f1"])}',f'{pct(r["event_f1"])} / {pct(r["event_macro_f1"])}',
           f'{r["mean_delay_ms"]:.1f} / {r["p95_delay_ms"]:.1f}',f'{r["REPORT"]} / {r["WAIT"]} / {r["REFINE"]}',
           f'{r["pcm_bytes"]:,} / {r["total_wire_bytes_estimate"]:,}',f'{r["late_frames"]} / {r["deadline_lost_boundary_matches"]}',str(r['latency_feasible'])] for r in rr])
    text += [metrics_table(primary),'','**Latency-constrained alternatives**','',metrics_table(constrained),'',
      'The primary and constrained rows may select the same checkpoint. Identical epoch identities share saved complete replays, with both selectors retained in the comparison manifest. Every visited epoch, including infeasible and unsuccessful epochs, remains in training.jsonl and its own checkpoint.','',
      '**Three-seed mean ± sample standard deviation**','']
    family_rows=[]
    for c in COEFFICIENTS:
        for selector in ['primary','constrained']:
            f=result['families'][f'{c}/{selector}/on'];m=f['metrics']
            if not f['seeds']:
                family_rows.append([f'{c} / {selector}',0,'No feasible checkpoint','—','—','—','—','—'])
                continue
            def fm(k,scale=1):return f'{scale*m[k]["mean"]:.3f} ± {scale*m[k]["sample_sd"]:.3f}' if m[k]['sample_sd'] is not None else f'{scale*m[k]["mean"]:.3f}'
            family_rows.append([f'{c} / {selector}',len(f['seeds']),fm('timely_f1',100),fm('boundary_f1',100),fm('event_f1',100),fm('mean_delay_ms'),fm('p95_delay_ms'),fm('pcm_bytes_per_recording')])
    text += [table(['Coefficient / selector','Seeds','Timely F1 %','Ordinary F1 %','Event F1 %','Mean ms','p95 ms','PCM bytes/recording'],family_rows),'',
      'All seeds are separate trained policies; these means do not describe an ensemble. Sample SD quantifies optimizer/initialization variability conditional on one fixed experience buffer. Complete action-frequency, traffic, late-frame and event-macro statistics are also retained in comparison.json / comparison.csv.','',
      table(['Coefficient','REPORT % mean ± SD','WAIT % mean ± SD','REFINE % mean ± SD'],[
          [c]+[f'{100*result["families"][f"{c}/primary/on"]["metrics"][k]["mean"]:.3f} ± {100*result["families"][f"{c}/primary/on"]["metrics"][k]["sample_sd"]:.3f}'
               for k in ('report_fraction','wait_fraction','refine_fraction')] for c in COEFFICIENTS]),'',
      '**Frozen validation comparators**','',metrics_table([r for r in rows if r['partition']=='validation' and r['selector']=='frozen']),'',
      table(['Family','Timely F1 mean ± SD','Mean delay ± SD ms','PCM bytes/recording ± SD'],[
          [name,f'{100*result["families"][name]["metrics"]["timely_f1"]["mean"]:.3f}% ± {100*result["families"][name]["metrics"]["timely_f1"]["sample_sd"]:.3f} pp',
           f'{result["families"][name]["metrics"]["mean_delay_ms"]["mean"]:.1f} ± {result["families"][name]["metrics"]["mean_delay_ms"]["sample_sd"]:.1f}',
           f'{result["families"][name]["metrics"]["pcm_bytes_per_recording"]["mean"]:.1f} ± {result["families"][name]["metrics"]["pcm_bytes_per_recording"]["sample_sd"]:.1f}'] for name in ('V5-','V6-3-')]),'',
      '![Validation trade-offs](ECE-M202A-Project/output/controller_v1_1/validation_tradeoff.png)','',
      '**REFINE on/off and paired coefficient differences**','']
    ablations=[]
    for r in [r for r in rows if r['partition']=='validation' and r['selector'] in ('primary','constrained') and r['mode']=='on']:
        off=next(x for x in rows if x['partition']=='validation' and x['id']==r['id'] and x['selector']==r['selector'] and x['mode']=='off')
        ci=result['comparisons'][f'{r["coefficient"]}/{r["seed"]}/{r["selector"]}']['refine_on_minus_off']['timely_f1']
        ablations.append([f'{r["coefficient"]}/{r["seed"]}/{r["selector"]}',f'{pct(r["timely_f1"])} / {pct(off["timely_f1"])}',interval(ci),r['REFINE'],f'{r["mean_delay_ms"]:.1f} / {off["mean_delay_ms"]:.1f}'])
    text += [table(['Configuration','On / off timely F1','On − off pp [95% CI]','Requests','On / off mean ms'],ablations),'',
      'Five of the six primary-selected controllers make no requests. Reduced-penalty seed 2028 makes 12 validation requests (102,737 PCM protocol bytes); masking REFINE reduces its timely F1 by 0.100 pp, with a paired interval spanning −0.248 to +0.559 pp. Its mean delay is slightly lower with REFINE because retrieval changes downstream WAIT decisions. This is a complete-policy effect and does not establish a consistent refinement advantage across seeds.','',
      table(['Comparison: reduced − original coefficient','Timely F1 pp [95% CI]','Mean delay ms [95% CI]'],[
        [k,interval(v['timely_f1']),f'{v["mean_delay_ms"]["point"]:+.1f} [{v["mean_delay_ms"]["low"]:+.1f}, {v["mean_delay_ms"]["high"]:+.1f}]'] for k,v in result['paired_coefficient_differences'].items()]),'',
      table(['Three-seed DDQN mean','Vs original V1 pp [95% CI]','Vs REPORT','Vs guarded','Vs V5 mean','Vs V6-3 mean'],[
          [c]+[interval(result['families'][f'{c}/primary/on'][k]['timely_f1']) for k in
               ('paired_vs_original','paired_vs_report','paired_vs_guarded','paired_vs_V5-','paired_vs_V6-3-')] for c in COEFFICIENTS]),'',
      'Intervals use 2,000 paired source-group bootstrap draws, seed 2026. Seed-mean differences average three separate pooled F1 values within each common resample; recordings are not triplicated as independent observations. These are descriptive intervals after repeated development-validation use, without multiplicity correction. No inferential claim about an untouched evaluation population is made.','',
      '![REFINE ablation and successor coverage](ECE-M202A-Project/output/controller_v1_1/refinement_and_coverage.png)','',
      '**Training population and reward ordering**','',metrics_table([r for r in rows if r['partition']=='train' and r['selector'] in ('primary','frozen') and r['mode']=='on']),'',
      table(['Validation policy','Mean return at c=0.02','Mean return at c=0.005'],[[r['id'],f'{r["mean_reward_002"]:.6f}',f'{r["mean_reward_0005"]:.6f}'] for r in rows if r['partition']=='validation' and r['mode']=='on' and (r['selector']=='primary' or r['id'] in ('REPORT','V1-2000','Guarded-no-PCM'))]),'',
      'Returns reconstruct full rollouts relative to their empty-event initial utility. Delay cost sums extra per-frame delay relative to immediate REPORT; it is not simply the mean reporting delay. Cross-coefficient rewards are different objectives, so both common anchors are shown. Training performance is descriptive and never used for checkpoint selection.','',
      'At c=0.005, the frozen V1 and guarded policies earn more return than immediate REPORT, confirming the earlier reward-alignment finding. Nevertheless, all three newly selected DDQNs earn less than REPORT under their own reduced-cost objective. Selection follows timely F1 rather than realized return, and offline bootstrapped learning is not guaranteed to maximize this surrogate. Thus the new experiment does not demonstrate successful reward optimization merely because two seeds improve F1.','',
      '**TD loss, Q values and stability**','']
    stability=[]
    for c in COEFFICIENTS:
        for seed in SEEDS:
            full=read(run_folder(c,seed)/'complete.json');h=full['history'];r=next(r for r in primary if r['coefficient']==c and r['seed']==seed)
            diag=h[r['epoch']-1]['diagnostics'];q=diag['legal_q']['quantiles']
            stability.append([f'{c}/{seed}',f'{full["epochs"]} / {r["epoch"]}',f'{h[0]["loss"]:.5f} → {h[-1]["loss"]:.5f}',
                f'{max(x["max_abs_q"] for x in h):.3f}',f'{q["p01"]:.3f} / {q["p50"]:.3f} / {q["p99"]:.3f}',
                f'{diag["td_error"]["mean"]:.4f} / {diag["td_error"]["std"]:.4f}'])
    text += [table(['c / seed','Epochs / primary selected','First → last TD loss','Peak absolute Q','Selected legal Q p01 / p50 / p99','Selected TD mean / SD'],stability),'',
      'Loss, Q values and targets remain finite. A rising TD loss under a moving bootstrapped target is not an independent supervised-fit convergence metric; the original run itself shows rising loss. Fixed 32,768-row diagnostics at every epoch retain legal Q distributions, target/TD distributions, greedy action counts, and supported/unsupported successor TD statistics by action. Diagnostic sampling does not consume the training RNG. Sampled gradient norms are also logged without gradient clipping or changed updates. The sparse support and gamma=1 bootstrap remain plausible limitations; these experiments do not establish a causal diagnosis of value overestimation.','',
      '![Training and Q diagnostics](ECE-M202A-Project/output/controller_v1_1/training_curves.png)','',
      '![Selected Q distributions](ECE-M202A-Project/output/controller_v1_1/selected_q_distributions.png)','',
      '**Limitations and decision**','',
      'The experiment isolates the delay coefficient and optimizer seed, conditional on the same imperfect offline buffer. It adds no exploration, successor-state coverage or representation. The original primary selector is preserved even when a selected policy exceeds the proposed aggregate latency limits; the secondary table supplies the constrained view without changing training. The fixed-rho utility is a surrogate for pooled F1 and remains imperfectly aligned even with reduced delay cost.','',
      'Validation has informed many previous versions. The internal test had already been reported before this new question, so motivation is not independent of historical evaluation; no new held-out selection or scoring occurs here. The public corpus remains reserved. Any future confirmatory use requires a separately frozen protocol, with all seeds retained.','',
      'The replay retains deterministic timing, per-recording budget/state resets, ordered EOF, finite coverage and one usable PCM request. Physical jitter, packet loss, sustained streaming and model-state integration are not newly evaluated. Nominal comparisons charge the existing hardware timing model; measured laptop controller times are stored separately and were not added to simulated time or used for selection. Model size and execution logic remain unchanged.','',
      '**Artifacts, preservation and reproduction**','']
    acceptance=read(OUT/'acceptance_audit.json')
    text += [f'Acceptance passed {acceptance["recording_policy_recounts"]:,} complete recording-policy recounts, all selected-checkpoint rules, the 639 original experience-shard hashes and all prepared-buffer hashes. {acceptance["prior_output_files_metadata_unchanged"]:,} prior output/cache files retain size and nanosecond modification time; {acceptance["prior_source_and_model_hashes_unchanged"]} previous source/model/report hashes match. Held-out result contents were not opened for preservation checks. No commit or push was performed.','',
      '- [Protocol](ECE-M202A-Project/output/controller_v1_1/protocol.json), [reward audit](ECE-M202A-Project/output/controller_v1_1/reconstruction_audit.json), [trajectory replay check](ECE-M202A-Project/output/controller_v1_1/trajectory_replay_check.json).',
      '- [Original-seed reproduction](ECE-M202A-Project/output/controller_v1_1/original_reproduction.json), [original training replay](ECE-M202A-Project/output/controller_v1_1/original_train_reproduction.json), [pilot](ECE-M202A-Project/output/controller_v1_1/pilot.log).',
      '- [Complete metrics CSV](ECE-M202A-Project/output/controller_v1_1/comparison.csv), [comparisons / seed statistics / intervals](ECE-M202A-Project/output/controller_v1_1/comparison.json), [acceptance audit](ECE-M202A-Project/output/controller_v1_1/acceptance_audit.json).',
      '- `output/controller_v1_1/buffer` stores shared original tensors and both reward arrays; `buffer_manifest.json` preserves source hashes/order; `behavior_paths` and `behavior_returns.json` preserve the telescoping evidence.',
      '- `training/{coefficient}/{seed}` retains configurations, every epoch checkpoint, best primary/constrained and last checkpoints, optimizer/target/RNG state, and diagnostic logs. `evaluation/{train,validation}` retains every recording’s events, actions, request positions, report times and metrics.',
      '- [Implementation](ECE-M202A-Project/learned_controller_v1_1/README.md).','',
      '```bash\ncd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project\nexport MPLCONFIGDIR="$PWD/cache/matplotlib"\nexport OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1\n./.conda/bin/python -u -m learned_controller_v1_1.run --stage prepare\n./.conda/bin/python -u -m learned_controller_v1_1.audit --smoke\n./.conda/bin/python -u -m learned_controller_v1_1.run --stage pilot\n./.conda/bin/python -u -m learned_controller_v1_1.run --stage train\n./.conda/bin/python -u -m learned_controller_v1_1.evaluate\n./.conda/bin/python -u -m learned_controller_v1_1.analyze\n./.conda/bin/python -u -m learned_controller_v1_1.audit\n./.conda/bin/python -u -m learned_controller_v1_1.report\n```','',
      'Completed stages reuse their artifacts. A partial training log is rejected instead of silently restarting with a different shuffle sequence. For a fresh reproduction, archive the entire V1.1 output to a separate location before running; preserve every earlier experiment. Individual full runs can be selected with `--coefficient 0.02|0.005 --seed 2026|2027|2028`.']
    (ROOT.parent/'Controller_V1_1_Results.md').write_text('\n'.join(text)+'\n')


if __name__=='__main__':report()
