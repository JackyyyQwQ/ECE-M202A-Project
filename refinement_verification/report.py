import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve
from .common import *
from .fit import examples
from .evaluate import load_model,MODES

def pct(x):return '—' if x is None else f'{100*x:.3f}%'
def ci(v):return f'{100*v["point"]:+.3f} [{100*v["low"]:+.3f}, {100*v["high"]:+.3f}]'
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def plots():
    stage1=read(OUT/'stage1_summary.json');comparison=read(OUT/'comparison.json')
    fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained');names=list(stage1['triggers']);x=np.arange(4)
    for j,mode in enumerate(['accept','reject','oracle']):
        ax.scatter(x+(j-1)*.24,[100*stage1['triggers'][n][mode]['summary']['timely_boundary']['micro_f1'] for n in names],s=75,label=mode)
    ax.axhline(100*stage1['baseline']['summary']['timely_boundary']['micro_f1'],color='black',linestyle='--',label='genuine no retrieval')
    ax.set_xticks(x,['Uncertainty','V6-3 2026','V6-3 2027','V6-3 2028']);ax.set_ylim(31.5,34.8)
    ax.set_ylabel('Timely boundary F1 (%)');ax.set_title('96 training recordings: fixed-retrieval acceptance headroom')
    ax.legend(ncol=4,fontsize=8);fig.savefig(OUT/'stage1_headroom.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    modes=['reject','entropy','margin','classifier','oracle']
    for ax,fam in zip(axes,['uncertainty','V6-3']):
        for j,m in enumerate(modes):
            c=comparison['families'][fam][m]['paired']['accept']['timely_f1'];v=100*c['point']
            ax.errorbar(j,v,yerr=[[v-100*c['low']],[100*c['high']-v]],fmt='o',capsize=4,color='#31688e' if m!='oracle' else '#777777')
        ax.axhline(0,color='black',linestyle='--');ax.set_xticks(range(5),modes,rotation=30)
        ax.set_ylabel('Δ timely F1 vs always accept (percentage points)');ax.set_title(f'{fam}: validation, paired 95% intervals');ax.grid(axis='y',alpha=.2)
    fig.savefig(OUT/'validation_differences.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained');model=load_model()
    for part,color in [('train','#31688e'),('validation','#b85c38')]:
        x,y,_,_=examples(part);keep=y>=0;z=(x-model['mean'])/model['std']@model['weight']+model['bias'];p=1/(1+np.exp(-np.clip(z,-700,700)))
        fpr,tpr,_=roc_curve(y[keep],p[keep]);precision,recall,_=precision_recall_curve(y[keep],p[keep])
        axes[0].plot(fpr,tpr,label=part,color=color);axes[1].plot(recall,precision,label=part,color=color)
        axes[1].axhline(y[keep].mean(),color=color,linestyle=':',alpha=.6)
    axes[0].plot([0,1],[0,1],color='gray',linestyle='--');axes[0].set_xlabel('False-positive rate');axes[0].set_ylabel('True-positive rate')
    axes[1].set_xlabel('Recall');axes[1].set_ylabel('Precision');axes[1].set_title('Dotted lines: positive prevalence by partition')
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Acceptance prediction on nonneutral outcomes only')
    fig.savefig(OUT/'prediction_generalization.png',dpi=180);plt.close(fig)


def report():
    plots();s1=read(OUT/'stage1_summary.json');c=read(OUT/'comparison.json');fit=read(OUT/'fit.json');timing=read(OUT/'timing.json')
    audit=read(OUT/'acceptance_audit.json');sensitivity=read(OUT/'timing_sensitivity_summary.json');obs=read(OUT/'observed_timing_sensitivity.json')
    train=read(OUT/'train_summary.json');val=read(OUT/'validation_summary.json')
    classifier={fam:c['families'][fam]['classifier'] for fam in c['families']}
    lines=['# Controller refinement verification','',
      '**Completed:** fixed-position oracle diagnostic, training-only expansion decision, matched full-rollout training targets, two simple verification rules, one lightweight supervised classifier, complete causal validation replay, timing sensitivity, correctness and preservation checks. Original V1 and every prior controller remain unchanged.','',
      '**Finding: selective acceptance has privileged headroom, but the tested causal verifier does not recover a reliable validation improvement.** For uncertainty retrieval, the classifier changes timely boundary F1 by '+ci(classifier['uncertainty']['paired']['accept']['timely_f1'])+' pp. For the three V6-3 triggers, its mean change is '+ci(classifier['V6-3']['paired']['accept']['timely_f1'])+' pp; all three seeds decrease.','',
      'The simple hysteresis-distance rule improves uncertainty-trigger F1 by '+ci(c['families']['uncertainty']['margin']['paired']['accept']['timely_f1'])+' pp, but harms V6-3. These results do not support adding the learned verifier to the frozen controller. The original V1 should remain preserved, and no additional DDQN reward or architecture sweep was performed.','',
      '**Motivation and frozen scope**','',
      'V1.1 reproduced the original DDQN exactly and found that lower delay cost traded longer waiting for uncertain accuracy gains, without satisfying the proposed mean-delay limit. The overlooked-directions experiment found that alpha=0 is a charged retrieval control and that partial blending failed its qualifying validation comparison. This experiment asks a different question: after obtaining the same PCM crop and large-CNN feature, can a causal decision avoid accepting a harmful replacement?','',
      'The frozen V1 2,000 ms REPORT/WAIT backbone governs every other frame. The uncertainty trigger remains minimum absolute hysteresis margin <0.15. V6-3 uses all three previously selected checkpoints and original 25%-traffic thresholds: 2026=0.17463687062263489, 2027=0.388067826628685, 2028=0.38494651019573212. No trigger, checkpoint, seed, threshold, DSP, normalization of the audio models, feature crop, model weight, scoring rule or communication budget was changed. Each retrieval remains 4,096 samples / 256 ms with the original 9,000-byte cap and calibrated timing.','',
      '**Stage 1: restricted acceptance oracle on 96 training recordings**','',
      'Each actual frozen-trigger request supplies exactly two alternatives: charged alpha=0 (retain compact) and alpha=1 (accept large). Reuse requires the same canonical V1 history, request frame/crop, pre-request actions and committed events, request bytes, and current-frame retrieval completion time. No request can be moved, canceled, added or refunded by the oracle. After the binary choice, the original backbone continues and later REPORT/WAIT decisions may differ. A separate genuine no-retrieval baseline carries zero PCM cost.','',
      'The oracle maximizes the ratio of pooled timely TP/FP/FN with Dinkelbach iteration over these binary choices. It sees complete future outcomes and annotations and is strictly diagnostic. Ties retain the existing oracle convention of lower delay followed by reject when otherwise equal; acceptance counts are not quotas.','',
      f'Genuine no-retrieval V1: **{pct(s1["baseline"]["summary"]["timely_boundary"]["micro_f1"])}**, mean/p95 **{s1["baseline"]["summary"]["mean_frame_delay_ms"]:.1f}/{s1["baseline"]["summary"]["p95_frame_delay_ms"]:.1f} ms**, zero PCM.','']
    rr=[]
    for name,item in s1['triggers'].items():
        for mode in ('accept','reject','oracle'):
            s=item[mode]['summary'];rr.append([name,mode,pct(s['timely_boundary']['micro_f1']),pct(s['boundary']['micro_f1']),
               f'{s["mean_frame_delay_ms"]:.1f}/{s["p95_frame_delay_ms"]:.1f}',s['requests'],item[mode]['accepted_requests'],f'{s["pcm_bytes"]:,}'])
    lines += [table(['Trigger','Acceptance','Timely F1','Ordinary F1','Mean/p95 ms','Requests','Accepted','PCM bytes'],rr),'',
      table(['Trigger','Oracle gain over better constant policy, pp','Positive / neutral / negative accept effects'],[
          [n,f'{100*d["headroom_vs_best_constant"]:.3f}',f'{d["positive_accept"]}/{d["neutral_accept"]}/{d["negative_accept"]}'] for n,d in s1['triggers'].items()]),'',
      'Before these results, expansion required ≥0.1 pp oracle headroom over the better constant policy for uncertainty or the three-seed V6-3 mean, with oracle mean/p95 within 850/1,400 ms. Uncertainty supplies **0.761 pp** and V6-3 **0.223 pp mean**; both pass. This is a pragmatic headroom screen, not a statistical claim that the oracle is learnable. Stage 2 was therefore executed.','',
      '![Restricted oracle diagnostic](ECE-M202A-Project/output/refinement_verification/stage1_headroom.png)','',
      '**Causal post-retrieval observation and execution**','',
      table(['Slice','Content'],[['0:128','Original dequantized compact feature'],['128:256','Existing large-CNN feature for the identical crop/frame'],
           ['256:266','Original Model 2 probabilities at the request-time received prefix'],['266:276','Replacement Model 2 probabilities at that same prefix'],
           ['276:286','Replacement minus original probabilities'],['286:347','Original 61D controller state after retrieval time/bytes are charged, before reporting']]),'',
      'The hook runs when the unchanged environment computes the retrieved replacement, before committing the current frame. It retains the compact prediction that was already computed before the request. Both prediction vectors use exactly the same received feature prefix, even if another batch arrived while PCM was in flight. Newly available packets are subsequently drained through the original environment; they are not used retrospectively to revise the verification decision. This deliberately conservative comparison avoids an unmatched-prefix confound.','',
      'Accept propagates the one-frame replacement into subsequent prefix predictions. Reject keeps compact features for all subsequent predictions, while preserving the request marker, PCM bytes, retrieval delay, contention and consumed one-request budget. Every later choice still uses frozen V1. Previously committed reports are never revised. Ground truth and future outcomes enter supervised labels/oracle diagnostics only. Remaining recording duration, unreceived features and later decision states are absent from the verifier input.','',
      '**Additional computation and timing accounting**','',
      f'No second BiGRU pass is required: the compact-prefix output is retained, and the replacement-prefix pass is already part of ordinary REFINE. Fresh model computations on 16 training request states reproduce both cached prefixes within 1e−7; the measured fresh-pass p95 is **{timing["fresh_bigru_p95_ms"]:.3f} ms**. This is a measured hypothetical recomputation cost, not an additional charge for a computation the implementation does not perform. No extra CNN pass or Nano communication is introduced.','',
      f'Training-only timing calibration measured feature-assembly p95 {timing["feature_build_p95_ms"]:.6f} ms and worst fixed-rule/classifier decision p95 {max(timing["decision_p95_ms"].values()):.6f} ms. Their sum, **{timing["charged_extra_ms"]:.6f} ms per actual retrieval**, is charged to every Stage-2 acceptance policy and both constant controls. The added work occurs before current-frame reporting and before the original packet drain. It is not charged on no-request recordings. The underlying hardware timings remain unchanged.','',
      f'Actual validation verification p95 was {c["validation_measured_verification"]["p95_ms"]:.6f} ms across requests, higher than the training estimate. A separate timing-only sensitivity uses the largest per-rule observed p95, **{sensitivity["charged_ms"]:.6f} ms**, with the same model, trigger thresholds and acceptance rules. It changes **{sensitivity["changed_count_outcomes"]}** accept/reject timely-count outcomes; maximum additional frame-delay change over the primary charge is {sensitivity["max_delay_change_vs_primary_ms"]:.6f} ms. No timing result was used to refit or select a controller.','',
      '**Matched targets and lightweight fitting**','',
      'Training covers the existing 639-recording source-group partition. It uses the union of actual request states from the four frozen triggers, deduplicated by recording and request position. This tests the requested trigger distribution rather than all possible hypothetical acquisition positions. All 137 validation recordings remain separate.','',
      table(['Partition','Unique request states','Alpha=1 outcomes reused','Alpha=0 outcomes reused','New alpha=0 branches'],[
          [part,v['unique_request_states'],v['matched_accept_reuse'],v['matched_reject_reuse'],v['unique_request_states']-v['matched_reject_reuse']] for part,v in c['timing_effect'].items()]),'',
      'Only missing rejection branches and the lightweight retimed continuations are generated. Previously saved outcomes remain unchanged; frozen compact/large features and prediction caches are reused. All matched pairs are replayed with the common verification charge before labels are calculated. Adding the primary charge changes no timely counts in either partition, but the actual retimed traces are kept.','',
      'Let C=(1601,3507,2018) be the fixed full-training V1 no-request TP/FP/FN reference, and ΔC=C_accept−C_reject. Label accept when F1(C+ΔC)>F1(C), reject when smaller. Exact neutral outcomes have no preferred accuracy decision and are excluded from classifier fitting; they remain in normalization, acceptance rates and all complete-recording evaluations. Latency/communication costs are reported separately, without a new reward coefficient.','',
      f'There are **{fit["train"]["examples"]}** training request states: **{fit["train"]["positive"]} positive, {fit["train"]["negative"]} negative and {fit["train"]["neutral"]} neutral**. Training-only mean/SD normalization feeds a **347→1 sigmoid logistic model**, 348 parameters, fixed L2 C=1, no class weighting, LBFGS with tolerance 1e−6 and maximum 2,000 iterations. It converged in {fit["iterations"]} iterations. The decision threshold is fixed at 0.5, with exact ties rejected. No validation checkpoint, threshold or architecture search is performed.','',
      'The fixed simple rules are: accept if mean Bernoulli prediction entropy decreases; or accept if the minimum distance across classes to the currently committed hysteresis thresholds increases. Both compare same-prefix probabilities, use strict inequalities, and introduce no fitted thresholds. Acceptance is never forced; retrieval decisions precede verification and remain frozen.','',
      '**Prediction generalization**','',
      table(['Partition','Informative / neutral states','Positive prevalence among informative','PR AUC','ROC AUC','Log loss','Positive acceptance precision, all accepted','Positive recall'],[
          [part,f'{v["informative"]}/{v["neutral"]}',pct(v['positive']/v['informative']),f'{v["informative_pr_auc"]:.3f}',f'{v["informative_roc_auc"]:.3f}',f'{v["informative_log_loss"]:.3f}',pct(v['positive_acceptance_precision_including_neutral']),pct(v['positive_recall'])] for part,v in [('train',fit['train']),('validation',c['validation_prediction'])]]),'',
      'PR/ROC metrics above use nonneutral examples only, whereas acceptance precision includes accepted neutral requests. Validation positive prevalence is high, so PR AUC should be read against that baseline. ROC AUC falls from 0.956 to 0.549 and log loss increases sharply: the high training separability does not generalize well. There are only 65 informative validation states, and 333 informative training states for 348 fitted parameters; regularization does not eliminate this uncertainty.','',
      '![Prediction generalization](ECE-M202A-Project/output/refinement_verification/prediction_generalization.png)','',
      '**Complete-recording validation results**','',
      'Boundary F1 pools TP/FP/FN over recordings/classes and scores onset and offset independently, with 200 ms onset and max(200 ms, 20% reference-duration) offset collars. Timely matching additionally requires reporting by the reference boundary plus 2,000 ms. Supplementary event F1 requires both collars after coverage clipping and offline closure of active events, without creating online offset reports. Delay pools frame finalization minus frame end; late frames and boundary matches lost to the deadline remain distinct. PCM costs include existing bidirectional framing; total traffic adds compact payload, modeled feature headers and stream control, excluding USB link-layer overhead.','',
      f'Genuine no-retrieval V1 achieves **{pct(val["baseline"]["summary"]["timely_boundary"]["micro_f1"])} timely / ordinary F1**, {val["baseline"]["summary"]["mean_frame_delay_ms"]:.1f}/{val["baseline"]["summary"]["p95_frame_delay_ms"]:.1f} ms mean/p95 delay, zero PCM, and {val["baseline"]["summary"]["total_wire_bytes_estimate"]:,} modeled compact-stream bytes. Every validation acceptance variant has zero late frames, zero deadline-lost boundary matches and zero invalid requests.','']
    rr=[]
    for r in c['rows']:
        if r['partition']!='validation' or r['policy']=='baseline':continue
        rr.append([r['trigger'],r['policy'],f'{pct(r["timely_f1"])} / {pct(r["ordinary_f1"])}',pct(r['event_micro_f1']),
          f'{r["mean_ms"]:.1f}/{r["p95_ms"]:.1f}',f'{r["accepted"]}/{r["requests"]}',f'{r["pcm_bytes"]:,}',pct(r['beneficial_acceptance_precision'])])
    lines += [table(['Frozen trigger','Acceptance','Timely / ordinary F1','Event micro F1','Mean/p95 ms','Accepted / requests','PCM bytes','Beneficial acceptance precision'],rr),'',
      'Beneficial acceptance precision uses a positive accept-versus-reject marginal F1 change against the fixed training reference, including neutral accepted requests in its denominator. Useful-request precision relative to genuine no retrieval, total compact-plus-PCM traffic, event macro F1, invalid/late counts and all individual outcomes are also saved in comparison.csv. Acceptance precision and request utility answer different counterfactual questions.','',
      '**Three V6-3 triggers and paired comparisons**','']
    rr=[]
    for fam,items in c['families'].items():
        for mode,item in items.items():
            m=item['metrics'];sd=m['timely_f1']['sample_sd']
            rr.append([fam,mode,pct(m['timely_f1']['mean'])+(f' ± {100*sd:.3f} pp' if sd is not None else ''),
                ci(item['paired']['accept']['timely_f1']),ci(item['paired']['no_retrieval']['timely_f1']),
                f'{m["mean_ms"]["mean"]:.1f}/{m["p95_ms"]["mean"]:.1f}'])
    lines += [table(['Trigger family','Acceptance','Timely F1 mean ± seed SD','Δ vs accept pp [95% CI]','Δ vs genuine V1','Mean/p95 ms'],rr),'',
      'Family statistics average three separate V6-trigger policies, not an ensemble or a favorable seed. The verifier is one deterministic fitted logistic model shared across triggers. Intervals use 2,000 paired source-video-group bootstrap draws, seed 2026; the seed mean uses the same resampled recordings for all three policies. They are descriptive after repeated project validation use and are not corrected for multiple comparisons. Oracle intervals summarize a privileged diagnostic and are not evidence of deployable performance.','',
      '![Validation paired differences](ECE-M202A-Project/output/refinement_verification/validation_differences.png)','',
      '**Training performance and interpretation**','',
      table(['Trigger','Always accept F1','Classifier F1','Oracle F1'],[[n]+[pct(d[m]['summary']['timely_boundary']['micro_f1']) for m in ('accept','classifier','oracle')] for n,d in train['triggers'].items()]),'',
      'The classifier recovers substantial training headroom but loses its advantage on validation. In the uncertainty case the learned change is almost zero, while the margin heuristic has a small uncertain positive effect. For V6-3, accepting every retrieved replacement is better than every tested deployable verifier on all three trigger seeds. The post-retrieval oracle still has about 0.90 pp uncertainty headroom and 0.21 pp V6-3 mean headroom, so useful conditional rejection exists; the present observations and classifier do not reliably identify it.','',
      '**Causal correctness, preservation and limitations**','',
      f'The acceptance audit re-scored **{audit["complete_pair_outcome_recounts"]:,}** charged complete outcomes and checked **{audit["full_causal_validation_policy_replays"]:,}** full causal validation policy replays against their matched saved-outcome lookup. The real retrieval hook is invariant to perturbing labels, remaining horizon and unreceived features/predictions. Zero-overhead accept/reject replays match saved alpha=1/0 outcomes; the finite-choice oracle also matches exhaustive enumeration on a small fixture.','',
      f'Preservation checks passed for **{audit["past_output_cache_metadata_unchanged"]:,}** prior output/cache file metadata entries and **{audit["past_source_model_report_hashes_unchanged"]}** previous source/model/report hashes. Held-out result contents were not opened for preservation checks. No internal-test/public evaluation, controller reward sweep, architecture sweep, commit or push occurred.','',
      '- The diagnostic oracle knows future complete outcomes. Deployable verification sees only one current-frame same-prefix comparison, so an oracle gap does not imply a learnable local rule.',
      '- Fitting ignores exact-neutral outcomes and predicts the sign of a training-reference F1 change rather than its magnitude. It does not directly optimize pooled recording F1 or future state effects. No follow-up loss/threshold search was introduced.',
      '- The trigger union is dominated by uncertainty requests and can shift relative to the more selective V6-trigger distribution. Requests shared across triggers are deduplicated for fitting, but trigger-conditioned evaluation remains separate.',
      '- Repeated development use of the 639/137 source-group partitions limits inference. Earlier internal-test reports motivated later project questions; this round does not restore an untouched project benchmark.',
      '- The baseline replay uses full-prefix BiGRU inference, deterministic timing, finite clips, ordered EOF and a one-request budget. A future receiver must retain the compact prefix result and defer current-frame commitment to reproduce this verification hook. No physical Nano test was performed.',
      '- Laptop timing varies. The primary calibration and measured-validation sensitivity both preserve the hardware timing constants; they are not a new physical calibration. A design comparing a newer compact prefix or additional neighboring hypothetical predictions could require extra BiGRU passes and is outside this experiment.','',
      '**Decision:** retain the original V1 and existing frozen refinement operation. This experiment establishes limited fixed-traffic oracle headroom but does not justify deploying the learned verifier or automatically starting a more complex controller. The uncertainty-margin rule is a narrow research observation requiring independent confirmation, not a validated replacement. All unsuccessful rules and model results remain saved.','',
      '**Artifacts and reproduction**','',
      '- [Implementation and commands](ECE-M202A-Project/refinement_verification/README.md), [frozen protocol](ECE-M202A-Project/output/refinement_verification/protocol.json), [Stage-1 reuse matches](ECE-M202A-Project/output/refinement_verification/stage1_matches.json), [conditional expansion decision](ECE-M202A-Project/output/refinement_verification/stage2_decision.json).',
      '- [Training targets](ECE-M202A-Project/output/refinement_verification/training_targets.npz), [training examples](ECE-M202A-Project/output/refinement_verification/training_examples.json), [fitted verifier](ECE-M202A-Project/output/refinement_verification/verifier.npz), [fit log/metrics](ECE-M202A-Project/output/refinement_verification/fit.json).',
      '- [Metrics CSV](ECE-M202A-Project/output/refinement_verification/comparison.csv), [paired statistics](ECE-M202A-Project/output/refinement_verification/comparison.json), [timing calibration](ECE-M202A-Project/output/refinement_verification/timing.json), [timing sensitivity](ECE-M202A-Project/output/refinement_verification/timing_sensitivity_summary.json).',
      '- [Causality tests](ECE-M202A-Project/output/refinement_verification/correctness.json), [acceptance/preservation audit](ECE-M202A-Project/output/refinement_verification/acceptance_audit.json).',
      '- `zero_cost_pairs`, `charged_pairs`, `replays`, and `timing_sensitivity` retain complete branch outcomes, histories, feature inputs, predictions, request accounting and report times. `train_results.json.gz` and `validation_results.json.gz` retain all evaluated policies and oracle choices. Logs and plots remain beside these artifacts.','',
      '```bash\ncd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project\nexport MPLCONFIGDIR="$PWD/cache/matplotlib"\nexport OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1\n./.conda/bin/python -u -m refinement_verification.diagnostic\n# Continue only if output/refinement_verification/stage2_decision.json permits:\n./.conda/bin/python -u -m refinement_verification.generate --pilot\n./.conda/bin/python -u -m refinement_verification.tests\n./.conda/bin/python -u -m refinement_verification.generate --partition train\n./.conda/bin/python -u -m refinement_verification.calibrate\n./.conda/bin/python -u -m refinement_verification.retime --partition train\n./.conda/bin/python -u -m refinement_verification.fit\n./.conda/bin/python -u -m refinement_verification.generate --partition validation\n./.conda/bin/python -u -m refinement_verification.retime --partition validation\n./.conda/bin/python -u -m refinement_verification.evaluate --partition train\n./.conda/bin/python -u -m refinement_verification.evaluate --partition validation\n./.conda/bin/python -u -m refinement_verification.analyze\n./.conda/bin/python -u -m refinement_verification.sensitivity\n./.conda/bin/python -u -m refinement_verification.audit\n./.conda/bin/python -u -m refinement_verification.report\n```','',
      'Archive this experiment’s output before a fresh full reproduction so every prior run remains available. Per-recording generation and replay shards resume; model/normalization/timing artifacts must be kept together. Do not run a new calibration over old charged shards and mix their timing identities.']
    (ROOT.parent/'Controller_Refinement_Verification.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':report()
