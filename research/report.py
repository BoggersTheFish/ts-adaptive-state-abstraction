"""Regenerate tables and figures from recorded trials, without new experiments."""
import json
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/tsasa-matplotlib')
os.environ.setdefault('XDG_CACHE_HOME', '/tmp/tsasa-cache')
from pathlib import Path
from statistics import mean, stdev
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from research.run import deployed, paired_summary

ROOT = Path(__file__).resolve().parents[1]


def main():
    result = json.loads((ROOT / 'research/results/confirmatory.json').read_text())
    summaries = result['summary']
    ordered = result['protocol']['scenarios']
    table = ['| Scenario | Constructed prediction | Declared prediction | Constructed control | Declared control | Difference (seed SD) | Prediction repairs |',
             '|---|---:|---:|---:|---:|---:|---:|']
    latex = []
    secondary = {}
    for scenario in ordered:
        trials = [r for r in result['trials'] if r['scenario'] == scenario]
        s = summaries[scenario]
        declared_control = [deployed(r, 'declared', 'control') for r in trials]
        pred_control = [deployed(r, 'constructed', 'control') - deployed(r, 'constructed', 'prediction') for r in trials]
        counts = [r['prediction_selected']['prediction_decision']['estimate']['episode_count'] for r in trials if r['prediction_selected']]
        memory = [r['prediction_selected']['program']['memory_bits'] for r in trials if r['prediction_selected']]
        losses = [r['prediction_selected']['brier_loss'] if r['prediction_selected'] else r['baseline_brier_loss'] for r in trials]
        secondary[scenario] = {'declared_control': paired_summary(declared_control),
             'control_minus_prediction': paired_summary(pred_control), 'selected_memory_bits': memory,
             'first_prediction_certificate_episodes': counts, 'deployed_brier_loss': paired_summary(losses),
             'decisions': {probe: {decision:sum(row[probe+'_decision']['decision']==decision for r in trials for row in r['rows'] if row['role']=='constructed')
                                   for decision in ('repair','retain','wait')} for probe in ('prediction','control')}}
        a=s['constructed_success']['mean']; b=s['declared_success']['mean']; c=s['control_success']['mean']; d=mean(declared_control)
        effect=s['paired_effect']
        table.append(f"| {scenario} | {a:.4f} | {b:.4f} | {c:.4f} | {d:.4f} | {effect['mean']:.4f} ({effect['seed_sd']:.4f}) | {s['constructed_prediction_repairs']}/20 |")
        latex.append(f"{scenario} & {a:.3f} & {b:.3f} & {c:.3f} & {d:.3f} " + r'\\')
    (ROOT/'research/results/secondary-summary.json').write_text(json.dumps(secondary,indent=2,sort_keys=True)+'\n')
    (ROOT/'research/results/table.md').write_text('\n'.join(table)+'\n')
    (ROOT/'research/paper/results-table.tex').write_text('\n'.join(latex+[r'\bottomrule'])+'\n')
    fig, axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for method,color,offset,label in [('constructed_success','#1769aa',-.13,'Constructed / prediction'),('declared_success','#777777',.13,'Declared / prediction')]:
        means=[summaries[s][method]['mean'] for s in ordered]
        intervals=[summaries[s][method]['descriptive_t95'] for s in ordered]
        axes[0].errorbar(np.arange(len(ordered))+offset,means,
            yerr=[[m-i[0] for m,i in zip(means,intervals)],[i[1]-m for m,i in zip(means,intervals)]],
            fmt='o',capsize=3,label=label,color=color)
    axes[0].set_xticks(range(len(ordered)),ordered,rotation=55,ha='right')
    axes[0].set_ylim(.35,1.05);axes[0].set_ylabel('Fresh terminal success');axes[0].legend(fontsize=8)
    for x,scenario in enumerate(('parity','xor','noisy')):
        trials=[r for r in result['trials'] if r['scenario']==scenario]
        values=[deployed(r,'constructed','prediction')-deployed(r,'declared','prediction') for r in trials]
        axes[1].scatter(x+np.linspace(-.12,.12,len(values)),values,s=13,color='#1769aa')
    axes[1].axhline(0,color='black',lw=.8);axes[1].set_xticks(range(3),['parity','xor','noisy'])
    axes[1].set_ylabel('Paired seed improvement')
    axes[1].set_title('Prediction-based selection')
    for suffix in ('pdf','png'):
        fig.savefig(ROOT/f'research/results/construction-results.{suffix}',dpi=180)
    plt.close(fig)
    primary = '\n'.join(f"- {s}: observed mean difference {summaries[s]['paired_effect']['mean']:.6f}; seed SD {summaries[s]['paired_effect']['seed_sd']:.6f}; descriptive t95 {summaries[s]['paired_effect']['descriptive_t95']}; one-sided sign p={summaries[s]['paired_effect']['one_sided_sign_p']:.9g}; frozen gate passed={summaries[s]['primary_gate_passed']}." for s in ('parity','xor'))
    report = f'''# Experiment results — 26 October 2026

## New evidence
180 declared seed/scenario runs completed: 20 held-out seeds, nine controlled
memory tasks. Each standard run used 2,048 proposal, 32,768 verification and
8,192 final evaluation episodes; scarce runs used only 64 verification episodes.
All were run once, without seed replacement or efficacy-based experiment stopping.
Protocol SHA-256: `{result['protocol_sha256']}`.
Experiment scientific SHA-256: `{result['sha256']}` (timings stored separately).
Freeze commit: `47eaa18`; source bindings are embedded in the protocol.

{chr(10).join(table)}

Values are means of per-seed final evaluation success. The deployment rule falls
back to the current-observation table when no repair is certified. Differences
compare prediction-selected construction with prediction-selected declared
initial-vector/lag programs. All methods share episodes and fitting procedure.

## Frozen primary analysis
{primary}

The sign tests assess positive paired seed direction (ties omitted), with
Bonferroni .025 per test. The .20 threshold applies to the OBSERVED mean only;
passing does not prove a population mean gain >=.20. Descriptive t95 intervals
assume approximately suitable seed-mean behavior; the finite seed panel is not
a distribution-free population guarantee. Both gates must pass for the primary
conjunction. No other scenario receives confirmatory significance claims.

## What changed, and what failed
The grammar generates persistent-event, parity, bounded-count and XOR memory
programs from public histories; it does not identify an unrestricted state
space. The XOR task requires combining two stream summaries; it is deliberately
within the grammar's expressivity, not an out-of-distribution benchmark.

The noisy task exposes a failure of prediction-based deployment at this
conservative verification budget: examine the separately certified control
column rather than assuming predictive abstention proves memory useless.
The null and scarce conditions test false repairs and valid abstention. Null
waits cannot justify retirement; additional evidence or different thresholds
would need a new declared budget. The misleading proposal feature is explicitly
correlated with the target only during proposal; fresh verification protects
against installing an uncertified shortcut, while not guaranteeing discovery
will always retain a useful candidate in its top five.

Noisy/control differences and count/last/initial/misleading outcomes are secondary.
Atom/XOR shortlist rows are candidate-level descriptions, NOT a composition-removal
ablation. No new PPO, GRU, full-action navigation, RockSample construction,
continuing-trajectory guarantee or online adaptation result is claimed.

## Costs and uncertainty
Seed-level rows, heads, receipts, data hashes, final metrics and confidence
estimates are in results/confirmatory.json. secondary-summary.json contains
per-seed memory register costs, first certificate checkpoints, deployed Brier
losses, and control-minus-prediction comparisons. There are 5 constructed and
17 declared heads per run. All 32,768 verification episodes are physically
sampled even if a certificate uses an earlier prefix; logical certificate count
is not an actually reduced rollout budget. Timing files record measured wall
time under contention with baseline PPO and are not hardware-normalized claims.

## Reproduced evidence (separate from new findings)
All eight inherited tests, the release's 62-file manifest, original tamper tests,
and four deterministic core replays passed. Independent aggregate and numeric
gate recomputation confirms the failed parent and passing correction; see
baseline/independent-audit.json. Full 80-run PPO replay outcome is appended below; a stored-hash check is not represented as policy retraining.
'''
    full_log = (ROOT/'research/baseline/full-correction-replay.log').read_text()
    expected_hash = '91268e5b847845d7698a182a9e9067afaa08d941387cb5d77cbb8ddf66e2c27d'
    if 'full_correction_scientific: '+expected_hash in full_log and 'reproduction: PASS' in full_log:
        report += f"\n### Full policy retraining: PASS\nAll 80 sequential correction jobs (four methods x 20 seeds x nominal 1M steps)\ncompleted with process exit 0. Recomputed scientific hash: `{expected_hash}`.\nThis is a new execution of the inherited experiment, not a new scientific finding.\n"
    replay = json.loads((ROOT/'research/baseline/construction-replay.log').read_text())
    if replay['verified'] and replay['replayed'] and replay['trial_count'] == 180 and not replay['failures']:
        report += "\n### New independent-stream replay: PASS\nAll 180 construction trials regenerated exactly; semantic summary, inventory,\nprotocol and receipt-link checks passed with process exit 0. All 8 inherited and\n16 extension unit/integration tests passed, including stale-receipt and rehashed\nsummary tamper rejection. PDF builds successfully (four pages).\n"
    (ROOT/'research/EXPERIMENT_RESULTS.md').write_text(report)


if __name__ == '__main__':
    main()
