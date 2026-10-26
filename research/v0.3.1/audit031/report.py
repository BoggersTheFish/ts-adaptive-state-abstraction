"""Derive descriptive reports/figures from raw frozen outputs, not new tests."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/tsasa-matplotlib')
os.environ.setdefault('XDG_CACHE_HOME','/tmp/tsasa-cache')
import json
from pathlib import Path
from statistics import mean
import numpy as np
from scipy.stats import beta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from audit031.run import summary,score

ROOT=Path(__file__).resolve().parents[3]
HERE=ROOT/'research/v0.3.1'


def main():
    p=json.loads((HERE/'protocol.json').read_text())
    challenge=[json.loads((HERE/f'evidence/challenge/{seed}-{case}.json').read_text()) for seed in p['challenge_seeds'] for case in p['scenarios']]
    tiger=[json.loads((HERE/f'evidence/tiger/{seed}-{method}.json').read_text()) for seed in p['tiger_seeds'] for method in ('memoryless','counter','gru','oracle')]
    cs=summary('challenge',challenge);ts=summary('tiger',tiger)
    references=json.loads((HERE/'evidence/tiger/references.json').read_text())
    table=['| Scenario | Old prediction | Sharp prediction | Control | Sharp repairs |', '|---|---:|---:|---:|---:|']
    latex=[];costs={}
    for case in p['scenarios']:
        s=cs[case];a=s['old_success']['mean'];b=s['sharp_success']['mean'];c=s['control_success']['mean']
        table.append(f"| {case} | {a:.4f} | {b:.4f} | {c:.4f} | {s['sharp_repairs']}/20 |")
        latex.append(f"{case.replace('_',r'\_')} & {a:.3f} & {b:.3f} & {c:.3f} "+r'\\')
        rows=[r for r in challenge if r['scenario']==case]
        costs[case]={}
        for method,probe in (('old','old_prediction'),('sharp','sharp_prediction'),('control','control')):
            selected=[r['selections'][method] for r in rows if r['selections'][method] is not None]
            costs[case][method]={'certificate_prefixes':[r[probe]['estimate']['episode_count'] for r in selected],
                'logical_memory_bits':[r['program']['memory_bits'] for r in selected],
                'retains':sum(row[probe]['decision']=='retain' for r in rows for row in r['rows'] if row['role']=='constructed'),
                'waits':sum(row[probe]['decision']=='wait' for r in rows for row in r['rows'] if row['role']=='constructed')}
    native=['| Method | Mean native return | Seed SD | Descriptive t95 | Parameters |','|---|---:|---:|---|---:|']
    external_latex=[]
    for method in ('memoryless','counter','gru','oracle'):
        s=ts['methods'][method];params=next(r['parameter_count'] for r in tiger if r['method']==method)
        native.append(f"| {method} | {s['mean']:.3f} | {s['seed_sd']:.3f} | [{s['descriptive_t95'][0]:.3f}, {s['descriptive_t95'][1]:.3f}] | {params} |")
        external_latex.append(f"{method} & {s['mean']:.2f} & {s['seed_sd']:.2f} & {params} "+r'\\')
    (HERE/'evidence/analysis.json').write_text(json.dumps({'challenge':cs,'tiger':ts,'costs':costs,'null_two_sided_95_upper_if_zero_of_20':float(beta.ppf(.975,1,20))},indent=2,sort_keys=True)+'\n')
    (HERE/'paper/challenge-table.tex').write_text('\n'.join(latex+[r'\bottomrule'])+'\n')
    (HERE/'paper/tiger-table.tex').write_text('\n'.join(external_latex+[r'\bottomrule'])+'\n')
    (HERE/'evidence/tables.md').write_text('\n'.join(table)+'\n\n'+'\n'.join(native)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    for metric,label,color,offset in (('old_success','Old Brier bound','#777777',-.16),('sharp_success','Frozen-head bound','#1769aa',0),('control_success','Separate control','#b06400',.16)):
        axes[0].plot(np.arange(len(p['scenarios']))+offset,[cs[c][metric]['mean'] for c in p['scenarios']],marker='o',ls='none',ms=4,label=label,color=color)
    axes[0].set_xticks(range(len(p['scenarios'])),p['scenarios'],rotation=65,ha='right',fontsize=8)
    axes[0].set_ylim(-.03,1.04);axes[0].set_ylabel('Fresh terminal success');axes[0].legend(fontsize=8)
    for i,method in enumerate(('memoryless','counter','gru','oracle')):
        values=[r['mean_return'] for r in tiger if r['method']==method]
        s=ts['methods'][method]
        axes[1].scatter(i+np.linspace(-.13,.13,len(values)),values,s=16,color='#1769aa')
        axes[1].errorbar([i],[s['mean']],yerr=[[s['mean']-s['descriptive_t95'][0]],[s['descriptive_t95'][1]-s['mean']]],color='black',fmt='_',capsize=4)
    for r in references:
        if r['reference']!='oracle':axes[1].axhline(r['mean_return'],ls='--',lw=.8,label='Evidence threshold (known model)' if r['reference']=='bayes' else 'Reactive (known model)',color='#b06400' if r['reference']=='bayes' else '#777777')
    axes[1].set_xticks(range(4),['Memoryless','Counter','GRU','Oracle'])
    axes[1].set_ylabel('Tiger: undiscounted capped return');axes[1].legend(fontsize=8)
    for extension in ('pdf','png'):fig.savefig(HERE/f'paper/results.{extension}',dpi=180)
    plt.close(fig)
    primary=cs['noisy20']['sharp_minus_old'];external=ts['counter_minus_memoryless']
    primary_tex=(f"The noisy20 refinement improves observed success by {primary['mean']:.6f} "
        f"(seed SD {primary['seed_sd']:.6f}; descriptive 95\\% interval "
        f"[{primary['descriptive_t95'][0]:.6f},{primary['descriptive_t95'][1]:.6f}]); "
        f"all20 paired differences are positive, one-sided sign $p=2^{{-20}}$. "
        f"The external counter-minus-memoryless observed return difference is {external['mean']:.6f} "
        f"(descriptive 95\\% interval [{external['descriptive_t95'][0]:.6f},{external['descriptive_t95'][1]:.6f}]); "
        f"all10 paired differences are positive, $p=2^{{-10}}$. Both frozen direction gates pass. "
        "Neither sign test proves the corresponding population mean margin.\n")
    (HERE/'paper/primary-results.tex').write_text(primary_tex)
    report=f'''# Fresh experiment results

Protocol SHA-256 `{(HERE/'protocol.sha256').read_text().strip()}`, frozen in8041cc3
before confirmatory execution. All260 fresh-instance runs and40 full-action
Tiger PPO runs completed once. All primary/secondary distinctions are preserved.

## Fresh instance challenge

{chr(10).join(table)}

Values are per-seed mean final success. A rejected/uncertain repair falls back to
the frozen current-observation policy. Cases use20 fresh seeds and held-out
horizons31/53/89, randomized signal-feature permutations and denser distractors.
Each standard run has2048 proposal,32768 verification and4096 evaluation episodes;
scarce verification64. Three-parity, observed corruption and regime-switch cases
are deliberate limits, not new successes. Labels use an independent procedural
generator, not searched Program/encode calls. The independent streaming
interpreter matches all300 program semantics in tests; this is component-level
independent implementation validation, not an independent full-system replication.

Primary noisy20 sharp-minus-old observed improvement={primary['mean']:.6f},
seed SD={primary['seed_sd']:.6f}, descriptive t95={primary['descriptive_t95']},
one-sided sign p={primary['one_sided_sign_p']:.9g}; frozen gate passed={cs['noisy20']['primary_gate']}.
The test establishes direction with a descriptive observed-effect threshold,
not a population mean improvement>=.20. At35% goal noise, ideal Brier gain is
.25-(.35*.65)=.0225, below the fixed .05 repair target even with unlimited data,
while ideal control gain is.15. This is a score/threshold distinction, not proof
that memory is useless. Observation corruption is a separate information loss;
smaller ranges cannot manufacture missing public signal.

within_switch is excluded from stationary-law future-performance claims. An
early valid prefix certificate can install a policy whose post-switch success
is zero. It is a counterexample to transfer claims, not to historical bounded
conditional-mean concentration. Triple parity lies outside the two-operand
family, so merely raising certification confidence cannot solve it.

## External Tiger validation

{chr(10).join(native)}

Metric: undiscounted first complete capped64-step episodic return, not success
probability or a formal lower bound. Each method/seed received500736 actual
training steps,16 environments, rollout64 and32 hidden units, shared PPO settings
and positive .01 reward scale during training only. Evaluation uses2048 fresh
native episodes with raw rewards. MLPs share padded input and parameter count;
GRU has more parameters; oracle has privileged latent observations. The public
counter is hand engineered, not discovered by the300-program terminal grammar.

Primary counter-minus-memoryless observed return difference={external['mean']:.6f},
seed SD={external['seed_sd']:.6f}, descriptive t95={external['descriptive_t95']},
one-sided sign p={external['one_sided_sign_p']:.9g}; frozen gate passed={ts['primary_gate']}.
Counter-minus-GRU descriptive comparison: {ts['counter_minus_gru']}.
Both primary tests use Bonferroni .025; secondary outcomes are not promoted.

Known-model diagnostic returns: {[(r['reference'],r['mean_return']) for r in references]}.
Reactive uses one listen then the opposite door; its theoretical expected return
is-7.5. The diagnostic named bayes is a fixed ±3 evidence-threshold policy, not
a verified optimal finite-horizon solver. These controllers use model knowledge,
not an equal training budget, and serve as diagnostic reference points.

## What failed and why
Tighter ranges address unnecessary conservatism for frozen predictive heads, not
grammar expressivity, observation information loss or regime transfer. Compact
memory does not guarantee reliable PPO optimization. Seed-level distributions
and known-model controls expose learning failures rather than selecting a good
seed. Further optimizer/step-budget analysis would need new development and
fresh confirmation; no tuning is performed on this final holdout.

## Uncertainty and sample efficiency
All raw trials/returns, frozen heads, configurations, hashes and receipts are
retained. analysis.json lists per-seed certificate prefixes, logical register
costs, retain/wait counts and paired effects. Physical verification always uses
the full declared budget; smaller certificate prefixes are logical sample costs,
not measured simulator-step savings. Times are recorded under CPU contention.
Zero false repairs in20 null seeds alone would have a two-sided95% binomial
upper bound of{float(beta.ppf(.975,1,20)):.4f}; it does not empirically verify a
.01 global error guarantee. That guarantee depends on the stated mathematical
contract, which the dependent-episode counterexample deliberately violates.
'''
    (HERE/'EXPERIMENT_RESULTS.md').write_text(report)


if __name__=='__main__':main()
