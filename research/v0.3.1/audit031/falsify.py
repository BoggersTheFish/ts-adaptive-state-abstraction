"""Small falsification diagnostics; original evidence is never mutated on disk."""
import copy,json
from pathlib import Path
from research.verify import verify_experiment
from research.run import summarize
from tsasa.canonical import object_sha256
from tsasa.episode_cs import triage_repair
from audit031.bounds import selection_failures,gate

ROOT=Path(__file__).resolve().parents[3]


def diagnostics():
    artifact=json.loads((ROOT/'research/results/confirmatory.json').read_text())
    assert verify_experiment(artifact)==[] and selection_failures(artifact)==[]
    forged=copy.deepcopy(artifact)
    trial=next(t for t in forged['trials'] if t['scenario']=='null')
    fake=copy.deepcopy(trial['rows'][0]);fake['evaluation_success']=1.
    assert fake['prediction_decision']['decision']!='repair'
    trial['prediction_selected']=fake;trial['selections']['constructed_prediction']=fake
    trial['sha256']=object_sha256({k:v for k,v in trial.items() if k!='sha256'},domain='TSASA-CONSTRUCTION-TRIAL-v1')
    forged['summary']=summarize(forged['trials'])
    forged['sha256']=object_sha256({k:v for k,v in forged.items() if k!='sha256'},domain='TSASA-CONSTRUCTION-EXPERIMENT-v1')
    old_accepts=not verify_experiment(forged)
    new_rejects=bool(selection_failures(forged))
    duplicate=triage_repair([1.]*32768,lower_bound=-1.,upper_bound=1.,delta=.01,code_length_bits=8,declared_probe_count=2,retain_tolerance=.02,repair_tolerance=.05,minimum_episodes=512)
    rejected=False
    try:gate([1.]*512,score_bounds=(-1,1),delta=.01,bits=8,episode_ids=[0]*512)
    except ValueError:rejected=True
    return {'semantic_forgery':{'original_accepts':old_accepts,'corrected_rejects':new_rejects},
            'duplicated_episode_counterexample':{'construction':'One fair Rademacher X repeated32768 times; marginal mean0',
                'conditional_on_X_plus1':duplicate.as_dict(),'false_certification_probability':.5,
                'claimed_delta_if_independence_wrongly_assumed':.01,'duplicate_identity_guard_rejects':rejected,
                'boundary':'This violates episode regeneration; it is not a counterexample under the actual original sampler.'}}

if __name__=='__main__':print(json.dumps(diagnostics(),indent=2,sort_keys=True))
