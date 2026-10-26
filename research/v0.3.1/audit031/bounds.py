"""Conditional finite-head bounds and semantic deployment checks.

These are post-v0.3 corrections; no original frozen file is changed. Episode
identities catch accidental reuse, not simulator dependence or dishonest labels.
"""
import numpy as np
from tsasa.canonical import object_sha256
from tsasa.episode_cs import estimate_gain


def brier_bounds(baseline, candidate):
    base=np.asarray(baseline.probabilities,float);cand=np.asarray(candidate.probabilities,float)
    if any(not np.isfinite(p).all() or (p<0).any() or (p>1).any() for p in (base,cand)):
        raise ValueError('frozen probabilities must be finite in [0,1]')
    scores=[]
    for action in (0,1):
        for outcome in (0.,1.):
            scores.extend(((base[:,action,None]-outcome)**2-(cand[None,:,action]-outcome)**2).ravel())
    # Padding covers floating arithmetic without using any verification label.
    return float(min(scores)-1e-12),float(max(scores)+1e-12)


def gate(gains, *, score_bounds, delta, bits, episode_ids):
    values=np.asarray(gains,float)
    lo,hi=score_bounds
    if values.ndim!=1 or not np.isfinite(values).all() or not np.isfinite([lo,hi]).all() or lo>hi:
        raise ValueError('finite one-dimensional bounded scores required')
    if not 0<delta<1 or not isinstance(bits,int) or bits<1:
        raise ValueError('invalid confidence allocation')
    if len(episode_ids)!=len(values) or len(set(episode_ids))!=len(values):
        raise ValueError('distinct regenerated episode identities required')
    if (values<lo).any() or (values>hi).any():
        raise ValueError('score escaped frozen bounds')
    if len(values)<512:
        return {'decision':'wait','reason':'insufficient_episode_support','estimate':None}
    if lo==hi:
        decision='repair' if lo>.05 else 'retain' if hi<=.02 else 'wait'
        return {'decision':decision,'reason':'constant_frozen_score','estimate':{'episode_count':len(values),'empirical_gain':lo,'radius':0.,'lower_confidence_bound':lo,'upper_confidence_bound':hi}}
    estimate=estimate_gain(values,lower_bound=lo,upper_bound=hi,delta=delta,code_length_bits=bits,declared_probe_count=2)
    decision='repair' if estimate.lower_confidence_bound>.05 else 'retain' if estimate.upper_confidence_bound<=.02 else 'wait'
    return {'decision':decision,'reason':'frozen_head_range' if decision!='wait' else 'confidence_interval_intersects_decision_gap','estimate':estimate.as_dict()}


def first_gate(gains, *, score_bounds, delta, bits):
    n=len(gains)
    for count in [v for v in (512,1024,2048,4096,8192,16384,32768) if v<n]+[n]:
        decision=gate(gains[:count],score_bounds=score_bounds,delta=delta,bits=bits,episode_ids=range(count))
        if decision['decision']!='wait':break
    return decision


def selection_failures(data):
    failures=[]
    try:
        for trial in data['trials']:
            for role in ('constructed','declared'):
                for probe in ('prediction','control'):
                    rows=[r for r in trial['rows'] if r['role']==role and r[probe+'_decision']['decision']=='repair']
                    expected=min(rows,key=lambda r:(r['program']['bits'],r['program']['memory_bits'],r['program']['name'])) if rows else None
                    selected=trial['selections'][role+'_'+probe]
                    if object_sha256(selected,domain='selection')!=object_sha256(expected,domain='selection'):
                        failures.append('selection')
            for probe in ('prediction','control'):
                if trial[probe+'_selected']!=trial['selections']['constructed_'+probe]:failures.append('selection_alias')
    except (ValueError,TypeError,KeyError):failures.append('malformed_selection')
    return sorted(set(failures))
