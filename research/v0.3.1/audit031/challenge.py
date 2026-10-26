"""Fresh instances with independently implemented labels and controlled failures."""
from dataclasses import asdict
import numpy as np
from research.construction import Batch,Program,grammar,baselines,fit,discover,evaluate,encode
from tsasa.canonical import object_sha256
from tsasa.episode_cs import validate_prefix_code_lengths
from tsasa.receipts import ReceiptChain,verify_chain_dict
from audit031.bounds import brier_bounds,first_gate

SCENARIOS=('parity','last','xor','triple','noisy20','noisy35','observed_noise','regime','within_switch','null','scarce','shortlist1','shortlist20')


def instance(seed,scenario):
    if scenario not in SCENARIOS:raise ValueError('unknown scenario')
    rng=np.random.default_rng(np.random.SeedSequence([seed,931]))
    return {'seed':seed,'scenario':scenario,'horizon':17 if seed<50000 else int(rng.choice([31,53,89])),
            'features':rng.permutation(3).tolist(),'goal_noise':.2 if scenario=='noisy20' else .35 if scenario=='noisy35' else 0.,
            'sensor_flip':.08 if scenario=='observed_noise' else 0.,'distractor_density':.4,
            'top_k':1 if scenario=='shortlist1' else 20 if scenario=='shortlist20' else 5}


def sample(spec,n,stream):
    if n<1 or stream not in (0,1,2):raise ValueError('invalid sample request')
    scenario=spec['scenario'];length=spec['horizon'];features=spec['features']
    rng=np.random.default_rng(np.random.SeedSequence([spec['seed'],SCENARIOS.index(scenario),stream,931]))
    d=spec['distractor_density']
    h=rng.choice(np.array([-1,0,1],np.int8),size=(n,length,3),p=[d/2,1-d,d/2])
    needed=3 if scenario=='triple' else 2 if scenario=='xor' else 1
    for f in features[:needed]:h[:,:,f]=rng.choice([-1,0,1],size=(n,length),p=[.12,.76,.12])
    h[:,-1]=0
    # Independent label implementation: no call to searched encode/Program here.
    target=np.zeros(n,np.int8)
    if scenario=='last':
        for time in range(length):
            values=h[:,time,features[0]]
            target=np.where(values!=0,values>0,target).astype(np.int8)
    else:
        for time in range(length):
            for f in features[:needed]:target ^= (h[:,time,f]>0).astype(np.int8)
    if spec['sensor_flip']:
        for f in features[:needed]:
            flip=rng.random((n,length))<spec['sensor_flip']
            h[:,:,f]=np.where(flip,np.where(h[:,:,f]>0,-1,1),h[:,:,f])
        h[:,-1]=0
    target ^= (rng.random(n)<spec['goal_noise']).astype(np.int8)
    if scenario=='null':target=rng.integers(0,2,n,dtype=np.int8)
    if scenario=='regime' and stream>0:target ^= 1
    if scenario=='within_switch':
        if stream==1:target[int(n*.75):] ^= 1
        if stream==2:target ^= 1
    actions=rng.integers(0,2,n,dtype=np.int8)
    return Batch(h,actions,(actions==target).astype(np.int8))


def reference_encode(program,history):
    if program.op=='xor':return reference_encode(program.children[0],history)^reference_encode(program.children[1],history)
    output=[]
    for trajectory in history:
        values=[int(row[program.feature]) for row in trajectory]
        if program.op=='initial':value=int(values[0]>0)
        elif program.op=='last':
            value=0
            for v in values:
                if v:value=int(v>0)
        elif program.op=='parity':
            value=0
            for v in values:value ^= int(v>0)
        elif program.op=='count2':
            count=0
            for v in values:count=min(2,count+int(v>0))
            value=int(count==2)
        else:
            index=len(values)-1-int(program.op[3:]);value=int(index>=0 and values[index]>0)
        output.append(value)
    return np.array(output,np.int64)


def run(scenario,*,seed,proposal_n=2048,verify_n=32768,evaluation_n=4096,delta=.00001):
    spec=instance(seed,scenario)
    proposal=sample(spec,proposal_n,0)
    chosen,shortlist=discover(proposal,top_k=spec['top_k'])
    declared=tuple(fit(p,proposal) for p in baselines());base=fit(Program('current'),proposal)
    validate_prefix_code_lengths([p.bits for p in grammar()+baselines()])
    frozen=[h.record() for h in (base,)+chosen+declared]
    chain=ReceiptChain()
    chain.append('proposal-frozen',{'heads':object_sha256(frozen,domain='AUDIT031-HEADS'),'proposal':proposal.digest})
    verification=sample(spec,verify_n,1);evaluation=sample(spec,evaluation_n,2)
    base_loss=(base.predictions(verification)-verification.outcomes)**2
    base_control=evaluate(base,verification)
    rows=[]
    for role,heads in (('constructed',chosen),('declared',declared)):
        for head in heads:
            loss=(head.predictions(verification)-verification.outcomes)**2
            gains=base_loss-loss
            bounds=brier_bounds(base,head)
            rows.append({'role':role,'program':head.program.record(),'brier_bounds':bounds,
                         'old_prediction':first_gate(gains,score_bounds=(-1.,1.),delta=delta,bits=head.program.bits),
                         'sharp_prediction':first_gate(gains,score_bounds=bounds,delta=delta,bits=head.program.bits),
                         'control':first_gate(evaluate(head,verification)-base_control,score_bounds=(-1.,1.),delta=delta,bits=head.program.bits),
                         'full_mean_gain':float(gains.mean()),'full_brier_loss':float(loss.mean()),
                         'evaluation_success':float(evaluate(head,evaluation).mean())})
    def choose(role,probe):
        candidates=[r for r in rows if r['role']==role and r[probe]['decision']=='repair']
        return min(candidates,key=lambda r:(r['program']['bits'],r['program']['memory_bits'],r['program']['name'])) if candidates else None
    selections={key:choose(role,probe) for key,role,probe in (
        ('old','constructed','old_prediction'),('sharp','constructed','sharp_prediction'),('control','constructed','control'),
        ('declared_old','declared','old_prediction'),('declared_sharp','declared','sharp_prediction'))}
    chain.append('verified',{'rows':object_sha256(rows,domain='AUDIT031-ROWS'),'verification':verification.digest})
    chain.append('evaluated',{'evaluation':evaluation.digest,'selections':object_sha256(selections,domain='AUDIT031-SELECTIONS')})
    data={'schema':'tsasa-audit031-trial','instance':spec,'seed':seed,'scenario':scenario,'delta':delta,
          'budgets':{'proposal':proposal_n,'verification':verify_n,'evaluation':evaluation_n},
          'public_hashes':[proposal.digest,verification.digest,evaluation.digest],
          'frozen_heads':frozen,'shortlist_hash':shortlist,'rows':rows,'selections':selections,
          'baseline_success':float(evaluate(base,evaluation).mean()),'receipt_chain':chain.as_dict()}
    data['sha256']=object_sha256(data,domain='AUDIT031-TRIAL')
    return data


def verify_trial(data):
    try:
        if data['sha256']!=object_sha256({k:v for k,v in data.items() if k!='sha256'},domain='AUDIT031-TRIAL'):return False
        if not verify_chain_dict(data['receipt_chain']):return False
        for key,role,probe in (('old','constructed','old_prediction'),('sharp','constructed','sharp_prediction'),('control','constructed','control'),('declared_old','declared','old_prediction'),('declared_sharp','declared','sharp_prediction')):
            rows=[r for r in data['rows'] if r['role']==role and r[probe]['decision']=='repair']
            expected=min(rows,key=lambda r:(r['program']['bits'],r['program']['memory_bits'],r['program']['name'])) if rows else None
            if data['selections'][key]!=expected:return False
        return True
    except (ValueError,KeyError,TypeError):return False
