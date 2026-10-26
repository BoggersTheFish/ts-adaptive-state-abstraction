"""Bounded history-program construction with independent episode certification.

Encoders consume public signed histories only. Binary terminal rewards have
complementary potential outcomes, enabling exact paired policy evaluation on
fresh episodes. This is a controlled task assumption, not a general off-policy
estimator. No original TSASA release files are changed.
"""
from dataclasses import dataclass, asdict
from hashlib import sha256
from itertools import combinations
import numpy as np
from tsasa.canonical import object_sha256
from tsasa.episode_cs import triage_repair, validate_prefix_code_lengths
from tsasa.receipts import ReceiptChain, verify_chain_dict

OPS = ('initial', 'last', 'parity', 'count2', 'lag1', 'lag2', 'lag4', 'lag11')
SCENARIOS = ('initial', 'last', 'parity', 'xor', 'noisy', 'null', 'misleading', 'scarce', 'count2')


@dataclass(frozen=True)
class Program:
    op: str
    feature: int = 0
    children: tuple = ()

    def __post_init__(self):
        if self.op not in OPS + ('xor', 'current', 'initial_vector', 'lag_vector'):
            raise ValueError('unknown operator')
        if self.op in OPS and self.feature not in range(3):
            raise ValueError('feature out of bounds')
        if self.op == 'xor' and (len(self.children) != 2 or any(p.op not in OPS for p in self.children)):
            raise ValueError('XOR requires exactly two atomic programs')
        if self.op != 'xor' and self.children:
            raise ValueError('only XOR has children')
        if self.op == 'lag_vector' and self.feature not in range(1, 17):
            raise ValueError('baseline lag out of bounds')

    @property
    def name(self):
        if self.op == 'xor':
            return 'xor(' + ','.join(p.name for p in self.children) + ')'
        return f'{self.op}:{self.feature}'

    @property
    def bits(self):
        return 17 if self.op == 'xor' else 8

    @property
    def memory_bits(self):
        # Logical streaming registers, excluding shared public input/action.
        if self.op == 'xor':
            return sum(p.memory_bits for p in self.children)
        if self.op == 'current':
            return 0
        if self.op == 'count2':
            return 2
        if self.op == 'initial_vector':
            return 6
        if self.op == 'lag_vector':
            return 6 * self.feature
        if self.op.startswith('lag'):
            return int(self.op[3:])
        return 1

    @property
    def states(self):
        return 27 if self.op in ('initial_vector', 'lag_vector') else 2

    def record(self):
        return {'name': self.name, 'bits': self.bits, 'memory_bits': self.memory_bits,
                'syntax': asdict(self)}


def grammar():
    atoms = tuple(Program(op, f) for op in OPS for f in range(3))
    return atoms + tuple(Program('xor', children=pair) for pair in combinations(atoms, 2))


def baselines():
    return (Program('initial_vector'),) + tuple(Program('lag_vector', lag) for lag in range(1, 17))


def encode(program, history):
    h = np.asarray(history)
    if h.ndim != 3 or h.shape[2] != 3 or h.shape[1] < 1 or not np.isin(h, [-1, 0, 1]).all():
        raise ValueError('history must be nonempty [episodes,time,3] signed public symbols')
    if program.op == 'xor':
        return encode(program.children[0], h) ^ encode(program.children[1], h)
    if program.op == 'current':
        return np.zeros(len(h), dtype=np.int64)
    if program.op in ('initial_vector', 'lag_vector'):
        index = 0 if program.op == 'initial_vector' else h.shape[1] - 1 - program.feature
        values = h[:, index, :] + 1 if index >= 0 else np.ones((len(h), 3), dtype=np.int8)
        return (values @ np.array([1, 3, 9])).astype(np.int64)
    values = h[:, :, program.feature]
    if program.op == 'initial':
        return (values[:, 0] > 0).astype(np.int64)
    if program.op == 'last':
        positions = np.where(values != 0, np.arange(h.shape[1]), -1).max(axis=1)
        return ((positions >= 0) & (values[np.arange(len(h)), np.maximum(positions, 0)] > 0)).astype(np.int64)
    if program.op == 'parity':
        return ((values > 0).sum(axis=1) % 2).astype(np.int64)
    if program.op == 'count2':
        return ((values > 0).sum(axis=1) >= 2).astype(np.int64)
    index = h.shape[1] - 1 - int(program.op[3:])
    return (values[:, index] > 0).astype(np.int64) if index >= 0 else np.zeros(len(h), dtype=np.int64)


@dataclass(frozen=True)
class Batch:
    history: np.ndarray
    actions: np.ndarray
    outcomes: np.ndarray

    @property
    def digest(self):
        digest = sha256(b'TSASA-CONSTRUCTION-PUBLIC-v1\0')
        for array in (self.history, self.actions, self.outcomes):
            digest.update(str(array.shape).encode() + b'\0')
            digest.update(np.asarray(array, dtype=np.int8).tobytes())
        return digest.hexdigest()


def sample(scenario, *, n, seed, stream):
    if scenario not in SCENARIOS or n < 1 or seed < 0 or stream not in (0, 1, 2):
        raise ValueError('invalid scenario, sample count or stream')
    rng = np.random.default_rng(np.random.SeedSequence([seed, SCENARIOS.index(scenario), stream]))
    length = 24
    h = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(n, length, 3), p=[.15, .7, .15])
    h[:, -1, :] = 0  # common public decision symbol
    if scenario == 'initial':
        h[:, :, 0] = 0
        h[:, 0, 0] = rng.choice([-1, 1], size=n)
        target = (h[:, 0, 0] > 0).astype(np.int8)
    elif scenario in ('last', 'misleading'):
        h[:, 0, 0] = 0  # initial memory cannot solve late events
        target = encode(Program('last', 0), h)
    elif scenario == 'count2':
        h[:, :, 0] = (rng.random((n, length)) < .04).astype(np.int8)
        h[:, -1, 0] = 0
        target = encode(Program('count2', 0), h)
    elif scenario == 'xor':
        target = encode(Program('last', 0), h) ^ encode(Program('parity', 1), h)
    else:
        target = encode(Program('parity', 0), h)
    if scenario == 'noisy':
        target = target ^ (rng.random(n) < .2)
    if scenario == 'null':
        target = rng.integers(0, 2, size=n)
    if scenario == 'misleading':
        h[:, :, 2] = 0
        h[:, 0, 2] = (2 * target - 1) if stream == 0 else rng.choice([-1, 1], size=n)
    actions = rng.integers(0, 2, size=n, dtype=np.int8)
    return Batch(h, actions, (actions == target).astype(np.int8))


@dataclass(frozen=True)
class Head:
    program: Program
    probabilities: tuple

    def predictions(self, batch):
        return np.asarray(self.probabilities)[encode(self.program, batch.history), batch.actions]

    def actions(self, batch):
        return np.asarray(self.probabilities).argmax(axis=1)[encode(self.program, batch.history)]

    def record(self):
        return {'program': self.program.record(), 'probabilities': self.probabilities}


def fit(program, batch):
    states = encode(program, batch.history)
    cell = states * 2 + batch.actions
    totals = np.bincount(cell, minlength=program.states * 2)
    positives = np.bincount(cell, weights=batch.outcomes, minlength=program.states * 2)
    probabilities = ((positives + .5) / (totals + 1)).reshape(program.states, 2)
    return Head(program, tuple(tuple(float(p) for p in row) for row in probabilities))


def discover(proposal, top_k=5):
    if not 1 <= top_k <= len(grammar()):
        raise ValueError('invalid shortlist size')
    heads = [fit(p, proposal) for p in grammar()]
    heads.sort(key=lambda h: (float(np.mean((h.predictions(proposal) - proposal.outcomes) ** 2)),
                              h.program.bits, h.program.memory_bits, h.program.name))
    selected = tuple(heads[:top_k])
    return selected, object_sha256([h.record() for h in selected], domain='TSASA-CONSTRUCTION-FROZEN-v1')


def evaluate(head, batch):
    # Replay both terminal actions under the simulator's complementary reward law.
    target = np.where(batch.outcomes == 1, batch.actions, 1 - batch.actions)
    return (head.actions(batch) == target).astype(float)


def _decision(gains, bits, delta):
    maximum = len(gains)
    checkpoints = [n for n in (512, 1024, 2048, 4096, 8192, 16384) if n < maximum] + [maximum]
    for n in checkpoints:
        decision = triage_repair(gains[:n], lower_bound=-1., upper_bound=1., delta=delta,
                                 code_length_bits=bits, declared_probe_count=2,
                                 retain_tolerance=.02, repair_tolerance=.05, minimum_episodes=512)
        if decision.decision != 'wait':
            break
    return decision.as_dict()


def run_trial(scenario, *, seed, proposal_n=2048, verify_n=32768, evaluation_n=8192, delta=.01):
    family = grammar() + baselines()
    validate_prefix_code_lengths([p.bits for p in family])
    proposal = sample(scenario, n=proposal_n, seed=seed, stream=0)
    chosen, frozen_hash = discover(proposal)
    base = fit(Program('current'), proposal)
    inherited = tuple(fit(p, proposal) for p in baselines())
    # These objects are immutable and fully fixed before verification generation.
    frozen = {'shortlist': [h.record() for h in chosen], 'baseline': base.record(),
              'declared': [h.record() for h in inherited]}
    verification = sample(scenario, n=verify_n, seed=seed, stream=1)
    evaluation = sample(scenario, n=evaluation_n, seed=seed, stream=2)
    base_loss = (base.predictions(verification) - verification.outcomes) ** 2
    base_control = evaluate(base, verification)
    rows = []
    for role, heads in (('constructed', chosen), ('declared', inherited)):
        for head in heads:
            loss = (head.predictions(verification) - verification.outcomes) ** 2
            control = evaluate(head, verification)
            rows.append({'role': role, 'program': head.program.record(),
                         'prediction_decision': _decision(base_loss - loss, head.program.bits, delta),
                         'control_decision': _decision(control - base_control, head.program.bits, delta),
                         'brier_loss': float(loss.mean()), 'verification_success': float(control.mean()),
                         'evaluation_success': float(evaluate(head, evaluation).mean())})
    def select(role, probe):
        candidates = [r for r in rows if r['role'] == role and r[probe + '_decision']['decision'] == 'repair']
        return min(candidates, key=lambda r: (r['program']['bits'], r['program']['memory_bits'], r['program']['name'])) if candidates else None
    selected = {f'{role}_{probe}': select(role, probe) for role in ('constructed', 'declared') for probe in ('prediction', 'control')}
    chain = ReceiptChain()
    chain.append('proposal-frozen-before-verification', {'proposal_hash': proposal.digest,
                 'shortlist_hash': frozen_hash, 'heads_hash': object_sha256(frozen, domain='TSASA-CONSTRUCTION-HEADS-v1')})
    chain.append('independent-verification', {'verification_hash': verification.digest,
                 'rows_hash': object_sha256(rows, domain='TSASA-CONSTRUCTION-ROWS-v1')})
    chain.append('independent-policy-evaluation', {'evaluation_hash': evaluation.digest})
    result = {'schema': 'tsasa-construction-trial-v1', 'scenario': scenario, 'seed': seed,
              'budgets': {'proposal': proposal_n, 'verification': verify_n, 'evaluation': evaluation_n},
              'delta': delta, 'shortlist_hash': frozen_hash, 'frozen': frozen,
              'public_hashes': [proposal.digest, verification.digest, evaluation.digest],
              'baseline_brier_loss': float(base_loss.mean()),
              'baseline_evaluation_success': float(evaluate(base, evaluation).mean()),
              'rows': rows, 'selections': selected,
              'prediction_selected': selected['constructed_prediction'],
              'control_selected': selected['constructed_control'], 'receipt_chain': chain.as_dict()}
    result['sha256'] = object_sha256(result, domain='TSASA-CONSTRUCTION-TRIAL-v1')
    return result


def verify_trial(result):
    try:
        return (result['sha256'] == object_sha256({k: v for k, v in result.items() if k != 'sha256'},
                                                domain='TSASA-CONSTRUCTION-TRIAL-v1')
                and verify_chain_dict(result['receipt_chain']))
    except (KeyError, TypeError, ValueError):
        return False
