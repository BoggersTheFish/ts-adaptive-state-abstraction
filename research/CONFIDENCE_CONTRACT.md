# Conditional construction and two-probe contract

Condition on the complete proposal data D. A finite grammar H and fixed code
lengths are declared before D. For each h, D determines at most one frozen
reward head and deterministic greedy terminal policy. The shortlist S(D) may be
arbitrarily overfit to D, but MUST NOT see verification or evaluation episodes.
All models and policies are fixed before verification stream generation.

Given D, the fresh episodes are independent draws from the scenario's fixed law.
For each h and probe c in {Brier gain, policy success gain}, Z_i is in [-1,1].
The original conditional Hoeffding argument applies with C_h=2. Use the actual
entire-grammar code length, not a post-selection uniform price of five programs.
Union over n with weights 1/[n(n+1)], both probes, and all programs gives failure
probability at most delta_run. This conditional statement holds for every D;
integration over D gives the same unconditional guarantee. Unqueried candidates
need not be evaluated. Union across R seed/scenario runs with delta_run=.01/R
bounds any false probe certification in this declared experiment by .01.

Kraft lengths: 24 atoms at 8 bits, 276 XOR compositions at 17 bits, and 17 adapted
declared-family baselines at 8 bits. Mass = 41/256 + 276/131072 < 1. These are
valid assignable prefix lengths by Kraft's theorem, not a claim that the Python
source is compressed to 8 bits. Memory register cost is separately reported:
initial/last/parity each 1, bounded count 2, lag k uses k binary registers, XOR
uses the sum of operands (an upper bound); vector history uses 6 bits per frame.

The first non-wait certificate is reported at frozen checkpoints. All final
metrics use the full sample. A retain certificate rules out an advantage of THAT
frozen head/policy under THAT episode law; it cannot certify that memory is
universally unnecessary or that no refitted policy could use it. A repair
certificate is relative to the frozen current-observation table only. Selection
among certified programs is by price, register cost, then name. There is NO
certificate of superiority over the declared-family selected program; that is
a distinct seed-level empirical comparison.

Control scores here are valid because the simulator has a binary terminal
choice and complementary potential rewards: the episode goal (including noise)
is fixed before action; reward(a)=1[a=goal]. Replaying the other action as 1-r
is exact in this simulator. Policies see public history only. This estimator
must not be reused for arbitrary RockSample actions, stochastic rewards without
shared goal coupling, multi-step policies, or unknown reward laws. No general
value-loss theorem or new POMDP control guarantee is established.

Average conditional gains need not predict future regimes. Misleading-history
experiments deliberately shift a proposal correlation; the fresh verifier may
reject a frozen shortcut. A new fitting round, regime, or additional probe
requires new allocated error budget; receipt identity alone does not restore a
certificate. New online adaptation/retirement is not implemented in this cycle.
The original separately tested lifecycle is retained unchanged.
