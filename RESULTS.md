# Results ledger

## Verified representation evidence

- Simple Chain: elapsed clock certified; reward Brier loss 0.0900000 ->
  0.0000000149 while next-observation loss is zero for both programs.
- T-Maze: persistent initial cue selected from 19 programs after 2,048
  verification episodes; empirical paired gain 0.249949, LCB 0.101298 at a
  0.10 repair threshold.
- RockSample 5x5: last-rock-observation selected by price; Brier loss 0.250031
  -> 0.035538. Bayes log-odds is more accurate at 0.004679 but costs one extra
  code bit.
- Lifecycle: repair -> retirement -> receipt-backed restoration; 4 receipts;
  tampering rejected.

## Sealed v0.1 - failed

Five untouched T-Maze seeds, one million steps each:

| Method | Mean success | Good seeds |
|---|---:|---:|
| Current observation PPO | 51.028% | 0/5 |
| Fixed lag 11 PPO | 90.184% | 4/5 |
| Frame stack 12 PPO | 49.371% | 1/5 |
| TS persistent cue PPO | 79.786% | 3/5 |
| Public memory oracle | 100.000% | 5/5 |
| GRU PPO | 100.000% | 5/5 |

The primary claim failed. Artifact hash:
`c5e0c4bf3aedb8a305db293009c4aed27e67296b35313fb8044c23f75ed84865`.

## Confirmatory v0.2 - passed

Twenty new T-Maze seeds, one million steps each:

| Method | Parameters | Mean success | Seed SD | Good seeds |
|---|---:|---:|---:|---:|
| Current observation PPO | 5,861 | 50.195% | 1.051% | 0/20 |
| TS certified one-bit memory | 5,861 | 99.998% | 0.008% | 20/20 |
| Public memory oracle | 5,861 | 99.998% | 0.008% | 20/20 |
| GRU PPO | 8,837 | 91.326% | 24.338% | 17/20 |

All frozen correction gates passed. Artifact hash:
`5874d873c562a0c051efb02c48e8189bfc577a7f009c38f1bd1612a20daed517`.

## Secondary RockSample result

Three seeds at 500,000 steps:

| Method | Mean return |
|---|---:|
| Current observation | 9.983 |
| TS selected last observation | 14.543 |
| Bayes log-odds | 18.685 |
| Public full-state oracle | 18.300 |
| GRU | 27.519 |

This result is high variance and secondary. It exposes a useful obstruction:
minimum-price predictive sufficiency need not maximize downstream control.

## Mechanism ablations

- Greedy in-sample null rule: 199/200 false repairs.
- Held-out anytime gate: 0/200 false repairs.
- Unpriced tie: selects fixed lag 11; priced tie: selects persistent one-bit
  cue.
- Retirement avoids one of three memory-active epochs (3 carrier bit-epochs).
