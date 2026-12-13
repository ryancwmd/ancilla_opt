# Robustness of trained schedules: rounding vs decode

| benchmark | N | runs | rounding optimal, z0 = 0 | rounding optimal, all starts | decode optimal, z0 = 0 | decode optimal, all starts | rounding max excess J | decode max excess J | rounding misses outside +-15% band | decode misses outside band | decode exact evaluations (mean / max) | brute force evaluations (2^N) | v2 vs v1 (max |dr|, rounding) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| toy | 1 | 756 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0 | 0 | 2.0 / 2 | 2 | 1.1e-15, same |
| bench2 | 2 | 756 | 1.000 | 0.997 | 1.000 | 0.999 | 0.0120 | 0.0120 | 0 | 0 | 3.1 / 4 | 4 | 2.1e-17, same |
| chain6 | 6 | 756 | 0.988 | 0.988 | 0.988 | 0.988 | 0.0019 | 0.0019 | 0 | 0 | 7.1 / 8 | 64 | 3.1e-17, same |
| chain10 | 10 | 756 | 0.976 | 0.989 | 0.976 | 0.989 | 0.0178 | 0.0178 | 0 | 0 | 11.1 / 15 | 1024 | 2.2e-16, same |
| overlap8 | 8 | 756 | 0.881 | 0.938 | 0.988 | 0.992 | 0.1234 | 0.0036 | 25 | 0 | 12.6 / 34 | 256 | 1.3e-15, same |
| overlap9 | 9 | 756 | 0.869 | 0.927 | 0.964 | 0.966 | 0.0970 | 0.0030 | 24 | 0 | 12.5 / 29 | 512 | 3.3e-16, same |

Runs: 21 lam_a x 4 noise scales x 9 starts (z0 = 0, 5 seeded N(0, 1) starts, all +2, all -2, alternating +-2), 300 Adam steps, lr 0.1, beta 2 -> 20, lam_d = 0.01. "Optimal" counts ties with the brute-force argmin. decode = search.decode with K = 16 Bernoulli(r) samples (seed 0), then single-flip local search from the rounded d and from the best sample; its evaluations are distinct schedules scored exactly.

## Per noise scale (all starts)

| benchmark | s | runs | rounding optimal | decode optimal | rounding mean excess J | decode mean excess J | rounding max excess J | decode max excess J | decode mean evaluations | decode max evaluations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| toy | 0.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2.0 | 2 |
| toy | 0.5 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2.0 | 2 |
| toy | 1.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2.0 | 2 |
| toy | 2.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2.0 | 2 |
| bench2 | 0.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3.2 | 4 |
| bench2 | 0.5 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3.1 | 4 |
| bench2 | 1.0 | 189 | 0.989 | 0.995 | 0.0001 | 0.0001 | 0.0120 | 0.0120 | 3.1 | 4 |
| bench2 | 2.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3.1 | 4 |
| chain6 | 0.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 7.1 | 8 |
| chain6 | 0.5 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 7.0 | 8 |
| chain6 | 1.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 7.0 | 8 |
| chain6 | 2.0 | 189 | 0.952 | 0.952 | 0.0001 | 0.0001 | 0.0019 | 0.0019 | 7.0 | 8 |
| chain10 | 0.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 11.2 | 15 |
| chain10 | 0.5 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 11.0 | 12 |
| chain10 | 1.0 | 189 | 0.979 | 0.979 | 0.0004 | 0.0004 | 0.0178 | 0.0178 | 11.0 | 12 |
| chain10 | 2.0 | 189 | 0.979 | 0.979 | 0.0001 | 0.0001 | 0.0066 | 0.0066 | 11.1 | 15 |
| overlap8 | 0.0 | 189 | 0.841 | 1.000 | 0.0062 | 0.0000 | 0.0882 | 0.0000 | 14.3 | 34 |
| overlap8 | 0.5 | 189 | 0.952 | 1.000 | 0.0059 | 0.0000 | 0.1234 | 0.0000 | 11.9 | 33 |
| overlap8 | 1.0 | 189 | 0.958 | 0.968 | 0.0002 | 0.0001 | 0.0036 | 0.0036 | 12.5 | 29 |
| overlap8 | 2.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 11.7 | 27 |
| overlap9 | 0.0 | 189 | 0.810 | 0.958 | 0.0063 | 0.0001 | 0.0882 | 0.0030 | 14.2 | 29 |
| overlap9 | 0.5 | 189 | 0.952 | 0.952 | 0.0046 | 0.0000 | 0.0970 | 0.0005 | 11.8 | 24 |
| overlap9 | 1.0 | 189 | 0.952 | 0.952 | 0.0001 | 0.0001 | 0.0014 | 0.0014 | 11.9 | 19 |
| overlap9 | 2.0 | 189 | 0.995 | 1.000 | 0.0001 | 0.0000 | 0.0236 | 0.0000 | 12.1 | 23 |

## Miss types (all starts, all scales, default hyperparameters)

| benchmark | runs | rounding: joint_peak | rounding: single_flip_peak | rounding: same_peak | decode: joint_peak | decode: single_flip_peak | decode: same_peak |
| --- | --- | --- | --- | --- | --- | --- | --- |
| toy | 756 | 0 | 0 | 0 | 0 | 0 | 0 |
| bench2 | 756 | 2 | 0 | 0 | 1 | 0 | 0 |
| chain6 | 756 | 9 | 0 | 0 | 9 | 0 | 0 |
| chain10 | 756 | 8 | 0 | 0 | 8 | 0 | 0 |
| overlap8 | 756 | 1 | 20 | 26 | 0 | 0 | 6 |
| overlap9 | 756 | 1 | 9 | 45 | 0 | 0 | 26 |

joint_peak: brute force has a lower peak and differs in two or more decisions, so lowering the peak needs several gaps freed together and no single flip reaches it. single_flip_peak: the lower peak is one flip away. same_peak: equal peak, a different fidelity or depth trade-off.

## decode against its sample count K (all starts, all scales)

| benchmark | K | decode optimal | mean evaluations | max evaluations |
| --- | --- | --- | --- | --- |
| toy | 0 | 1.0000 | 2.0 | 2 |
| toy | 1 | 1.0000 | 2.0 | 2 |
| toy | 4 | 1.0000 | 2.0 | 2 |
| toy | 16 | 1.0000 | 2.0 | 2 |
| toy | 64 | 1.0000 | 2.0 | 2 |
| bench2 | 0 | 0.9974 | 3.0 | 3 |
| bench2 | 1 | 0.9974 | 3.0 | 3 |
| bench2 | 4 | 0.9987 | 3.0 | 4 |
| bench2 | 16 | 0.9987 | 3.1 | 4 |
| bench2 | 64 | 0.9987 | 3.1 | 4 |
| chain6 | 0 | 0.9881 | 7.0 | 7 |
| chain6 | 1 | 0.9881 | 7.0 | 7 |
| chain6 | 4 | 0.9881 | 7.0 | 7 |
| chain6 | 16 | 0.9881 | 7.1 | 8 |
| chain6 | 64 | 0.9881 | 7.1 | 9 |
| chain10 | 0 | 0.9894 | 11.0 | 11 |
| chain10 | 1 | 0.9894 | 11.0 | 20 |
| chain10 | 4 | 0.9894 | 11.0 | 12 |
| chain10 | 16 | 0.9894 | 11.1 | 15 |
| chain10 | 64 | 0.9894 | 11.4 | 20 |
| overlap8 | 0 | 0.9894 | 9.4 | 16 |
| overlap8 | 1 | 0.9894 | 10.9 | 28 |
| overlap8 | 4 | 0.9894 | 11.2 | 30 |
| overlap8 | 16 | 0.9921 | 12.6 | 34 |
| overlap8 | 64 | 1.0000 | 16.1 | 53 |
| overlap9 | 0 | 0.9643 | 10.4 | 18 |
| overlap9 | 1 | 0.9643 | 13.1 | 36 |
| overlap9 | 4 | 0.9722 | 13.4 | 36 |
| overlap9 | 16 | 0.9656 | 12.5 | 29 |
| overlap9 | 64 | 0.9696 | 14.2 | 38 |

K = 0 is rounding followed by local search alone.

## Rounding misses that free more gaps than brute force

| benchmark | s | start | lam_a | rounded d | brute-force d | excess J | surrogate prefers, final beta | surrogate prefers, true max | surrogate prefers, true max and depth | decode optimal | beta 5 -> 50 optimal (z0 = 0) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| overlap8 | 0.0 | zero | 0.1519 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 0.1801 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 0.2135 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 0.2531 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 0.3000 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.1519 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.1801 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.2135 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.2531 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.3000 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.1519 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.1801 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.2135 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.2531 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.3000 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 1.0 | zero | 0.1801 | 01001010 | 00000000 | 0.0036 | miss | miss | optimum | False | False |
| overlap8 | 1.0 | seed0 | 0.1801 | 01001010 | 00000000 | 0.0036 | miss | miss | optimum | False | False |
| overlap8 | 1.0 | seed1 | 0.1801 | 01001010 | 00000000 | 0.0036 | miss | miss | optimum | False | False |
| overlap8 | 1.0 | seed2 | 0.1801 | 01001010 | 00000000 | 0.0036 | miss | miss | optimum | False | False |
| overlap8 | 1.0 | seed3 | 0.1801 | 01001010 | 00000000 | 0.0036 | miss | miss | optimum | True | False |
| overlap8 | 1.0 | seed4 | 0.1801 | 01001010 | 00000000 | 0.0036 | miss | miss | optimum | False | False |
| overlap8 | 1.0 | plus2 | 0.1801 | 01001010 | 00000000 | 0.0036 | miss | miss | optimum | False | False |
| overlap8 | 1.0 | alt2 | 0.1801 | 01001010 | 00000000 | 0.0036 | miss | miss | optimum | True | False |
| overlap9 | 0.0 | zero | 0.0770 | 000100100 | 000000000 | 0.0400 | optimum | optimum | optimum | False | False |
| overlap9 | 0.0 | zero | 0.1519 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 0.1801 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 0.2135 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 0.2531 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 0.3000 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | seed0 | 0.0770 | 000100100 | 000000000 | 0.0400 | optimum | optimum | optimum | False | False |
| overlap9 | 0.0 | seed1 | 0.0770 | 010100100 | 000000000 | 0.0030 | miss | miss | optimum | False | False |
| overlap9 | 0.0 | seed1 | 0.2135 | 011100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | seed2 | 0.0770 | 101000100 | 000000000 | 0.0030 | miss | miss | optimum | False | False |
| overlap9 | 0.0 | seed3 | 0.0770 | 100100100 | 000000000 | 0.0030 | miss | miss | optimum | False | False |
| overlap9 | 0.0 | seed4 | 0.0770 | 011000100 | 000000000 | 0.0030 | miss | miss | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.0770 | 000100100 | 000000000 | 0.0400 | optimum | optimum | optimum | False | False |
| overlap9 | 0.0 | plus2 | 0.1519 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.1801 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.2135 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.2531 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.3000 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.0770 | 000100100 | 000000000 | 0.0400 | optimum | optimum | optimum | False | False |
| overlap9 | 0.0 | minus2 | 0.1519 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.1801 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.2135 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.2531 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.3000 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | alt2 | 0.0770 | 100100100 | 000000000 | 0.0030 | miss | miss | optimum | False | False |
| overlap9 | 0.5 | zero | 0.1801 | 000100100 | 000000000 | 0.0970 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | seed0 | 0.1801 | 000100100 | 000000000 | 0.0970 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | seed1 | 0.1801 | 000100100 | 000000000 | 0.0970 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | seed2 | 0.1801 | 000100100 | 000000000 | 0.0970 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | seed3 | 0.1801 | 000100100 | 000000000 | 0.0970 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | seed4 | 0.1801 | 000100100 | 000000000 | 0.0970 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | plus2 | 0.1801 | 000100100 | 000000000 | 0.0970 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | minus2 | 0.1801 | 000100100 | 000000000 | 0.0970 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | alt2 | 0.1801 | 000100100 | 000000000 | 0.0970 | optimum | optimum | optimum | False | False |
| overlap9 | 1.0 | zero | 0.1519 | 010100100 | 000000000 | 0.0014 | miss | miss | optimum | False | False |
| overlap9 | 1.0 | seed0 | 0.1519 | 010100100 | 000000000 | 0.0014 | miss | miss | optimum | False | False |
| overlap9 | 1.0 | seed1 | 0.1519 | 010100100 | 000000000 | 0.0014 | miss | miss | optimum | False | False |
| overlap9 | 1.0 | seed2 | 0.1519 | 010100100 | 000000000 | 0.0014 | miss | miss | optimum | False | False |
| overlap9 | 1.0 | seed3 | 0.1519 | 010100100 | 000000000 | 0.0014 | miss | miss | optimum | False | False |
| overlap9 | 1.0 | seed4 | 0.1519 | 010100100 | 000000000 | 0.0014 | miss | miss | optimum | False | False |
| overlap9 | 1.0 | plus2 | 0.1519 | 010100100 | 000000000 | 0.0014 | miss | miss | optimum | False | False |
| overlap9 | 1.0 | minus2 | 0.1519 | 010100100 | 000000000 | 0.0014 | miss | miss | optimum | False | False |
| overlap9 | 1.0 | alt2 | 0.1519 | 010100100 | 000000000 | 0.0014 | miss | miss | optimum | False | False |
| overlap9 | 2.0 | seed2 | 0.3000 | 011100100 | 010100100 | 0.0236 | optimum | optimum | optimum | True | True |

"Surrogate prefers" compares the training loss evaluated at the two discrete schedules: (1 - F_d) + lam_a * SmoothMax_beta(x(d)) + lam_d * sum_i d_i Delta_i, at beta = 20, with the true max, and with the true max and the exact depth (which then equals J).

## Hyperparameter grid (z0 = 0, optimal fraction over all benchmarks, scales and lam_a)

| beta schedule | learning rate | steps | rounding optimal | decode optimal |
| --- | --- | --- | --- | --- |
| 1 -> 10 | 0.03 | 100 | 0.933 | 0.992 |
| 1 -> 10 | 0.03 | 300 | 0.944 | 0.988 |
| 1 -> 10 | 0.03 | 1000 | 0.950 | 0.988 |
| 1 -> 10 | 0.1 | 100 | 0.942 | 0.986 |
| 1 -> 10 | 0.1 | 300 | 0.946 | 0.988 |
| 1 -> 10 | 0.1 | 1000 | 0.950 | 0.986 |
| 1 -> 10 | 0.3 | 100 | 0.933 | 0.980 |
| 1 -> 10 | 0.3 | 300 | 0.944 | 0.984 |
| 1 -> 10 | 0.3 | 1000 | 0.948 | 0.986 |
| 2 -> 20 | 0.03 | 100 | 0.942 | 0.990 |
| 2 -> 20 | 0.03 | 300 | 0.954 | 0.988 |
| 2 -> 20 | 0.03 | 1000 | 0.954 | 0.988 |
| 2 -> 20 | 0.1 | 100 | 0.956 | 0.990 |
| 2 -> 20 | 0.1 | 300 | 0.952 | 0.986 |
| 2 -> 20 | 0.1 | 1000 | 0.952 | 0.986 |
| 2 -> 20 | 0.3 | 100 | 0.944 | 0.988 |
| 2 -> 20 | 0.3 | 300 | 0.952 | 0.986 |
| 2 -> 20 | 0.3 | 1000 | 0.952 | 0.986 |
| 5 -> 50 | 0.03 | 100 | 0.942 | 0.976 |
| 5 -> 50 | 0.03 | 300 | 0.950 | 0.986 |
| 5 -> 50 | 0.03 | 1000 | 0.954 | 0.988 |
| 5 -> 50 | 0.1 | 100 | 0.954 | 0.990 |
| 5 -> 50 | 0.1 | 300 | 0.956 | 0.988 |
| 5 -> 50 | 0.1 | 1000 | 0.958 | 0.990 |
| 5 -> 50 | 0.3 | 100 | 0.958 | 0.990 |
| 5 -> 50 | 0.3 | 300 | 0.958 | 0.990 |
| 5 -> 50 | 0.3 | 1000 | 0.958 | 0.990 |

## Non-optimal rounding runs outside the +-15% band (default hyperparameters)

| benchmark | s | start | lam_a | rounding d | brute-force d | excess J |
| --- | --- | --- | --- | --- | --- | --- |
| overlap8 | 0.0 | zero | 0.1081 | 01000010 | 01001010 | 0.0681 |
| overlap8 | 0.0 | zero | 0.1282 | 01000010 | 01001010 | 0.0882 |
| overlap8 | 0.0 | zero | 0.1519 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 0.1801 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 0.2135 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 0.2531 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 0.3000 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed3 | 0.1081 | 01000010 | 01001010 | 0.0681 |
| overlap8 | 0.0 | seed3 | 0.2135 | 01011100 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed3 | 0.2531 | 01011100 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed3 | 0.3000 | 01011100 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.1081 | 01000010 | 01001010 | 0.0681 |
| overlap8 | 0.0 | plus2 | 0.1282 | 01000010 | 01001010 | 0.0882 |
| overlap8 | 0.0 | plus2 | 0.1519 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.1801 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.2135 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.2531 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.3000 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.1081 | 01000010 | 01001010 | 0.0681 |
| overlap8 | 0.0 | minus2 | 0.1282 | 01000010 | 01001010 | 0.0882 |
| overlap8 | 0.0 | minus2 | 0.1519 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.1801 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.2135 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.2531 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.3000 | 01011010 | 01001010 | 0.0200 |
| overlap9 | 0.0 | zero | 0.1081 | 000100100 | 010100100 | 0.0681 |
| overlap9 | 0.0 | zero | 0.1282 | 000100100 | 010100100 | 0.0882 |
| overlap9 | 0.0 | zero | 0.1519 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 0.1801 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 0.2135 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 0.2531 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 0.3000 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | seed1 | 0.2135 | 011100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 0.1081 | 000100100 | 010100100 | 0.0681 |
| overlap9 | 0.0 | plus2 | 0.1282 | 000100100 | 010100100 | 0.0882 |
| overlap9 | 0.0 | plus2 | 0.1519 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 0.1801 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 0.2135 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 0.2531 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 0.3000 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.1081 | 000100100 | 010100100 | 0.0681 |
| overlap9 | 0.0 | minus2 | 0.1282 | 000100100 | 010100100 | 0.0882 |
| overlap9 | 0.0 | minus2 | 0.1519 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.1801 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.2135 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.2531 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.3000 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | alt2 | 0.2531 | 101100100 | 010100100 | 0.0200 |
| overlap9 | 2.0 | seed2 | 0.3000 | 011100100 | 010100100 | 0.0236 |

## Non-optimal decode runs outside the +-15% band (default hyperparameters)

None.
