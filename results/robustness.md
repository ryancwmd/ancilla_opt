# Robustness of trained schedules: rounding vs decode

| benchmark | N | runs | rounding optimal, z0 = 0 | rounding optimal, all starts | decode optimal, z0 = 0 | decode optimal, all starts | rounding max excess J | decode max excess J | rounding misses outside +-15% band | decode misses outside band | decode exact evaluations (mean / max) | brute force evaluations (2^N) | v2 vs v1 (max |dr|, rounding) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| toy | 1 | 756 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0 | 0 | 2.0 / 2 | 2 | 2.2e-16, same |
| bench2 | 2 | 756 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0 | 0 | 3.1 / 4 | 4 | 1.5e-16, same |
| chain6 | 6 | 756 | 0.988 | 0.988 | 1.000 | 1.000 | 0.3191 | 0.0000 | 0 | 0 | 7.1 / 15 | 64 | 6.2e-17, same |
| chain10 | 10 | 756 | 0.893 | 0.893 | 0.976 | 0.974 | 0.2871 | 0.2780 | 61 | 8 | 12.1 / 27 | 1024 | 9.4e-17, same |
| overlap8 | 8 | 756 | 0.798 | 0.853 | 0.988 | 0.988 | 0.2374 | 0.0067 | 92 | 0 | 15.0 / 43 | 256 | 1.2e-16, same |
| overlap9 | 9 | 756 | 0.762 | 0.847 | 0.988 | 0.995 | 0.2946 | 0.0277 | 92 | 0 | 14.3 / 38 | 512 | 1.4e-16, same |

Runs: 21 lam_a x 4 noise scales x 9 starts (z0 = 0, 5 seeded N(0, 1) starts, all +2, all -2, alternating +-2), 300 Adam steps, lr 0.1, beta 2 -> 20, lam_d = 0.01, fidelity loss -log F. "Optimal" counts ties with the brute-force argmin. decode = search.decode with K = 16 Bernoulli(r) samples (seed 0), then single-flip local search from the rounded d and from the best sample; its evaluations are distinct schedules scored exactly.

## Per noise scale (all starts)

| benchmark | s | runs | rounding optimal | decode optimal | rounding mean excess J | decode mean excess J | rounding max excess J | decode max excess J | decode mean evaluations | decode max evaluations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| toy | 0.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2.0 | 2 |
| toy | 0.5 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2.0 | 2 |
| toy | 1.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2.0 | 2 |
| toy | 2.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2.0 | 2 |
| bench2 | 0.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3.1 | 4 |
| bench2 | 0.5 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3.1 | 4 |
| bench2 | 1.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3.1 | 4 |
| bench2 | 2.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3.2 | 4 |
| chain6 | 0.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 7.1 | 8 |
| chain6 | 0.5 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 7.0 | 8 |
| chain6 | 1.0 | 189 | 0.952 | 1.000 | 0.0118 | 0.0000 | 0.3191 | 0.0000 | 7.4 | 15 |
| chain6 | 2.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 7.0 | 8 |
| chain10 | 0.0 | 189 | 0.974 | 0.979 | 0.0000 | 0.0000 | 0.0014 | 0.0014 | 11.7 | 27 |
| chain10 | 0.5 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 11.1 | 13 |
| chain10 | 1.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 11.1 | 13 |
| chain10 | 2.0 | 189 | 0.598 | 0.915 | 0.0140 | 0.0098 | 0.2871 | 0.2780 | 14.6 | 21 |
| overlap8 | 0.0 | 189 | 0.608 | 0.958 | 0.0111 | 0.0003 | 0.1014 | 0.0067 | 18.8 | 43 |
| overlap8 | 0.5 | 189 | 0.810 | 1.000 | 0.0235 | 0.0000 | 0.2374 | 0.0000 | 16.3 | 34 |
| overlap8 | 1.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 13.5 | 28 |
| overlap8 | 2.0 | 189 | 0.995 | 0.995 | 0.0000 | 0.0000 | 0.0062 | 0.0062 | 11.2 | 21 |
| overlap9 | 0.0 | 189 | 0.720 | 1.000 | 0.0080 | 0.0000 | 0.0685 | 0.0000 | 17.0 | 38 |
| overlap9 | 0.5 | 189 | 0.714 | 0.979 | 0.0332 | 0.0006 | 0.2467 | 0.0277 | 15.1 | 31 |
| overlap9 | 1.0 | 189 | 0.952 | 1.000 | 0.0140 | 0.0000 | 0.2946 | 0.0000 | 12.9 | 23 |
| overlap9 | 2.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 12.0 | 19 |

## Miss types (all starts, all scales, default hyperparameters)

| benchmark | runs | rounding: joint_peak | rounding: single_flip_peak | rounding: same_peak | decode: joint_peak | decode: single_flip_peak | decode: same_peak |
| --- | --- | --- | --- | --- | --- | --- | --- |
| toy | 756 | 0 | 0 | 0 | 0 | 0 | 0 |
| bench2 | 756 | 0 | 0 | 0 | 0 | 0 | 0 |
| chain6 | 756 | 2 | 7 | 0 | 0 | 0 | 0 |
| chain10 | 756 | 7 | 0 | 74 | 6 | 0 | 14 |
| overlap8 | 756 | 1 | 14 | 96 | 1 | 0 | 8 |
| overlap9 | 756 | 1 | 26 | 89 | 0 | 0 | 4 |

joint_peak: brute force has a lower peak and differs in two or more decisions, so lowering the peak needs several gaps freed together and no single flip reaches it. single_flip_peak: the lower peak is one flip away. same_peak: equal peak, a different fidelity or depth trade-off.

## decode against its sample count K (all starts, all scales)

| benchmark | K | decode optimal | mean evaluations | max evaluations |
| --- | --- | --- | --- | --- |
| toy | 0 | 1.0000 | 2.0 | 2 |
| toy | 1 | 1.0000 | 2.0 | 2 |
| toy | 4 | 1.0000 | 2.0 | 2 |
| toy | 16 | 1.0000 | 2.0 | 2 |
| toy | 64 | 1.0000 | 2.0 | 2 |
| bench2 | 0 | 1.0000 | 3.0 | 3 |
| bench2 | 1 | 1.0000 | 3.0 | 3 |
| bench2 | 4 | 1.0000 | 3.0 | 4 |
| bench2 | 16 | 1.0000 | 3.1 | 4 |
| bench2 | 64 | 1.0000 | 3.1 | 4 |
| chain6 | 0 | 0.9974 | 7.0 | 12 |
| chain6 | 1 | 0.9974 | 7.4 | 20 |
| chain6 | 4 | 0.9974 | 7.1 | 17 |
| chain6 | 16 | 1.0000 | 7.1 | 15 |
| chain6 | 64 | 1.0000 | 7.2 | 15 |
| chain10 | 0 | 0.9722 | 11.9 | 20 |
| chain10 | 1 | 0.9722 | 12.6 | 39 |
| chain10 | 4 | 0.9722 | 12.1 | 34 |
| chain10 | 16 | 0.9735 | 12.1 | 27 |
| chain10 | 64 | 0.9775 | 12.5 | 39 |
| overlap8 | 0 | 0.9881 | 10.1 | 28 |
| overlap8 | 1 | 0.9881 | 12.7 | 38 |
| overlap8 | 4 | 0.9881 | 12.8 | 36 |
| overlap8 | 16 | 0.9881 | 15.0 | 43 |
| overlap8 | 64 | 0.9934 | 20.0 | 60 |
| overlap9 | 0 | 0.9934 | 11.3 | 25 |
| overlap9 | 1 | 0.9947 | 14.7 | 41 |
| overlap9 | 4 | 1.0000 | 14.9 | 36 |
| overlap9 | 16 | 0.9947 | 14.3 | 38 |
| overlap9 | 64 | 1.0000 | 17.6 | 49 |

K = 0 is rounding followed by local search alone.

## Rounding misses that free more gaps than brute force

| benchmark | s | start | lam_a | rounded d | brute-force d | excess J | surrogate prefers, final beta | surrogate prefers, true max | surrogate prefers, true max and depth | decode optimal | beta 5 -> 50 optimal (z0 = 0) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chain10 | 2.0 | zero | 0.3131 | 1010101011 | 0000000000 | 0.0573 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | zero | 0.4081 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | zero | 0.5318 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | zero | 0.6931 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | zero | 0.9034 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | zero | 1.1774 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | zero | 1.5345 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | zero | 2.0000 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed0 | 0.3131 | 1010101011 | 0000000000 | 0.0573 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | seed0 | 0.4081 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed0 | 0.5318 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed0 | 0.6931 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed0 | 0.9034 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed0 | 1.1774 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed0 | 1.5345 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed0 | 2.0000 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed1 | 0.2402 | 1010101011 | 0000000000 | 0.1301 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | seed1 | 0.3131 | 1010101011 | 0000000000 | 0.0573 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | seed1 | 0.4081 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed1 | 0.5318 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed1 | 0.6931 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed1 | 0.9034 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed1 | 1.1774 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed1 | 1.5345 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed1 | 2.0000 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed2 | 0.2402 | 1010101011 | 0000000000 | 0.1301 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | seed2 | 0.3131 | 1010101011 | 0000000000 | 0.0573 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | seed2 | 0.4081 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed2 | 0.5318 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed2 | 0.6931 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed2 | 0.9034 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed2 | 1.1774 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed2 | 1.5345 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed2 | 2.0000 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed3 | 0.3131 | 1010101010 | 0000000000 | 0.0482 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | seed3 | 0.4081 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed3 | 0.5318 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed3 | 0.6931 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed3 | 0.9034 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed3 | 1.1774 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed3 | 1.5345 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed3 | 2.0000 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed4 | 0.5318 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed4 | 0.6931 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed4 | 0.9034 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed4 | 1.1774 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed4 | 1.5345 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed4 | 2.0000 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | plus2 | 0.0639 | 0000000010 | 0000000000 | 0.1493 | optimum | optimum | optimum | True | True |
| chain10 | 2.0 | plus2 | 0.0833 | 1010101011 | 0000000000 | 0.2871 | optimum | optimum | optimum | False | True |
| chain10 | 2.0 | plus2 | 0.1085 | 1010101011 | 0000000000 | 0.2619 | optimum | optimum | optimum | False | True |
| chain10 | 2.0 | plus2 | 0.1414 | 1010101011 | 0000000000 | 0.2290 | optimum | optimum | optimum | False | True |
| chain10 | 2.0 | plus2 | 0.1843 | 1010101011 | 0000000000 | 0.1861 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | plus2 | 0.2402 | 1010101011 | 0000000000 | 0.1301 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | plus2 | 0.3131 | 1010101011 | 0000000000 | 0.0573 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | plus2 | 0.4081 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | plus2 | 0.5318 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | plus2 | 0.6931 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | plus2 | 0.9034 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | plus2 | 1.1774 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | plus2 | 1.5345 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | plus2 | 2.0000 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | minus2 | 0.9034 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | minus2 | 1.1774 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | minus2 | 1.5345 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | minus2 | 2.0000 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | alt2 | 0.3131 | 1010101011 | 0000000000 | 0.0573 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | alt2 | 0.4081 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | alt2 | 0.5318 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | alt2 | 0.6931 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | alt2 | 0.9034 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | alt2 | 1.1774 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | alt2 | 1.5345 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | alt2 | 2.0000 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| overlap8 | 0.0 | zero | 0.0833 | 01000010 | 00000000 | 0.0500 | optimum | optimum | optimum | False | False |
| overlap8 | 0.0 | zero | 0.1843 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 0.2402 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 0.3131 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 0.4081 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 0.5318 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 0.6931 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 0.9034 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 1.1774 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 1.5345 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 2.0000 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed0 | 0.0833 | 01010010 | 00000000 | 0.0067 | miss | miss | optimum | False | False |
| overlap8 | 0.0 | seed1 | 0.0833 | 01001010 | 00000000 | 0.0067 | miss | miss | optimum | False | False |
| overlap8 | 0.0 | seed1 | 0.4081 | 01001110 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed1 | 0.5318 | 01001110 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed1 | 0.6931 | 01001110 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed1 | 0.9034 | 01001110 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed1 | 1.1774 | 01001110 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed1 | 1.5345 | 01001110 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed1 | 2.0000 | 01001110 | 01001010 | 0.0200 | miss | optimum | optimum | True | False |
| overlap8 | 0.0 | seed2 | 0.0833 | 01001000 | 00000000 | 0.0600 | optimum | optimum | optimum | False | False |
| overlap8 | 0.0 | seed2 | 0.5318 | 01001110 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed2 | 0.6931 | 11001110 | 01001010 | 0.0400 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed2 | 0.9034 | 11001110 | 01001010 | 0.0400 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed2 | 1.1774 | 11001110 | 01001010 | 0.0400 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed2 | 1.5345 | 11001110 | 01001010 | 0.0400 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed2 | 2.0000 | 11001110 | 01001010 | 0.0400 | miss | optimum | optimum | True | False |
| overlap8 | 0.0 | seed3 | 0.0833 | 10000010 | 00000000 | 0.0500 | optimum | optimum | optimum | False | False |
| overlap8 | 0.0 | seed4 | 0.0833 | 01010010 | 00000000 | 0.0067 | miss | miss | optimum | False | False |
| overlap8 | 0.0 | plus2 | 0.0833 | 00000010 | 00000000 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.1414 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.1843 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.2402 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.3131 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.4081 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.5318 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.6931 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.9034 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 1.1774 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 1.5345 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 2.0000 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.0833 | 01000010 | 00000000 | 0.0500 | optimum | optimum | optimum | False | False |
| overlap8 | 0.0 | minus2 | 0.1414 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.1843 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.2402 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.3131 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.4081 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.5318 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.6931 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.9034 | 01011110 | 01001010 | 0.0400 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 1.1774 | 11011110 | 01001010 | 0.0600 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 1.5345 | 11011110 | 01001010 | 0.0600 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 2.0000 | 11011110 | 01001010 | 0.0600 | miss | optimum | optimum | True | False |
| overlap8 | 0.0 | alt2 | 0.0833 | 10001010 | 00000000 | 0.0067 | miss | miss | optimum | False | False |
| overlap8 | 0.5 | zero | 1.1774 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | zero | 1.5345 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | zero | 2.0000 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | seed0 | 1.1774 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | seed0 | 1.5345 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | seed0 | 2.0000 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | seed1 | 1.1774 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | seed1 | 1.5345 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | seed1 | 2.0000 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | seed2 | 1.1774 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | seed2 | 1.5345 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | seed2 | 2.0000 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | seed3 | 1.1774 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | seed3 | 1.5345 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | seed3 | 2.0000 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | seed4 | 1.1774 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | seed4 | 1.5345 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | seed4 | 2.0000 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | plus2 | 1.1774 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | plus2 | 1.5345 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | plus2 | 2.0000 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | minus2 | 1.1774 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | minus2 | 1.5345 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | minus2 | 2.0000 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | alt2 | 1.1774 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | alt2 | 1.5345 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap8 | 0.5 | alt2 | 2.0000 | 01011010 | 01001010 | 0.0856 | optimum | optimum | optimum | True | True |
| overlap9 | 0.0 | zero | 0.1414 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 0.1843 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 0.2402 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 0.3131 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 0.4081 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 0.5318 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 0.6931 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 0.9034 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 1.1774 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 1.5345 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 2.0000 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | seed0 | 0.6931 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | seed0 | 0.9034 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | seed0 | 1.1774 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | seed0 | 1.5345 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | seed0 | 2.0000 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.1414 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.1843 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.2402 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.3131 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.4081 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.5318 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.6931 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.9034 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 1.1774 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 1.5345 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 2.0000 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.1414 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.1843 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.2402 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.3131 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.4081 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.5318 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.6931 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.9034 | 111100100 | 010100100 | 0.0400 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 1.1774 | 111100100 | 010100100 | 0.0400 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 1.5345 | 111100100 | 010100100 | 0.0400 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 2.0000 | 111100100 | 010100100 | 0.0400 | optimum | optimum | optimum | True | False |
| overlap9 | 0.5 | zero | 0.3131 | 000100100 | 000000000 | 0.1794 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | zero | 0.9034 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | zero | 1.1774 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | zero | 1.5345 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | zero | 2.0000 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed0 | 0.3131 | 000000100 | 000000000 | 0.0950 | optimum | optimum | optimum | True | False |
| overlap9 | 0.5 | seed0 | 0.9034 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed0 | 1.1774 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed0 | 1.5345 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed0 | 2.0000 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed1 | 0.3131 | 000000100 | 000000000 | 0.0950 | optimum | optimum | optimum | True | False |
| overlap9 | 0.5 | seed1 | 0.9034 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed1 | 1.1774 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed1 | 1.5345 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed1 | 2.0000 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed2 | 0.3131 | 000100100 | 000000000 | 0.1794 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | seed2 | 0.9034 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed2 | 1.1774 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed2 | 1.5345 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed2 | 2.0000 | 111100100 | 010100100 | 0.1544 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed3 | 0.3131 | 000000100 | 000000000 | 0.0950 | optimum | optimum | optimum | True | False |
| overlap9 | 0.5 | seed3 | 0.9034 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed3 | 1.1774 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed3 | 1.5345 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed3 | 2.0000 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed4 | 0.3131 | 000100100 | 000000000 | 0.1794 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | seed4 | 0.9034 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed4 | 1.1774 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed4 | 1.5345 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed4 | 2.0000 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | plus2 | 0.3131 | 000000100 | 000000000 | 0.0950 | optimum | optimum | optimum | True | False |
| overlap9 | 0.5 | plus2 | 0.9034 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | plus2 | 1.1774 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | plus2 | 1.5345 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | plus2 | 2.0000 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | minus2 | 0.3131 | 000100100 | 000000000 | 0.1794 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | minus2 | 0.9034 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | minus2 | 1.1774 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | minus2 | 1.5345 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | minus2 | 2.0000 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | alt2 | 0.3131 | 000000100 | 000000000 | 0.0950 | optimum | optimum | optimum | True | False |
| overlap9 | 0.5 | alt2 | 0.9034 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | alt2 | 1.1774 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | alt2 | 1.5345 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | alt2 | 2.0000 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |

"Surrogate prefers" compares the training loss evaluated at the two discrete schedules: fidelity term + lam_a * SmoothMax_beta(x(d)) + lam_d * sum_i d_i Delta_i, at beta = 20, with the true max, and with the true max and the exact depth (which then equals J).

## Hyperparameter grid (z0 = 0, optimal fraction over all benchmarks, scales and lam_a)

| beta schedule | learning rate | steps | rounding optimal | decode optimal |
| --- | --- | --- | --- | --- |
| 1 -> 10 | 0.03 | 100 | 0.899 | 0.990 |
| 1 -> 10 | 0.03 | 300 | 0.901 | 0.992 |
| 1 -> 10 | 0.03 | 1000 | 0.897 | 0.994 |
| 1 -> 10 | 0.1 | 100 | 0.895 | 0.990 |
| 1 -> 10 | 0.1 | 300 | 0.893 | 0.990 |
| 1 -> 10 | 0.1 | 1000 | 0.897 | 0.996 |
| 1 -> 10 | 0.3 | 100 | 0.883 | 0.984 |
| 1 -> 10 | 0.3 | 300 | 0.891 | 0.988 |
| 1 -> 10 | 0.3 | 1000 | 0.897 | 0.994 |
| 2 -> 20 | 0.03 | 100 | 0.917 | 0.990 |
| 2 -> 20 | 0.03 | 300 | 0.919 | 0.994 |
| 2 -> 20 | 0.03 | 1000 | 0.909 | 0.994 |
| 2 -> 20 | 0.1 | 100 | 0.917 | 0.990 |
| 2 -> 20 | 0.1 | 300 | 0.907 | 0.992 |
| 2 -> 20 | 0.1 | 1000 | 0.909 | 0.994 |
| 2 -> 20 | 0.3 | 100 | 0.907 | 0.992 |
| 2 -> 20 | 0.3 | 300 | 0.907 | 0.992 |
| 2 -> 20 | 0.3 | 1000 | 0.909 | 0.992 |
| 5 -> 50 | 0.03 | 100 | 0.929 | 0.990 |
| 5 -> 50 | 0.03 | 300 | 0.937 | 0.990 |
| 5 -> 50 | 0.03 | 1000 | 0.925 | 0.992 |
| 5 -> 50 | 0.1 | 100 | 0.938 | 0.990 |
| 5 -> 50 | 0.1 | 300 | 0.925 | 0.992 |
| 5 -> 50 | 0.1 | 1000 | 0.927 | 0.992 |
| 5 -> 50 | 0.3 | 100 | 0.933 | 0.994 |
| 5 -> 50 | 0.3 | 300 | 0.925 | 0.992 |
| 5 -> 50 | 0.3 | 1000 | 0.929 | 0.992 |

## Non-optimal rounding runs outside the +-15% band (default hyperparameters)

| benchmark | s | start | lam_a | rounding d | brute-force d | excess J |
| --- | --- | --- | --- | --- | --- | --- |
| chain10 | 2.0 | zero | 0.5318 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | zero | 0.6931 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | zero | 0.9034 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | zero | 1.1774 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | zero | 1.5345 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | zero | 2.0000 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed0 | 0.5318 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed0 | 0.6931 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed0 | 0.9034 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed0 | 1.1774 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed0 | 1.5345 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed0 | 2.0000 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed1 | 0.2402 | 1010101011 | 0000000000 | 0.1301 |
| chain10 | 2.0 | seed1 | 0.5318 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed1 | 0.6931 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed1 | 0.9034 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed1 | 1.1774 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed1 | 1.5345 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed1 | 2.0000 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed2 | 0.2402 | 1010101011 | 0000000000 | 0.1301 |
| chain10 | 2.0 | seed2 | 0.5318 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed2 | 0.6931 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed2 | 0.9034 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed2 | 1.1774 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed2 | 1.5345 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed2 | 2.0000 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed3 | 0.5318 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed3 | 0.6931 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed3 | 0.9034 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed3 | 1.1774 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed3 | 1.5345 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed3 | 2.0000 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed4 | 0.5318 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed4 | 0.6931 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed4 | 0.9034 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed4 | 1.1774 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed4 | 1.5345 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed4 | 2.0000 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | plus2 | 0.0639 | 0000000010 | 0000000000 | 0.1493 |
| chain10 | 2.0 | plus2 | 0.0833 | 1010101011 | 0000000000 | 0.2871 |
| chain10 | 2.0 | plus2 | 0.1085 | 1010101011 | 0000000000 | 0.2619 |
| chain10 | 2.0 | plus2 | 0.1414 | 1010101011 | 0000000000 | 0.2290 |
| chain10 | 2.0 | plus2 | 0.1843 | 1010101011 | 0000000000 | 0.1861 |
| chain10 | 2.0 | plus2 | 0.2402 | 1010101011 | 0000000000 | 0.1301 |
| chain10 | 2.0 | plus2 | 0.5318 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | plus2 | 0.6931 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | plus2 | 0.9034 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | plus2 | 1.1774 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | plus2 | 1.5345 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | plus2 | 2.0000 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | minus2 | 0.5318 | 0000000000 | 1010101010 | 0.1705 |
| chain10 | 2.0 | minus2 | 0.9034 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | minus2 | 1.1774 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | minus2 | 1.5345 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | minus2 | 2.0000 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | alt2 | 0.5318 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | alt2 | 0.6931 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | alt2 | 0.9034 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | alt2 | 1.1774 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | alt2 | 1.5345 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | alt2 | 2.0000 | 1010101011 | 1010101010 | 0.0091 |
| overlap8 | 0.0 | zero | 0.1085 | 01000010 | 01001010 | 0.0685 |
| overlap8 | 0.0 | zero | 0.1414 | 01000010 | 01001010 | 0.1014 |
| overlap8 | 0.0 | zero | 0.1843 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 0.2402 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 0.3131 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 0.4081 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 0.5318 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 0.6931 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 0.9034 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 1.1774 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 1.5345 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 2.0000 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed1 | 0.4081 | 01001110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed1 | 0.5318 | 01001110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed1 | 0.6931 | 01001110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed1 | 0.9034 | 01001110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed1 | 1.1774 | 01001110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed1 | 1.5345 | 01001110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed1 | 2.0000 | 01001110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed2 | 0.5318 | 01001110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed2 | 0.6931 | 11001110 | 01001010 | 0.0400 |
| overlap8 | 0.0 | seed2 | 0.9034 | 11001110 | 01001010 | 0.0400 |
| overlap8 | 0.0 | seed2 | 1.1774 | 11001110 | 01001010 | 0.0400 |
| overlap8 | 0.0 | seed2 | 1.5345 | 11001110 | 01001010 | 0.0400 |
| overlap8 | 0.0 | seed2 | 2.0000 | 11001110 | 01001010 | 0.0400 |
| overlap8 | 0.0 | seed3 | 0.1085 | 01000010 | 01001010 | 0.0685 |
| overlap8 | 0.0 | seed3 | 0.2402 | 01011100 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed3 | 0.3131 | 01011100 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed3 | 0.4081 | 11011100 | 01001010 | 0.0400 |
| overlap8 | 0.0 | seed3 | 0.5318 | 10011100 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed3 | 0.6931 | 10011100 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed3 | 0.9034 | 10011100 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed3 | 1.1774 | 10011100 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed3 | 1.5345 | 10011100 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed3 | 2.0000 | 10011100 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed4 | 0.5318 | 01010110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed4 | 0.6931 | 01010110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed4 | 0.9034 | 01010110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed4 | 1.1774 | 01010110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed4 | 1.5345 | 01010110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed4 | 2.0000 | 01010110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.1085 | 01000010 | 01001010 | 0.0685 |
| overlap8 | 0.0 | plus2 | 0.1414 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.1843 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.2402 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.3131 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.4081 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.5318 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.6931 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.9034 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 1.1774 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 1.5345 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 2.0000 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.1085 | 01000010 | 01001010 | 0.0685 |
| overlap8 | 0.0 | minus2 | 0.1414 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.1843 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.2402 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.3131 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.4081 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.5318 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.6931 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.9034 | 01011110 | 01001010 | 0.0400 |
| overlap8 | 0.0 | minus2 | 1.1774 | 11011110 | 01001010 | 0.0600 |
| overlap8 | 0.0 | minus2 | 1.5345 | 11011110 | 01001010 | 0.0600 |
| overlap8 | 0.0 | minus2 | 2.0000 | 11011110 | 01001010 | 0.0600 |
| overlap8 | 0.5 | zero | 1.1774 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | zero | 1.5345 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | zero | 2.0000 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | seed0 | 1.1774 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | seed0 | 1.5345 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | seed0 | 2.0000 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | seed1 | 1.1774 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | seed1 | 1.5345 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | seed1 | 2.0000 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | seed2 | 1.1774 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | seed2 | 1.5345 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | seed2 | 2.0000 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | seed3 | 1.1774 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | seed3 | 1.5345 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | seed3 | 2.0000 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | seed4 | 1.1774 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | seed4 | 1.5345 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | seed4 | 2.0000 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | plus2 | 1.1774 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | plus2 | 1.5345 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | plus2 | 2.0000 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | minus2 | 1.1774 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | minus2 | 1.5345 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | minus2 | 2.0000 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | alt2 | 1.1774 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | alt2 | 1.5345 | 01011010 | 01001010 | 0.0856 |
| overlap8 | 0.5 | alt2 | 2.0000 | 01011010 | 01001010 | 0.0856 |
| overlap9 | 0.0 | zero | 0.1085 | 000100100 | 010100100 | 0.0685 |
| overlap9 | 0.0 | zero | 0.1414 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 0.1843 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 0.2402 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 0.3131 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 0.4081 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 0.5318 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 0.6931 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 0.9034 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 1.1774 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 1.5345 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 2.0000 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | seed0 | 0.6931 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | seed0 | 0.9034 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | seed0 | 1.1774 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | seed0 | 1.5345 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | seed0 | 2.0000 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | seed3 | 0.6931 | 101100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | seed3 | 0.9034 | 101100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | seed3 | 1.1774 | 101100110 | 010100100 | 0.0500 |
| overlap9 | 0.0 | seed3 | 1.5345 | 101100110 | 010100100 | 0.0500 |
| overlap9 | 0.0 | seed3 | 2.0000 | 101100010 | 010100100 | 0.0300 |
| overlap9 | 0.0 | plus2 | 0.1085 | 000100100 | 010100100 | 0.0685 |
| overlap9 | 0.0 | plus2 | 0.1414 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 0.1843 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 0.2402 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 0.3131 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 0.4081 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 0.5318 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 0.6931 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 0.9034 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 1.1774 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 1.5345 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 2.0000 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.1085 | 000100100 | 010100100 | 0.0685 |
| overlap9 | 0.0 | minus2 | 0.1414 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.1843 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.2402 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.3131 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.4081 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.5318 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.6931 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.9034 | 111100100 | 010100100 | 0.0400 |
| overlap9 | 0.0 | minus2 | 1.1774 | 111100100 | 010100100 | 0.0400 |
| overlap9 | 0.0 | minus2 | 1.5345 | 111100100 | 010100100 | 0.0400 |
| overlap9 | 0.0 | minus2 | 2.0000 | 111100100 | 010100100 | 0.0400 |
| overlap9 | 0.0 | alt2 | 0.2402 | 101100100 | 010100100 | 0.0200 |
| overlap9 | 0.5 | zero | 0.4081 | 000100100 | 010100100 | 0.2467 |
| overlap9 | 0.5 | zero | 0.9034 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | zero | 1.1774 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | zero | 1.5345 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | zero | 2.0000 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed0 | 0.4081 | 000100100 | 010100100 | 0.2467 |
| overlap9 | 0.5 | seed0 | 0.9034 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed0 | 1.1774 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed0 | 1.5345 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed0 | 2.0000 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed1 | 0.4081 | 000100100 | 010100100 | 0.2467 |
| overlap9 | 0.5 | seed1 | 0.9034 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed1 | 1.1774 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed1 | 1.5345 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed1 | 2.0000 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed2 | 0.4081 | 000100100 | 010100100 | 0.2467 |
| overlap9 | 0.5 | seed2 | 0.9034 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed2 | 1.1774 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed2 | 1.5345 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed2 | 2.0000 | 111100100 | 010100100 | 0.1544 |
| overlap9 | 0.5 | seed3 | 0.4081 | 000100100 | 010100100 | 0.2467 |
| overlap9 | 0.5 | seed3 | 0.9034 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed3 | 1.1774 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed3 | 1.5345 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed3 | 2.0000 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed4 | 0.4081 | 000100100 | 010100100 | 0.2467 |
| overlap9 | 0.5 | seed4 | 0.9034 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed4 | 1.1774 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed4 | 1.5345 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed4 | 2.0000 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | plus2 | 0.4081 | 000100100 | 010100100 | 0.2467 |
| overlap9 | 0.5 | plus2 | 0.9034 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | plus2 | 1.1774 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | plus2 | 1.5345 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | plus2 | 2.0000 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | minus2 | 0.4081 | 000100100 | 010100100 | 0.2467 |
| overlap9 | 0.5 | minus2 | 0.9034 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | minus2 | 1.1774 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | minus2 | 1.5345 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | minus2 | 2.0000 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | alt2 | 0.4081 | 000100100 | 010100100 | 0.2467 |
| overlap9 | 0.5 | alt2 | 0.9034 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | alt2 | 1.1774 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | alt2 | 1.5345 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | alt2 | 2.0000 | 110100100 | 010100100 | 0.0771 |

## Non-optimal decode runs outside the +-15% band (default hyperparameters)

| benchmark | s | start | lam_a | decode d | brute-force d | excess J |
| --- | --- | --- | --- | --- | --- | --- |
| chain10 | 2.0 | seed1 | 0.2402 | 1010101010 | 0000000000 | 0.1211 |
| chain10 | 2.0 | seed2 | 0.2402 | 1010101010 | 0000000000 | 0.1211 |
| chain10 | 2.0 | plus2 | 0.0833 | 1010101010 | 0000000000 | 0.2780 |
| chain10 | 2.0 | plus2 | 0.1085 | 1010101010 | 0000000000 | 0.2528 |
| chain10 | 2.0 | plus2 | 0.1414 | 1010101010 | 0000000000 | 0.2199 |
| chain10 | 2.0 | plus2 | 0.1843 | 1010101010 | 0000000000 | 0.1770 |
| chain10 | 2.0 | plus2 | 0.2402 | 1010101010 | 0000000000 | 0.1211 |
| chain10 | 2.0 | minus2 | 0.5318 | 0000000000 | 1010101010 | 0.1705 |
