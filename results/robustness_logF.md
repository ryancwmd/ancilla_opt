# Robustness of trained schedules: rounding vs decode

| benchmark | N | runs | rounding optimal, z0 = 0 | rounding optimal, all starts | decode optimal, z0 = 0 | decode optimal, all starts | rounding max excess J | decode max excess J | rounding misses outside +-15% band | decode misses outside band | decode exact evaluations (mean / max) | brute force evaluations (2^N) | v2 vs v1 (max |dr|, rounding) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| toy | 1 | 756 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0 | 0 | 2.0 / 2 | 2 | 2.2e-16, same |
| bench2 | 2 | 756 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0 | 0 | 3.1 / 4 | 4 | 1.5e-16, same |
| chain6 | 6 | 756 | 0.988 | 0.989 | 0.988 | 0.989 | 0.0340 | 0.0340 | 0 | 0 | 7.0 / 8 | 64 | 6.2e-17, same |
| chain10 | 10 | 756 | 0.917 | 0.918 | 0.976 | 0.972 | 0.2909 | 0.2819 | 47 | 13 | 11.7 / 20 | 1024 | 9.4e-17, same |
| overlap8 | 8 | 756 | 0.857 | 0.914 | 1.000 | 1.000 | 0.2275 | 0.0000 | 52 | 0 | 13.1 / 39 | 256 | 1.2e-16, same |
| overlap9 | 9 | 756 | 0.810 | 0.886 | 0.964 | 0.966 | 0.2907 | 0.0268 | 59 | 0 | 13.0 / 38 | 512 | 1.4e-16, same |

Runs: 21 lam_a x 4 noise scales x 9 starts (z0 = 0, 5 seeded N(0, 1) starts, all +2, all -2, alternating +-2), 300 Adam steps, lr 0.1, beta 2 -> 20, lam_d = 0.01, fidelity term -logF. "Optimal" counts ties with the brute-force argmin. decode = search.decode with K = 16 Bernoulli(r) samples (seed 0), then single-flip local search from the rounded d and from the best sample; its evaluations are distinct schedules scored exactly.

## Per noise scale (all starts)

| benchmark | s | runs | rounding optimal | decode optimal | rounding mean excess J | decode mean excess J | rounding max excess J | decode max excess J | decode mean evaluations | decode max evaluations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| toy | 0.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2.0 | 2 |
| toy | 0.5 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2.0 | 2 |
| toy | 1.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2.0 | 2 |
| toy | 2.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2.0 | 2 |
| bench2 | 0.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3.1 | 4 |
| bench2 | 0.5 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3.1 | 4 |
| bench2 | 1.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3.2 | 4 |
| bench2 | 2.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3.1 | 4 |
| chain6 | 0.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 7.0 | 8 |
| chain6 | 0.5 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 7.0 | 8 |
| chain6 | 1.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 7.0 | 8 |
| chain6 | 2.0 | 189 | 0.958 | 0.958 | 0.0014 | 0.0014 | 0.0340 | 0.0340 | 7.0 | 8 |
| chain10 | 0.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 11.1 | 13 |
| chain10 | 0.5 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 11.2 | 15 |
| chain10 | 1.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 11.0 | 11 |
| chain10 | 2.0 | 189 | 0.672 | 0.889 | 0.0173 | 0.0138 | 0.2909 | 0.2819 | 13.7 | 20 |
| overlap8 | 0.0 | 189 | 0.704 | 1.000 | 0.0081 | 0.0000 | 0.0859 | 0.0000 | 17.1 | 39 |
| overlap8 | 0.5 | 189 | 0.952 | 1.000 | 0.0108 | 0.0000 | 0.2275 | 0.0000 | 13.7 | 33 |
| overlap8 | 1.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 11.7 | 28 |
| overlap8 | 2.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 9.8 | 18 |
| overlap9 | 0.0 | 189 | 0.735 | 0.958 | 0.0072 | 0.0000 | 0.0859 | 0.0006 | 15.9 | 38 |
| overlap9 | 0.5 | 189 | 0.857 | 0.952 | 0.0235 | 0.0012 | 0.2367 | 0.0246 | 13.3 | 25 |
| overlap9 | 1.0 | 189 | 0.952 | 0.952 | 0.0138 | 0.0013 | 0.2907 | 0.0268 | 11.9 | 22 |
| overlap9 | 2.0 | 189 | 1.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 11.2 | 19 |

## Miss types (all starts, all scales, default hyperparameters)

| benchmark | runs | rounding: joint_peak | rounding: single_flip_peak | rounding: same_peak | decode: joint_peak | decode: single_flip_peak | decode: same_peak |
| --- | --- | --- | --- | --- | --- | --- | --- |
| toy | 756 | 0 | 0 | 0 | 0 | 0 | 0 |
| bench2 | 756 | 0 | 0 | 0 | 0 | 0 | 0 |
| chain6 | 756 | 8 | 0 | 0 | 8 | 0 | 0 |
| chain10 | 756 | 3 | 0 | 59 | 3 | 0 | 18 |
| overlap8 | 756 | 1 | 15 | 49 | 0 | 0 | 0 |
| overlap9 | 756 | 0 | 15 | 71 | 0 | 0 | 26 |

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
| chain6 | 0 | 0.9894 | 7.0 | 7 |
| chain6 | 1 | 0.9894 | 7.2 | 12 |
| chain6 | 4 | 0.9894 | 7.0 | 7 |
| chain6 | 16 | 0.9894 | 7.0 | 8 |
| chain6 | 64 | 0.9894 | 7.1 | 9 |
| chain10 | 0 | 0.9722 | 11.7 | 20 |
| chain10 | 1 | 0.9722 | 11.8 | 20 |
| chain10 | 4 | 0.9722 | 11.7 | 20 |
| chain10 | 16 | 0.9722 | 11.7 | 20 |
| chain10 | 64 | 0.9722 | 12.0 | 24 |
| overlap8 | 0 | 0.9987 | 9.6 | 22 |
| overlap8 | 1 | 1.0000 | 11.5 | 38 |
| overlap8 | 4 | 1.0000 | 11.5 | 32 |
| overlap8 | 16 | 1.0000 | 13.1 | 39 |
| overlap8 | 64 | 1.0000 | 16.5 | 56 |
| overlap9 | 0 | 0.9643 | 10.9 | 25 |
| overlap9 | 1 | 0.9643 | 13.6 | 36 |
| overlap9 | 4 | 0.9828 | 13.9 | 34 |
| overlap9 | 16 | 0.9656 | 13.0 | 38 |
| overlap9 | 64 | 0.9934 | 15.6 | 50 |

K = 0 is rounding followed by local search alone.

## Rounding misses that free more gaps than brute force

| benchmark | s | start | lam_a | rounded d | brute-force d | excess J | surrogate prefers, final beta | surrogate prefers, true max | surrogate prefers, true max and depth | decode optimal | beta 5 -> 50 optimal (z0 = 0) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chain10 | 2.0 | zero | 0.2512 | 1010101011 | 0000000000 | 0.1192 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | zero | 0.3162 | 1010101011 | 0000000000 | 0.0541 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | zero | 0.3981 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | zero | 0.5012 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | zero | 0.6310 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | zero | 0.7943 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | zero | 1.0000 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed0 | 0.3162 | 1010101011 | 0000000000 | 0.0541 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | seed0 | 0.3981 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed0 | 0.5012 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed0 | 0.6310 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed0 | 0.7943 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed0 | 1.0000 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed1 | 0.1995 | 1010101010 | 0000000000 | 0.1618 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | seed1 | 0.2512 | 1010101011 | 0000000000 | 0.1192 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | seed1 | 0.3162 | 1010101011 | 0000000000 | 0.0541 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | seed1 | 0.3981 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed1 | 0.5012 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed1 | 0.6310 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed1 | 0.7943 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed1 | 1.0000 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed2 | 0.2512 | 1010101011 | 0000000000 | 0.1192 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | seed2 | 0.3162 | 1010101011 | 0000000000 | 0.0541 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | seed2 | 0.3981 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed2 | 0.5012 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed2 | 0.6310 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed2 | 0.7943 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed2 | 1.0000 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed3 | 0.3162 | 1010101010 | 0000000000 | 0.0451 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | seed3 | 0.3981 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed3 | 0.5012 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed3 | 0.6310 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed3 | 0.7943 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed3 | 1.0000 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed4 | 0.6310 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed4 | 0.7943 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | seed4 | 1.0000 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | plus2 | 0.0631 | 0000000010 | 0000000000 | 0.1493 | optimum | optimum | optimum | True | True |
| chain10 | 2.0 | plus2 | 0.0794 | 1010101011 | 0000000000 | 0.2909 | optimum | optimum | optimum | False | True |
| chain10 | 2.0 | plus2 | 0.1000 | 1010101011 | 0000000000 | 0.2704 | optimum | optimum | optimum | False | True |
| chain10 | 2.0 | plus2 | 0.1259 | 1010101011 | 0000000000 | 0.2445 | optimum | optimum | optimum | False | True |
| chain10 | 2.0 | plus2 | 0.1585 | 1010101011 | 0000000000 | 0.2119 | optimum | optimum | optimum | False | True |
| chain10 | 2.0 | plus2 | 0.1995 | 1010101011 | 0000000000 | 0.1708 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | plus2 | 0.2512 | 1010101011 | 0000000000 | 0.1192 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | plus2 | 0.3162 | 1010101011 | 0000000000 | 0.0541 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | plus2 | 0.3981 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | plus2 | 0.5012 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | plus2 | 0.6310 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | plus2 | 0.7943 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | plus2 | 1.0000 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | minus2 | 0.7943 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | minus2 | 1.0000 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | alt2 | 0.2512 | 1010101011 | 0000000000 | 0.1192 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | alt2 | 0.3162 | 1010101011 | 0000000000 | 0.0541 | optimum | optimum | optimum | False | False |
| chain10 | 2.0 | alt2 | 0.3981 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | alt2 | 0.5012 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | alt2 | 0.6310 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | alt2 | 0.7943 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| chain10 | 2.0 | alt2 | 1.0000 | 1010101011 | 1010101010 | 0.0091 | miss | miss | optimum | True | False |
| overlap8 | 0.0 | zero | 0.1585 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 0.1995 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 0.2512 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 0.3162 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 0.3981 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 0.5012 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 0.6310 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 0.7943 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | zero | 1.0000 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed1 | 0.3981 | 01001110 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed1 | 0.5012 | 01001110 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed1 | 0.6310 | 01001110 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed1 | 0.7943 | 01001110 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed1 | 1.0000 | 01001110 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed2 | 0.6310 | 01001110 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed2 | 0.7943 | 11001110 | 01001010 | 0.0400 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed2 | 1.0000 | 11001110 | 01001010 | 0.0400 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | seed3 | 0.1585 | 01001110 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.1585 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.1995 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.2512 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.3162 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.3981 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.5012 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.6310 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 0.7943 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | plus2 | 1.0000 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.1585 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.1995 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.2512 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.3162 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.3981 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.5012 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.6310 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 0.7943 | 01011010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | minus2 | 1.0000 | 01011110 | 01001010 | 0.0400 | optimum | optimum | optimum | True | False |
| overlap8 | 0.0 | alt2 | 0.3981 | 11001010 | 01001010 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 0.0794 | 000100100 | 000000000 | 0.0400 | optimum | optimum | optimum | False | False |
| overlap9 | 0.0 | zero | 0.1585 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 0.1995 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 0.2512 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 0.3162 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 0.3981 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 0.5012 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 0.6310 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 0.7943 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | zero | 1.0000 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | seed0 | 0.0794 | 000100100 | 000000000 | 0.0400 | optimum | optimum | optimum | False | False |
| overlap9 | 0.0 | seed0 | 0.6310 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | seed0 | 0.7943 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | seed0 | 1.0000 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | seed1 | 0.0794 | 010100100 | 000000000 | 0.0006 | miss | miss | optimum | False | False |
| overlap9 | 0.0 | seed1 | 0.1995 | 011100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | seed2 | 0.0794 | 100000100 | 000000000 | 0.0500 | optimum | optimum | optimum | False | False |
| overlap9 | 0.0 | seed3 | 0.0794 | 100100100 | 000000000 | 0.0006 | miss | miss | optimum | False | False |
| overlap9 | 0.0 | seed4 | 0.0794 | 011000100 | 000000000 | 0.0006 | miss | miss | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.0794 | 000100100 | 000000000 | 0.0400 | optimum | optimum | optimum | False | False |
| overlap9 | 0.0 | plus2 | 0.1585 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.1995 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.2512 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.3162 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.3981 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.5012 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.6310 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 0.7943 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | plus2 | 1.0000 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.0794 | 000100100 | 000000000 | 0.0400 | optimum | optimum | optimum | False | False |
| overlap9 | 0.0 | minus2 | 0.1585 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.1995 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.2512 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.3162 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.3981 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.5012 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.6310 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 0.7943 | 110100100 | 010100100 | 0.0200 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | minus2 | 1.0000 | 111100100 | 010100100 | 0.0400 | optimum | optimum | optimum | True | False |
| overlap9 | 0.0 | alt2 | 0.0794 | 100100100 | 000000000 | 0.0006 | miss | miss | optimum | False | False |
| overlap9 | 0.5 | zero | 0.3162 | 000100100 | 000000000 | 0.1794 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | zero | 1.0000 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed0 | 0.3162 | 000100100 | 000000000 | 0.1794 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | seed0 | 1.0000 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed1 | 0.3162 | 000100100 | 000000000 | 0.1794 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | seed1 | 1.0000 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed2 | 0.3162 | 000100100 | 000000000 | 0.1794 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | seed2 | 1.0000 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed3 | 0.3162 | 000100100 | 000000000 | 0.1794 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | seed3 | 1.0000 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | seed4 | 0.3162 | 000100100 | 000000000 | 0.1794 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | seed4 | 1.0000 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | plus2 | 0.3162 | 000100100 | 000000000 | 0.1794 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | plus2 | 1.0000 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | minus2 | 0.3162 | 000100100 | 000000000 | 0.1794 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | minus2 | 1.0000 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 0.5 | alt2 | 0.3162 | 000100100 | 000000000 | 0.1794 | optimum | optimum | optimum | False | False |
| overlap9 | 0.5 | alt2 | 1.0000 | 110100100 | 010100100 | 0.0771 | optimum | optimum | optimum | True | True |
| overlap9 | 1.0 | zero | 0.5012 | 000100100 | 000000000 | 0.2907 | optimum | optimum | optimum | False | False |
| overlap9 | 1.0 | seed0 | 0.5012 | 000100100 | 000000000 | 0.2907 | optimum | optimum | optimum | False | False |
| overlap9 | 1.0 | seed1 | 0.5012 | 000100100 | 000000000 | 0.2907 | optimum | optimum | optimum | False | False |
| overlap9 | 1.0 | seed2 | 0.5012 | 000100100 | 000000000 | 0.2907 | optimum | optimum | optimum | False | False |
| overlap9 | 1.0 | seed3 | 0.5012 | 000100100 | 000000000 | 0.2907 | optimum | optimum | optimum | False | False |
| overlap9 | 1.0 | seed4 | 0.5012 | 000100100 | 000000000 | 0.2907 | optimum | optimum | optimum | False | False |
| overlap9 | 1.0 | plus2 | 0.5012 | 000100100 | 000000000 | 0.2907 | optimum | optimum | optimum | False | False |
| overlap9 | 1.0 | minus2 | 0.5012 | 000100100 | 000000000 | 0.2907 | optimum | optimum | optimum | False | False |
| overlap9 | 1.0 | alt2 | 0.5012 | 000100100 | 000000000 | 0.2907 | optimum | optimum | optimum | False | False |

"Surrogate prefers" compares the training loss evaluated at the two discrete schedules: (1 - F_d or -log F_d) + lam_a * SmoothMax_beta(x(d)) + lam_d * sum_i d_i Delta_i, at beta = 20, with the true max, and with the true max and the exact depth (which then equals J).

## Hyperparameter grid (z0 = 0, optimal fraction over all benchmarks, scales and lam_a)

| beta schedule | learning rate | steps | rounding optimal | decode optimal |
| --- | --- | --- | --- | --- |
| 1 -> 10 | 0.03 | 100 | 0.925 | 0.996 |
| 1 -> 10 | 0.03 | 300 | 0.925 | 0.994 |
| 1 -> 10 | 0.03 | 1000 | 0.923 | 0.996 |
| 1 -> 10 | 0.1 | 100 | 0.921 | 0.992 |
| 1 -> 10 | 0.1 | 300 | 0.923 | 0.996 |
| 1 -> 10 | 0.1 | 1000 | 0.923 | 0.996 |
| 1 -> 10 | 0.3 | 100 | 0.917 | 0.988 |
| 1 -> 10 | 0.3 | 300 | 0.923 | 0.994 |
| 1 -> 10 | 0.3 | 1000 | 0.925 | 0.996 |
| 2 -> 20 | 0.03 | 100 | 0.931 | 0.988 |
| 2 -> 20 | 0.03 | 300 | 0.940 | 0.990 |
| 2 -> 20 | 0.03 | 1000 | 0.929 | 0.988 |
| 2 -> 20 | 0.1 | 100 | 0.938 | 0.990 |
| 2 -> 20 | 0.1 | 300 | 0.929 | 0.988 |
| 2 -> 20 | 0.1 | 1000 | 0.931 | 0.990 |
| 2 -> 20 | 0.3 | 100 | 0.925 | 0.992 |
| 2 -> 20 | 0.3 | 300 | 0.929 | 0.990 |
| 2 -> 20 | 0.3 | 1000 | 0.931 | 0.990 |
| 5 -> 50 | 0.03 | 100 | 0.938 | 0.986 |
| 5 -> 50 | 0.03 | 300 | 0.942 | 0.990 |
| 5 -> 50 | 0.03 | 1000 | 0.933 | 0.988 |
| 5 -> 50 | 0.1 | 100 | 0.942 | 0.988 |
| 5 -> 50 | 0.1 | 300 | 0.933 | 0.988 |
| 5 -> 50 | 0.1 | 1000 | 0.935 | 0.988 |
| 5 -> 50 | 0.3 | 100 | 0.938 | 0.988 |
| 5 -> 50 | 0.3 | 300 | 0.933 | 0.988 |
| 5 -> 50 | 0.3 | 1000 | 0.935 | 0.988 |

## Non-optimal rounding runs outside the +-15% band (default hyperparameters)

| benchmark | s | start | lam_a | rounding d | brute-force d | excess J |
| --- | --- | --- | --- | --- | --- | --- |
| chain10 | 2.0 | zero | 0.2512 | 1010101011 | 0000000000 | 0.1192 |
| chain10 | 2.0 | zero | 0.5012 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | zero | 0.6310 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | zero | 0.7943 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | zero | 1.0000 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed0 | 0.5012 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed0 | 0.6310 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed0 | 0.7943 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed0 | 1.0000 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed1 | 0.1995 | 1010101010 | 0000000000 | 0.1618 |
| chain10 | 2.0 | seed1 | 0.2512 | 1010101011 | 0000000000 | 0.1192 |
| chain10 | 2.0 | seed1 | 0.5012 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed1 | 0.6310 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed1 | 0.7943 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed1 | 1.0000 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed2 | 0.2512 | 1010101011 | 0000000000 | 0.1192 |
| chain10 | 2.0 | seed2 | 0.5012 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed2 | 0.6310 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed2 | 0.7943 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed2 | 1.0000 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed3 | 0.5012 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed3 | 0.6310 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed3 | 0.7943 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed3 | 1.0000 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed4 | 0.6310 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed4 | 0.7943 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | seed4 | 1.0000 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | plus2 | 0.0631 | 0000000010 | 0000000000 | 0.1493 |
| chain10 | 2.0 | plus2 | 0.0794 | 1010101011 | 0000000000 | 0.2909 |
| chain10 | 2.0 | plus2 | 0.1000 | 1010101011 | 0000000000 | 0.2704 |
| chain10 | 2.0 | plus2 | 0.1259 | 1010101011 | 0000000000 | 0.2445 |
| chain10 | 2.0 | plus2 | 0.1585 | 1010101011 | 0000000000 | 0.2119 |
| chain10 | 2.0 | plus2 | 0.1995 | 1010101011 | 0000000000 | 0.1708 |
| chain10 | 2.0 | plus2 | 0.2512 | 1010101011 | 0000000000 | 0.1192 |
| chain10 | 2.0 | plus2 | 0.5012 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | plus2 | 0.6310 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | plus2 | 0.7943 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | plus2 | 1.0000 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | minus2 | 0.5012 | 0000000000 | 1010101010 | 0.1399 |
| chain10 | 2.0 | minus2 | 0.6310 | 0000000000 | 1010101010 | 0.2697 |
| chain10 | 2.0 | minus2 | 0.7943 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | minus2 | 1.0000 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | alt2 | 0.2512 | 1010101011 | 0000000000 | 0.1192 |
| chain10 | 2.0 | alt2 | 0.5012 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | alt2 | 0.6310 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | alt2 | 0.7943 | 1010101011 | 1010101010 | 0.0091 |
| chain10 | 2.0 | alt2 | 1.0000 | 1010101011 | 1010101010 | 0.0091 |
| overlap8 | 0.0 | zero | 0.1259 | 01000010 | 01001010 | 0.0859 |
| overlap8 | 0.0 | zero | 0.1585 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 0.1995 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 0.2512 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 0.3162 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 0.3981 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 0.5012 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 0.6310 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 0.7943 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | zero | 1.0000 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed1 | 0.3981 | 01001110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed1 | 0.5012 | 01001110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed1 | 0.6310 | 01001110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed1 | 0.7943 | 01001110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed1 | 1.0000 | 01001110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed2 | 0.6310 | 01001110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed2 | 0.7943 | 11001110 | 01001010 | 0.0400 |
| overlap8 | 0.0 | seed2 | 1.0000 | 11001110 | 01001010 | 0.0400 |
| overlap8 | 0.0 | seed3 | 0.1585 | 01001110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed3 | 0.1995 | 01011100 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed3 | 0.2512 | 01011100 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed3 | 0.3162 | 01011100 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed3 | 0.3981 | 11011100 | 01001010 | 0.0400 |
| overlap8 | 0.0 | seed3 | 0.5012 | 10011100 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed3 | 0.6310 | 10011100 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed3 | 0.7943 | 10011100 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed3 | 1.0000 | 10011100 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed4 | 0.5012 | 01010110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed4 | 0.6310 | 01010110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed4 | 0.7943 | 01010110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | seed4 | 1.0000 | 01010110 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.1259 | 01000010 | 01001010 | 0.0859 |
| overlap8 | 0.0 | plus2 | 0.1585 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.1995 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.2512 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.3162 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.3981 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.5012 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.6310 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 0.7943 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | plus2 | 1.0000 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.1259 | 01000010 | 01001010 | 0.0859 |
| overlap8 | 0.0 | minus2 | 0.1585 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.1995 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.2512 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.3162 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.3981 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.5012 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.6310 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 0.7943 | 01011010 | 01001010 | 0.0200 |
| overlap8 | 0.0 | minus2 | 1.0000 | 01011110 | 01001010 | 0.0400 |
| overlap8 | 0.0 | alt2 | 0.3981 | 11001010 | 01001010 | 0.0200 |
| overlap9 | 0.0 | zero | 0.1000 | 000100100 | 010100100 | 0.0600 |
| overlap9 | 0.0 | zero | 0.1259 | 000100100 | 010100100 | 0.0859 |
| overlap9 | 0.0 | zero | 0.1585 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 0.1995 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 0.2512 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 0.3162 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 0.3981 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 0.5012 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 0.6310 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 0.7943 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | zero | 1.0000 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | seed0 | 0.6310 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | seed0 | 0.7943 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | seed0 | 1.0000 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | seed1 | 0.1995 | 011100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | seed3 | 0.6310 | 101100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | seed3 | 0.7943 | 101100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | seed3 | 1.0000 | 101100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 0.1000 | 000100100 | 010100100 | 0.0600 |
| overlap9 | 0.0 | plus2 | 0.1259 | 000100100 | 010100100 | 0.0859 |
| overlap9 | 0.0 | plus2 | 0.1585 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 0.1995 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 0.2512 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 0.3162 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 0.3981 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 0.5012 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 0.6310 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 0.7943 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | plus2 | 1.0000 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.1000 | 000100100 | 010100100 | 0.0600 |
| overlap9 | 0.0 | minus2 | 0.1259 | 000100100 | 010100100 | 0.0859 |
| overlap9 | 0.0 | minus2 | 0.1585 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.1995 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.2512 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.3162 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.3981 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.5012 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.6310 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 0.7943 | 110100100 | 010100100 | 0.0200 |
| overlap9 | 0.0 | minus2 | 1.0000 | 111100100 | 010100100 | 0.0400 |
| overlap9 | 0.0 | alt2 | 0.2512 | 101100100 | 010100100 | 0.0200 |
| overlap9 | 0.5 | zero | 0.3981 | 000100100 | 010100100 | 0.2367 |
| overlap9 | 0.5 | zero | 1.0000 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed0 | 0.3981 | 000100100 | 010100100 | 0.2367 |
| overlap9 | 0.5 | seed0 | 1.0000 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed1 | 0.3981 | 000100100 | 010100100 | 0.2367 |
| overlap9 | 0.5 | seed1 | 1.0000 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed2 | 0.3981 | 000100100 | 010100100 | 0.2367 |
| overlap9 | 0.5 | seed2 | 1.0000 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed3 | 0.3981 | 000100100 | 010100100 | 0.2367 |
| overlap9 | 0.5 | seed3 | 1.0000 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | seed4 | 0.3981 | 000100100 | 010100100 | 0.2367 |
| overlap9 | 0.5 | seed4 | 1.0000 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | plus2 | 0.3981 | 000100100 | 010100100 | 0.2367 |
| overlap9 | 0.5 | plus2 | 1.0000 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | minus2 | 0.3981 | 000100100 | 010100100 | 0.2367 |
| overlap9 | 0.5 | minus2 | 1.0000 | 110100100 | 010100100 | 0.0771 |
| overlap9 | 0.5 | alt2 | 0.3981 | 000100100 | 010100100 | 0.2367 |
| overlap9 | 0.5 | alt2 | 1.0000 | 110100100 | 010100100 | 0.0771 |

## Non-optimal decode runs outside the +-15% band (default hyperparameters)

| benchmark | s | start | lam_a | decode d | brute-force d | excess J |
| --- | --- | --- | --- | --- | --- | --- |
| chain10 | 2.0 | zero | 0.2512 | 1010101010 | 0000000000 | 0.1101 |
| chain10 | 2.0 | seed1 | 0.1995 | 1010101010 | 0000000000 | 0.1618 |
| chain10 | 2.0 | seed1 | 0.2512 | 1010101010 | 0000000000 | 0.1101 |
| chain10 | 2.0 | seed2 | 0.2512 | 1010101010 | 0000000000 | 0.1101 |
| chain10 | 2.0 | plus2 | 0.0794 | 1010101010 | 0000000000 | 0.2819 |
| chain10 | 2.0 | plus2 | 0.1000 | 1010101010 | 0000000000 | 0.2613 |
| chain10 | 2.0 | plus2 | 0.1259 | 1010101010 | 0000000000 | 0.2354 |
| chain10 | 2.0 | plus2 | 0.1585 | 1010101010 | 0000000000 | 0.2028 |
| chain10 | 2.0 | plus2 | 0.1995 | 1010101010 | 0000000000 | 0.1618 |
| chain10 | 2.0 | plus2 | 0.2512 | 1010101010 | 0000000000 | 0.1101 |
| chain10 | 2.0 | minus2 | 0.5012 | 0000000000 | 1010101010 | 0.1399 |
| chain10 | 2.0 | minus2 | 0.6310 | 0000000000 | 1010101010 | 0.2697 |
| chain10 | 2.0 | alt2 | 0.2512 | 1010101010 | 0000000000 | 0.1101 |
