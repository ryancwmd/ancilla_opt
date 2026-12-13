# Study B: noise-aware against noise-unaware schedule choice

**Hypothesis (noise-awareness changes the best schedule at a fixed peak, worth at least 0.005 in F while the noiseless pick still has F >= 0.1): supported on overlap8, overlap9, not supported on toy, bench2, chain6, chain10.** Comparisons under min depth where that gain needs a pick outside the noiseless objective's tie set: 1. Where it comes from choosing within the tie set: 61.

Base noise: p1 = 0.001, p2 = 0.01, p3 = 1-(1-p2)^6, t_layer = 3 µs, T1 = 200 µs, T2 = 150 µs; lam_d = 0.01. Settings: s in 0.25, 0.5, 1, 2, 4 plus the 13 x 13 gate x idle grid.

A comparison is one (benchmark, noise setting, peak level with at least two schedules, noiseless rule). The noise-aware pick is outside the tie set when no schedule tied under the noiseless rule reaches the best fidelity. Gain is the best fidelity minus the mean fidelity of the tie set, the expected loss of a method that cannot tell the ties apart.

## Comparisons where the noiseless pick has F >= 0.1

| benchmark | noiseless rule | comparisons | pick outside the tie set | of those, gain >= 0.005 | pick inside the tie set, gain >= 0.005 | max gain |
| --- | --- | --- | --- | --- | --- | --- |
| toy | min depth | 0 | 0 | 0 | 0 | 0.0000 |
| toy | min 2q | 0 | 0 | 0 | 0 | 0.0000 |
| bench2 | min depth | 133 | 0 | 0 | 0 | 0.0000 |
| bench2 | min 2q | 133 | 0 | 0 | 0 | 0.0000 |
| chain6 | min depth | 173 | 2 | 0 | 0 | 0.0016 |
| chain6 | min 2q | 173 | 2 | 0 | 0 | 0.0016 |
| chain10 | min depth | 122 | 0 | 0 | 0 | 0.0000 |
| chain10 | min 2q | 122 | 0 | 0 | 0 | 0.0000 |
| overlap8 | min depth | 186 | 4 | 0 | 39 | 0.0169 |
| overlap8 | min 2q | 186 | 4 | 0 | 39 | 0.0169 |
| overlap9 | min depth | 172 | 1 | 1 | 22 | 0.0126 |
| overlap9 | min 2q | 172 | 1 | 1 | 22 | 0.0126 |

## All comparisons, including those near the fidelity floor

| benchmark | noiseless rule | comparisons | pick outside the tie set | of those, gain >= 0.005 | pick inside the tie set, gain >= 0.005 | max gain |
| --- | --- | --- | --- | --- | --- | --- |
| toy | min depth | 0 | 0 | 0 | 0 | 0.0000 |
| toy | min 2q | 0 | 0 | 0 | 0 | 0.0000 |
| bench2 | min depth | 174 | 2 | 0 | 0 | 0.0025 |
| bench2 | min 2q | 174 | 2 | 0 | 0 | 0.0025 |
| chain6 | min depth | 348 | 71 | 0 | 0 | 0.0046 |
| chain6 | min 2q | 348 | 71 | 0 | 0 | 0.0046 |
| chain10 | min depth | 348 | 149 | 48 | 0 | 0.0194 |
| chain10 | min 2q | 348 | 149 | 48 | 0 | 0.0194 |
| overlap8 | min depth | 348 | 63 | 7 | 54 | 0.0169 |
| overlap8 | min 2q | 348 | 63 | 7 | 54 | 0.0169 |
| overlap9 | min depth | 348 | 89 | 21 | 31 | 0.0126 |
| overlap9 | min 2q | 348 | 89 | 21 | 31 | 0.0126 |

## By noise regime (min depth, all benchmarks, all comparisons)

| regime | comparisons | pick outside the tie set | of those, gain >= 0.005 | pick inside the tie set, gain >= 0.005 | max gain |
| --- | --- | --- | --- | --- | --- |
| idle > gate | 702 | 152 | 52 | 85 | 0.0194 |
| idle = gate | 117 | 28 | 7 | 0 | 0.0088 |
| gate > idle | 702 | 185 | 16 | 0 | 0.0087 |

## Picks outside the tie set worth at least 0.005 with F >= 0.1 (min depth)

| benchmark | gate scale | idle scale | peak | noise-aware d | min-depth d (first tie) | tied | F aware | F min depth | gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| overlap9 | 0.125 | 5.66 | 2 | 010100101 | 010100100 | 4 | 0.1127 | 0.1012 | 0.0115 |

## By noise scale s (min depth)

| benchmark | s | peak | noise-aware d | min-depth d (first tie) | tied | F aware | F min depth (mean of ties) | gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chain6 | 0.25 | 1 | 101010 | 101010 | 1 | 0.5918 | 0.5918 | 0.0000 |
| chain6 | 0.5 | 1 | 101010 | 101010 | 1 | 0.3572 | 0.3572 | 0.0000 |
| chain6 | 1 | 1 | 101010 | 101010 | 1 | 0.1416 | 0.1416 | 0.0000 |
| chain6 | 2 | 1 | 101010 | 101010 | 1 | 0.0387 | 0.0387 | 0.0000 |
| chain6 | 4 | 1 | 101110 | 101010 | 1 | 0.0215 | 0.0215 | 0.0000 |
| chain6 | 4 | 2 | 011111 | 000000 | 1 | 0.0207 | 0.0205 | 0.0002 |
| chain10 | 0.25 | 1 | 1010101010 | 1010101010 | 1 | 0.4341 | 0.4341 | 0.0000 |
| chain10 | 0.5 | 1 | 1010101010 | 1010101010 | 1 | 0.1988 | 0.1988 | 0.0000 |
| chain10 | 1 | 1 | 1010101010 | 1010101010 | 1 | 0.0557 | 0.0557 | 0.0000 |
| chain10 | 2 | 1 | 1010101011 | 1010101010 | 1 | 0.0219 | 0.0214 | 0.0005 |
| chain10 | 4 | 1 | 1111101111 | 1010101010 | 1 | 0.0219 | 0.0195 | 0.0023 |
| chain10 | 4 | 2 | 0111111111 | 0000000000 | 1 | 0.0216 | 0.0145 | 0.0071 |
| overlap8 | 0.25 | 2 | 01001010 | 01001010 | 8 | 0.5921 | 0.5890 | 0.0031 |
| overlap8 | 0.5 | 2 | 01001010 | 01001010 | 8 | 0.3592 | 0.3548 | 0.0044 |
| overlap8 | 1 | 2 | 01001010 | 01001010 | 8 | 0.1448 | 0.1403 | 0.0045 |
| overlap8 | 2 | 2 | 01001010 | 01001010 | 8 | 0.0390 | 0.0366 | 0.0024 |
| overlap8 | 4 | 2 | 10110101 | 01001010 | 8 | 0.0196 | 0.0178 | 0.0018 |
| overlap8 | 4 | 3 | 00110101 | 00000000 | 1 | 0.0187 | 0.0179 | 0.0008 |
| overlap9 | 0.25 | 2 | 010100100 | 010100100 | 4 | 0.5732 | 0.5718 | 0.0014 |
| overlap9 | 0.5 | 2 | 010100100 | 010100100 | 4 | 0.3377 | 0.3356 | 0.0021 |
| overlap9 | 1 | 2 | 010100100 | 010100100 | 4 | 0.1299 | 0.1276 | 0.0023 |
| overlap9 | 2 | 2 | 010100100 | 010100100 | 4 | 0.0335 | 0.0322 | 0.0013 |
| overlap9 | 4 | 2 | 010100101 | 010100100 | 4 | 0.0175 | 0.0155 | 0.0020 |
| overlap9 | 4 | 3 | 000100111 | 000000000 | 1 | 0.0166 | 0.0151 | 0.0015 |
