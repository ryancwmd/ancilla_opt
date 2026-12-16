# Study A: gate error and idle decay varied independently

**Hypothesis (the idle/gate ratio drives hold-or-free): not supported.** The ratio is the best single predictor of the first flip point on 0 of 6 benchmarks. The lowest-peak schedule is the same over the whole grid on 3 of 6. On chain10, cell pairs choose the same schedule with frequency 0.555 at equal ratio, 0.632 at equal gate scale and 0.746 at equal idle scale. On overlap8, cell pairs choose the same schedule with frequency 0.700 at equal ratio, 0.850 at equal gate scale and 0.672 at equal idle scale. On overlap9, cell pairs choose the same schedule with frequency 0.606 at equal ratio, 0.756 at equal gate scale and 0.650 at equal idle scale. Both gate error and idle decay raise the flip point next to zero noise on 6 of 6 benchmarks.

Base noise: p1 = 0.001, p2 = 0.01, p3 = 1-(1-p2)^6, t_layer = 3 µs, T1 = 200 µs, T2 = 150 µs; lam_d = 0.01. Grid: 13 x 13, scales 0.125 to 8 on each axis.

## What predicts the first flip point

| benchmark | min flip | max flip | R2 ratio | R2 magnitude | R2 gate | R2 idle | noiseless flip | flip slope per gate scale | flip slope per idle scale | cells where freeing raises F |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| toy | 0.0377 | 0.6266 | 0.45 | 0.47 | 0.94 | 0.00 | 0.0200 | +0.1092 | +0.0330 | 0 |
| bench2 | 0.0000 | 0.8911 | 0.16 | 0.76 | 0.51 | 0.12 | 0.0600 | +0.2187 | +0.2307 | 2 |
| chain6 | 0.0000 | 0.6933 | 0.09 | 0.39 | 0.70 | 0.10 | 0.0800 | +0.3346 | +0.2083 | 30 |
| chain10 | 0.0000 | 0.8392 | 0.14 | 0.53 | 0.66 | 0.15 | 0.1400 | +0.5630 | +0.4587 | 44 |
| overlap8 | 0.0000 | 0.8264 | 0.09 | 0.41 | 0.58 | 0.19 | 0.0900 | +0.3330 | +0.2952 | 28 |
| overlap9 | 0.0000 | 0.7752 | 0.14 | 0.36 | 0.57 | 0.23 | 0.0800 | +0.3330 | +0.2451 | 36 |

R2: share of the variance of the first flip over the grid explained by grouping cells on the idle/gate ratio, the product idle x gate (magnitude), the gate scale or the idle scale.

## Chosen schedule at the lowest peak

| benchmark | distinct | schedules | agreement: any two cells | same ratio | same gate scale | same idle scale |
| --- | --- | --- | --- | --- | --- | --- |
| toy | 1 | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| bench2 | 1 | 11 | 1.000 | 1.000 | 1.000 | 1.000 |
| chain6 | 1 | 101010 | 1.000 | 1.000 | 1.000 | 1.000 |
| chain10 | 4 | 1010101010 1010101011 1010101111 1110101010 | 0.580 | 0.555 | 0.632 | 0.746 |
| overlap8 | 5 | 01001010 01001101 01001110 10010100 10010101 | 0.669 | 0.700 | 0.850 | 0.672 |
| overlap9 | 5 | 010100100 010100101 010100110 101000010 101000111 | 0.617 | 0.606 | 0.756 | 0.650 |

## First flip point at the corners and centre (gate scale, idle scale)

| benchmark | (0.125, 0.125) | (0.125, 1) | (0.125, 8) | (1, 0.125) | (1, 1) | (1, 8) | (8, 0.125) | (8, 1) | (8, 8) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| toy | 0.0377 | 0.0627 | 0.1129 | 0.1317 | 0.1547 | 0.1895 | 0.6266 | 0.5860 | 0.2601 |
| bench2 | 0.1156 | 0.2897 | 0.5101 | 0.3017 | 0.4638 | 0.5740 | 0.5970 | 0.4673 | 0.0000 |
| chain6 | 0.1470 | 0.2950 | 0.1618 | 0.4202 | 0.5315 | 0.2260 | 0.0000 | 0.0000 | 0.0000 |
| chain10 | 0.2655 | 0.5696 | 0.1375 | 0.6893 | 0.8329 | 0.2081 | 0.0000 | 0.0000 | 0.0514 |
| overlap8 | 0.1670 | 0.3543 | 0.1146 | 0.4436 | 0.5891 | 0.1559 | 0.0000 | 0.0000 | 0.0000 |
| overlap9 | 0.1507 | 0.2932 | 0.0393 | 0.4264 | 0.5280 | 0.0745 | 0.0000 | 0.0000 | 0.0007 |

## Trained lam_a sweeps against brute force (21 lam_a around the flips, z0 = 0)

| benchmark | gate scale | idle scale | optimal | misses outside +-15% of a flip | max excess J |
| --- | --- | --- | --- | --- | --- |
| toy | 0.25 | 4.0 | 21/21 | 0 | 0.00e+00 |
| toy | 4.0 | 0.25 | 21/21 | 0 | 0.00e+00 |
| toy | 1.0 | 4.0 | 21/21 | 0 | 0.00e+00 |
| toy | 4.0 | 1.0 | 21/21 | 0 | 0.00e+00 |
| toy | 0.125 | 8.0 | 21/21 | 0 | 0.00e+00 |
| toy | 8.0 | 0.125 | 21/21 | 0 | 0.00e+00 |
| bench2 | 0.25 | 4.0 | 21/21 | 0 | 0.00e+00 |
| bench2 | 4.0 | 0.25 | 21/21 | 0 | 0.00e+00 |
| bench2 | 1.0 | 4.0 | 21/21 | 0 | 4.44e-16 |
| bench2 | 4.0 | 1.0 | 20/21 | 0 | 4.11e-01 |
| bench2 | 0.125 | 8.0 | 21/21 | 0 | 0.00e+00 |
| bench2 | 8.0 | 0.125 | 20/21 | 0 | 8.88e-02 |
| chain6 | 0.25 | 4.0 | 21/21 | 0 | 0.00e+00 |
| chain6 | 4.0 | 0.25 | 18/21 | 2 | 1.40e-01 |
| chain6 | 1.0 | 4.0 | 21/21 | 0 | 0.00e+00 |
| chain6 | 4.0 | 1.0 | 15/21 | 5 | 1.53e-01 |
| chain6 | 0.125 | 8.0 | 21/21 | 0 | 0.00e+00 |
| chain6 | 8.0 | 0.125 | 21/21 | 0 | 0.00e+00 |
| chain10 | 0.25 | 4.0 | 21/21 | 0 | 0.00e+00 |
| chain10 | 4.0 | 0.25 | 21/21 | 0 | 0.00e+00 |
| chain10 | 1.0 | 4.0 | 12/21 | 9 | 8.05e-04 |
| chain10 | 4.0 | 1.0 | 21/21 | 0 | 0.00e+00 |
| chain10 | 0.125 | 8.0 | 0/21 | 18 | 1.59e-02 |
| chain10 | 8.0 | 0.125 | 21/21 | 0 | 0.00e+00 |
| overlap8 | 0.25 | 4.0 | 21/21 | 0 | 4.44e-16 |
| overlap8 | 4.0 | 0.25 | 21/21 | 0 | 0.00e+00 |
| overlap8 | 1.0 | 4.0 | 21/21 | 0 | 0.00e+00 |
| overlap8 | 4.0 | 1.0 | 19/21 | 1 | 1.24e-01 |
| overlap8 | 0.125 | 8.0 | 17/21 | 3 | 1.48e-02 |
| overlap8 | 8.0 | 0.125 | 0/21 | 21 | 3.08e-02 |
| overlap9 | 0.25 | 4.0 | 21/21 | 0 | 0.00e+00 |
| overlap9 | 4.0 | 0.25 | 10/21 | 9 | 1.75e-02 |
| overlap9 | 1.0 | 4.0 | 21/21 | 0 | 0.00e+00 |
| overlap9 | 4.0 | 1.0 | 17/21 | 3 | 1.60e-01 |
| overlap9 | 0.125 | 8.0 | 17/21 | 3 | 1.67e-02 |
| overlap9 | 8.0 | 0.125 | 0/21 | 21 | 3.44e-03 |
