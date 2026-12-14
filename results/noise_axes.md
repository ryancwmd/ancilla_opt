# Study A: gate error and idle decay varied independently

**Hypothesis (the idle/gate ratio drives hold-or-free): not supported.** The ratio is the best single predictor of the first flip point on 0 of 6 benchmarks. The lowest-peak schedule is the same over the whole grid on 5 of 6. On overlap8, cell pairs choose the same schedule with frequency 0.935 at equal ratio, 0.919 at equal gate scale and 0.836 at equal idle scale. Both gate error and idle decay raise the flip point next to zero noise on 6 of 6 benchmarks.

Base noise: p1 = 0.001, p2 = 0.01, p3 = 1-(1-p2)^6, t_layer = 3 µs, T1 = 200 µs, T2 = 150 µs; lam_d = 0.01. Grid: 13 x 13, scales 0.125 to 8 on each axis.

## What predicts the first flip point

| benchmark | min flip | max flip | R2 ratio | R2 magnitude | R2 gate | R2 idle | noiseless flip | flip slope per gate scale | flip slope per idle scale | cells where freeing raises F |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| toy | 0.0261 | 0.1156 | 0.38 | 0.35 | 0.56 | 0.28 | 0.0200 | +0.1088 | +0.0329 | 0 |
| bench2 | 0.0567 | 0.2126 | 0.16 | 0.66 | 0.62 | 0.23 | 0.0600 | +0.2173 | +0.2296 | 2 |
| chain6 | 0.0731 | 0.1870 | 0.15 | 0.77 | 0.58 | 0.28 | 0.0800 | +0.3309 | +0.2067 | 30 |
| chain10 | 0.1323 | 0.2711 | 0.18 | 0.85 | 0.55 | 0.26 | 0.1400 | +0.5533 | +0.4533 | 48 |
| overlap8 | 0.0841 | 0.2137 | 0.16 | 0.77 | 0.57 | 0.29 | 0.0900 | +0.3293 | +0.2931 | 27 |
| overlap9 | 0.0727 | 0.1820 | 0.17 | 0.79 | 0.49 | 0.36 | 0.0800 | +0.3290 | +0.2432 | 36 |

R2: share of the variance of the first flip over the grid explained by grouping cells on the idle/gate ratio, the product idle x gate (magnitude), the gate scale or the idle scale.

## Chosen schedule at the lowest peak

| benchmark | distinct | schedules | agreement: any two cells | same ratio | same gate scale | same idle scale |
| --- | --- | --- | --- | --- | --- | --- |
| toy | 1 | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| bench2 | 1 | 11 | 1.000 | 1.000 | 1.000 | 1.000 |
| chain6 | 1 | 101010 | 1.000 | 1.000 | 1.000 | 1.000 |
| chain10 | 1 | 1010101010 | 1.000 | 1.000 | 1.000 | 1.000 |
| overlap8 | 2 | 01001010 10010100 | 0.837 | 0.935 | 0.919 | 0.836 |
| overlap9 | 1 | 010100100 | 1.000 | 1.000 | 1.000 | 1.000 |

## First flip point at the corners and centre (gate scale, idle scale)

| benchmark | (0.125, 0.125) | (0.125, 1) | (0.125, 8) | (1, 0.125) | (1, 1) | (1, 8) | (8, 0.125) | (8, 1) | (8, 8) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| toy | 0.0362 | 0.0504 | 0.0363 | 0.0927 | 0.0884 | 0.0425 | 0.0515 | 0.0453 | 0.0261 |
| bench2 | 0.1085 | 0.1966 | 0.1108 | 0.1822 | 0.2015 | 0.0993 | 0.0682 | 0.0657 | 0.0567 |
| chain6 | 0.1332 | 0.1738 | 0.0860 | 0.1854 | 0.1608 | 0.0883 | 0.0731 | 0.0733 | 0.0760 |
| chain10 | 0.2276 | 0.2640 | 0.1358 | 0.2312 | 0.1957 | 0.1432 | 0.1323 | 0.1325 | 0.1346 |
| overlap8 | 0.1514 | 0.2136 | 0.0928 | 0.1979 | 0.1837 | 0.0945 | 0.0868 | 0.0864 | 0.0841 |
| overlap9 | 0.1353 | 0.1715 | 0.0727 | 0.1779 | 0.1534 | 0.0806 | 0.0766 | 0.0765 | 0.0761 |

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
| bench2 | 1.0 | 4.0 | 21/21 | 0 | 0.00e+00 |
| bench2 | 4.0 | 1.0 | 21/21 | 0 | 0.00e+00 |
| bench2 | 0.125 | 8.0 | 21/21 | 0 | 0.00e+00 |
| bench2 | 8.0 | 0.125 | 21/21 | 0 | 0.00e+00 |
| chain6 | 0.25 | 4.0 | 21/21 | 0 | 0.00e+00 |
| chain6 | 4.0 | 0.25 | 21/21 | 0 | 0.00e+00 |
| chain6 | 1.0 | 4.0 | 21/21 | 0 | 0.00e+00 |
| chain6 | 4.0 | 1.0 | 21/21 | 0 | 0.00e+00 |
| chain6 | 0.125 | 8.0 | 21/21 | 0 | 0.00e+00 |
| chain6 | 8.0 | 0.125 | 21/21 | 0 | 0.00e+00 |
| chain10 | 0.25 | 4.0 | 21/21 | 0 | 0.00e+00 |
| chain10 | 4.0 | 0.25 | 21/21 | 0 | 0.00e+00 |
| chain10 | 1.0 | 4.0 | 21/21 | 0 | 2.22e-16 |
| chain10 | 4.0 | 1.0 | 21/21 | 0 | 0.00e+00 |
| chain10 | 0.125 | 8.0 | 21/21 | 0 | 2.22e-16 |
| chain10 | 8.0 | 0.125 | 21/21 | 0 | 0.00e+00 |
| overlap8 | 0.25 | 4.0 | 21/21 | 0 | 0.00e+00 |
| overlap8 | 4.0 | 0.25 | 21/21 | 0 | 0.00e+00 |
| overlap8 | 1.0 | 4.0 | 21/21 | 0 | 0.00e+00 |
| overlap8 | 4.0 | 1.0 | 21/21 | 0 | 2.22e-16 |
| overlap8 | 0.125 | 8.0 | 21/21 | 0 | 2.22e-16 |
| overlap8 | 8.0 | 0.125 | 10/21 | 9 | 2.01e-02 |
| overlap9 | 0.25 | 4.0 | 21/21 | 0 | 2.22e-16 |
| overlap9 | 4.0 | 0.25 | 21/21 | 0 | 0.00e+00 |
| overlap9 | 1.0 | 4.0 | 21/21 | 0 | 0.00e+00 |
| overlap9 | 4.0 | 1.0 | 21/21 | 0 | 0.00e+00 |
| overlap9 | 0.125 | 8.0 | 21/21 | 0 | 0.00e+00 |
| overlap9 | 8.0 | 0.125 | 20/21 | 1 | 3.11e-05 |
