# Study C: -log F in place of 1 - F

**Hypothesis (the first flip point is non-decreasing in noise), judged over four sets of noise scales.** A verdict is "supported" when it holds on every benchmark.

| read over | -log F | 1 - F |
| --- | --- | --- |
| the scales where F_hold >= 0.1 | supported (6 of 6) | not supported (0 of 6) |
| s rising by 2^(1/8) from 0.05 while F_hold >= 0.1 | supported (6 of 6) | not supported (0 of 6) |
| all scales, s = 0, 0.125, 0.25, 0.5, 1, 2, 4, 8 | not supported (0 of 6) | not supported (0 of 6) |
| the sweep scales, s = 0, 0.5, 1, 2 | not supported (5 of 6) | not supported (0 of 6) |

Base noise: p1 = 0.001, p2 = 0.01, p3 = 1-(1-p2)^6, t_layer = 3 µs, T1 = 200 µs, T2 = 150 µs; lam_d = 0.01.

## First exact flip point in lam_a

| benchmark | loss | s = 0 | s = 0.125 | s = 0.25 | s = 0.5 | s = 1 | s = 2 | s = 4 | s = 8 | largest s with F_hold >= 0.1 | monotone on sweep scales | monotone on all scales | monotone on F_hold >= 0.1 | monotone on F_hold >= 0.1, fine grid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| toy | 1-F | 0.0200 | 0.0362 | 0.0495 | 0.0691 | 0.0884 | 0.0879 | 0.0565 | 0.0261 | 4 | no | no | no | no |
| toy | -logF | 0.0200 | 0.0377 | 0.0551 | 0.0893 | 0.1547 | 0.2708 | 0.4171 | 0.2601 | 4 | yes | no | yes | yes |
| bench2 | 1-F | 0.0600 | 0.1085 | 0.1437 | 0.1850 | 0.2015 | 0.1551 | 0.0848 | 0.0567 | 2 | no | no | no | no |
| bench2 | -logF | 0.0600 | 0.1156 | 0.1699 | 0.2743 | 0.4638 | 0.7427 | 0.7488 | 0.0000 | 2 | yes | no | yes | yes |
| chain6 | 1-F | 0.0800 | 0.1332 | 0.1635 | 0.1833 | 0.1608 | 0.1062 | 0.0790 | 0.0760 | 1 | no | no | no | no |
| chain6 | -logF | 0.0800 | 0.1470 | 0.2119 | 0.3340 | 0.5315 | 0.5970 | 0.0315 | 0.0000 | 1 | yes | no | yes | yes |
| chain10 | 1-F | 0.1400 | 0.2276 | 0.2607 | 0.2559 | 0.1957 | 0.1453 | 0.1350 | 0.1346 | 1 | no | no | no | no |
| chain10 | -logF | 0.1400 | 0.2655 | 0.3853 | 0.5992 | 0.8329 | 0.3613 | 0.0061 | 0.0514 | 1 | no | no | yes | yes |
| overlap8 | 1-F | 0.0900 | 0.1514 | 0.1863 | 0.2090 | 0.1837 | 0.1218 | 0.0892 | 0.0841 | 1 | no | no | no | no |
| overlap8 | -logF | 0.0900 | 0.1670 | 0.2406 | 0.3762 | 0.5891 | 0.6870 | 0.0298 | 0.0000 | 1 | yes | no | yes | yes |
| overlap9 | 1-F | 0.0800 | 0.1353 | 0.1648 | 0.1806 | 0.1534 | 0.1020 | 0.0791 | 0.0761 | 1 | no | no | no | no |
| overlap9 | -logF | 0.0800 | 0.1507 | 0.2180 | 0.3408 | 0.5280 | 0.5839 | 0.0000 | 0.0007 | 1 | yes | no | yes | yes |

## Why the flip point turns over: fidelity of the hold and lowest-peak schedules

The fidelity part of a flip is F_hold - F_low under 1 - F and ln(F_hold / F_low) under -log F.

| benchmark | s | F hold | F lowest peak | F_hold - F_low | ln(F_hold / F_low) |
| --- | --- | --- | --- | --- | --- |
| toy | 0 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| toy | 0.125 | 0.9248 | 0.9086 | 0.0162 | 0.0177 |
| toy | 0.25 | 0.8557 | 0.8262 | 0.0295 | 0.0351 |
| toy | 0.5 | 0.7337 | 0.6846 | 0.0491 | 0.0693 |
| toy | 1 | 0.5430 | 0.4745 | 0.0684 | 0.1347 |
| toy | 2 | 0.3060 | 0.2381 | 0.0679 | 0.2508 |
| toy | 4 | 0.1113 | 0.0748 | 0.0365 | 0.3971 |
| toy | 8 | 0.0286 | 0.0225 | 0.0061 | 0.2401 |
| bench2 | 0 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| bench2 | 0.125 | 0.8963 | 0.8479 | 0.0485 | 0.0556 |
| bench2 | 0.25 | 0.8040 | 0.7203 | 0.0837 | 0.1099 |
| bench2 | 0.5 | 0.6484 | 0.5233 | 0.1250 | 0.2143 |
| bench2 | 1 | 0.4258 | 0.2843 | 0.1415 | 0.4038 |
| bench2 | 2 | 0.1922 | 0.0971 | 0.0951 | 0.6827 |
| bench2 | 4 | 0.0498 | 0.0250 | 0.0248 | 0.6888 |
| bench2 | 8 | 0.0118 | 0.0151 | -0.0033 | -0.2434 |
| chain6 | 0 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| chain6 | 0.125 | 0.8208 | 0.7676 | 0.0532 | 0.0670 |
| chain6 | 0.25 | 0.6753 | 0.5918 | 0.0835 | 0.1319 |
| chain6 | 0.5 | 0.4605 | 0.3572 | 0.1033 | 0.2540 |
| chain6 | 1 | 0.2223 | 0.1416 | 0.0808 | 0.4515 |
| chain6 | 2 | 0.0649 | 0.0387 | 0.0262 | 0.5170 |
| chain6 | 4 | 0.0205 | 0.0215 | -0.0010 | -0.0485 |
| chain6 | 8 | 0.0177 | 0.0217 | -0.0040 | -0.2018 |
| chain10 | 0 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| chain10 | 0.125 | 0.7430 | 0.6554 | 0.0876 | 0.1255 |
| chain10 | 0.25 | 0.5548 | 0.4341 | 0.1207 | 0.2453 |
| chain10 | 0.5 | 0.3146 | 0.1988 | 0.1159 | 0.4592 |
| chain10 | 1 | 0.1113 | 0.0557 | 0.0557 | 0.6929 |
| chain10 | 2 | 0.0267 | 0.0214 | 0.0053 | 0.2213 |
| chain10 | 4 | 0.0145 | 0.0195 | -0.0050 | -0.2947 |
| chain10 | 8 | 0.0148 | 0.0201 | -0.0054 | -0.3108 |
| overlap8 | 0 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| overlap8 | 0.125 | 0.8288 | 0.7674 | 0.0614 | 0.0770 |
| overlap8 | 0.25 | 0.6884 | 0.5921 | 0.0963 | 0.1506 |
| overlap8 | 0.5 | 0.4783 | 0.3592 | 0.1190 | 0.2862 |
| overlap8 | 1 | 0.2385 | 0.1448 | 0.0937 | 0.4991 |
| overlap8 | 2 | 0.0708 | 0.0390 | 0.0318 | 0.5970 |
| overlap8 | 4 | 0.0179 | 0.0187 | -0.0008 | -0.0445 |
| overlap8 | 8 | 0.0134 | 0.0193 | -0.0059 | -0.3628 |
| overlap9 | 0 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| overlap9 | 0.125 | 0.8100 | 0.7547 | 0.0553 | 0.0707 |
| overlap9 | 0.25 | 0.6580 | 0.5732 | 0.0848 | 0.1380 |
| overlap9 | 0.5 | 0.4383 | 0.3377 | 0.1006 | 0.2608 |
| overlap9 | 1 | 0.2032 | 0.1299 | 0.0734 | 0.4480 |
| overlap9 | 2 | 0.0555 | 0.0335 | 0.0220 | 0.5039 |
| overlap9 | 4 | 0.0151 | 0.0160 | -0.0009 | -0.0603 |
| overlap9 | 8 | 0.0119 | 0.0158 | -0.0039 | -0.2841 |

## Chosen schedules

| benchmark | (s, peak) levels | levels where the loss changes the schedule | changes (1 - F to -log F) |
| --- | --- | --- | --- |
| toy | 16 | 0 | none |
| bench2 | 16 | 1 | s=8 peak 2: 00 to 01 |
| chain6 | 16 | 1 | s=8 peak 2: 000000 to 001010 |
| chain10 | 16 | 4 | s=4 peak 1: 1010101010 to 1010101011; s=4 peak 2: 0000000000 to 0010101011; s=8 peak 1: 1010101010 to 1010101011; s=8 peak 2: 0000000000 to 0000001011 |
| overlap8 | 16 | 3 | s=4 peak 2: 01001010 to 10010101; s=8 peak 2: 01001010 to 10010101; s=8 peak 3: 00000000 to 00010101 |
| overlap9 | 16 | 4 | s=4 peak 2: 010100100 to 010100101; s=4 peak 3: 000000000 to 000100101; s=8 peak 2: 010100100 to 010100101; s=8 peak 3: 000000000 to 000100101 |

## Trained lam_a sweeps against brute force (21 lam_a in [0.01, 2], z0 = 0)

| benchmark | loss | s | optimal | misses outside +-15% of a flip | max excess J |
| --- | --- | --- | --- | --- | --- |
| toy | 1-F | 0 | 21/21 | 0 | 0.00e+00 |
| toy | 1-F | 0.5 | 21/21 | 0 | 0.00e+00 |
| toy | 1-F | 1 | 21/21 | 0 | 0.00e+00 |
| toy | 1-F | 2 | 21/21 | 0 | 0.00e+00 |
| toy | -logF | 0 | 21/21 | 0 | 0.00e+00 |
| toy | -logF | 0.5 | 21/21 | 0 | 0.00e+00 |
| toy | -logF | 1 | 21/21 | 0 | 0.00e+00 |
| toy | -logF | 2 | 21/21 | 0 | 0.00e+00 |
| bench2 | 1-F | 0 | 21/21 | 0 | 0.00e+00 |
| bench2 | 1-F | 0.5 | 21/21 | 0 | 0.00e+00 |
| bench2 | 1-F | 1 | 21/21 | 0 | 0.00e+00 |
| bench2 | 1-F | 2 | 21/21 | 0 | 0.00e+00 |
| bench2 | -logF | 0 | 21/21 | 0 | 0.00e+00 |
| bench2 | -logF | 0.5 | 21/21 | 0 | 0.00e+00 |
| bench2 | -logF | 1 | 21/21 | 0 | 0.00e+00 |
| bench2 | -logF | 2 | 21/21 | 0 | 0.00e+00 |
| chain6 | 1-F | 0 | 21/21 | 0 | 0.00e+00 |
| chain6 | 1-F | 0.5 | 20/21 | 0 | 1.00e-03 |
| chain6 | 1-F | 1 | 21/21 | 0 | 0.00e+00 |
| chain6 | 1-F | 2 | 20/21 | 0 | 2.29e-03 |
| chain6 | -logF | 0 | 21/21 | 0 | 0.00e+00 |
| chain6 | -logF | 0.5 | 21/21 | 0 | 0.00e+00 |
| chain6 | -logF | 1 | 20/21 | 0 | 3.19e-01 |
| chain6 | -logF | 2 | 21/21 | 0 | 0.00e+00 |
| chain10 | 1-F | 0 | 20/21 | 0 | 1.42e-03 |
| chain10 | 1-F | 0.5 | 21/21 | 0 | 0.00e+00 |
| chain10 | 1-F | 1 | 21/21 | 0 | 0.00e+00 |
| chain10 | 1-F | 2 | 21/21 | 0 | 0.00e+00 |
| chain10 | -logF | 0 | 20/21 | 0 | 1.42e-03 |
| chain10 | -logF | 0.5 | 21/21 | 0 | 0.00e+00 |
| chain10 | -logF | 1 | 21/21 | 0 | 0.00e+00 |
| chain10 | -logF | 2 | 13/21 | 6 | 5.73e-02 |
| overlap8 | 1-F | 0 | 8/21 | 12 | 1.01e-01 |
| overlap8 | 1-F | 0.5 | 15/21 | 6 | 4.28e-02 |
| overlap8 | 1-F | 1 | 17/21 | 4 | 3.61e-02 |
| overlap8 | 1-F | 2 | 18/21 | 3 | 2.48e-02 |
| overlap8 | -logF | 0 | 8/21 | 12 | 1.01e-01 |
| overlap8 | -logF | 0.5 | 17/21 | 3 | 2.37e-01 |
| overlap8 | -logF | 1 | 21/21 | 0 | 0.00e+00 |
| overlap8 | -logF | 2 | 21/21 | 0 | 0.00e+00 |
| overlap9 | 1-F | 0 | 8/21 | 12 | 6.85e-02 |
| overlap9 | 1-F | 0.5 | 14/21 | 6 | 1.01e-01 |
| overlap9 | 1-F | 1 | 17/21 | 4 | 3.26e-02 |
| overlap9 | 1-F | 2 | 18/21 | 3 | 2.37e-02 |
| overlap9 | -logF | 0 | 8/21 | 12 | 6.85e-02 |
| overlap9 | -logF | 0.5 | 15/21 | 5 | 2.47e-01 |
| overlap9 | -logF | 1 | 20/21 | 0 | 2.95e-01 |
| overlap9 | -logF | 2 | 21/21 | 0 | 0.00e+00 |

1-F: 448 of 504 trained runs optimal. Of the 50 misses outside the band, 47 free more gaps than brute force and 3 free fewer.

-logF: 457 of 504 trained runs optimal. Of the 38 misses outside the band, 34 free more gaps than brute force and 4 free fewer.
