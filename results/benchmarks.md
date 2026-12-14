# Benchmarks: baselines and brute force
Backend: A: sim.run_discrete. lam_d = 0.01. Git 602c195.

## toy (8 qubits, decisions ['a_gap'], extra_depth [2], extra_2q [12])

| schedule | peak ancillas | physical qubits | depth (layers) | 2q-equiv | F (s=0.0) | F (s=0.5) | F (s=1.0) | F (s=2.0) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no reuse | 2 | 8 | 7 | 37 | 1.0000 | 0.7337 | 0.5430 | 0.3060 |
| hold, reassigned | 2 | 8 | 7 | 37 | 1.0000 | 0.7337 | 0.5430 | 0.3060 |
| d = 0 | 2 | 8 | 7 | 37 | 1.0000 | 0.7337 | 0.5430 | 0.3060 |
| d = 1 | 1 | 7 | 9 | 49 | 1.0000 | 0.6846 | 0.4745 | 0.2381 |

Brute-force flip thresholds in lam_a, fidelity loss -log F (J linear in lam_a):

- s = 0.0: 0.0200 (0 to 1)
- s = 0.5: 0.0893 (0 to 1)
- s = 1.0: 0.1547 (0 to 1)
- s = 2.0: 0.2708 (0 to 1)

Brute-force flip thresholds in lam_a, fidelity loss 1 - F (J linear in lam_a):

- s = 0.0: 0.0200 (0 to 1)
- s = 0.5: 0.0691 (0 to 1)
- s = 1.0: 0.0884 (0 to 1)
- s = 2.0: 0.0879 (0 to 1)

## bench2 (9 qubits, decisions ['a_gap1', 'a_gap2'], extra_depth [2, 4], extra_2q [12, 12])

| schedule | peak ancillas | physical qubits | depth (layers) | 2q-equiv | F (s=0.0) | F (s=0.5) | F (s=1.0) | F (s=2.0) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no reuse | 2 | 9 | 9 | 56 | 1.0000 | 0.6484 | 0.4259 | 0.1924 |
| hold, reassigned | 2 | 8 | 9 | 56 | 1.0000 | 0.6484 | 0.4258 | 0.1922 |
| d = 00 | 2 | 8 | 9 | 56 | 1.0000 | 0.6484 | 0.4258 | 0.1922 |
| d = 01 | 2 | 8 | 13 | 68 | 1.0000 | 0.5599 | 0.3228 | 0.1199 |
| d = 10 | 2 | 8 | 11 | 68 | 1.0000 | 0.6052 | 0.3729 | 0.1512 |
| d = 11 | 1 | 7 | 15 | 80 | 1.0000 | 0.5233 | 0.2843 | 0.0971 |

Brute-force flip thresholds in lam_a, fidelity loss -log F (J linear in lam_a):

- s = 0.0: 0.0600 (00 to 11)
- s = 0.5: 0.2743 (00 to 11)
- s = 1.0: 0.4638 (00 to 11)
- s = 2.0: 0.7427 (00 to 11)

Brute-force flip thresholds in lam_a, fidelity loss 1 - F (J linear in lam_a):

- s = 0.0: 0.0600 (00 to 11)
- s = 0.5: 0.1850 (00 to 11)
- s = 1.0: 0.2015 (00 to 11)
- s = 2.0: 0.1551 (00 to 11)

## chain6 (9 qubits, decisions ['A_gap1', 'A_gap2', 'A_gap3', 'A_gap4', 'A_gap5', 'A_gap6'], extra_depth [3, 4, 3, 2, 2, 2], extra_2q [12, 12, 12, 12, 12, 12])

| schedule | peak ancillas | physical qubits | depth (layers) | 2q-equiv | F (s=0.0) | F (s=0.5) | F (s=1.0) | F (s=2.0) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no reuse | 2 | 9 | 19 | 99 | 1.0000 | 0.4605 | 0.2223 | 0.0647 |
| hold, reassigned | 2 | 7 | 19 | 99 | 1.0000 | 0.4605 | 0.2223 | 0.0649 |
| d = 101010 | 1 | 6 | 27 | 135 | 1.0000 | 0.3572 | 0.1416 | 0.0387 |
| d = 111111 | 1 | 6 | 35 | 171 | 1.0000 | 0.2692 | 0.0892 | 0.0277 |

Rows: baselines, all-free, and every brute-force argmin; the JSON has all 64 schedules.

Brute-force flip thresholds in lam_a, fidelity loss -log F (J linear in lam_a):

- s = 0.0: 0.0800 (000000 to 101010)
- s = 0.5: 0.3340 (000000 to 101010)
- s = 1.0: 0.5315 (000000 to 101010)
- s = 2.0: 0.5970 (000000 to 101010)

Brute-force flip thresholds in lam_a, fidelity loss 1 - F (J linear in lam_a):

- s = 0.0: 0.0800 (000000 to 101010)
- s = 0.5: 0.1833 (000000 to 101010)
- s = 1.0: 0.1608 (000000 to 101010)
- s = 2.0: 0.1062 (000000 to 101010)

## chain10 (11 qubits, decisions ['A_gap1', 'A_gap2', 'A_gap3', 'A_gap4', 'A_gap5', 'A_gap6', 'A_gap7', 'A_gap8', 'A_gap9', 'A_gap10'], extra_depth [3, 4, 3, 2, 2, 2, 3, 4, 3, 2], extra_2q [12, 12, 12, 12, 12, 12, 12, 12, 12, 12])

| schedule | peak ancillas | physical qubits | depth (layers) | 2q-equiv | F (s=0.0) | F (s=0.5) | F (s=1.0) | F (s=2.0) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no reuse | 2 | 11 | 28 | 152 | 1.0000 | 0.3146 | 0.1112 | 0.0261 |
| hold, reassigned | 2 | 7 | 28 | 152 | 1.0000 | 0.3146 | 0.1113 | 0.0267 |
| d = 1010101010 | 1 | 6 | 42 | 212 | 1.0000 | 0.1988 | 0.0557 | 0.0214 |
| d = 1111111111 | 1 | 6 | 56 | 272 | 1.0000 | 0.1260 | 0.0342 | 0.0212 |

Rows: baselines, all-free, and every brute-force argmin; the JSON has all 1024 schedules.

Brute-force flip thresholds in lam_a, fidelity loss -log F (J linear in lam_a):

- s = 0.0: 0.1400 (0000000000 to 1010101010)
- s = 0.5: 0.5992 (0000000000 to 1010101010)
- s = 1.0: 0.8329 (0000000000 to 1010101010)
- s = 2.0: 0.3613 (0000000000 to 1010101010)

Brute-force flip thresholds in lam_a, fidelity loss 1 - F (J linear in lam_a):

- s = 0.0: 0.1400 (0000000000 to 1010101010)
- s = 0.5: 0.2559 (0000000000 to 1010101010)
- s = 1.0: 0.1957 (0000000000 to 1010101010)
- s = 2.0: 0.1453 (0000000000 to 1010101010)

## overlap8 (10 qubits, decisions ['A_gap1', 'B_gap1', 'A_gap2', 'A_gap3', 'B_gap2', 'A_gap4', 'B_gap3', 'A_gap5'], extra_depth [3, 3, 3, 3, 3, 2, 2, 3], extra_2q [12, 12, 12, 12, 12, 12, 12, 12])

| schedule | peak ancillas | physical qubits | depth (layers) | 2q-equiv | F (s=0.0) | F (s=0.5) | F (s=1.0) | F (s=2.0) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no reuse | 3 | 10 | 16 | 101 | 1.0000 | 0.4783 | 0.2386 | 0.0708 |
| hold, reassigned | 3 | 8 | 16 | 101 | 1.0000 | 0.4783 | 0.2385 | 0.0708 |
| d = 01001010 | 2 | 7 | 25 | 137 | 1.0000 | 0.3592 | 0.1448 | 0.0390 |
| d = 11111111 | 2 | 7 | 35 | 197 | 1.0000 | 0.2567 | 0.0822 | 0.0239 |

Rows: baselines, all-free, and every brute-force argmin; the JSON has all 256 schedules.

Brute-force flip thresholds in lam_a, fidelity loss -log F (J linear in lam_a):

- s = 0.0: 0.0900 (00000000 to 01001010)
- s = 0.5: 0.3762 (00000000 to 01001010)
- s = 1.0: 0.5891 (00000000 to 01001010)
- s = 2.0: 0.6870 (00000000 to 01001010)

Brute-force flip thresholds in lam_a, fidelity loss 1 - F (J linear in lam_a):

- s = 0.0: 0.0900 (00000000 to 01001010)
- s = 0.5: 0.2090 (00000000 to 01001010)
- s = 1.0: 0.1837 (00000000 to 01001010)
- s = 2.0: 0.1218 (00000000 to 01001010)

## overlap9 (10 qubits, decisions ['A_gap1', 'B_gap1', 'A_gap2', 'B_gap2', 'A_gap3', 'A_gap4', 'B_gap3', 'A_gap5', 'B_gap4'], extra_depth [3, 3, 2, 2, 3, 3, 2, 3, 2], extra_2q [12, 12, 12, 12, 12, 12, 12, 12, 12])

| schedule | peak ancillas | physical qubits | depth (layers) | 2q-equiv | F (s=0.0) | F (s=0.5) | F (s=1.0) | F (s=2.0) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no reuse | 3 | 10 | 18 | 108 | 1.0000 | 0.4384 | 0.2034 | 0.0556 |
| hold, reassigned | 3 | 8 | 18 | 108 | 1.0000 | 0.4383 | 0.2032 | 0.0555 |
| d = 010100100 | 2 | 7 | 26 | 144 | 1.0000 | 0.3377 | 0.1299 | 0.0335 |
| d = 111111111 | 2 | 7 | 38 | 216 | 1.0000 | 0.2280 | 0.0683 | 0.0209 |

Rows: baselines, all-free, and every brute-force argmin; the JSON has all 512 schedules.

Brute-force flip thresholds in lam_a, fidelity loss -log F (J linear in lam_a):

- s = 0.0: 0.0800 (000000000 to 010100100)
- s = 0.5: 0.3408 (000000000 to 010100100)
- s = 1.0: 0.5280 (000000000 to 010100100)
- s = 2.0: 0.5839 (000000000 to 010100100)

Brute-force flip thresholds in lam_a, fidelity loss 1 - F (J linear in lam_a):

- s = 0.0: 0.0800 (000000000 to 010100100)
- s = 0.5: 0.1806 (000000000 to 010100100)
- s = 1.0: 0.1534 (000000000 to 010100100)
- s = 2.0: 0.1020 (000000000 to 010100100)
