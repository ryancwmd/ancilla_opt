# Runtime scaling

| family | problem | N | active qubits | largest v2 group | v2 branches per evaluation | v2 train (s) | v1 train (s) | brute force (s) | v2 = brute force |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chain | chain2 | 2 | 7 | 2 | 4 | 10.7 | 0.1 | 0.9 | yes |
| chain | chain4 | 4 | 7 | 2 | 8 | 15.6 | 0.1 | 1.0 | yes |
| chain | chain6 | 6 | 7 | 2 | 12 | 18.4 | 0.2 | 0.3 | yes |
| chain | chain8 | 8 | 7 | 2 | 16 | 26.1 | 0.2 | 0.3 | yes |
| chain | chain10 | 10 | 7 | 2 | 20 | 32.8 | 0.5 | 0.5 | yes |
| chain | chain12 | 12 | 7 | 2 | 24 | 37.7 | 0.7 | 1.4 | yes |
| chain | chain14 | 14 | 7 | 2 | 28 | 44.0 | n/a | 4.9 | yes |
| chain | chain16 | 16 | 7 | 3 | 34 | 63.3 | n/a | 17.8 | yes |
| chain | chain20 | 20 | 7 | 3 | 44 | 85.2 | n/a | 286.7 | yes |
| overlap | overlapY | 3 | 8 | 3 | 8 | 55.1 | 0.2 | 1.1 | yes |
| overlap | overlapYZ | 5 | 8 | 3 | 12 | 70.9 | 0.2 | 1.4 | yes |
| overlap | overlapYZY | 8 | 8 | 5 | 40 | 382.6 | 0.7 | 0.7 | yes |

One training run of 300 Adam steps at noise scale s = 1, lam_a = 0.1, lam_d = 0.01; wall-clock seconds including compilation. v1 runs only for N <= 12 and brute force for N <= 20. Brute force runs before v1, so v1 reuses compiled kernels. Git 602c195.
