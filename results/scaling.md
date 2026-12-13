# Runtime scaling

| family | problem | N | active qubits | largest v2 group | v2 branches per evaluation | v2 train (s) | v1 train (s) | brute force (s) | v2 = brute force |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chain | chain2 | 2 | 7 | 2 | 4 | 10.6 | 0.1 | 0.8 | yes |
| chain | chain4 | 4 | 7 | 2 | 8 | 15.0 | 0.1 | 1.0 | yes |
| chain | chain6 | 6 | 7 | 2 | 12 | 18.7 | 0.2 | 0.3 | yes |
| chain | chain8 | 8 | 7 | 2 | 16 | 24.0 | 0.2 | 0.3 | yes |
| chain | chain10 | 10 | 7 | 2 | 20 | 30.1 | 0.4 | 0.5 | yes |
| chain | chain12 | 12 | 7 | 2 | 24 | 33.4 | 0.7 | 1.3 | yes |
| chain | chain14 | 14 | 7 | 2 | 28 | 41.2 | n/a | n/a | n/a |
| chain | chain16 | 16 | 7 | 3 | 34 | 59.5 | n/a | n/a | n/a |
| chain | chain20 | 20 | 7 | 3 | 44 | 78.3 | n/a | n/a | n/a |
| overlap | overlapY | 3 | 8 | 3 | 8 | 51.9 | 0.2 | 1.1 | yes |
| overlap | overlapYZ | 5 | 8 | 3 | 12 | 66.6 | 0.2 | 1.7 | yes |
| overlap | overlapYZY | 8 | 8 | 5 | 40 | 383.1 | 0.7 | 0.8 | yes |

One training run of 300 Adam steps at noise scale s = 1, lam_a = 0.1, lam_d = 0.01; wall-clock seconds including compilation. v1 and brute force run only for N <= 12. Brute force runs before v1, so v1 reuses compiled kernels. Git 5c2d4cd.
