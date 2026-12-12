# Runtime scaling

| family | problem | N | active qubits | largest v2 group | v2 branches per evaluation | v2 train (s) | v1 train (s) | brute force (s) | v2 = brute force |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chain | chain2 | 2 | 7 | 2 | 4 | 10.4 | 0.1 | 1.0 | yes |
| chain | chain4 | 4 | 7 | 2 | 8 | 15.2 | 0.3 | 0.3 | yes |
| chain | chain6 | 6 | 7 | 2 | 12 | 18.6 | 0.7 | 1.0 | yes |
| chain | chain8 | 8 | 7 | 2 | 16 | 23.7 | 3.1 | 3.1 | yes |
| chain | chain10 | 10 | 7 | 2 | 20 | 29.9 | 14.7 | 14.7 | yes |
| chain | chain12 | 12 | 7 | 2 | 24 | 33.6 | 70.5 | 70.2 | yes |
| chain | chain14 | 14 | 7 | 2 | 28 | 42.6 | n/a | n/a | n/a |
| chain | chain16 | 16 | 7 | 3 | 34 | 60.9 | n/a | n/a | n/a |
| chain | chain20 | 20 | 7 | 3 | 44 | 80.3 | n/a | n/a | n/a |
| overlap | overlapY | 3 | 8 | 3 | 8 | 54.1 | 0.2 | 1.0 | yes |
| overlap | overlapYZ | 5 | 8 | 3 | 12 | 69.9 | 0.9 | 1.1 | yes |
| overlap | overlapYZY | 8 | 8 | 5 | 40 | 396.0 | 10.6 | 10.0 | yes |

One training run of 300 Adam steps at noise scale s = 1, lam_a = 0.1, lam_d = 0.01; wall-clock seconds including compilation. v1 and brute force run only for N <= 12. Brute force runs before v1, so v1 reuses compiled kernels. Git afccdbb.
