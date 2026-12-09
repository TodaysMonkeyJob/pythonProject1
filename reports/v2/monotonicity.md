# Monotonicity of the V2 systems (V2-6 / TOD-62)

1. **Tables.** Every table of the spec is monotonic: along each row and column the output term never goes down (rows and columns are ordered from the least to the most dangerous term).

- acoustic / table: monotonic
- air_lower / table: monotonic
- r1 / table: monotonic
- top / supervisor: monotonic
- top / additive: monotonic
- video / true: monotonic
- video / false: monotonic

2. **Crisp output.** Min / max Mamdani with centroid is not exactly monotonic even on monotonic tables: where two rows (columns) with the same output terms cross at 0.5 each, the aggregated strength of their term drops to 0.5 and the centroid moves towards the neighbouring term. Grid check (largest fall below an earlier value, steps where the dominant term goes down):

| System | Figure | Falls along x | Falls along y | Largest fall | Level drops x / y |
| -- | -- | -- | -- | -- | -- |
| acoustic | [acoustic.png](acoustic.png) | 383 / 3660 | 0 / 3660 | 0.0449 | 3 / 0 |
| air_lower | [air_lower.png](air_lower.png) | 232 / 3660 | 354 / 3660 | 0.0276 | 1 / 2 |
| r1 | [r1.png](r1.png) | 466 / 3660 | 466 / 3660 | 0.0302 | 3 / 3 |
| top | [top_supervisor_r3_0.png](top_supervisor_r3_0.png) | 429 / 3660 | 429 / 3660 | 0.0301 | 3 / 3 |
| top | [top_supervisor_r3_0.5.png](top_supervisor_r3_0.5.png) | 0 / 3660 | 0 / 3660 | 0.0000 | 0 / 0 |
| top | [top_supervisor_r3_1.png](top_supervisor_r3_1.png) | 942 / 3660 | 942 / 3660 | 0.0185 | 0 / 0 |
| top | [top_additive_r3_0.png](top_additive_r3_0.png) | 466 / 3660 | 466 / 3660 | 0.0302 | 3 / 3 |
| top | [top_additive_r3_0.5.png](top_additive_r3_0.5.png) | 26 / 3660 | 26 / 3660 | 0.0107 | 0 / 0 |
| top | [top_additive_r3_1.png](top_additive_r3_1.png) | 942 / 3660 | 942 / 3660 | 0.0185 | 0 / 0 |
| video | [video_activ_true.png](video_activ_true.png) | 220 / 3660 | 278 / 3660 | 0.0366 | 0 / 4 |
| video | [video_activ_false.png](video_activ_false.png) | 106 / 3660 | 381 / 3660 | 0.0430 | 0 / 4 |

The falls are ≤ 0.045 of the risk scale; level drops happen only next to a level boundary. Exact monotonicity would need product / sum inference (as V1) — the spec prescribes min / max.
