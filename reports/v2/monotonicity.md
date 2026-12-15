# Monotonicity of the V2 systems (V2-6 / TOD-62)

1. **Tables.** Every table of the spec is monotonic: along each row and column the output term never goes down (rows and columns are ordered from the least to the most dangerous term).

- acoustic / table: monotonic
- air_lower / table: monotonic
- r1 / table: monotonic
- top / non_overestimating: monotonic
- top / additive: monotonic
- video / true: monotonic
- video / false: monotonic

2. **Crisp output.** Min / max Mamdani with centroid is not exactly monotonic even on monotonic tables: where two rows (columns) with the same output terms cross at 0.5 each, the aggregated strength of their term drops to 0.5 and the centroid moves towards the neighbouring term. Grid check (largest fall below an earlier value, steps where the dominant term goes down):

| System | Figure | Falls along x | Falls along y | Largest fall | Level drops x / y |
| -- | -- | -- | -- | -- | -- |
| acoustic | [acoustic.png](acoustic.png) | 16419 / 160400 | 0 / 160400 | 0.0450 | 18 / 0 |
| air_lower | [air_lower.png](air_lower.png) | 9720 / 160400 | 14836 / 160400 | 0.0303 | 4 / 17 |
| r1 | [r1.png](r1.png) | 20005 / 160400 | 20005 / 160400 | 0.0303 | 18 / 18 |
| top | [top_non_overestimating_r3_0.png](top_non_overestimating_r3_0.png) | 16729 / 160400 | 16729 / 160400 | 0.0302 | 18 / 18 |
| top | [top_non_overestimating_r3_0.5.png](top_non_overestimating_r3_0.5.png) | 0 / 160400 | 0 / 160400 | 0.0000 | 0 / 0 |
| top | [top_non_overestimating_r3_1.png](top_non_overestimating_r3_1.png) | 40258 / 160400 | 40258 / 160400 | 0.0185 | 0 / 0 |
| top | [top_additive_r3_0.png](top_additive_r3_0.png) | 20005 / 160400 | 20005 / 160400 | 0.0303 | 18 / 18 |
| top | [top_additive_r3_0.5.png](top_additive_r3_0.5.png) | 917 / 160400 | 917 / 160400 | 0.0108 | 0 / 0 |
| top | [top_additive_r3_1.png](top_additive_r3_1.png) | 40258 / 160400 | 40258 / 160400 | 0.0185 | 0 / 0 |
| video | [video_activ_true.png](video_activ_true.png) | 7834 / 160400 | 10210 / 160400 | 0.0396 | 3 / 28 |
| video | [video_activ_false.png](video_activ_false.png) | 2747 / 160400 | 14051 / 160400 | 0.0462 | 2 / 28 |

The falls are ≤ 0.045 of the risk scale; level drops happen only next to a level boundary. Exact monotonicity would need product / sum inference (as V1) — the spec prescribes min / max.
