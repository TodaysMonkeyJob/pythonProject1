# V1 vs V2 on the Article 1 scenarios (V2-6 / TOD-62)

50 scenarios of `experiments/hfs/scenarios.yaml` (draft — author's expert labels, to be confirmed by a domain expert), the same events and seeds for both systems. V1 is scored on the original labels, V2 on the labels with the relabelling of `relabel.md` (inputs V2 no longer has). False alarm = level above the label, missed = below; missed critical = a critical scenario not called critical.

| System | Labels | Accuracy | Macro-F1 | False alarms | Missed | Missed critical |
| -- | -- | -- | -- | -- | -- | -- |
| V1 (deployed: triangular, IT2) | original | 0.94 | 0.938 | 1 | 2 | 0 |
| V1 type-1 | original | 0.96 | 0.956 | 1 | 1 | 0 |
| V2 shipped (non-overestimating top table, pass_up activations) | relabelled | 0.90 | 0.899 | 1 | 4 | 1 |
| V2 additive top table | relabelled | 0.92 | 0.920 | 1 | 3 | 1 |
| V2 pass_up peaks (TOD-61) | relabelled | 0.82 | 0.820 | 2 | 7 | 4 |
| V2 pass_up centroid (the spec literally) | relabelled | 0.56 | 0.486 | 13 | 9 | 7 |
| V2 shipped on the original labels | original | 0.76 | 0.763 | 2 | 10 | 1 |

## V2 shipped: where it differs from the labels

- false alarms: c03
- missed: c07, c08, a04, x08

Decision records of these scenarios:

- **c03**: повітря R1 — немає даних; відео R2 — помірний (0,29); звук R3 — низький (0,11) → загальна загроза R = помірний (0,29); збій сенсора: повітря R1
- **c07**: повітря R1 — немає даних; відео R2 — помірний (0,36); звук R3 — низький (0,11) → загальна загроза R = помірний (0,36); збій сенсора: повітря R1
- **c08**: повітря R1 — немає даних; відео R2 — низький (0,11); звук R3 — низький (0,11) → загальна загроза R = низький (0,11); збій сенсора: повітря R1
- **a04**: повітря R1 — немає даних; відео R2 — низький (0,11); звук R3 — помірний (0,49) → загальна загроза R = високий (0,60); збій сенсора: повітря R1
- **x08**: повітря R1 — помірний (0,41); відео R2 — помірний (0,33); звук R3 — низький (0,13) → загальна загроза R = помірний (0,41)
