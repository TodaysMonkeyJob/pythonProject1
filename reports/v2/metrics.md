# V1 vs V2 on the Article 1 scenarios (V2-6 / TOD-62)

50 scenarios of `experiments/hfs/scenarios.yaml` (draft — author's expert labels, to be confirmed by the supervisor), the same events and seeds for both systems. V1 is scored on the original labels, V2 on the labels with the relabelling of `relabel.md` (inputs V2 no longer has). False alarm = level above the label, missed = below; missed critical = a critical scenario not called critical.

| System | Labels | Accuracy | Macro-F1 | False alarms | Missed | Missed critical |
| -- | -- | -- | -- | -- | -- | -- |
| V1 (deployed: triangular, IT2) | original | 0.94 | 0.938 | 1 | 2 | 0 |
| V1 type-1 | original | 0.96 | 0.956 | 1 | 1 | 0 |
| V2 shipped (additive, chain, pass_up activations) | relabelled | 0.90 | 0.898 | 2 | 3 | 1 |
| V2 conservative top table | relabelled | 0.88 | 0.876 | 2 | 4 | 1 |
| V2 joint top (64 derived rules) | relabelled | 0.90 | 0.898 | 2 | 3 | 1 |
| V2 pass_up peaks (TOD-61) | relabelled | 0.80 | 0.801 | 5 | 5 | 3 |
| V2 pass_up centroid (the spec literally) | relabelled | 0.48 | 0.424 | 18 | 8 | 7 |
| V2 shipped on the original labels | original | 0.76 | 0.760 | 3 | 9 | 1 |

## V2 shipped: where it differs from the labels

- false alarms: c03, a05
- missed: c07, c08, a04

Decision records of these scenarios:

- **c03**: повітря R1 — немає даних; відео R2 — помірний (0,29); звук R3 — низький (0,11) → R12 = помірний (0,29) → загальна загроза R = помірний (0,29); без даних: повітря R1
- **a05**: повітря R1 — немає даних; відео R2 — низький (0,11); звук R3 — критичний (0,85) → R12 = низький (0,11) → загальна загроза R = критичний (0,85); без даних: повітря R1
- **c07**: повітря R1 — немає даних; відео R2 — помірний (0,36); звук R3 — низький (0,11) → R12 = помірний (0,36) → загальна загроза R = помірний (0,36); без даних: повітря R1
- **c08**: повітря R1 — немає даних; відео R2 — низький (0,11); звук R3 — низький (0,11) → R12 = низький (0,11) → загальна загроза R = низький (0,11); без даних: повітря R1
- **a04**: повітря R1 — немає даних; відео R2 — низький (0,11); звук R3 — високий (0,57) → R12 = низький (0,11) → загальна загроза R = високий (0,67); без даних: повітря R1
