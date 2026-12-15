# T5 — продуктивність

Машина: Apple M2 Pro, 10 ядер, 16.0 ГБ RAM, Darwin 24.6.0, Python 3.12.3. Повторів на етап: 1000 (без розігріву). Raspberry Pi не вимірювався.

| Етап | n | p50, мс | p95, мс | p99, мс |
| -- | -- | -- | -- | -- |
| gas: conversion to C / C_cr | 10000 | 0.0004 | 0.0004 | 0.0005 |
| gas: mixture index + dynamics (event intake) | 1000 | 0.0167 | 0.0179 | 0.019 |
| gas: lower level + R1 | 1000 | 0.3369 | 0.3434 | 0.3495 |
| camera: R2 | 1000 | 0.3036 | 0.3103 | 0.316 |
| microphone: R3 | 1000 | 0.2507 | 0.2621 | 0.2646 |
| top level: R (supervisor) | 1000 | 0.1648 | 0.173 | 0.1775 |
| top level: R (additive) | 1000 | 0.1647 | 0.1689 | 0.1728 |
| decision: whole location (subsystems + top) | 1000 | 1.088 | 1.0986 | 1.1077 |
| gas: sensor frame parsing (PMS5003) | 10000 | 0.0007 | 0.0007 | 0.0008 |
| gas: graphene model (classifier + regressor) | 200 | 0.3393 | 0.3456 | 0.3514 |
| camera: frame capture (JPEG decode) | 1000 | 1.586 | 1.6218 | 1.6326 |
| camera: motion (adaptive MOG2) | 1000 | 2.7738 | 3.2394 | 3.9893 |
| camera: person detection (YOLO11n yolo11n.pt, 320 px) | 100 | 16.0322 | 17.9428 | 19.1963 |
| camera: face detection (YuNet) | 1000 | 12.0426 | 13.044 | 13.3795 |
| camera: face embedding (SFace) | 1000 | 15.3808 | 15.8686 | 16.6986 |
| microphone: lexicon lookup + threat t | 1000 | 0.0098 | 0.0118 | 0.0123 |
| microphone: WAV read | 100 | 0.0451 | 0.0477 | 0.0492 |
| microphone: VAD per fragment (12.7 s, 30 ms frames) | 100 | 1.1558 | 1.1655 | 1.1738 |
| microphone: Whisper tiny per fragment | 21 | 932.2063 | 1151.6733 | 1247.4909 |
| microphone: Whisper base per fragment | 21 | 1288.3457 | 1666.2079 | 1840.7327 |
| microphone: Whisper small per fragment | 21 | 3211.3188 | 3916.7194 | 4239.731 |
| end to end: event → decision in the log (one process) | 1000 | 1.0168 | 1.0312 | 1.0459 |
| end to end: event → bus → decision process → log (two processes) | 1000 | 1.0537 | 1.0759 | 1.1355 |

| Камер | RAM на процес, МБ | RAM разом, МБ | кадр/с на камеру | CPU середнє, % |
| -- | -- | -- | -- | -- |
| 1 | 419.0 | 419.0 | 52.87 | 91.8 |
| 2 | 422.1 | 844.2 | 39.29 | 100.0 |
| 4 | 366.2 | 1464.9 | 21.48 | 100.0 |
| 8 | 318.7 | 2549.9 | 9.79 | 100.0 |

Процес рішень (HFS) займає 56.0 МБ RAM. Найбільше камер, за якого кожна ще дає ≥ 5 кадр/с: 8.
