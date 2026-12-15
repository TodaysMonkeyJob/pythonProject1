# T5 — продуктивність

Машина: Apple M2 Pro, 10 ядер, 16.0 ГБ RAM, Darwin 24.6.0, Python 3.12.3. Повторів на етап: 1000 (без розігріву). Raspberry Pi не вимірювався.

| Етап | n | p50, мс | p95, мс | p99, мс |
| -- | -- | -- | -- | -- |
| gas: conversion to C / C_cr | 10000 | 0.0004 | 0.0004 | 0.0004 |
| gas: mixture index + dynamics (event intake) | 1000 | 0.0168 | 0.0182 | 0.021 |
| gas: lower level + R1 | 1000 | 0.3376 | 0.3444 | 0.3557 |
| camera: R2 | 1000 | 0.3023 | 0.3084 | 0.3168 |
| microphone: R3 | 1000 | 0.2505 | 0.2603 | 0.2731 |
| top level: R (non_overestimating) | 1000 | 0.1641 | 0.1692 | 0.1774 |
| top level: R (additive) | 1000 | 0.1642 | 0.1693 | 0.1769 |
| decision: whole location (subsystems + top) | 1000 | 1.0845 | 1.1026 | 1.1381 |
| gas: sensor frame parsing (PMS5003) | 10000 | 0.0007 | 0.0007 | 0.0008 |
| gas: graphene model (classifier + regressor) | 200 | 0.3363 | 0.3525 | 0.3702 |
| camera: frame capture (JPEG decode) | 1000 | 1.5838 | 1.6478 | 1.6983 |
| camera: motion (adaptive MOG2) | 1000 | 2.5384 | 2.9522 | 3.146 |
| camera: person detection (YOLO11n yolo11n.pt, 320 px) | 100 | 15.7062 | 18.6708 | 21.0912 |
| camera: face detection (YuNet) | 1000 | 11.3893 | 13.07 | 14.8398 |
| camera: face embedding (SFace) | 1000 | 15.271 | 16.1805 | 16.8159 |
| microphone: lexicon lookup + threat t | 1000 | 0.0099 | 0.0118 | 0.0121 |
| microphone: WAV read | 100 | 0.045 | 0.0489 | 0.0506 |
| microphone: VAD per fragment (12.7 s, 30 ms frames) | 100 | 1.1559 | 1.1629 | 1.1679 |
| microphone: Whisper tiny per fragment | 21 | 906.9874 | 1140.7049 | 1263.0539 |
| microphone: Whisper base per fragment | 21 | 1318.1184 | 1674.9007 | 1846.0122 |
| microphone: Whisper small per fragment | 21 | 3201.2089 | 4030.7349 | 4234.7281 |
| end to end: event → decision in the log (one process) | 1000 | 1.023 | 1.037 | 1.0511 |
| end to end: event → bus → decision process → log (two processes) | 1000 | 1.0584 | 1.082 | 1.0919 |

| Камер | RAM на процес, МБ | RAM разом, МБ | кадр/с на камеру | CPU середнє, % |
| -- | -- | -- | -- | -- |
| 1 | 413.1 | 413.1 | 50.08 | 83.0 |
| 2 | 420.2 | 840.5 | 30.08 | 100.0 |
| 4 | 398.6 | 1594.4 | 14.99 | 99.9 |
| 8 | 328.9 | 2631.6 | 7.85 | 100.0 |

Процес рішень (HFS) займає 54.9 МБ RAM. Найбільше камер, за якого кожна ще дає ≥ 5 кадр/с: 8.
