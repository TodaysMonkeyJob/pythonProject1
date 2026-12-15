# T5 — продуктивність

Машина: Apple M2 Pro, 10 ядер, 16.0 ГБ RAM, Darwin 24.6.0, Python 3.12.3. Повторів на етап: 1000 (без розігріву). Raspberry Pi не вимірювався.

| Етап | n | p50, мс | p95, мс | p99, мс |
| -- | -- | -- | -- | -- |
| gas: conversion to C / C_cr | 10000 | 0.0004 | 0.0004 | 0.0004 |
| gas: mixture index + dynamics (event intake) | 1000 | 0.0167 | 0.0183 | 0.0205 |
| gas: lower level + R1 | 1000 | 0.3404 | 0.3472 | 0.354 |
| camera: R2 | 1000 | 0.3054 | 0.3117 | 0.3176 |
| microphone: R3 | 1000 | 0.2527 | 0.259 | 0.2639 |
| top level: R (non_overestimating) | 1000 | 0.1661 | 0.1715 | 0.1762 |
| top level: R (additive) | 1000 | 0.1661 | 0.1709 | 0.1743 |
| decision: whole location (subsystems + top) | 1000 | 1.0992 | 1.1103 | 1.12 |
| gas: sensor frame parsing (PMS5003) | 10000 | 0.0007 | 0.0007 | 0.0008 |
| gas: graphene model (classifier + regressor) | 200 | 0.3374 | 0.3462 | 0.3527 |
| camera: frame capture (JPEG decode) | 1000 | 1.5426 | 1.5567 | 1.5707 |
| camera: motion (adaptive MOG2) | 1000 | 2.6623 | 3.0915 | 3.2788 |
| camera: person detection (YOLO11n yolo11n.pt, 320 px) | 100 | 16.9429 | 21.4918 | 23.3831 |
| camera: face detection (YuNet) | 1000 | 11.3336 | 12.3115 | 13.4043 |
| camera: face embedding (SFace) | 1000 | 15.304 | 15.6918 | 16.2722 |
| microphone: lexicon lookup + threat t | 1000 | 0.01 | 0.0123 | 0.0127 |
| microphone: WAV read | 100 | 0.0444 | 0.0506 | 0.0683 |
| microphone: VAD per fragment (12.7 s, 30 ms frames) | 100 | 1.1599 | 1.1832 | 1.2108 |
| microphone: Whisper tiny per fragment | 21 | 915.9119 | 1201.1401 | 1290.3593 |
| microphone: Whisper base per fragment | 21 | 1331.4504 | 1705.0855 | 1830.4014 |
| microphone: Whisper small per fragment | 21 | 3241.8559 | 4074.9448 | 4300.2958 |
| end to end: event → decision in the log (one process) | 1000 | 1.0201 | 1.035 | 1.0486 |
| end to end: event → bus → decision process → log (two processes) | 1000 | 1.0537 | 1.0759 | 1.0926 |

| Камер | RAM на процес, МБ | RAM разом, МБ | кадр/с на камеру | CPU середнє, % |
| -- | -- | -- | -- | -- |
| 1 | 415.0 | 415.0 | 54.14 | 81.8 |
| 2 | 418.9 | 837.8 | 38.05 | 100.0 |
| 4 | 372.4 | 1489.6 | 19.54 | 100.0 |
| 8 | 335.2 | 2681.8 | 9.87 | 100.0 |

Процес рішень (HFS) займає 55.1 МБ RAM. Найбільше камер, за якого кожна ще дає ≥ 5 кадр/с: 8.
