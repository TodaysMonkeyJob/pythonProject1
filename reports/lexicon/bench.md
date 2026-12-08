# Danger-word lexicon — lookup benchmark

`python -m tools.lexicon_bench` on macOS-15.7.7-arm64-arm-64bit (arm64, Python 3.12.3).

| | |
| -- | -- |
| entries in the lookup | 1,100,967 (1260 real + 1,000,000 synthetic words + 100,000 synthetic phrases) |
| fragments | 5000 of 5–30 words |
| build (compile) | 3.76 s |
| p50 per fragment | 0.0293 ms |
| p99 per fragment | 0.0629 ms |
| max | 0.0772 ms |
| memory (peak RSS) | 1175.7 MB (before loading: 31.1 MB) |

Target p99 < 1 ms on the Raspberry Pi 5 at 1 M entries: met on this machine. The lookup does one hash lookup per word and one Aho–Corasick pass per fragment, so its time does not grow with the size of the lexicon; the memory does (Python dicts). Run the same command on the Raspberry Pi for the deployment numbers.
