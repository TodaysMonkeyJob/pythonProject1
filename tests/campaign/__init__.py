"""
TOD-72 test campaign of the autonomous system (Article 1): T1a public gas data, T1 harness and data sets, T2 surfaces,
T3 sensor configurations and failures, T4 natural speech, T5 performance, T6 report. One command runs it all::

    python -m tests.campaign [--only T1,T2] [--quick] [--seed 42]

Results go to ``reports/tests/<task>/`` (CSV + figures + summary.md, every file with the seed, config hash and git
commit); the report ``reports/tests/REPORT_uk.md`` (+ PDF) is generated from them.
"""
