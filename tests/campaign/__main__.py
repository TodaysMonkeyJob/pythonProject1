"""
The whole test campaign of the autonomous system (TOD-72) in one command::

    python -m tests.campaign [--only T1,T2] [--quick] [--seed 42] [--no-download] [--no-pdf]

Order (the sub-tasks' dependencies): T1a public data (download + conversion; skipped without network or with
``--no-download`` — the committed scenario files are used) → T1 data sets and harness → T2 surfaces → T3 sensor
configurations and failures → T4 natural speech → T5 performance → T6 report. ``--quick`` runs every stage on a
subset (minutes instead of an hour) — for checking the code, not for the report.
"""
import argparse
import time

STAGES = ("T1a", "T1", "T2", "T3", "T4", "T5", "T6")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", default="", help=f"comma-separated stages of {', '.join(STAGES)}")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args(argv)
    chosen = [s for s in args.only.split(",") if s] or list(STAGES)
    seed = ["--seed", str(args.seed)]
    quick = ["--quick"] if args.quick else []
    for stage in chosen:
        began = time.time()
        print(f"=== {stage}", flush=True)
        if stage == "T1a":
            from tests.campaign.public_data import convert, download

            if not args.no_download:
                try:
                    download.main([])
                except Exception as e:  # no network: the committed scenarios stay valid
                    print(f"T1a download skipped: {e}")
            try:
                convert.main(seed)
            except (OSError, FileNotFoundError) as e:
                print(f"T1a conversion skipped (raw data missing: {e}); committed scenarios used")
        elif stage == "T1":
            from tests.campaign import t1

            t1.main(seed + quick)
        elif stage == "T2":
            from tests.campaign import t2

            t2.main(seed + (["--points", "41"] if args.quick else []))
        elif stage == "T3":
            from tests.campaign import t3

            t3.main(seed + quick)
        elif stage == "T4":
            from tests.campaign import t4

            t4.main(seed + quick)
        elif stage == "T5":
            from bench import run_all

            run_all.main(seed + quick)
        elif stage == "T6":
            from tests.campaign import t6

            t6.main(["--no-pdf"] if args.no_pdf else [])
        print(f"=== {stage} done in {time.time() - began:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
