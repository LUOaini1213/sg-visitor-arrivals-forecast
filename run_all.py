"""Reproduce results/ and regenerate README.md, docs/MODEL_CARD.md, brief/BRIEF.md.

    python run_all.py                  # everything except the backtest if its output exists
    python run_all.py --backtest       # also re-run the rolling-origin backtest (~7 min, 8 cores)
    python run_all.py --readme-only    # only re-render the documents from results/

Raw data comes from data/raw (committed snapshot). `python scripts/fetch_data.py --force` takes
a new snapshot; `python scripts/mutation_test.py` runs the mutation check (separate, slow).
"""
from __future__ import annotations

import argparse
import time

from sva import config, pipeline, report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--readme-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    if not a.readme_only:
        from sva import plots, stages
        t0 = time.time()
        if a.backtest or not (config.RESULTS / pipeline.FORECASTS).exists():
            pipeline.stage_backtest(a.jobs)
            print(f"[1/6] backtest {time.time() - t0:.0f}s", flush=True)
        elif pipeline.read_json("backtest_meta.json")["data_fingerprint"] != pipeline.data_fingerprint():
            raise SystemExit("data/raw changed since the backtest; re-run with --backtest")
        comp = stages.stage_evaluate()
        print("[2/6] evaluation", flush=True)
        stages.stage_segmentation()
        stages.stage_context()
        print("[3/6] segmentation + context", flush=True)
        stages.stage_monitor(comp["champion"])
        print("[4/6] monitor backtest", flush=True)
        stages.stage_serve(comp["champion"])
        print("[5/6] artifacts + forecast", flush=True)
        report.write_all()
        plots.make_all()
    else:
        report.write_all()
    print("[6/6] documents rendered", flush=True)


if __name__ == "__main__":
    main()
