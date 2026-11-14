"""Operational command line.

    python -m sva.cli retrain [--model lgbm_full] [--cutoff YYYY-MM] [--strategy mask|asis]
    python -m sva.cli score   --artifact models/lgbm_full_202609 [--origin YYYY-MM] [--out file.csv]
    python -m sva.cli monitor --artifact models/lgbm_full_202609 [--out file.json]

retrain  fits on data/raw up to the cutoff and writes an artifact directory under models/.
         Interval calibration is taken from results/backtest_forecasts.csv.gz when present.
score    forecasts the 12 months after the origin with the frozen artifact (no refit).
monitor  runs the data-drift and performance-drift checks; exit code 2 when either alarms,
         so a scheduler can branch on it.
"""
from __future__ import annotations

import argparse
import json
import sys

from . import backtest, config, evaluation, pipeline, serve


def _evm():
    if not (config.RESULTS / pipeline.FORECASTS).exists():
        return None
    Y, _ = pipeline.load_inputs()
    ev = backtest.attach_actuals(pipeline.load_forecasts(), Y)
    return evaluation.combined_strategy(ev, "mask")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sva")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("retrain")
    r.add_argument("--model", default=None, help="default: the champion in results/comparisons.json")
    r.add_argument("--cutoff", default=None)
    r.add_argument("--strategy", default="mask", choices=["mask", "asis"])
    r.add_argument("--out-dir", default=None)
    s = sub.add_parser("score")
    s.add_argument("--artifact", required=True)
    s.add_argument("--origin", default=None)
    s.add_argument("--out", default=None)
    m = sub.add_parser("monitor")
    m.add_argument("--artifact", required=True)
    m.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "retrain":
        model = a.model or pipeline.read_json("comparisons.json")["champion"]
        evm = _evm()
        if a.strategy != "mask":
            evm = None  # calibration residuals exist for the mask policy only
        print(serve.retrain(model, a.cutoff, a.strategy, a.out_dir, evm))
        return 0
    if a.cmd == "score":
        fc = serve.score(a.artifact, a.origin)
        if a.out:
            fc.to_csv(a.out, index=False)
        else:
            print(fc.to_string(index=False))
        return 0
    status = serve.monitor_status(a.artifact)
    text = json.dumps(status, indent=2)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)
    alarm = status["data_drift"]["alarm"] or bool(status["performance"].get("alarm_months"))
    return 2 if alarm else 0


if __name__ == "__main__":
    sys.exit(main())
