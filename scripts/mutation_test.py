"""Mutation check: break the code on purpose and confirm the test suite notices.

Works on a throw-away copy of the repository (the working tree is never edited). For each
mutant: apply one textual change, run the suite with -x, record whether any test failed,
restore the file and check its SHA-256 is back to the original. The unmutated copy must pass
first, otherwise the run aborts. Writes results/mutation_report.json.

    python scripts/mutation_test.py
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COPY = ["sva", "tests", "data", "results", "models", "sql", "run_all.py"]
# test_readme_numbers checks the committed documents and this script's own output; it is not
# a test of the code under mutation.
# Fast unit tests first so that a killed mutant stops early; the slow CLI test runs last.
TEST_ORDER = ["tests/test_metrics.py", "tests/test_models.py", "tests/test_leakage.py",
              "tests/test_evaluation_monitor.py", "tests/test_data_holidays.py",
              "tests/test_sql.py", "tests/test_cli.py"]
PYTEST = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *TEST_ORDER]

MUTANTS = [
    dict(id="leak_feature_next_month", leak=True, file="sva/features.py",
         old="dev1=ds[i - 1] - level",
         new="dev1=logy[min(i + 1, n - 1)] - sidx[months[min(i + 1, n - 1)] - 1] - level",
         what="a lag feature reads next month's value instead of last month's"),
    dict(id="leak_training_future_targets", leak=True, file="sva/backtest.py",
         old='train = design[has_target & (design["target_month"] <= T)]',
         new='train = design[has_target & (design["origin"] <= T)]',
         what="LightGBM training rows filtered on origin, so targets after the forecast origin get in"),
    dict(id="leak_calibration_future_errors", leak=True, file="sva/evaluation.py",
         old='known = np.searchsorted(target, origin, side="right")',
         new="known = np.full(len(origin), len(target))",
         what="interval radius computed from all errors, including ones not yet published"),
    dict(id="covid_mask_one_month_short", leak=False, file="sva/features.py",
         old="out.loc[config.COVID_START:config.COVID_END] = np.nan",
         new='out.loc[config.COVID_START:"2022-02"] = np.nan',
         what="COVID mask ends a month early"),
    dict(id="conformal_no_finite_sample_correction", leak=False, file="sva/metrics.py",
         old="k = math.ceil((n + 1) * level)", new="k = math.ceil(n * level)",
         what="conformal quantile without the (n+1) correction"),
    dict(id="mase_scale_lag1", leak=False, file="sva/metrics.py",
         old="np.abs(y[season:] - y[:-season])", new="np.abs(y[1:] - y[:-1])",
         what="MASE denominator uses the naive (lag-1) error instead of the seasonal-naive one"),
    dict(id="monitor_threshold_two_sigma", leak=False, file="sva/monitor.py",
         old="roll.mean() + PERF_SIGMA * roll.std(ddof=1)",
         new="roll.mean() + (PERF_SIGMA - 1) * roll.std(ddof=1)",
         what="performance-monitor threshold at mean + 2 sd instead of mean + 3 sd"),
    dict(id="pre_window_scores_covid_targets", leak=False, file="sva/evaluation.py",
         old='return (ev["origin"] >= ts(config.PRE_EVAL_START)) & (ev["target_month"] <= ts(config.PRE_LAST_TARGET))',
         new='return (ev["origin"] >= ts(config.PRE_EVAL_START)) & (ev["target_month"] <= ts(config.COVID_END))',
         what="pre-COVID evaluation window lets in forecasts whose target is a closed-border month"),
]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(cwd: Path) -> tuple[int, str, float]:
    t0 = time.time()
    p = subprocess.run(PYTEST, cwd=cwd, capture_output=True, text=True)
    lines = [l for l in p.stdout.splitlines() if l.strip()]
    failed = [l for l in lines if l.startswith("FAILED") or l.startswith("ERROR")]
    return p.returncode, (failed[0] if failed else (lines[-1] if lines else "")), time.time() - t0


def check_anchors() -> None:
    """Fail fast: every mutant's anchor must occur exactly once before anything runs."""
    bad = [f"{m['id']} ({(ROOT / m['file']).read_text(encoding='utf-8').count(m['old'])}x in {m['file']})"
           for m in MUTANTS if (ROOT / m["file"]).read_text(encoding="utf-8").count(m["old"]) != 1]
    if bad:
        raise SystemExit("anchor not found exactly once: " + ", ".join(bad))
    if set(TEST_ORDER) | {"tests/test_readme_numbers.py"} != {
            f"tests/{p.name}" for p in (ROOT / "tests").glob("test_*.py")}:
        raise SystemExit("TEST_ORDER does not list every test file except test_readme_numbers.py")


def main() -> None:
    check_anchors()
    originals = {m["file"]: sha(ROOT / m["file"]) for m in MUTANTS}
    collect = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
                             cwd=ROOT, capture_output=True, text=True).stdout
    n_tests = int(re.search(r"(\d+) tests? collected", collect).group(1))
    with tempfile.TemporaryDirectory(prefix="sva_mut_") as tmp:
        work = Path(tmp) / "repo"
        work.mkdir()
        for c in COPY:
            src = ROOT / c
            (shutil.copytree if src.is_dir() else shutil.copy2)(src, work / c,
                                                                **({"ignore": shutil.ignore_patterns("__pycache__")} if src.is_dir() else {}))
        code, summary, secs = run(work)
        print(f"baseline: exit {code} ({secs:.0f}s) {summary}", flush=True)
        if code != 0:
            raise SystemExit("unmutated suite fails; fix that first")
        results = []
        for m in MUTANTS:
            f = work / m["file"]
            original = f.read_bytes()   # restored as bytes: a Windows checkout may have CRLF endings
            text = f.read_text(encoding="utf-8")
            if text.count(m["old"]) != 1:
                raise SystemExit(f"{m['id']}: anchor not found exactly once in {m['file']}")
            f.write_text(text.replace(m["old"], m["new"]), encoding="utf-8", newline="")
            code, summary, secs = run(work)
            f.write_bytes(original)
            restored = sha(f) == originals[m["file"]]
            killed = code != 0
            results.append(dict(id=m["id"], file=m["file"], what=m["what"], leak=m["leak"],
                                killed=killed, first_failure=summary, seconds=round(secs, 1),
                                restored=restored))
            print(f"{m['id']}: {'KILLED' if killed else 'SURVIVED'} ({secs:.0f}s) {summary}", flush=True)
        code, summary, _ = run(work)
        restored_suite_passes = code == 0
    report = {
        "total": len(results), "caught": sum(r["killed"] for r in results),
        "n_tests_baseline": n_tests, "mutants": results,
        "restored_clean": all(r["restored"] for r in results) and restored_suite_passes
                          and all(sha(ROOT / f) == h for f, h in originals.items()),
        "note": "run on a temporary copy; test_readme_numbers.py excluded from mutant runs",
    }
    (ROOT / "results" / "mutation_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"{report['caught']}/{report['total']} killed; restored_clean={report['restored_clean']}")


if __name__ == "__main__":
    main()
