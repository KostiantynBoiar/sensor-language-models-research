# Test-people access log

Every use of the held-out test people P101-P151 before the final test is
logged here (one entry per access). The proposal allows exactly one earlier
use: a logged reproduction of the CAPTURE-24 benchmark forest, to check that
our data processing matches the benchmark.

## 2026-12-01 13:22:30-13:25:57 UTC - benchmark forest reproduction (the only pre-final use)

- **Command:** `./venv/bin/python src/scripts/benchmark_reproduction.py --mode final --include-test --workers 6`,
  run once at commit `3eeaf9d` (clean tree). Before it ran, a dry run on development people
  only (80 train / 20 validation, `results/benchmark_reproduction/dry_run_metrics.json`) was used to
  debug the pipeline.
- **What was read:** the raw files `data/capture24/P101.csv.gz`-`P151.csv.gz`, which were cut into our
  10-s windows with WillettsSpecific2018 labels (`src/windowing.py`). Only labelled windows were kept,
  as the benchmark does. The official `features.py` was applied to their 100 Hz samples.
- **What was computed on them:** the predictions of a balanced random forest trained on P001-P100,
  and from those only aggregate numbers. These were macro-F1, Cohen's kappa, Matthews phi, accuracy,
  and per-class F1 and support. Window counts were also computed: the total, the labelled windows, and
  per-class counts for WillettsSpecific2018 and Walmsley2020.
- **What was not done:** no caption features, no exploratory analysis, no plots, and no per-person
  results. Nothing about the test people was written to disk except the aggregates in
  `results/benchmark_reproduction/metrics.json`. Their windows and features were held in memory only.
  Nothing was written to `data/processed/` or to the development feature cache. The run log, which
  held per-person window counts, was kept in a temporary scratch directory and deleted.
- **Result:** see `results/benchmark_reproduction/report.md`.
- **Re-run guard:** as of 2026-12-02, `--mode final` refuses to run while this log has the heading of
  this entry, while `results/benchmark_reproduction/metrics.json` exists, or with any other `--out-dir`.
  There is no `--force` override. Until then, the guard checked only `<out-dir>/metrics.json` and
  could be bypassed with `--force` or another `--out-dir`. No such run is known: no other final-mode
  output was found in this repository, and this entry is the only logged access. Since 2026-12-02 the
  final mode also writes `results/benchmark_reproduction/final_run.lock` before it reads any test
  person, and refuses while that file exists.
- **Record-keeping note (2026-12-02):** "clean tree" above rests on a commit stamp that ignores untracked
  files, so it is not proven. The development-only files `dry_run_annomode_metrics.json` and
  `dry_run_metrics_seed{0,1}.json` are named like dry runs, but they ran after this access
  (13:27-13:35 UTC). They are post-hoc checks on development people, prompted by the test result.
  Only `dry_run_metrics.json` (13:11-13:17 UTC) preceded it. None of them read P101-P151. See
  `results/benchmark_reproduction/report.md`.
