# CAPTURE-24 benchmark forest reproduction (one-time use of P101-P151)

**Run:** 2026-12-01, 13:22:30 to 13:25:57 UTC, with
`./venv/bin/python src/scripts/benchmark_reproduction.py --mode final --include-test`.
It ran once, at our commit `3eeaf9d9747c07aa5905b16c10288209bb580f69` with window-cache
params hash `7615180ef6c499f2`. Raw output: `metrics.json`. The stamp in `metrics.json` has no `-dirty`
suffix, but that stamp ignores untracked files, so it does not prove a clean tree (see "Record-keeping
note" below).

**This is the only use of the test people P101-P151 before the final test** (see `TEST_ACCESS_LOG.md`).

- **Computed on them:** the forest's predictions and these aggregate numbers only:
  - macro-F1, Cohen's kappa, Matthews phi and accuracy;
  - per-class F1 and support;
  - window counts: the total, the labelled windows, and the per-class counts for WillettsSpecific2018 and Walmsley2020.
- **Not computed:** no caption features, no exploratory analysis, no plots and no per-person results.
- **Storage:** their windows and features stayed in memory. Nothing about them was written except `metrics.json`.

## Setup

| | |
|---|---|
| Benchmark code | github.com/OxWearables/capture24 at commit `f861b44f5675cb3e8294cd3d560d7a71a749616f` (2024-11-19). The files are kept unchanged in `third_party/capture24/`, which is gitignored because of the academic-use licence. SHA-256 of each file is in `metrics.json`. |
| Published reference | Chan et al. (2024), *CAPTURE-24: A large dataset of wrist-worn activity tracker data collected in the wild for human activity recognition*, Sci Data 11:1135, doi:10.1038/s41597-024-03960-3, Table 5(b), row "RF" (no HMM). arXiv:2402.19229v1 gives the same numbers. |
| Split | Train P001-P100, test P101-P151 (the official split in `benchmark.py`). |
| Windows and labels | **Ours** (`src/windowing.py`): 10-s non-overlapping bins from the first sample, exactly 1000 samples, no NaN. The label is the mode of the mapped WillettsSpecific2018 classes over annotated samples. Only labelled windows are used, as in the benchmark. |
| Model input | The raw 100 Hz samples of each window, as float32 (the benchmark's `load_data` dtype), taken before our 30 Hz resampling. |
| Features | The official `features.extract_features(xyz, sample_rate=100)`, unchanged: 32 features. |
| Forest | `imblearn.ensemble.BalancedRandomForestClassifier` with the official `rf.py` `DEFAULT_ATTRIBUTES`: `n_estimators=3000, replacement=True, sampling_strategy='not minority', oob_score=True, random_state=42, max_features='sqrt'`. We also set `bootstrap=True` explicitly (explained below), and `n_jobs=14`, which does not change the result. No hyper-parameter tuning, no HMM. |
| Packages | Python 3.14.1, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1, imbalanced-learn 0.14.2, statsmodels 0.15.0, joblib 1.6.0. The benchmark pins scikit-learn 1.5.2 and imbalanced-learn 0.12.4, which have no Python 3.14 wheels. |

**Why `bootstrap=True` is set:** in imbalanced-learn 0.12.4, `bootstrap` defaults to `'warn'`, which
means `True` (we checked `_forest.py` of the 0.12.4 wheel). From 0.13 the default is `False`.
Setting it explicitly reproduces the benchmark's behaviour.

## Results: ours vs published (per window, no HMM)

| Metric | Ours (P101-P151) | Published RF (95% CI) | Difference |
|---|---|---|---|
| Macro-F1 | **0.387** | 0.388 (0.386, 0.390) | -0.001 |
| Cohen's kappa | **0.490** | 0.514 (0.512, 0.516) | -0.024 |
| Matthews phi | **0.497** | 0.519 (0.518, 0.521) | -0.022 |
| Accuracy | 0.607 | not reported | |

Per-class F1 (support): sleep 0.885 (110,375); sitting 0.626 (102,943); household-chores 0.402
(24,494); walking 0.314 (22,463); mixed-activity 0.281 (17,108); vehicle 0.364 (11,020); standing 0.141
(9,693); manual-work 0.114 (5,196); sports 0.232 (2,599); bicycling 0.513 (2,557).

## Window and label counts

| | Ours | Current official code (Benchmark.ipynb output) | Paper |
|---|---|---|---|
| Test labelled windows, P101-P151 | **308,448** | 308,448 | 304,070 |
| Test Walmsley2020 counts (sleep / sedentary / light / MVPA) | 110,375 / 115,213 / 64,484 / 18,376 | 110,375 / 115,213 / 64,484 / 18,376 | not reported |
| Derivation labelled windows, P001-P100 | 626,314 | not reported | 618,129 |
| Derivation windows under the pre-2023 official rule (our `y_annomode`) | 618,129 | | 618,129 |

The notebook output at the pinned commit is for Walmsley2020 labels. Its windows are the same windows the
WillettsSpecific2018 run uses, because every annotation maps in both schemes.

- **Against the current official code:** our test window count and all four Walmsley2020 class
  supports match the notebook exactly.
- **On development people:** the independent check (`src/scripts/check_against_official.py`, results in
  `results/official_windowing_check_all_dev.json`) runs the unchanged official `prepare_data.make_windows`.
  On all 100 development people it gives the same 626,314 windows as our cache, with identical start times
  and identical WillettsSpecific2018 and Walmsley2020 labels.
- **Features:** on P003, P027 and P077 the official features of the official windows equal those of our
  windows bit for bit (`check_against_official.py --features`, results in `results/official_feature_check.json`).

**Why the paper's counts are smaller:** before the July 2023 refactor (commit `1dbdb98`), the official
`prepare_data.py` labelled a window by the mode of the raw annotation, with "unannotated" counted as a
value. It dropped windows where "unannotated" won. That is our `y_annomode` rule. Under it, P001-P100
give exactly the paper's 618,129 windows. So the paper's tables come from the older window rule. We
did not compute the corresponding test count (304,070 expected), so as not to use the test people again.

## Record-keeping note (added 2026-12-02)

Two things in the original record were less clear than they should have been. No test-set number
changes.

- **Clean tree not proven.** The commit stamp used then (`processed_cache.git_commit()`) checks only
  tracked files. Untracked files were present in the working tree. Results written from now on also
  record `git status --porcelain` and a `dirty` flag (`git_state`).
- **Ambiguous labels on development runs.** All files named `dry_run_*.json` used development people
  only (train on 80, score on 20). But only `dry_run_metrics.json` (13:11-13:17 UTC, stamp
  `6f4d469-dirty`) was the dry run before the one-time test run. `dry_run_annomode_metrics.json`
  (13:27-13:32), `dry_run_metrics_seed0.json` (13:33-13:34) and `dry_run_metrics_seed1.json`
  (13:34-13:35), all stamped `3eeaf9d-dirty`, ran **after** the test run (13:22-13:26). They were
  chosen after we had seen the kappa gap on the test people, so they are post-hoc investigations
  on development people, not pre-registered dry runs. The P003 feature bit-identity check behind the
  "Features" line above was an ad-hoc run that was not committed at the time. It is now
  `src/scripts/check_against_official.py --features`, which was re-run on P003, P027 and P077 on
  2026-12-02 (bit-identical).

## Interpretation

**Our data processing matches the benchmark's current code exactly.** The evidence:

- identical windows and labels on all 100 development people;
- identical features;
- identical test window and class counts.

**Macro-F1 reproduces the published value** (0.387 vs 0.388, inside its CI).

**Kappa and phi are about 2.3 points below the published values.** The evidence below says the cause is
the benchmark's own code history, not our processing:

1. **The benchmark's own notebook shows the same gap.** At the pinned commit, `Benchmark.ipynb`
   (current official code, RF, no smoothing, Walmsley2020) reports macro-F1 0.706 and kappa 0.647.
   The paper reports 0.711 and 0.665 for the same model and labels. That is the same pattern as ours:
   macro-F1 close, kappa about 2 points lower. The paper's RF numbers therefore cannot be reproduced
   exactly from the current official code either.
2. **The window rule is not the cause** (development people only). We trained on the 80 training
   people and evaluated on the 20 validation people from `data/splits/capture24_split.json`:

   | Development run (80 -> 20 people) | Macro-F1 | Kappa | Phi |
   |---|---|---|---|
   | Benchmark rule, seed 42 (`dry_run_metrics.json`) | 0.375 | 0.457 | 0.465 |
   | Pre-2023 annotation-mode rule, seed 42 (`dry_run_annomode_metrics.json`) | 0.376 | 0.459 | 0.467 |
   | Benchmark rule, seed 0 / seed 1 (`dry_run_metrics_seed{0,1}.json`) | 0.375 / 0.376 | 0.456 / 0.457 | 0.464 / 0.466 |

   Switching to the paper's window rule changes kappa by only +0.0015. Forest seeds change it by
   about 0.001.
3. **Tuned forest hyper-parameters may explain the gap.** The official `benchmark.py` builds each
   forest with `Classifier(model, seed, optimisedir=optimised_params/rf_<labels>.pkl)`, and `rf.py`'s
   `load_rf()` merges the hyper-parameters stored there (tuned with hyperopt over `max_depth`,
   `min_samples_split`, `min_samples_leaf`, `max_features`, `min_weight_fraction_leaf` and
   `max_leaf_nodes`, 100 evaluations, 3-fold macro-F1) over `DEFAULT_ATTRIBUTES`. Those tuned values
   are not in the repository, so we ran the untuned `DEFAULT_ATTRIBUTES`. If the paper's forest used
   tuned values, that alone could explain kappa 0.490 vs 0.514 and phi 0.497 vs 0.519 while leaving
   macro-F1 almost unchanged. We have not tested this: tuning and re-scoring would need the test
   people again.
4. **Otherwise: software versions, or a detail the paper does not report.** The forest settings,
   features and labels of the pre-2023 code (`rf.py` and `features.py` at `1dbdb98^`) are the same as
   now. What the paper and the notebook ran on, and we cannot replicate, are older scikit-learn and
   imbalanced-learn versions (tree-building and resampling internals) and possibly an older annotation
   dictionary. The paper mentions 40 features, while `features.py` both before and after the refactor
   yields 32. We cannot attribute the remaining ~2 kappa points further without using the test people
   again, and we will not do that.

**Conclusion:** the processing check passes. The benchmark's windows and labels are reproduced
exactly, and the benchmark forest on our windows gives the published macro-F1. The ~2-point kappa and
phi shortfall is also present in the benchmark authors' own current-code output, so it does not come
from our processing. For comparisons in this project, the reference RF numbers to use are ours
(macro-F1 0.387, kappa 0.490), because they come from the same windows and code version as our
other arms.
