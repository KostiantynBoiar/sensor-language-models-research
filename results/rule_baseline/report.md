# Rule baseline (validation people)

Trained on the labelled windows of the 80 training people (499,398 windows), scored on the 20 validation people (126,916 windows). WillettsSpecific2018, 10 classes, per window, no smoothing. Test people were not read.

**The rule baseline is `brf/features`** (min_samples_leaf=1, max_features=sqrt): validation macro-F1 0.420 ± 0.001 (mean ± sd over seeds [0, 1, 2, 3, 4]; per seed 0.419, 0.419, 0.420, 0.421, 0.419), balanced accuracy 0.502, Cohen's kappa 0.518.

It was chosen as the best of eight candidates (four classifiers × two inputs) by validation macro-F1 of its best of four pre-declared trials (seed 0). Validation people therefore chose both the trial and the candidate, so these scores are optimistic for the rule baseline; the test people will give the unbiased number.

## The eight candidates

| Candidate | Best trial | Macro-F1 (tuning seed) | Macro-F1, 5 seeds (mean ± sd) | Bal. acc. | Kappa | All four trials |
|---|---|---|---|---|---|---|
| `logreg/features` | C=1.0 | 0.343 | 0.343 ± 0.000 | 0.444 | 0.392 | 0.332 / 0.338 / 0.343 / 0.343 |
| `logreg/indicators` | C=0.001 | 0.371 | 0.371 ± 0.000 | 0.476 | 0.477 | 0.370 / 0.371 / 0.370 / 0.370 |
| `rff/features` | bandwidth=2.0, C=1.0 | 0.377 | 0.377 ± 0.002 | 0.470 | 0.431 | 0.311 / 0.364 / 0.310 / 0.377 |
| `rff/indicators` | bandwidth=2.0, C=1.0 | 0.369 | 0.371 ± 0.002 | 0.467 | 0.479 | 0.324 / 0.336 / 0.315 / 0.369 |
| `brf/features` **(selected)** | min_samples_leaf=1, max_features=sqrt | 0.419 | 0.420 ± 0.001 | 0.501 | 0.517 | 0.419 / 0.413 / 0.417 / 0.410 |
| `brf/indicators` | min_samples_leaf=1, max_features=0.3 | 0.390 | 0.390 ± 0.000 | 0.471 | 0.499 | 0.389 / 0.380 / 0.390 / 0.380 |
| `mlp/features` | hidden=512, weight_decay=0.1 | 0.413 | 0.411 ± 0.004 | 0.491 | 0.500 | 0.400 / 0.398 / 0.407 / 0.413 |
| `mlp/indicators` | hidden=128, weight_decay=0.1 | 0.368 | 0.376 ± 0.008 | 0.464 | 0.469 | 0.365 / 0.368 / 0.362 / 0.367 |

Trials in the order of `TRIAL_GRIDS` in `src/scripts/rule_baseline.py`. "Macro-F1 (tuning seed)", "Bal. acc." and "Kappa" are the best trial's validation scores at the tuning seed 0; "Macro-F1, 5 seeds" is the mean ± sd over seeds [0, 1, 2, 3, 4], which include the tuning seed that chose the trial and the candidate. The `features` input has 39 columns: the 37 caption features plus 2 missing indicators (roll undefined, no rhythm); `indicators` has 175.

## Grid edges and random-feature scaling (disclosure)

Apart from the four C values of `logreg`, every grid has two values per parameter, so most best trials sit at an edge of their grid; a best trial at the least regularised end (highest C) or at the strongest weight decay may be bettered outside the grid. The grids were pre-declared and are not changed after seeing these results. Best trials: `logreg/features`: highest C (1.0); `logreg/indicators`: no numeric grid edge; `rff/features`: highest bandwidth (2.0), highest C (1.0); `rff/indicators`: highest bandwidth (2.0), highest C (1.0); `brf/features`: lowest min_samples_leaf (1); `brf/indicators`: lowest min_samples_leaf (1); `mlp/features`: highest hidden (512), highest weight_decay (0.1); `mlp/indicators`: lowest hidden (128), highest weight_decay (0.1).

The random Fourier features z(x) = sqrt(2/D) cos(...) with D = 1024 go to the logistic regression unstandardised, so each column has a standard deviation of about 0.01-0.03 (at most 1/sqrt(D) = 0.031). The same C therefore means a far stronger L2 penalty (roughly 1000 times) than on standardised inputs, and the RFF trials with C = 0.001 are close to useless. An off-grid check reported by an independent review on 2026-12-02 (`rff/features`, bandwidth 1.0, C = 100; not run by this script and not used for selection) gave validation macro-F1 0.388, below the selected 0.420, so the selection would not change. The RFF scaling is kept here because the candidates were pre-declared; for the frozen-encoder probes the random features should be standardised (or C rescaled) before this readout is reused.

## Per-class F1 of the rule baseline (mean over seeds)

| Class | F1 | Validation windows | Validation people |
|---|---|---|---|
| sleep | 0.884 | 46,391 | 20 |
| sitting | 0.662 | 47,925 | 20 |
| standing | 0.188 | 4,322 | 20 |
| household-chores | 0.410 | 8,265 | 20 |
| manual-work | 0.117 | 1,019 | 3 |
| walking | 0.289 | 7,970 | 20 |
| mixed-activity | 0.306 | 4,294 | 17 |
| vehicle | 0.482 | 4,847 | 12 |
| sports | 0.133 | 535 | 2 |
| bicycling | 0.726 | 1,348 | 6 |

## Diagnostics (reference rows, not candidates)

The selected classifier and setting (`brf`, min_samples_leaf=1, max_features=sqrt, seed 0) on other inputs:

| Input | Macro-F1 | Bal. acc. | Kappa |
|---|---|---|---|
| Movement only (acceleration-magnitude caption features) | 0.370 | 0.453 | 0.430 |
| Time only (hour of day) | 0.154 | 0.243 | 0.260 |

## Notes

* Class imbalance: logistic regression, random features and the network use class-balanced weights (balanced); the balanced forest undersamples per tree. Fixed, not tuned.
* Undefined roll and rhythm features: training median plus one missing-indicator column per group.
* Logistic regression has no random part, so its seeds give identical scores.
* Total run time 32 min (fits that were reused from the cache count with their original time in `metrics.json`).
