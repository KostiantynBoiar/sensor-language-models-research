# Sensor-Language Model Research Experiments

Project checklist for **Do Sensor-Language Models Learn More Than Their Caption Rules?**

## 1. Project setup
- [x] Set up the repository structure.
- [x] Set up the Python environment and install dependencies.
- [x] Configure Git and `.gitignore`.

## 2. Dataset preparation
- [x] Download and organise CAPTURE-24.
- [x] Inspect the dataset and annotation files.
- [x] Create the train, validation and test participant splits (validation stratified by class, seed 42).
- [x] Verify that the splits are participant-disjoint.
- [x] Save and document the splits.

## 3. Data processing
- [x] Implement sensor data loading.
- [x] Implement 10-second window extraction (benchmark convention, timestamp bins, anti-aliased 30 Hz resampling).
- [x] Cache windows per participant (P001-P100).
- [x] Implement the 37 caption features with fixed physical thresholds (NaN where roll or a dominant rhythm is undefined).
- [x] Validate the processed data (validator steps 1-6).
- [x] Check windows and labels against the official CAPTURE-24 code (exact match on all 100 development people; `src/scripts/check_against_official.py`; official features bit-identical on P003, P027, P077 with `--features`).
- [x] Logged reproduction of the benchmark forest on P101-P151, the only use of test people before the final test (macro-F1 0.387 vs published 0.388; kappa 0.490 vs 0.514; see `results/benchmark_reproduction/report.md` and `TEST_ACCESS_LOG.md`).

## 4. Caption generation
- [x] Define the caption statements and templates (175 statements, including "Wrist roll is undefined." and "There is no dominant rhythm.").
- [x] Implement caption generation (levels from percentiles fitted on all training windows, on the defined values only).
- [x] Ensure captions contain no activity names or time-of-day information.
- [x] Audit the generated captions on training people (`results/caption_audit/report.md`; frozen CLIP ViT-L/14 text encoder, ViT-B/32 as a cross-check).

## 5. Baselines
- [x] Implement the feature-based rule baseline (`src/scripts/rule_baseline.py`: caption features with training-median imputation plus undefined-group indicators, or the 175 statement indicators; 8 candidates with 4 pre-declared trials each).
- [x] Implement the required classification readouts (`src/readouts.py`: logistic regression, logistic regression on 1,024 random Fourier features, the benchmark balanced random forest, a one-hidden-layer network; class-balanced weights).
- [x] Establish baseline results on validation people (`results/rule_baseline/report.md`): the rule baseline is the balanced forest on the caption features, macro-F1 0.420 ± 0.001 over 5 seeds; movement-only and time-only diagnostics reported.

## 6. Model development
- [x] Implement the sensor encoder (`src/encoders.py`: harnet10 from ssl-wearables, unchanged; projection heads).
- [x] Integrate the frozen CLIP text encoder (`src/targets.py`: statement tables from CLIP ViT-L/14, slot codes, random vectors; decodability check in `results/targets/report.md`).
- [ ] Implement contrastive training.
- [ ] Implement the alternative training controls.
- [ ] Configure experiment seeds and training settings.

## 7. Training and validation
- [ ] Run initial experiments.
- [ ] Tune model settings using validation participants.
- [ ] Compare training controls.
- [ ] Finalise the experimental configuration.

## 8. Evaluation
- [ ] Freeze the experimental protocol.
- [ ] Finalise the statistical analysis plan.
- [ ] Evaluate models on held-out test participants.
- [ ] Compare macro-F1 results.
- [ ] Analyse results and draw conclusions.

## 9. Further experiments
- [ ] Audit existing sensor-language models.
- [ ] Experiment with alternative caption pipelines.
- [ ] Develop and evaluate a simplified model.
- [ ] Compare model performance and computational cost.

### 9a. Other datasets (secondary, after the main experiment, pre-registered)
Both have labels annotated from video, not from the signal.

- **WEAR** (Bock et al., IMWUT 2024; <https://mariusbock.github.io/wear/>; CC BY-NC-SA 4.0):
  22 people, Bangle.js watches on both wrists and ankles, 50 Hz, ±8 g, 18 outdoor workout
  activities plus NULL. Question: does the frozen CAPTURE-24 encoder still beat the rule
  baseline on new people and new activities?
  - [ ] Download the inertial data only (the full download with video is 164 GB).
  - [ ] Loader: right-wrist watch, 50 Hz → 30 Hz with the same anti-aliasing resampler.
  - [ ] Check axis orientation against CAPTURE-24 (gravity direction at rest), so pitch and roll mean the same.
  - [ ] Add WEAR activity names (jogging, sit-ups, push-ups, stretches, …) to the label-word check.
  - [ ] Captions with the CAPTURE-24 percentiles, nothing refitted.
  - [ ] Linear probe and rule baseline, scored per person: on the 18 main people (leave-one-person-out), or the
        4 new test people only. The official test set reuses 2 training people.
- **HARTH** (Logacjov et al., Sensors 2021; <https://archive.ics.uci.edu/dataset/779/harth>):
  22 people, Axivity AX3 on the thigh and lower back (no wrist), 50 Hz, ±8 g, free-living,
  12 activities including sitting vs sitting in transport. Question: does the conclusion hold for
  another sensor position? The wrist model cannot be applied, so the comparison is rerun inside HARTH.
  - [ ] Confirm the licence on the UCI page and the units (g vs m/s²).
  - [ ] Loader: thigh sensor, 50 Hz → 30 Hz; 10-s windows with majority labels.
  - [ ] Add HARTH activity names (cycling, stairs, transport, shuffling, …) to the label-word check.
  - [ ] Percentiles, captions, caption model and rule baseline, all fitted inside HARTH, with folds grouped by person.
  - [ ] Audit check: can captions separate sitting from sitting in transport (as for sitting vs vehicle)?

## 10. Finalisation
- [ ] Organise experiment results.
- [ ] Document the implementation.
- [ ] Prepare figures and tables.
- [ ] Write up the findings.
- [ ] Clean up and prepare the repository for release.

**Current status**: Sections 1-5 are done, including the logged benchmark reproduction, the caption audit and the rule baseline (validation macro-F1 0.420, selected on validation people, so optimistic). Next: the sensor encoder (Section 6).

## How to run

All commands from the repository root; data lives in `data/` (not tracked).

1. **Preprocess** the development people P001-P100 into `data/processed/<PID>/`
   (windows, labels, timestamps, purity, `manifest.json`); the test people P101-P151
   are refused unless `--include-test` is given:

       ./venv/bin/python src/scripts/preprocess.py --workers 6

2. **Split**: choose the 20 stratified validation people from the cached class counts
   (writes `data/splits/capture24_split.{json,csv}` and `split_report.md`):

       ./venv/bin/python src/scripts/splitter.py            # refuses to overwrite; add --force to redo

3. **Fit percentiles** on all windows of the 80 training people (also caches
   `features.npy` for training and validation people). Features that can be undefined
   (roll, dominant frequency and its power share) are fitted on their defined values only:

       ./venv/bin/python src/scripts/fit_percentiles.py

4. **Validate** (steps 1-6) and, optionally, write the label-free feature report:

       ./venv/bin/python src/scripts/data_validation.py
       ./venv/bin/python src/scripts/feature_report.py

5. **Caption audit** (training people only). It uses the frozen `openai/clip-vit-large-patch14`
   text encoder. `--secondary-text-model` adds `openai/clip-vit-base-patch32` as a cross-check, and
   `--skip-text` skips the CLIP part. It also runs the secondary StratifiedGroupKFold check, which is
   not pre-registered:

       ./venv/bin/python src/scripts/caption_audit.py --secondary-text-model

6. **Rule baseline** (training and validation people only; about 30 min on 12 cores). Fits all 8 candidates
   × 4 trials, selects on validation macro-F1, refits every candidate's best trial with seeds 0-4 and
   adds the movement-only and time-only diagnostics. Writes `results/rule_baseline/{metrics.json,report.md}`,
   and the selected candidate's validation probabilities to `data/rule_baseline/validation_predictions.npz`.
   Fits are cached in `data/rule_baseline/fits/`, so an interrupted run resumes (`--no-cache` refits):

       ./venv/bin/python src/scripts/rule_baseline.py --n-jobs 12

7. **Official-code checks** need the unchanged benchmark code in `third_party/capture24/`
   (gitignored, academic licence; see `third_party/capture24/SOURCE.txt`):

       ./venv/bin/python src/scripts/check_against_official.py
       ./venv/bin/python src/scripts/check_against_official.py --features --out results/official_feature_check.json
       # one-time only, already done and logged in TEST_ACCESS_LOG.md; refuses to re-run
       # (the guard reads the access log, so --out-dir cannot bypass it; there is no --force):
       # ./venv/bin/python src/scripts/benchmark_reproduction.py --mode final --include-test

8. **Tests** (fast synthetic tests; tests marked `data` use the real development files and skip
   without them; no test can read the real test-people files):

       ./venv/bin/python -m pytest -q
       ./venv/bin/python -m pytest -q -m "not data"
