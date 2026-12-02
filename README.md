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
- [ ] Implement the feature-based rule baseline.
- [ ] Implement the required classification readouts.
- [ ] Establish baseline results.

## 6. Model development
- [ ] Implement the sensor encoder.
- [ ] Integrate the frozen CLIP text encoder.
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

## 10. Finalisation
- [ ] Organise experiment results.
- [ ] Document the implementation.
- [ ] Prepare figures and tables.
- [ ] Write up the findings.
- [ ] Clean up and prepare the repository for release.

**Current status**: Sections 1-4 are done, including the logged benchmark reproduction and the caption audit. Next: the rule baseline (Section 5).

## How to run

All commands from the repository root; data lives in `data/` (not tracked).

1. **Preprocess** the development people P001-P100 into `data/processed/<PID>/`
   (windows, labels, timestamps, purity, `manifest.json`); the test people P101-P151
   are refused unless `--include-test` is given:

       ./venv/bin/python src/preprocess.py --workers 6

2. **Split**: choose the 20 stratified validation people from the cached class counts
   (writes `data/splits/capture24_split.{json,csv}` and `split_report.md`):

       ./venv/bin/python src/scripts/splitter.py            # refuses to overwrite; add --force to redo

3. **Fit percentiles** on all windows of the 80 training people (also caches
   `features.npy` for training and validation people). Features that can be undefined
   (roll, dominant frequency and its power share) are fitted on their defined values only:

       ./venv/bin/python src/main.py

4. **Validate** (steps 1-6) and, optionally, write the label-free feature report:

       ./venv/bin/python src/data_validation.py
       ./venv/bin/python src/scripts/feature_report.py

5. **Caption audit** (training people only). It uses the frozen `openai/clip-vit-large-patch14`
   text encoder. `--secondary-text-model` adds `openai/clip-vit-base-patch32` as a cross-check, and
   `--skip-text` skips the CLIP part. It also runs the secondary StratifiedGroupKFold check, which is
   not pre-registered:

       ./venv/bin/python src/caption_audit.py --secondary-text-model

6. **Official-code checks** need the unchanged benchmark code in `third_party/capture24/`
   (gitignored, academic licence; see `third_party/capture24/SOURCE.txt`):

       ./venv/bin/python src/scripts/check_against_official.py
       ./venv/bin/python src/scripts/check_against_official.py --features --out results/official_feature_check.json
       # one-time only, already done and logged in TEST_ACCESS_LOG.md; refuses to re-run
       # (the guard reads the access log, so --out-dir cannot bypass it; there is no --force):
       # ./venv/bin/python src/scripts/benchmark_reproduction.py --mode final --include-test

7. **Tests** (fast synthetic tests; tests marked `data` use the real development files and skip
   without them; no test can read the real test-people files):

       ./venv/bin/python -m pytest -q
       ./venv/bin/python -m pytest -q -m "not data"
