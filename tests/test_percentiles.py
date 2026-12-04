"""Split loading, percentile fitting/saving/loading and the percentile leakage check."""

import json
import shutil

import numpy as np
import pytest

from data_processing import (
    DataProcessing,
    PercentileProvenanceError,
    file_sha256,
    load_split,
    percentile_meta_path,
)
from scripts.data_validation import DataValidator


def random_features(n: int = 500, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(n, 37)).astype(np.float32)
    features[:, 34:] = rng.integers(0, 2, size=(n, 3))
    return features


def write_meta(percentiles_path, **overrides) -> None:
    with open(percentile_meta_path(percentiles_path), "r", encoding="utf-8") as file:
        meta = json.load(file)
    meta.update(overrides)
    with open(percentile_meta_path(percentiles_path), "w", encoding="utf-8") as file:
        json.dump(meta, file)


@pytest.fixture
def saved_percentiles(dp, split, split_dir):
    """Percentiles fitted and saved with the correct (train-only) provenance."""
    dp.fit_percentiles(random_features(), split["train"])
    path = split_dir / "feature_percentiles.npy"
    dp.save_percentiles(path, split_seed=split["seed"])
    return path


# --- split loading ---------------------------------------------------------- #

def test_load_split_returns_sorted_lists(split_dir, split):
    loaded = load_split(split_dir / "capture24_split.json")
    assert loaded["seed"] == split["seed"]
    assert loaded["train"] == sorted(split["train"])
    assert (len(loaded["train"]), len(loaded["validation"]), len(loaded["test"])) == (80, 20, 51)


def test_dataprocessing_load_split_uses_split_dir(dp, split):
    assert dp.load_split()["validation"] == sorted(split["validation"])


def test_load_split_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_split(tmp_path / "nope.json")


def test_load_split_missing_key_raises(tmp_path):
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"seed": 1, "train": []}))
    with pytest.raises(KeyError):
        load_split(path)


def test_train_split_is_not_first_80(split):
    # The bug being fixed: range(1, 81) is not the training split.
    assert split["train"] != [f"P{i:03d}" for i in range(1, 81)]


@pytest.mark.data
def test_real_split_file(real_split_file):
    split = load_split(real_split_file)
    train, val, test = set(split["train"]), set(split["validation"]), set(split["test"])
    assert (len(train), len(val), len(test)) == (80, 20, 51)
    assert not (train & val or train & test or val & test)
    first_80 = {f"P{i:03d}" for i in range(1, 81)}
    assert first_80 & val, "P001-P080 overlaps validation; percentiles must use split['train']"


# --- fitting ---------------------------------------------------------------- #

def test_percentiles_unset_before_fit(dp):
    assert dp.percentiles is None


def test_fit_percentiles_shape_and_monotonic(dp, capsys):
    result = dp.fit_percentiles(random_features(), ["P001", "P002"])
    assert result is dp.percentiles
    assert dp.percentiles.shape == (4, 34)
    assert np.all(np.diff(dp.percentiles, axis=0) >= 0)
    assert dp.percentiles_n_windows == 500
    assert dp.percentiles_participant_ids == ["P001", "P002"]
    assert capsys.readouterr().out == ""


def test_fit_percentiles_values_match_numpy(dp):
    features = random_features()
    dp.fit_percentiles(features, ["P001"])
    expected = np.percentile(features[:, :34].astype(np.float64), [20, 40, 60, 80], axis=0)
    np.testing.assert_allclose(dp.percentiles, expected)


@pytest.mark.parametrize("bad", [np.zeros((10, 20)), np.zeros(37), np.zeros((0, 37))])
def test_fit_percentiles_rejects_bad_input(dp, bad):
    with pytest.raises(ValueError):
        dp.fit_percentiles(bad, ["P001"])


def test_fit_percentiles_rejects_nan(dp):
    features = random_features()
    features[3, 5] = np.nan
    with pytest.raises(ValueError):
        dp.fit_percentiles(features, ["P001"])


@pytest.mark.parametrize("pids", [[], ["P001", "P001"], [1, 2], None])
def test_fit_percentiles_rejects_bad_participant_ids(dp, pids):
    with pytest.raises((ValueError, TypeError)):
        dp.fit_percentiles(random_features(), pids)


# --- saving / loading ------------------------------------------------------- #

def test_save_writes_meta_with_exact_pids(saved_percentiles, split):
    meta_path = percentile_meta_path(saved_percentiles)
    assert meta_path.name == "feature_percentiles.meta.json"
    meta = json.loads(meta_path.read_text())
    assert meta["participant_ids"] == sorted(split["train"])
    assert meta["n_participants"] == 80
    assert meta["split_seed"] == split["seed"]
    assert meta["n_windows"] == 500
    assert meta["sha256"] == file_sha256(saved_percentiles)


def test_save_uses_ids_recorded_at_fit(dp, tmp_path):
    dp.fit_percentiles(random_features(), ["P003", "P001"])
    dp.save_percentiles(tmp_path / "p.npy", split_seed=0)
    meta = json.loads(percentile_meta_path(tmp_path / "p.npy").read_text())
    assert meta["participant_ids"] == ["P001", "P003"]


def test_save_before_fit_raises(dp, tmp_path):
    with pytest.raises(RuntimeError):
        dp.save_percentiles(tmp_path / "p.npy", split_seed=0)


def test_load_percentiles_roundtrip(saved_percentiles, data_dir, split_dir, split):
    fresh = DataProcessing(data_dir=data_dir, split_dir=split_dir)
    loaded = fresh.load_percentiles(saved_percentiles)
    np.testing.assert_array_equal(loaded, np.load(saved_percentiles))
    assert fresh.percentiles_meta["participant_ids"] == sorted(split["train"])
    assert fresh.percentiles_n_windows == 500


def test_load_percentiles_without_meta_raises(saved_percentiles, data_dir, split_dir):
    fresh = DataProcessing(data_dir=data_dir, split_dir=split_dir)
    percentile_meta_path(saved_percentiles).unlink()
    with pytest.raises(PercentileProvenanceError, match="missing"):
        fresh.load_percentiles(saved_percentiles)
    assert fresh.percentiles is None


def test_load_percentiles_without_meta_debug(saved_percentiles, dp):
    percentile_meta_path(saved_percentiles).unlink()
    dp.load_percentiles(saved_percentiles, require_provenance=False)
    assert dp.percentiles.shape == (4, 34)
    assert dp.percentiles_meta is None


def test_load_percentiles_rejects_tampered_npy(saved_percentiles, dp):
    np.save(saved_percentiles, np.load(saved_percentiles) + 1.0)
    with pytest.raises(PercentileProvenanceError, match="sha256"):
        dp.load_percentiles(saved_percentiles)


def test_load_percentiles_rejects_non_train_pids(saved_percentiles, dp, split):
    write_meta(saved_percentiles, participant_ids=split["train"][1:] + [split["validation"][0]])
    with pytest.raises(PercentileProvenanceError, match="validation"):
        dp.load_percentiles(saved_percentiles)


def test_load_percentiles_rejects_duplicate_pids(saved_percentiles, dp, split):
    write_meta(saved_percentiles, participant_ids=split["train"] + [split["train"][0]])
    with pytest.raises(PercentileProvenanceError, match="duplicated"):
        dp.load_percentiles(saved_percentiles)


def test_load_percentiles_accepts_unsorted_pids(saved_percentiles, dp, split):
    write_meta(saved_percentiles, participant_ids=list(reversed(split["train"])))
    dp.load_percentiles(saved_percentiles)


def test_load_percentiles_rejects_wrong_seed(saved_percentiles, dp, split):
    write_meta(saved_percentiles, split_seed=split["seed"] + 1)
    with pytest.raises(PercentileProvenanceError, match="seed"):
        dp.load_percentiles(saved_percentiles)


def test_load_percentiles_rejects_bad_shape(dp, tmp_path):
    np.save(tmp_path / "bad.npy", np.zeros((5, 34)))
    with pytest.raises(ValueError):
        dp.load_percentiles(tmp_path / "bad.npy")


def test_load_percentiles_rejects_non_monotonic(dp, tmp_path):
    cuts = np.tile(np.array([[3.0], [2.0], [1.0], [0.0]]), (1, 34))
    np.save(tmp_path / "bad.npy", cuts)
    with pytest.raises(ValueError):
        dp.load_percentiles(tmp_path / "bad.npy")


def test_load_percentiles_missing_file(dp, tmp_path):
    with pytest.raises(FileNotFoundError):
        dp.load_percentiles(tmp_path / "missing.npy")


# --- leakage validator ------------------------------------------------------ #

@pytest.fixture
def validator(data_dir, split_dir):
    return DataValidator(data_dir=str(data_dir), split_dir=str(split_dir))


def test_provenance_passes_for_train_pids(validator, saved_percentiles):
    res = validator.validate_percentile_provenance(str(saved_percentiles))
    assert res.meta_file_exists and res.pids_match_train_exactly and res.split_seed_matches
    assert res.sha256_matches and res.problems == []
    assert res.no_val_or_test_leakage
    assert res.n_windows == 500


def test_full_check_passes_for_train_pids(validator, saved_percentiles):
    res = validator.validate_percentile_leakage_and_balance(
        str(saved_percentiles), check_level_usage=False
    )
    assert res.no_val_or_test_leakage
    assert res.level_usage == {} and res.level_usage_n_windows == 0
    assert res.all_valid


def test_full_check_reports_ties_without_failing(validator, dp, split, split_dir):
    features = random_features()
    features[:, 30] = np.maximum(np.round(features[:, 30]), 0)   # zero-inflated count
    dp.fit_percentiles(features, split["train"])
    path = split_dir / "feature_percentiles.npy"
    dp.save_percentiles(path, split_seed=split["seed"])
    res = validator.validate_percentile_leakage_and_balance(str(path), check_level_usage=False)
    assert not res.no_tied_cut_points
    assert sorted(res.tied_features) == [30]
    assert res.tied_features[30]["unreachable"] and not res.tied_features[30]["degenerate"]
    assert res.degenerate_features == [] and res.all_valid


def test_full_check_fails_for_degenerate_feature(validator, dp, split, split_dir):
    features = random_features()
    features[:, 5] = 0.0                              # constant feature: all cuts equal
    dp.fit_percentiles(features, split["train"])
    path = split_dir / "feature_percentiles.npy"
    dp.save_percentiles(path, split_seed=split["seed"])
    res = validator.validate_percentile_leakage_and_balance(str(path), check_level_usage=False)
    assert res.degenerate_features == [5] and not res.all_valid
    assert res.no_val_or_test_leakage


def test_level_usage_from_training_cache(validator, dp, split, split_dir, data_dir, monkeypatch):
    import scripts.data_validation as data_validation

    per_pid = {pid: random_features(n=50, seed=i) for i, pid in enumerate(split["train"])}
    monkeypatch.setattr(
        data_validation, "load_or_compute_features", lambda pid, *a, **k: per_pid[pid]
    )
    dp.fit_percentiles(np.concatenate(list(per_pid.values())), split["train"])
    path = split_dir / "feature_percentiles.npy"
    dp.save_percentiles(path, split_seed=split["seed"])
    res = validator.validate_percentile_leakage_and_balance(str(path))
    assert res.level_usage_n_windows == 80 * 50
    assert len(res.level_usage) == 34
    for shares in res.level_usage.values():
        assert sum(shares) == pytest.approx(1.0, abs=1e-3)
        assert all(0.15 < v < 0.25 for v in shares)
    with pytest.raises(ValueError, match="training participants only"):
        validator.training_features([split["validation"][0]])


def test_full_check_no_ties(validator, saved_percentiles):
    res = validator.validate_percentile_leakage_and_balance(
        str(saved_percentiles), check_level_usage=False
    )
    assert res.no_tied_cut_points and res.tied_features == {}


def test_provenance_fails_with_validation_pid(validator, saved_percentiles, split):
    leaked = split["validation"][0]
    write_meta(saved_percentiles, participant_ids=split["train"][1:] + [leaked])
    res = validator.validate_percentile_provenance(str(saved_percentiles))
    assert not res.no_val_or_test_leakage
    assert res.leaked_validation_pids == [leaked]
    assert res.missing_train_pids == [split["train"][0]]


def test_provenance_fails_with_extra_test_pid(validator, saved_percentiles, split):
    write_meta(saved_percentiles, participant_ids=split["train"] + ["P151"])
    res = validator.validate_percentile_provenance(str(saved_percentiles))
    assert not res.no_val_or_test_leakage
    assert res.leaked_test_pids == ["P151"]
    assert res.extra_pids == ["P151"]
    full = validator.validate_percentile_leakage_and_balance(
        str(saved_percentiles), check_level_usage=False
    )
    assert not full.no_val_or_test_leakage and not full.all_valid


def test_provenance_fails_for_first_80_people(validator, saved_percentiles, split):
    # Exactly what the old main.py (now scripts/fit_percentiles.py) did.
    write_meta(saved_percentiles, participant_ids=[f"P{i:03d}" for i in range(1, 81)])
    res = validator.validate_percentile_provenance(str(saved_percentiles))
    assert not res.no_val_or_test_leakage
    assert res.leaked_validation_pids == sorted(
        set(split["validation"]) & {f"P{i:03d}" for i in range(1, 81)}
    )


def test_provenance_fails_for_train_subset(validator, saved_percentiles, split):
    write_meta(saved_percentiles, participant_ids=split["train"][:10])
    res = validator.validate_percentile_provenance(str(saved_percentiles))
    assert not res.pids_match_train_exactly and not res.no_val_or_test_leakage


def test_provenance_fails_for_wrong_seed(validator, saved_percentiles, split):
    write_meta(saved_percentiles, split_seed=split["seed"] + 1)
    res = validator.validate_percentile_provenance(str(saved_percentiles))
    assert res.pids_match_train_exactly and not res.split_seed_matches
    assert not res.no_val_or_test_leakage


def test_provenance_fails_when_meta_missing(validator, saved_percentiles):
    percentile_meta_path(saved_percentiles).unlink()
    res = validator.validate_percentile_provenance(str(saved_percentiles))
    assert not res.meta_file_exists and not res.no_val_or_test_leakage
    full = validator.validate_percentile_leakage_and_balance(
        str(saved_percentiles), check_level_usage=False
    )
    assert not full.no_val_or_test_leakage and not full.all_valid


def test_provenance_fails_for_duplicated_train_pid(validator, saved_percentiles, split):
    write_meta(saved_percentiles, participant_ids=split["train"] + [split["train"][5]])
    res = validator.validate_percentile_provenance(str(saved_percentiles))
    assert res.duplicate_pids == [split["train"][5]]
    assert res.missing_train_pids == [] and res.extra_pids == []
    assert not res.pids_match_train_exactly and not res.no_val_or_test_leakage


def test_provenance_fails_when_npy_changed(validator, saved_percentiles):
    np.save(saved_percentiles, np.load(saved_percentiles) * 2.0)
    res = validator.validate_percentile_provenance(str(saved_percentiles))
    assert res.pids_match_train_exactly and not res.sha256_matches
    assert not res.no_val_or_test_leakage


def test_provenance_fails_when_sha_missing(validator, saved_percentiles):
    write_meta(saved_percentiles, sha256=None)
    assert not validator.validate_percentile_provenance(str(saved_percentiles)).no_val_or_test_leakage


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[1, 2, 3]",
        json.dumps({"participant_ids": None, "split_seed": 42}),
        json.dumps({"participant_ids": "P001", "split_seed": 42}),
        json.dumps({"participant_ids": [1, 2], "split_seed": 42}),
        json.dumps({"split_seed": 42}),
    ],
)
def test_provenance_fails_for_malformed_meta(validator, saved_percentiles, content):
    percentile_meta_path(saved_percentiles).write_text(content)
    res = validator.validate_percentile_provenance(str(saved_percentiles))
    assert res.meta_file_exists
    assert res.meta_error is not None
    assert not res.no_val_or_test_leakage


# --- fit_percentiles.py fits on the training split ---------------------------- #

def test_main_fits_on_all_train_windows_only(tmp_path, data_dir, split_dir, split, monkeypatch):
    import scripts.fit_percentiles as main
    from windowing import WindowSet

    shutil.copytree(data_dir, tmp_path / "data" / "capture24")
    shutil.copytree(split_dir, tmp_path / "data" / "splits")
    monkeypatch.chdir(tmp_path)

    feature_pids, window_pids = [], []
    rng = np.random.default_rng(1)

    def fake_features(pid, processed_dir, *args, **kwargs):
        feature_pids.append(pid)
        return random_features(n=3, seed=int(pid[1:]))

    def fake_windows(pid, processed_dir, *args, **kwargs):
        window_pids.append(pid)
        y = np.array([2, -1, -1], np.int8)      # 1 labelled, 2 unlabelled
        return WindowSet(X=rng.normal(size=(3, 300, 3)).astype(np.float32), y=y,
                         t=np.zeros(3, np.int64), purity=np.ones(3, np.float32), y_annomode=y)

    monkeypatch.setattr(main.fc, "load_or_compute_features", fake_features)
    monkeypatch.setattr(main.pc, "load_processed", fake_windows)
    main.main()

    # validation features are cached, but only training people are fitted on
    assert sorted(feature_pids) == sorted(split["train"] + split["validation"])
    assert window_pids == sorted(split["train"])
    assert not set(feature_pids) & set(split["test"])
    meta = json.loads((tmp_path / "data" / "splits" / "feature_percentiles.meta.json").read_text())
    assert meta["participant_ids"] == sorted(split["train"])
    assert meta["n_windows"] == 240
    assert meta["n_labelled_windows"] == 80 and meta["n_unlabelled_windows"] == 160
    assert "feature_params_hash" in meta and "window_params_hash" in meta
    expected = np.percentile(
        np.concatenate([random_features(n=3, seed=int(p[1:])) for p in sorted(split["train"])])[:, :34],
        [20, 40, 60, 80], axis=0,
    )
    np.testing.assert_allclose(np.load(tmp_path / "data" / "splits" / "feature_percentiles.npy"), expected)
    validator = DataValidator(data_dir="data/capture24", split_dir="data/splits")
    assert validator.validate_percentile_provenance(
        "data/splits/feature_percentiles.npy"
    ).no_val_or_test_leakage


def test_collect_features_refuses_test_people(tmp_path):
    import scripts.fit_percentiles as main

    with pytest.raises(ValueError, match="test participant"):
        main.collect_features(["P120"], tmp_path)


def test_save_percentiles_extra_meta_cannot_override(dp, tmp_path, split):
    dp.fit_percentiles(random_features(), split["train"])
    dp.save_percentiles(tmp_path / "p.npy", split_seed=42,
                        extra_meta={"participant_ids": ["P101"], "n_labelled_windows": 7})
    meta = json.loads(percentile_meta_path(tmp_path / "p.npy").read_text())
    assert meta["participant_ids"] == sorted(split["train"]) and meta["n_labelled_windows"] == 7


def test_load_split_keeps_method(tmp_path, split):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({**split, "method": "stratified", "description": "d"}))
    assert load_split(path)["method"] == "stratified"


# --- staleness: parameter hashes include the feature and windowing source --- #

def test_save_records_current_param_hashes(saved_percentiles):
    import feature_cache as fc
    import processed_cache as pc

    meta = json.loads(percentile_meta_path(saved_percentiles).read_text())
    assert meta["feature_params_hash"] == fc.feature_params_hash()
    assert meta["window_params_hash"] == pc.params_hash()


@pytest.mark.parametrize("key", ["feature_params_hash", "window_params_hash", "caption_rules_hash"])
def test_provenance_fails_for_stale_or_missing_hash(validator, saved_percentiles, key):
    write_meta(saved_percentiles, **{key: "0000000000000000"})
    res = validator.validate_percentile_provenance(str(saved_percentiles))
    assert not res.no_val_or_test_leakage
    assert any("stale" in p and key in p for p in res.problems)

    meta = json.loads(percentile_meta_path(saved_percentiles).read_text())
    del meta[key]
    percentile_meta_path(saved_percentiles).write_text(json.dumps(meta))
    assert not validator.validate_percentile_provenance(str(saved_percentiles)).no_val_or_test_leakage


def test_feature_source_change_makes_percentiles_stale(saved_percentiles, dp, monkeypatch):
    import feature_cache as fc

    before = fc.feature_params_hash()
    monkeypatch.setattr(fc, "CAPTION_FEATURES_SOURCE_SHA256", "edited-source")
    assert fc.feature_params_hash() != before
    with pytest.raises(PercentileProvenanceError, match="feature_params_hash"):
        dp.load_percentiles(saved_percentiles)


def test_windowing_source_change_makes_percentiles_stale(saved_percentiles, dp, monkeypatch):
    import processed_cache as pc

    before = pc.params_hash()
    monkeypatch.setitem(pc.PREPROCESS_PARAMS, "windowing_source_sha256", "edited-source")
    assert pc.params_hash() != before
    with pytest.raises(PercentileProvenanceError, match="window_params_hash"):
        dp.load_percentiles(saved_percentiles)


def test_source_hashes_track_the_files():
    import caption_features as cf
    import feature_cache as fc
    import processed_cache as pc
    import windowing as W

    assert fc.CAPTION_FEATURES_SOURCE_SHA256 == file_sha256(cf.__file__)
    assert fc.FEATURE_CACHE_SOURCE_SHA256 == file_sha256(fc.__file__)
    assert pc.PREPROCESS_PARAMS["windowing_source_sha256"] == file_sha256(W.__file__)


def test_fit_percentiles_nan_aware_for_undefined_groups(dp, tmp_path, split):
    import caption_features as cf

    rng = np.random.default_rng(12)
    features = rng.normal(size=(500, 37))
    roll, rhythm = list(cf.ROLL_FEATURES), list(cf.RHYTHM_FEATURES)
    features[:100][:, roll] = np.nan             # 100 windows without roll
    features[50:250][:, rhythm] = np.nan         # 200 windows without rhythm
    dp.fit_percentiles(features, split["train"])
    np.testing.assert_allclose(dp.percentiles[:, 20], np.percentile(features[100:, 20], [20, 40, 60, 80]))
    np.testing.assert_allclose(
        dp.percentiles[:, 32], np.percentile(features[np.r_[0:50, 250:500], 32], [20, 40, 60, 80])
    )
    np.testing.assert_allclose(dp.percentiles[:, 0], np.percentile(features[:, 0], [20, 40, 60, 80]))
    assert np.isfinite(dp.percentiles).all()
    dp.save_percentiles(tmp_path / "p.npy", split_seed=split["seed"])
    meta = json.loads((tmp_path / "p.meta.json").read_text())
    n_defined = meta["nan_aware"]["n_defined_windows"]
    assert n_defined["20"] == n_defined["29"] == 400 and n_defined["32"] == n_defined["33"] == 300
    assert meta["nan_aware"]["undefined_feature_groups"] == {"roll": roll, "no_rhythm": rhythm}
    assert meta["n_windows"] == 500


def test_fit_percentiles_rejects_all_undefined_feature(dp, split):
    features = np.random.default_rng(13).normal(size=(50, 37))
    features[:, [32, 33]] = np.nan
    with pytest.raises(ValueError, match="No defined value"):
        dp.fit_percentiles(features, split["train"])


def test_fit_percentiles_rejects_inf(dp, split):
    features = np.random.default_rng(14).normal(size=(50, 37))
    features[3, 20] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        dp.fit_percentiles(features, split["train"])


def test_feature_cache_source_change_makes_percentiles_stale(saved_percentiles, dp, monkeypatch):
    import feature_cache as fc

    before = fc.feature_params_hash()
    monkeypatch.setattr(fc, "FEATURE_CACHE_SOURCE_SHA256", "edited-source")
    assert fc.feature_params_hash() != before
    with pytest.raises(PercentileProvenanceError, match="feature_params_hash"):
        dp.load_percentiles(saved_percentiles)


@pytest.mark.parametrize("change", ["template", "level_code"])
def test_level_or_statement_change_makes_percentiles_stale(saved_percentiles, dp, monkeypatch, change):
    import data_processing

    meta = json.loads(percentile_meta_path(saved_percentiles).read_text())
    assert meta["caption_rules_hash"] == data_processing.caption_rules_hash()
    if change == "template":
        monkeypatch.setattr(data_processing, "UNDEFINED_STATEMENTS",
                            {"roll": "Roll is not defined.", "no_rhythm": "There is no dominant rhythm."})
    else:
        def edited(self, features):          # a different level rule
            return np.zeros((len(features), 34), np.int64)
        monkeypatch.setattr(data_processing.DataProcessing, "features_to_levels_batch", edited)
    assert data_processing.caption_rules_hash() != meta["caption_rules_hash"]
    with pytest.raises(PercentileProvenanceError, match="caption_rules_hash"):
        dp.load_percentiles(saved_percentiles)


def test_caption_rules_hash_ignores_unrelated_code(monkeypatch):
    import data_processing

    before = data_processing.caption_rules_hash()
    monkeypatch.setattr(data_processing, "load_split", lambda path: {})
    assert data_processing.caption_rules_hash() == before


def test_caption_rules_hash_covers_statement_order(monkeypatch):
    # the indicator columns follow ALL_STATEMENTS; reordering them (e.g. the
    # insertion order of UNDEFINED_STATEMENTS) must make percentiles stale
    import data_processing

    before = data_processing.caption_rules_hash()
    swapped = list(data_processing.ALL_STATEMENTS)
    swapped[-2], swapped[-1] = swapped[-1], swapped[-2]
    monkeypatch.setattr(data_processing, "ALL_STATEMENTS", tuple(swapped))
    assert data_processing.caption_rules_hash() != before
    monkeypatch.setattr(data_processing, "ALL_STATEMENTS", tuple(sorted(swapped)))
    assert data_processing.caption_rules_hash() != before
