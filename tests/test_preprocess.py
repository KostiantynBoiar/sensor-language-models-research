"""preprocess.py CLI and the processed-window cache."""

import json

import numpy as np
import pandas as pd
import pytest

import processed_cache as pc
import scripts.preprocess as preprocess

SLEEP = "7030 sleeping;MET 0.95"
WALK = "transportation;walking;17161 walking not as the single means of transports;MET 2.5"


def write_recording(path, annotations):
    n = len(annotations)
    times = pd.date_range("2016-11-13 02:18:00", periods=n, freq="10ms")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "time": times.strftime("%Y-%m-%d %H:%M:%S.%f"),
        "x": rng.normal(0, 0.01, n), "y": rng.normal(0, 0.01, n), "z": 1.0 + rng.normal(0, 0.01, n),
        "annotation": annotations,
    })
    df.to_csv(path, index=False, compression="gzip")


@pytest.fixture
def raw_dir(data_dir):
    write_recording(data_dir / "P001.csv.gz", [SLEEP] * 3000 + [None] * 1000 + ["unknown;MET 1"] * 1000)
    write_recording(data_dir / "P002.csv.gz", [WALK] * 2500)
    return data_dir


def run(raw_dir, processed, *extra):
    return preprocess.main(["--data-dir", str(raw_dir), "--processed-dir", str(processed),
                            "--workers", "1", *extra])


def test_preprocess_writes_cache(raw_dir, tmp_path):
    processed = tmp_path / "processed"
    assert run(raw_dir, processed, "--pids", "P001", "P002") == 0
    ws = pc.load_processed("P001", processed)
    assert isinstance(ws.X, np.memmap)
    assert ws.X.shape == (5, 300, 3) and ws.X.dtype == np.float32
    assert ws.y.dtype == np.int8 and list(ws.y) == [0, 0, 0, -1, -1]
    assert ws.t.dtype == np.int64 and np.all(np.diff(ws.t) == 10_000_000_000)
    assert ws.purity.dtype == np.float32
    assert ws.y_walmsley.dtype == np.int8 and list(ws.y_walmsley) == [0, 0, 0, -1, -1]   # sleep
    assert list(pc.load_processed("P002", processed).y_walmsley) == [3, 3]          # moderate-vigorous

    manifest = pc.load_manifest(processed)
    assert manifest["params_hash"] == pc.params_hash()
    assert manifest["params"]["fs_target"] == 30
    assert set(manifest["participants"]) == {"P001", "P002"}
    p1 = manifest["participants"]["P001"]
    assert p1["n_windows"] == 5 and p1["n_labelled"] == 3 and p1["n_unlabelled"] == 2
    assert p1["class_counts"]["sleep"] == 3
    assert p1["intensity_counts"] == {"sleep": 3, "sedentary": 0, "light": 0, "moderate-vigorous": 0}
    assert p1["unmapped_annotations"] == ["unknown;MET 1"]
    assert manifest["totals"]["class_counts"]["walking"] == 2
    assert manifest["totals"]["n_windows"] == 7


def test_preprocess_is_idempotent(raw_dir, tmp_path, capsys):
    processed = tmp_path / "processed"
    run(raw_dir, processed, "--pids", "P002")
    mtime = (processed / "P002" / "X.npy").stat().st_mtime_ns
    capsys.readouterr()
    run(raw_dir, processed, "--pids", "P002")
    assert "P002: skipped" in capsys.readouterr().out
    assert (processed / "P002" / "X.npy").stat().st_mtime_ns == mtime
    run(raw_dir, processed, "--pids", "P002", "--force")
    assert "P002: processed" in capsys.readouterr().out


def test_stale_params_are_redone(raw_dir, tmp_path, capsys):
    processed = tmp_path / "processed"
    run(raw_dir, processed, "--pids", "P002")
    meta_path = processed / "P002" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["params_hash"] = "old"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        pc.load_processed("P002", processed)
    capsys.readouterr()
    run(raw_dir, processed, "--pids", "P002")
    assert "P002: processed" in capsys.readouterr().out


@pytest.mark.parametrize("pids", [["P101"], ["P001", "P151"]])
def test_refuses_test_people(raw_dir, tmp_path, pids):
    with pytest.raises(preprocess.TestParticipantError):
        run(raw_dir, tmp_path / "processed", "--pids", *pids)
    assert not (tmp_path / "processed" / "P001").exists()


def test_default_pids_are_dev_only():
    assert preprocess.DEV_PIDS == [f"P{i:03d}" for i in range(1, 101)]
    assert not any(pc.is_test_pid(pid) for pid in preprocess.DEV_PIDS)
    assert pc.is_test_pid("P101") and pc.is_test_pid("P151") and not pc.is_test_pid("P100")


def test_include_test_flag_allows(raw_dir, tmp_path):
    assert preprocess.check_pids(["P101"], include_test=True) == ["P101"]


def test_cache_loaders_refuse_test_people_without_opt_in(raw_dir, tmp_path):
    import feature_cache as fc

    write_recording(raw_dir / "P101.csv.gz", [SLEEP] * 1000)
    processed = tmp_path / "processed"
    assert run(raw_dir, processed, "--pids", "P101", "--include-test") == 0
    for pid in ("P101", "p101"):
        with pytest.raises(preprocess.TestParticipantError):
            pc.load_processed(pid, processed)
        with pytest.raises(preprocess.TestParticipantError):
            fc.load_or_compute_features(pid, processed, write=False)
    with pytest.raises(preprocess.TestParticipantError):
        pc.load_processed("P101", processed, include_test="yes")      # only True opts in
    assert len(pc.load_processed("P101", processed, include_test=True)) == 1
    assert fc.load_or_compute_features("P101", processed, write=False, include_test=True).shape[0] == 1
    # the guard comes before any file access
    with pytest.raises(preprocess.TestParticipantError):
        pc.load_processed("P151", tmp_path / "nowhere")
    with pytest.raises(preprocess.TestParticipantError):
        fc.load_or_compute_features("P151", tmp_path / "nowhere")


def test_missing_cache_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        pc.load_processed("P001", tmp_path)


def test_dataprocessing_load_processed(raw_dir, tmp_path, split_dir):
    from data_processing import DataProcessing

    processed = tmp_path / "processed"
    run(raw_dir, processed, "--pids", "P002")
    dp = DataProcessing(raw_dir, split_dir, processed_dir=processed)
    assert len(dp.load_processed("P002")) == 2
    assert DataProcessing(raw_dir, split_dir).processed_dir == raw_dir.parent / "processed"


def test_class_count_matrix(raw_dir, tmp_path):
    processed = tmp_path / "processed"
    run(raw_dir, processed, "--pids", "P001", "P002")
    counts = pc.class_count_matrix(["P002", "P001"], processed)
    assert counts.shape == (2, 10)
    assert counts[0, 5] == 2 and counts[1, 0] == 3


# --- feature cache ---------------------------------------------------------- #

def test_feature_cache_roundtrip_and_staleness(raw_dir, tmp_path, monkeypatch):
    import caption_features as cf
    import feature_cache as fc

    processed = tmp_path / "processed"
    run(raw_dir, processed, "--pids", "P001")
    assert not fc.features_up_to_date("P001", processed)
    feats = fc.load_or_compute_features("P001", processed)
    assert feats.shape == (5, 37) and feats.dtype == np.float32
    np.testing.assert_array_equal(feats, cf.compute_features_batch(pc.load_processed("P001", processed).X))
    assert fc.features_up_to_date("P001", processed)
    assert isinstance(fc.load_or_compute_features("P001", processed), np.memmap)

    monkeypatch.setitem(cf.FEATURE_PARAMS, "still_std_g", 0.5)
    assert not fc.features_up_to_date("P001", processed)


def test_feature_cache_no_write(raw_dir, tmp_path):
    import feature_cache as fc

    processed = tmp_path / "processed"
    run(raw_dir, processed, "--pids", "P002")
    fc.load_or_compute_features("P002", processed, write=False)
    assert not (processed / "P002" / "features.npy").exists()


@pytest.mark.data
def test_real_cache_has_no_test_people():
    from conftest import ROOT

    processed = ROOT / "data" / "processed"
    if not (processed / pc.MANIFEST_NAME).exists():
        pytest.skip("No processed cache")
    folders = [p.name for p in processed.glob("P[0-9][0-9][0-9]")]
    assert folders and not any(pc.is_test_pid(pid) for pid in folders)
    manifest = pc.load_manifest(processed)
    assert not any(pc.is_test_pid(pid) for pid in manifest["participants"])
    assert manifest["params_hash"] == pc.params_hash()


def test_feature_cache_stale_after_feature_source_change(raw_dir, tmp_path, monkeypatch):
    import feature_cache as fc

    processed = tmp_path / "processed"
    run(raw_dir, processed, "--pids", "P001")
    fc.load_or_compute_features("P001", processed)
    assert fc.features_up_to_date("P001", processed)
    monkeypatch.setattr(fc, "CAPTION_FEATURES_SOURCE_SHA256", "edited-source")
    assert not fc.features_up_to_date("P001", processed)


def test_window_cache_stale_after_windowing_source_change(raw_dir, tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    run(raw_dir, processed, "--pids", "P001")
    assert pc.is_up_to_date("P001", processed)
    monkeypatch.setitem(pc.PREPROCESS_PARAMS, "windowing_source_sha256", "edited-source")
    assert not pc.is_up_to_date("P001", processed)


# --- test-people guards ------------------------------------------------------ #

def test_abbreviated_include_test_is_rejected(raw_dir, tmp_path):
    # allow_abbrev=False: '--inc' is not '--include-test'
    with pytest.raises(SystemExit):
        run(raw_dir, tmp_path / "processed", "--pids", "P101", "--inc")
    assert not (tmp_path / "processed" / "P101").exists()


def test_process_one_refuses_test_people(raw_dir, tmp_path):
    write_recording(raw_dir / "P101.csv.gz", [SLEEP] * 1000)
    with pytest.raises(preprocess.TestParticipantError):
        preprocess.process_one("P101", str(raw_dir), str(tmp_path / "processed"), force=True)
    assert not (tmp_path / "processed" / "P101").exists()


def test_include_test_opt_in_reads_test_people(raw_dir, tmp_path):
    write_recording(raw_dir / "P101.csv.gz", [SLEEP] * 1000)
    assert run(raw_dir, tmp_path / "processed", "--pids", "P101", "--include-test") == 0
    assert pc.is_up_to_date("P101", tmp_path / "processed")


def test_read_recording_guard(raw_dir):
    import windowing as W

    write_recording(raw_dir / "P151.csv.gz", [SLEEP] * 1000)
    with pytest.raises(W.TestParticipantError):
        W.read_recording(raw_dir / "P151.csv.gz")
    with pytest.raises(W.TestParticipantError):
        W.read_recording(raw_dir / "P151.csv.gz", include_test="yes")   # only True opts in
    assert len(W.read_recording(raw_dir / "P151.csv.gz", include_test=True)) == 1000
    assert len(W.read_recording(raw_dir / "P002.csv.gz")) == 2500
    assert W.test_pid_of_path("data/P100.csv.gz") is None
    assert W.test_pid_of_path("data/P101.csv.gz") == "P101"


@pytest.mark.parametrize("name", ["p101.csv.gz", "P101.CSV.GZ", "p151.Csv", "P120.csv.GZ"])
def test_test_pid_of_path_ignores_case(name):
    import windowing as W

    assert W.test_pid_of_path(f"data/{name}") == name[:4].upper()


def test_test_pid_of_path_leaves_development_names_alone():
    import windowing as W

    for name in ("p100.csv.gz", "P001.CSV.GZ", "P101.csv.gz.bak", "xP101.csv.gz", "P1010.csv.gz"):
        assert W.test_pid_of_path(f"data/{name}") is None, name


def test_read_recording_refuses_other_case_of_test_file(raw_dir):
    # on a case-insensitive volume 'p151.csv.gz' opens P151.csv.gz
    import windowing as W

    write_recording(raw_dir / "P151.csv.gz", [SLEEP] * 1000)
    with pytest.raises(W.TestParticipantError):
        W.read_recording(raw_dir / "p151.csv.gz")
    with pytest.raises(W.TestParticipantError):
        W.read_recording(raw_dir / "P151.CSV.GZ")


def test_read_recording_refuses_symlink_to_test_file(raw_dir, tmp_path):
    import windowing as W

    write_recording(raw_dir / "P151.csv.gz", [SLEEP] * 1000)
    link = tmp_path / "innocent.csv.gz"
    link.symlink_to(raw_dir / "P151.csv.gz")
    assert W.test_pid_of_path(link) == "P151"
    with pytest.raises(W.TestParticipantError):
        W.read_recording(link)
    assert len(W.read_recording(link, include_test=True)) == 1000


def test_benchmark_inputs_passes_include_test(raw_dir, monkeypatch):
    import windowing as W
    import scripts.benchmark_reproduction as br

    seen = {}

    def fake_read(path, include_test=False):
        seen["include_test"] = include_test
        raise RuntimeError("stop before reading")

    monkeypatch.setattr(W, "read_recording", fake_read)
    with pytest.raises(RuntimeError, match="stop"):
        br.benchmark_inputs("P002", str(raw_dir))
    assert seen["include_test"] is False


def test_dataprocessing_load_guard(raw_dir, split_dir):
    from data_processing import DataProcessing
    from windowing import TestParticipantError

    write_recording(raw_dir / "P120.csv.gz", [SLEEP] * 1000)
    dp = DataProcessing(data_dir=raw_dir, split_dir=split_dir)
    with pytest.raises(TestParticipantError):
        dp.load("P120")
    with pytest.raises(TestParticipantError):
        dp.load("P120", include_test="yes")      # only True opts in
    assert len(dp.load("P120", include_test=True)) == 1000
    assert len(dp.load("P001")) == 5000
    assert issubclass(preprocess.TestParticipantError, ValueError)


def test_git_state_flags_untracked_files(tmp_path):
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.org"]
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / "a.txt").write_text("a")
    subprocess.run(git + ["add", "a.txt"], cwd=repo, check=True)
    subprocess.run(git + ["commit", "-q", "-m", "init"], cwd=repo, check=True)
    clean = pc.git_state(repo)
    assert clean["dirty"] is False and len(clean["commit"]) == 40 and clean["status_porcelain"] == []
    (repo / "new.txt").write_text("untracked")
    state = pc.git_state(repo)
    assert state["dirty"] is True and state["status_porcelain"] == ["?? new.txt"]
    assert pc.git_commit(repo) == clean["commit"]          # the bare stamp cannot see it
    manifest = pc.write_manifest(tmp_path / "processed")
    assert set(manifest["git_state"]) == {"commit", "dirty", "status_porcelain"}
