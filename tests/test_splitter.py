"""Stratified validation split on synthetic per-person class counts."""

import json

import numpy as np
import pytest

from scripts.splitter import (
    CLASSES,
    DEV_PIDS,
    RANDOM_BACKUP_NAME,
    Capture24Splitter,
    split_cost,
    split_report,
    stratified_validation,
)


def synthetic_counts(seed: int = 0) -> np.ndarray:
    """(100, 10) counts: common classes for everyone, rare ones for few people."""
    rng = np.random.default_rng(seed)
    counts = rng.poisson([800, 2000, 300, 400, 200, 300, 200, 200, 50, 60], size=(100, 10))
    owners = {4: 15, 7: 30, 8: 10, 9: 8}          # manual-work, vehicle, sports, bicycling
    for c, n in owners.items():
        keep = rng.choice(100, size=n, replace=False)
        mask = np.zeros(100, bool)
        mask[keep] = True
        counts[~mask, c] = 0
    return counts


def test_deterministic():
    counts = synthetic_counts()
    a = stratified_validation(counts, 20, seed=42, n_restarts=5)
    b = stratified_validation(counts, 20, seed=42, n_restarts=5)
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1] == b[1]


def test_better_than_random_and_hits_rare_classes():
    counts = synthetic_counts()
    val, cost = stratified_validation(counts, 20, seed=42, n_restarts=5)
    assert len(val) == 20 and len(set(val)) == 20
    members = np.zeros(100, bool)
    members[val] = True
    assert cost == pytest.approx(split_cost(members, counts, 0.2))
    rng = np.random.default_rng(1)
    random_costs = []
    for _ in range(50):
        m = np.zeros(100, bool)
        m[rng.choice(100, 20, replace=False)] = True
        random_costs.append(split_cost(m, counts, 0.2))
    assert cost < min(random_costs)
    for c in (4, 7, 8, 9):
        people = (counts[members, c] > 0).sum()
        target = 0.2 * (counts[:, c] > 0).sum()
        assert abs(people - target) <= 1
        share = counts[members, c].sum() / counts[:, c].sum()
        assert 0.1 <= share <= 0.3


def test_class_absent_everywhere_is_ignored():
    counts = synthetic_counts()
    counts[:, 9] = 0
    val, cost = stratified_validation(counts, 20, seed=0, n_restarts=2)
    assert np.isfinite(cost) and len(val) == 20


def test_bad_n_val():
    with pytest.raises(ValueError):
        stratified_validation(synthetic_counts(), 0, seed=0)


def fake_cache(processed_dir, counts):
    for pid, row in zip(DEV_PIDS, counts):
        folder = processed_dir / pid
        folder.mkdir(parents=True)
        meta = {"class_counts": {c: int(v) for c, v in zip(CLASSES, row)}}
        (folder / "meta.json").write_text(json.dumps(meta))


def test_splitter_run_writes_split_backup_and_report(tmp_path, monkeypatch):
    import scripts.splitter as splitter_module

    monkeypatch.setattr(splitter_module, "N_RESTARTS", 3)
    data_dir = tmp_path / "capture24"
    data_dir.mkdir()
    for i in range(1, 152):
        (data_dir / f"P{i:03d}.csv.gz").write_bytes(b"")   # never opened
    fake_cache(tmp_path / "processed", synthetic_counts())
    out = tmp_path / "splits"
    splitter = Capture24Splitter(data_dir, out, seed=42)
    old = splitter.create_random_split()
    out.mkdir()
    (out / "capture24_split.json").write_text(json.dumps({k: old[k] for k in ("seed", "train", "validation", "test")}))

    splitter.run()
    new = json.loads((out / "capture24_split.json").read_text())
    assert new["method"] == "stratified" and new["seed"] == 42 and "description" in new
    assert (len(new["train"]), len(new["validation"]), len(new["test"])) == (80, 20, 51)
    assert set(new["train"]) | set(new["validation"]) == set(DEV_PIDS)
    assert not set(new["train"]) & set(new["validation"])
    assert new["test"] == [f"P{i:03d}" for i in range(101, 152)]
    backup = json.loads((out / RANDOM_BACKUP_NAME).read_text())
    assert backup["validation"] == old["validation"]
    csv_lines = (out / "capture24_split.csv").read_text().splitlines()
    assert csv_lines[0] == "participant,split" and len(csv_lines) == 152
    report = (out / "split_report.md").read_text()
    assert "bicycling" in report and "P125" not in report

    # re-running refuses to overwrite the stratified split ...
    import scripts.splitter as splitter_module
    with pytest.raises(splitter_module.SplitExistsError):
        splitter.run()
    assert json.loads((out / "capture24_split.json").read_text()) == new
    # ... unless forced; then it keeps the backup and reproduces the split
    splitter.run(force=True)
    assert json.loads((out / "capture24_split.json").read_text()) == new
    assert json.loads((out / RANDOM_BACKUP_NAME).read_text())["validation"] == old["validation"]


def test_random_split_reproduces_original():
    old = Capture24Splitter("x", "y", seed=42).create_random_split()
    assert len(old["validation"]) == 20 and old["validation"] == sorted(old["validation"])


def test_split_report_table():
    counts = synthetic_counts()
    old = {"seed": 42, "train": DEV_PIDS[20:], "validation": DEV_PIDS[:20]}
    new = {"seed": 42, "method": "stratified", "train": DEV_PIDS[:80], "validation": DEV_PIDS[80:]}
    report = split_report(DEV_PIDS, counts, old, new)
    assert report.count("\n| ") == 11      # header + 10 classes


@pytest.mark.data
def test_real_split_is_stratified(real_split_file):
    split = json.loads(real_split_file.read_text())
    if split.get("method") != "stratified":
        pytest.skip("Real split is not the stratified one yet")
    assert len(split["validation"]) == 20 and split["seed"] == 42
    assert set(split["validation"]) <= set(DEV_PIDS)


def test_save_refuses_to_overwrite_stratified_split(tmp_path):
    import scripts.splitter as splitter_module

    out = tmp_path / "splits"
    splitter = Capture24Splitter(tmp_path / "capture24", out, seed=42)
    first = splitter.create_split(synthetic_counts())
    splitter.save(first)
    other = dict(first, seed=7)
    with pytest.raises(splitter_module.SplitExistsError):
        splitter.save(other)
    assert json.loads((out / "capture24_split.json").read_text())["seed"] == 42
    splitter.save(other, force=True)
    assert json.loads((out / "capture24_split.json").read_text())["seed"] == 7


def test_cli_refuses_without_force(tmp_path, monkeypatch, capsys):
    import scripts.splitter as splitter_module

    calls = []

    class Fake(Capture24Splitter):
        def run(self, force=False):
            calls.append(force)
            if not force:
                raise splitter_module.SplitExistsError("exists")

    monkeypatch.setattr(splitter_module, "Capture24Splitter", Fake)
    assert splitter_module.main([]) == 1 and "exists" in capsys.readouterr().err
    assert splitter_module.main(["--force"]) == 0
    assert calls == [False, True]
    with pytest.raises(SystemExit):
        splitter_module.main(["--for"])      # no abbreviations
