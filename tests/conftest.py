"""Shared fixtures. Puts src/ on sys.path so tests import modules as the code does."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

REAL_DATA_DIR = ROOT / "data" / "capture24"
REAL_SPLIT_DIR = ROOT / "data" / "splits"
REAL_DICTIONARY = REAL_DATA_DIR / "annotation-label-dictionary.csv"
REAL_SPLIT_FILE = REAL_SPLIT_DIR / "capture24_split.json"

SCHEMES = [
    "label:WillettsSpecific2018",
    "label:WillettsMET2018",
    "label:DohertySpecific2018",
    "label:Willetts2018",
    "label:Doherty2018",
    "label:Walmsley2020",
]

# A tiny stand-in for annotation-label-dictionary.csv with the same structure.
SYNTHETIC_DICTIONARY_ROWS = [
    ("7030 sleeping;MET 0.95", "sleep", "sleep", "sleep", "sleep", "sleep", "sleep"),
    (
        "occupation;office and administrative support;11580 office/computer work general;MET 1.5",
        "sitting", "sitstand+lowactivity", "sedentary-screen", "sit-stand", "sedentary", "sedentary",
    ),
    (
        "home activity;household chores;house cleaning;miscellaneous;5100 making bed/changing linens;MET 3.3",
        "household-chores", "sitstand+activity", "tasks-moderate", "mixed", "moderate", "light",
    ),
    (
        "transportation;private transportation;16010 driving automobile or light truck (not a semi);MET 2.5",
        "vehicle", "vehicle", "vehicle", "vehicle", "sedentary", "sedentary",
    ),
    (
        "transportation;walking;17161 walking not as the single means of transports;MET 2.5",
        "walking", "walking", "walking", "walking", "walking", "moderate-vigorous",
    ),
    (
        "leisure;miscellaneous;21016 sitting child care only active periods;MET 2.0",
        "sitting", "sitting", "sedentary-non-screen", "sit-stand", "sedentary", "sedentary",
    ),
    (
        "home activity;miscellaneous;walking;5121 walking with moving and lifting loads such as bikes and furniture;MET 4.0",
        "walking", "walking+activity", "walking", "walking", "walking", "moderate-vigorous",
    ),
    ("sports/gym;MET 3.0", "sports", "gym", "sports-continuous", "mixed", "moderate", "moderate-vigorous"),
    ("bicycling;MET 6.8", "bicycling", "bicycling", "bicycling", "bicycling", "moderate", "moderate-vigorous"),
]


def make_split(seed: int = 42) -> dict:
    """Synthetic split with the real counts (80 / 20 / 51) and real ID format."""
    rng = np.random.default_rng(seed)
    development = [f"P{i:03d}" for i in range(1, 101)]
    validation = sorted(rng.choice(development, size=20, replace=False).tolist())
    train = sorted(set(development) - set(validation))
    test = [f"P{i:03d}" for i in range(101, 152)]
    return {"seed": seed, "train": train, "validation": validation, "test": test}


@pytest.fixture
def synthetic_dictionary() -> pd.DataFrame:
    return pd.DataFrame(SYNTHETIC_DICTIONARY_ROWS, columns=["annotation", *SCHEMES])


@pytest.fixture
def data_dir(tmp_path: Path, synthetic_dictionary: pd.DataFrame) -> Path:
    path = tmp_path / "capture24"
    path.mkdir()
    synthetic_dictionary.to_csv(path / "annotation-label-dictionary.csv", index=False)
    return path


@pytest.fixture
def split() -> dict:
    return make_split()


@pytest.fixture
def split_dir(tmp_path: Path, split: dict) -> Path:
    path = tmp_path / "splits"
    path.mkdir()
    with open(path / "capture24_split.json", "w", encoding="utf-8") as file:
        json.dump(split, file, indent=4)
    return path


@pytest.fixture
def dp(data_dir: Path, split_dir: Path):
    from data_processing import DataProcessing

    return DataProcessing(data_dir=data_dir, split_dir=split_dir)


@pytest.fixture
def real_dictionary() -> Path:
    if not REAL_DICTIONARY.exists():
        pytest.skip(f"Real annotation dictionary not found at {REAL_DICTIONARY}")
    return REAL_DICTIONARY


@pytest.fixture
def real_split_file() -> Path:
    if not REAL_SPLIT_FILE.exists():
        pytest.skip(f"Real split file not found at {REAL_SPLIT_FILE}")
    return REAL_SPLIT_FILE


def real_test_pid_of_path(path) -> str | None:
    """'P1xx' if path names (in any case, or through a symlink) a real raw file of
    a test participant under REAL_DATA_DIR, else None (also for file objects)."""
    import windowing as W

    if not isinstance(path, (str, os.PathLike)):
        return None
    pid = W.test_pid_of_path(path)
    if pid is None:
        return None
    real = os.path.normcase(str(REAL_DATA_DIR.resolve())).casefold()
    for candidate in (os.path.abspath(path), str(Path(path).resolve())):
        candidate = os.path.normcase(candidate).casefold()
        if candidate == real or candidate.startswith(real + os.sep):
            return pid
    return None


def _refuse_real_test_file(path) -> None:
    pid = real_test_pid_of_path(path)
    if pid is not None:
        raise RuntimeError(f"tests must never read the real test participant {pid}")


@pytest.fixture(autouse=True)
def _never_read_real_test_people(monkeypatch):
    """No test may read the real raw files of the test people P101-P151, even
    with include_test=True: their one-time use is spent. Guards our
    read_recording, pandas.read_csv (used by the official prepare_data.load_data)
    and the official load_data itself. Synthetic test-people files under
    tmp_path stay readable (the opt-in logic is tested on them)."""
    import official_benchmark as ob
    import windowing as W

    original = W.read_recording

    def guarded(path, include_test=False):
        _refuse_real_test_file(path)
        return original(path, include_test=include_test)

    guarded.__name__ = "guarded_read_recording"
    monkeypatch.setattr(W, "read_recording", guarded)
    import data_processing
    monkeypatch.setattr(data_processing, "read_recording", guarded)

    original_read_csv = pd.read_csv

    def guarded_read_csv(filepath_or_buffer, *args, **kwargs):
        _refuse_real_test_file(filepath_or_buffer)
        return original_read_csv(filepath_or_buffer, *args, **kwargs)

    guarded_read_csv.__name__ = "guarded_read_csv"
    monkeypatch.setattr(pd, "read_csv", guarded_read_csv)

    original_load_official = ob.load_official

    def guarded_load_official(*args, **kwargs):
        official = original_load_official(*args, **kwargs)
        original_load_data = official.prepare_data.load_data

        def guarded_load_data(datafile, *a, **k):
            _refuse_real_test_file(datafile)
            return original_load_data(datafile, *a, **k)

        guarded_load_data.__name__ = "guarded_load_data"
        monkeypatch.setattr(official.prepare_data, "load_data", guarded_load_data)
        return official

    guarded_load_official.__name__ = "guarded_load_official"
    monkeypatch.setattr(ob, "load_official", guarded_load_official)
