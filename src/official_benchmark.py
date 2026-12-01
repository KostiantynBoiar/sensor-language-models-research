"""Loads the official CAPTURE-24 benchmark code from third_party/ without changing it.

The benchmark code (github.com/OxWearables/capture24, Academic Use Licence) is
not part of this repository: it is fetched once into third_party/capture24/
(gitignored; see third_party/capture24/SOURCE.txt for the commit) and used
unchanged. This module only imports it:

* ``prepare_data`` (load_data, make_windows) and ``features``
  (extract_features) are imported as modules. prepare_data.py does
  ``from utils import check_files_exist`` at import time and the official
  utils.py imports matplotlib and IPython; make_windows/load_data never call
  it, so a stand-in ``utils`` module providing only that name is used while
  importing (no behaviour of the used functions changes).
* rf.py imports hyperopt and utils (matplotlib, IPython) at module level; its
  forest settings ``DEFAULT_ATTRIBUTES`` are a literal dict, so they are read
  from the file with ``ast.literal_eval`` instead of importing it.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path

DEFAULT_THIRD_PARTY_DIR = Path(__file__).resolve().parents[1] / "third_party" / "capture24"
COMMIT_FILE = "SOURCE.txt"
REQUIRED_FILES = ("prepare_data.py", "features.py", "rf.py", "benchmark.py")


@dataclass
class OfficialCode:
    """Handles to the official modules and settings."""

    prepare_data: types.ModuleType
    features: types.ModuleType
    rf_default_attributes: dict
    directory: Path
    commit: str | None
    file_sha256: dict


def is_available(third_party_dir: str | Path = DEFAULT_THIRD_PARTY_DIR) -> bool:
    """True if the official files are present."""
    folder = Path(third_party_dir)
    return all((folder / name).is_file() for name in REQUIRED_FILES)


def read_commit(third_party_dir: str | Path = DEFAULT_THIRD_PARTY_DIR) -> str | None:
    """Commit SHA recorded in SOURCE.txt ('Commit: <sha> ...'), or None."""
    path = Path(third_party_dir) / COMMIT_FILE
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("Commit:"):
            return line.split()[1]
    return None


def rf_default_attributes(rf_path: str | Path) -> dict:
    """The literal ``DEFAULT_ATTRIBUTES = {...}`` dict of the official rf.py."""
    tree = ast.parse(Path(rf_path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "DEFAULT_ATTRIBUTES" for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"DEFAULT_ATTRIBUTES not found in {rf_path}")


def _import_file(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_official(third_party_dir: str | Path = DEFAULT_THIRD_PARTY_DIR) -> OfficialCode:
    """Imports the official prepare_data and features modules (unchanged).

    The modules are registered as ``capture24_official_features`` and
    ``capture24_official_prepare_data``; the bare names ``features`` and
    ``utils`` that prepare_data.py imports are only set during the import and
    restored afterwards.

    Raises:
        FileNotFoundError: If the official files are missing.
    """
    folder = Path(third_party_dir).resolve()
    if not is_available(folder):
        raise FileNotFoundError(
            f"Official CAPTURE-24 code not found in {folder}; fetch github.com/OxWearables/capture24 "
            "into third_party/capture24/ (see SOURCE.txt)"
        )
    saved = {name: sys.modules.get(name) for name in ("features", "utils")}
    try:
        features = _import_file("capture24_official_features", folder / "features.py")
        stand_in = types.ModuleType("utils")
        stand_in.check_files_exist = _unused_check_files_exist
        sys.modules["features"] = features
        sys.modules["utils"] = stand_in
        prepare_data = _import_file("capture24_official_prepare_data", folder / "prepare_data.py")
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    sha = {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
        for name in REQUIRED_FILES
    }
    return OfficialCode(
        prepare_data=prepare_data,
        features=features,
        rf_default_attributes=rf_default_attributes(folder / "rf.py"),
        directory=folder,
        commit=read_commit(folder),
        file_sha256=sha,
    )


def _unused_check_files_exist(*args, **kwargs):
    raise RuntimeError("utils.check_files_exist is not available (official utils.py is not imported)")
