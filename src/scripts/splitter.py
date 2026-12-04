"""Participant split for CAPTURE-24: 80 train / 20 validation from P001-P100,
test = P101-P151 (the benchmark's test people).

Stratified validation draw (method "stratified")
------------------------------------------------
Input: for each development person (P001-P100) the number of LABELLED windows
of each of the 10 classes, read from the preprocessing cache (meta.json).
Test people are never read.

For every class c let P_c be the number of development people who have c and
W_c its number of windows. Targets for the 20 validation people are
0.2 * P_c people and 0.2 * W_c windows (20 of 100 people). A candidate
validation set S costs

    cost(S) = sum_c w_c * [ ((people_c(S) - 0.2 P_c) / (0.2 P_c))^2
                          + ((windows_c(S) - 0.2 W_c) / (0.2 W_c))^2 ]

with class weights w_c = max_c' P_c' / P_c, so that classes held by few
people (sports, bicycling, vehicle, manual work) count most; classes nobody
has are skipped. The search is a deterministic local search: start from a
random 20 (numpy default_rng(seed)), repeatedly apply the single
validation<->train swap that lowers the cost most until no swap helps;
repeat from N_RESTARTS random starts drawn from the same generator and keep
the lowest cost (first one on ties). Same inputs + same seed -> same split.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

CLASSES: tuple[str, ...] = (
    "sleep", "sitting", "standing", "household-chores",
    "manual-work", "walking", "mixed-activity",
    "vehicle", "sports", "bicycling",
)
DEV_PIDS = [f"P{i:03d}" for i in range(1, 101)]
TEST_PIDS = [f"P{i:03d}" for i in range(101, 152)]
N_VALIDATION = 20
N_RESTARTS = 50
SPLIT_NAME = "capture24_split"
RANDOM_BACKUP_NAME = "capture24_split_random_seed42.json"

STRATIFIED_DESCRIPTION = (
    "20 validation people drawn from P001-P100 by deterministic local search "
    "(best single swaps, %d random restarts from numpy default_rng(seed)) minimising, "
    "over the 10 WillettsSpecific2018 classes, the squared relative deviation from "
    "20%% of the people who have the class and 20%% of its labelled windows, with "
    "class weights max(P)/P_c favouring classes held by few people. Labelled-window "
    "counts come from the preprocessing cache of P001-P100 only; test = P101-P151; "
    "train = the other 80." % N_RESTARTS
)


def stratification_targets(counts: np.ndarray, fraction: float):
    """Per-class people/window targets and weights for a (people, classes) count matrix."""
    has = counts > 0
    n_people = has.sum(axis=0).astype(np.float64)
    n_windows = counts.sum(axis=0).astype(np.float64)
    active = n_people > 0
    target_people = fraction * n_people
    target_windows = fraction * n_windows
    weights = np.zeros_like(n_people)
    weights[active] = n_people.max() / n_people[active]
    return has, target_people, target_windows, weights, active


def split_cost(members: np.ndarray, counts: np.ndarray, fraction: float) -> float:
    """cost(S) of the module docstring for a boolean membership vector."""
    has, tp, tw, w, active = stratification_targets(counts, fraction)
    people = has[members].sum(axis=0)
    windows = counts[members].sum(axis=0)
    dp = (people[active] - tp[active]) / tp[active]
    dw = (windows[active] - tw[active]) / tw[active]
    return float(np.sum(w[active] * (dp ** 2 + dw ** 2)))


def stratified_validation(counts: np.ndarray, n_val: int, seed: int,
                          n_restarts: int = N_RESTARTS) -> tuple[np.ndarray, float]:
    """Indices (sorted) of the validation people and the final cost.

    Args:
        counts: (n_people, n_classes) labelled-window counts.
        n_val: number of validation people.
        seed: seed of numpy.random.default_rng for the random starts.
        n_restarts: number of random starts.
    """
    counts = np.asarray(counts, dtype=np.int64)
    n_people = counts.shape[0]
    if not 0 < n_val < n_people:
        raise ValueError(f"n_val must be in (0, {n_people}), got {n_val}")
    fraction = n_val / n_people
    has, tp, tw, w, active = stratification_targets(counts, fraction)
    has_a, counts_a = has[:, active].astype(np.float64), counts[:, active].astype(np.float64)
    tp_a, tw_a, w_a = tp[active], tw[active], w[active]

    def cost_of(people, windows):
        return np.sum(w_a * (((people - tp_a) / tp_a) ** 2 + ((windows - tw_a) / tw_a) ** 2), axis=-1)

    rng = np.random.default_rng(seed)
    best_members, best_cost = None, np.inf
    for _ in range(n_restarts):
        members = np.zeros(n_people, dtype=bool)
        members[rng.choice(n_people, size=n_val, replace=False)] = True
        people, windows = has_a[members].sum(0), counts_a[members].sum(0)
        cost = float(cost_of(people, windows))
        while True:
            inside, outside = np.flatnonzero(members), np.flatnonzero(~members)
            # all swaps (i out of S, j into S) at once: (n_in, n_out, classes)
            new_people = people - has_a[inside][:, None, :] + has_a[outside][None, :, :]
            new_windows = windows - counts_a[inside][:, None, :] + counts_a[outside][None, :, :]
            costs = cost_of(new_people, new_windows)
            k = int(np.argmin(costs))       # first minimum: deterministic
            a, b = divmod(k, len(outside))
            if costs[a, b] >= cost - 1e-12:
                break
            members[inside[a]], members[outside[b]] = False, True
            people, windows, cost = new_people[a, b], new_windows[a, b], float(costs[a, b])
        if cost < best_cost - 1e-12:
            best_members, best_cost = members.copy(), cost
    return np.flatnonzero(best_members), best_cost


def per_class_table(pids: list[str], counts: np.ndarray, groups: dict[str, list[str]]) -> dict:
    """{group: {class: (people, windows)}} for the given (pids x classes) counts."""
    index = {pid: i for i, pid in enumerate(pids)}
    table = {}
    for name, members in groups.items():
        rows = counts[[index[p] for p in members]]
        table[name] = {
            cls: (int((rows[:, c] > 0).sum()), int(rows[:, c].sum())) for c, cls in enumerate(CLASSES)
        }
    return table


def split_report(pids: list[str], counts: np.ndarray, old: dict, new: dict) -> str:
    """Markdown comparison of two splits on the development people (no test data)."""
    old_t = per_class_table(pids, counts, {"train": old["train"], "validation": old["validation"]})
    new_t = per_class_table(pids, counts, {"train": new["train"], "validation": new["validation"]})
    total_people = (counts > 0).sum(axis=0)
    total_windows = counts.sum(axis=0)
    lines = [
        "# Validation split: random vs stratified",
        "",
        "Development people P001-P100 only (labelled windows, WillettsSpecific2018). "
        "Nothing about the test people P101-P151 is used or shown.",
        "",
        f"Old: random draw (seed {old['seed']}), backed up as `{RANDOM_BACKUP_NAME}`. "
        f"New: {new.get('method', '?')} (seed {new['seed']}).",
        "",
        "Targets for validation: 20% of the people who have the class and 20% of its windows.",
        "",
        "| class | people (all dev) | windows (all dev) | old val people | old val windows (%) "
        "| new val people | new val windows (%) | old train people / windows | new train people / windows |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c, cls in enumerate(CLASSES):
        op, ow = old_t["validation"][cls]
        np_, nw = new_t["validation"][cls]
        otp, otw = old_t["train"][cls]
        ntp, ntw = new_t["train"][cls]
        tw = max(total_windows[c], 1)
        lines.append(
            f"| {cls} | {total_people[c]} | {total_windows[c]} | {op} | {ow} ({100 * ow / tw:.1f}%) "
            f"| {np_} | {nw} ({100 * nw / tw:.1f}%) | {otp} / {otw} | {ntp} / {ntw} |"
        )
    n_old = sum(old_t["validation"][c][1] for c in CLASSES)
    n_new = sum(new_t["validation"][c][1] for c in CLASSES)
    lines += [
        "",
        f"Labelled validation windows: old {n_old}, new {n_new} "
        f"(of {int(total_windows.sum())} labelled development windows).",
        "",
        f"Cost (see splitter.py): old {split_cost(np.isin(pids, old['validation']), counts, 0.2):.3f}, "
        f"new {split_cost(np.isin(pids, new['validation']), counts, 0.2):.3f}.",
        "",
    ]
    return "\n".join(lines)


class SplitExistsError(RuntimeError):
    """Raised when a stratified split file exists and overwriting was not forced."""


class Capture24Splitter:
    def __init__(self, data_dir, output_dir, seed=42, processed_dir=None):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.seed = seed
        self.processed_dir = Path(processed_dir) if processed_dir else self.data_dir.parent / "processed"

    def get_participants(self):
        """Participant numbers from the file names (files are not opened)."""
        return sorted(
            int(path.name.removesuffix(".csv.gz")[1:])
            for path in self.data_dir.glob("P*.csv.gz")
            if path.name.removesuffix(".csv.gz")[1:].isdigit()
        )

    def create_random_split(self):
        """The original plain random draw (kept to reproduce the backed-up split)."""
        development = list(range(1, 101))
        rng = random.Random(self.seed)
        validation = sorted(rng.sample(development, 20))
        train = sorted(set(development) - set(validation))
        return {
            "seed": self.seed,
            "method": "random",
            "train": [f"P{i:03d}" for i in train],
            "validation": [f"P{i:03d}" for i in validation],
            "test": list(TEST_PIDS),
        }

    def dev_class_counts(self) -> np.ndarray:
        """(100, 10) labelled-window counts of P001-P100 from the cache meta files."""
        rows = []
        for pid in DEV_PIDS:
            path = self.processed_dir / pid / "meta.json"
            if not path.exists():
                raise FileNotFoundError(f"{path} missing; run src/scripts/preprocess.py first")
            meta = json.loads(path.read_text(encoding="utf-8"))
            rows.append([meta["class_counts"][c] for c in CLASSES])
        return np.asarray(rows, dtype=np.int64)

    def create_split(self, counts: np.ndarray | None = None):
        """Stratified split from (100, 10) dev class counts (read from the cache if None)."""
        counts = self.dev_class_counts() if counts is None else np.asarray(counts)
        if counts.shape != (len(DEV_PIDS), len(CLASSES)):
            raise ValueError(f"Expected ({len(DEV_PIDS)}, {len(CLASSES)}) counts, got {counts.shape}")
        val_idx, cost = stratified_validation(counts, N_VALIDATION, self.seed)
        validation = [DEV_PIDS[i] for i in val_idx]
        train = sorted(set(DEV_PIDS) - set(validation))
        return {
            "seed": self.seed,
            "method": "stratified",
            "description": STRATIFIED_DESCRIPTION,
            "cost": round(cost, 6),
            "train": train,
            "validation": validation,
            "test": list(TEST_PIDS),
        }

    def check_overwrite(self, force: bool = False) -> None:
        """Refuses to replace an existing stratified split unless force.

        The stratified split is drawn once (pre-registration); percentiles,
        caches and every result depend on it, so silently redrawing it (e.g.
        after the cache's class counts changed) must not happen.

        Raises:
            SplitExistsError: If capture24_split.json exists with method
                "stratified" (or is unreadable) and force is False.
        """
        json_path = self.output_dir / f"{SPLIT_NAME}.json"
        if force or not json_path.exists():
            return
        try:
            method = json.loads(json_path.read_text(encoding="utf-8")).get("method", "random")
        except (OSError, ValueError, AttributeError):
            method = "unreadable"
        if method != "random":
            raise SplitExistsError(
                f"{json_path} already holds a {method} split; refusing to overwrite it "
                "(pass --force to redraw it deliberately)."
            )

    def save(self, splits, force: bool = False):
        self.check_overwrite(force)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        json_path = self.output_dir / f"{SPLIT_NAME}.json"
        backup = self.output_dir / RANDOM_BACKUP_NAME
        if json_path.exists() and not backup.exists():
            current = json.loads(json_path.read_text(encoding="utf-8"))
            if current.get("method", "random") == "random":
                shutil.copy2(json_path, backup)

        with json_path.open("w") as file:
            json.dump(splits, file, indent=4)

        with (self.output_dir / f"{SPLIT_NAME}.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["participant", "split"])
            for split_name in ("train", "validation", "test"):
                for participant in splits[split_name]:
                    writer.writerow([participant, split_name])

    def run(self, force: bool = False):
        self.check_overwrite(force)
        participants = self.get_participants()
        if len(participants) != 151:
            raise ValueError(f"Expected 151 participants, found {len(participants)}.")

        counts = self.dev_class_counts()
        splits = self.create_split(counts)
        self.save(splits, force=force)

        backup = self.output_dir / RANDOM_BACKUP_NAME
        old = json.loads(backup.read_text()) if backup.exists() else self.create_random_split()
        report = split_report(DEV_PIDS, counts, old, splits)
        (self.output_dir / "split_report.md").write_text(report, encoding="utf-8")

        print(f"Training:   {len(splits['train'])}")
        print(f"Validation: {len(splits['validation'])} {splits['validation']}")
        print(f"Test:       {len(splits['test'])}")
        print(f"Cost:       {splits['cost']}")
        print(f"Saved to:   {self.output_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing stratified capture24_split.json")
    args = parser.parse_args(argv)
    project_root = Path(__file__).resolve().parents[2]
    splitter = Capture24Splitter(
        data_dir=project_root / "data" / "capture24",
        output_dir=project_root / "data" / "splits",
        seed=42,
    )
    try:
        splitter.run(force=args.force)
    except SplitExistsError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
