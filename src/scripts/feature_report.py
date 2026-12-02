"""Label-free prevalence report of the caption features on the TRAINING people.

Reads every training person's cached features (data/processed/<PID>/features.npy,
computed if missing) - all windows, labels are never loaded - and writes
data/splits/feature_report.md: event prevalence (overall and across people)
and, per numeric feature, quantiles, the share of zeros, the share of the most
common value (ties) and the number of distinct values; with fitted percentiles,
also the level usage.

Run from the repository root: ./venv/bin/python src/scripts/feature_report.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import caption_features as cf
import feature_cache as fc
from data_processing import (
    EVENT_STATEMENTS,
    LEVEL_NAMES,
    NUMERIC_TEMPLATES,
    UNDEFINED_STATEMENTS,
    DataProcessing,
    load_split,
    percentile_tie_report,
)

QUANTILES = (0, 1, 5, 20, 40, 60, 80, 95, 99, 100)


def build_report(per_person: dict[str, np.ndarray], percentiles: np.ndarray | None) -> str:
    features = np.concatenate(list(per_person.values()))
    n = features.shape[0]
    lines = [
        "# Caption-feature prevalence on training people",
        "",
        f"{len(per_person)} training people, {n} windows (labelled and unlabelled; labels not read).",
        "",
        "## Thresholds",
        "",
        "```",
        *[f"{k}: {v}" for k, v in cf.FEATURE_PARAMS.items()],
        "```",
        "",
        "## Events",
        "",
        "| event | prevalence (all windows) | min / median / max across people |",
        "|---|---|---|",
    ]
    for j, name in enumerate(EVENT_STATEMENTS):
        per = np.array([f[:, 34 + j].mean() for f in per_person.values()])
        lines.append(
            f"| {name} | {100 * features[:, 34 + j].mean():.2f}% | "
            f"{100 * per.min():.1f}% / {100 * np.median(per):.1f}% / {100 * per.max():.1f}% |"
        )
    undefined = cf.undefined_mask(features)
    lines += [
        "",
        "## Undefined features",
        "",
        "| statement | features | share of windows (all) | min / median / max across people |",
        "|---|---|---|---|",
    ]
    for name, cols in cf.UNDEFINED_FEATURE_GROUPS.items():
        per = np.array([cf.undefined_mask(f)[name].mean() for f in per_person.values()])
        lines.append(
            f"| {UNDEFINED_STATEMENTS[name]} | {', '.join(map(str, cols))} | {100 * undefined[name].mean():.2f}% | "
            f"{100 * per.min():.1f}% / {100 * np.median(per):.1f}% / {100 * per.max():.1f}% |"
        )
    lines += [
        "",
        "## Numeric features",
        "",
        "Over the windows where the feature is defined (undefined = NaN share of all windows). "
        "Quantiles " + ", ".join(f"q{q}" for q in QUANTILES) + "; zeros = share exactly 0; "
        "mode share = share of defined windows at the most common value; distinct = number of distinct values.",
        "",
        "| # | feature | undefined | " + " | ".join(f"q{q}" for q in QUANTILES) + " | zeros | mode share | distinct |",
        "|---|---|---|" + "---|" * (len(QUANTILES) + 3),
    ]
    for i, template in enumerate(NUMERIC_TEMPLATES):
        col = features[:, i]
        defined = col[~np.isnan(col)]
        qs = np.percentile(defined, QUANTILES)
        values, counts = np.unique(defined, return_counts=True)
        lines.append(
            f"| {i} | {template.format(level='...')} | {100 * np.isnan(col).mean():.1f}% | "
            + " | ".join(f"{q:.4g}" for q in qs)
            + f" | {100 * (defined == 0).mean():.1f}% | {100 * counts.max() / len(defined):.1f}% | {len(values)} |"
        )
    if percentiles is not None:
        dp = DataProcessing.__new__(DataProcessing)
        dp.percentiles = percentiles
        levels = dp.features_to_levels_batch(features)
        ties = percentile_tie_report(percentiles)
        lines += [
            "",
            "## Levels (fitted percentiles, training windows)",
            "",
            "Shares of the windows where the feature is defined.",
            "",
            "| # | feature | cuts | " + " | ".join(LEVEL_NAMES) + " | unreachable |",
            "|---|---|---|" + "---|" * (len(LEVEL_NAMES) + 1),
        ]
        for i, template in enumerate(NUMERIC_TEMPLATES):
            share = np.bincount(levels[:, i][levels[:, i] >= 0], minlength=5) / max(int((levels[:, i] >= 0).sum()), 1)
            cuts = ", ".join(f"{c:.4g}" for c in percentiles[:, i])
            lines.append(
                f"| {i} | {template.format(level='...')} | {cuts} | "
                + " | ".join(f"{100 * v:.1f}%" for v in share)
                + f" | {', '.join(ties[i]['unreachable']) if i in ties else '-'} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    split = load_split("data/splits/capture24_split.json")
    per_person = {pid: np.asarray(fc.load_or_compute_features(pid, "data/processed")) for pid in split["train"]}
    path = Path("data/splits/feature_percentiles.npy")
    percentiles = np.load(path) if path.exists() else None
    out = Path("data/splits/feature_report.md")
    out.write_text(build_report(per_person, percentiles), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
