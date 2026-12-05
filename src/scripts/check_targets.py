"""M1 checks: target-table decodability and how much the distortions change captions.

1. Decodability (proposal: the slot codes count only if they keep the caption
   information). For each table (clip, slot, random): caption vectors of
   labelled training windows (a fixed sample of DECODER_TRAIN_WINDOWS) ->
   ridge decoder to the 175 indicators -> macro-F1 on all labelled
   validation windows, over the statements that occur in the training sample.
   Rule (fixed before running): the slot-code arm counts iff its macro-F1 is at
   least the CLIP table's minus targets.DECODABILITY_MARGIN.
2. Distortions: for a fixed sample of DISTORTION_WINDOWS labelled training
   windows, the caption of the distorted window (augment.distort) vs the
   original caption: share of windows whose caption changes, mean number of
   changed slots, change rate per slot. The used setting (shared time-warp
   curve, magnitude warp on movement only) and, for comparison, each
   distortion alone and the standard magnitude warp that also scales gravity.

Training and validation people only; test people are never read.

    ./venv/bin/python src/scripts/check_targets.py      # writes results/targets/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/

import numpy as np

import augment as A
import feature_cache as fc
import processed_cache as pc
import targets as T
from data_processing import ALL_STATEMENTS, N_NUMERIC_FEATURES, DataProcessing

SEED = 0
DECODER_TRAIN_WINDOWS = 100_000
DISTORTION_WINDOWS = 5_000
PERCENTILES_PATH = Path("data/splits/feature_percentiles.npy")
OUTPUT_DIR = Path("results/targets")


def labelled_indicators(dp: DataProcessing, pids: list[str]) -> np.ndarray:
    parts = []
    for pid in pids:
        pc.refuse_test_pid(pid)
        feats = np.asarray(fc.load_or_compute_features(pid, write=False))
        y = np.asarray(pc.load_processed(pid).y)
        parts.append(dp.features_to_indicators_batch(feats[y >= 0]))
    return np.concatenate(parts)


def slot_values(ind: np.ndarray) -> np.ndarray:
    """(N, 37) slot id per window: level (or undefined) of each numeric feature, then events."""
    from scripts.caption_audit import slots
    return slots(ind)


DISTORTION_VARIANTS: dict[str, dict] = {
    "used": {"shift": True, "time_warp": True, "magnitude_warp": True, "per_axis": False, "keep_gravity": True},
    "shift only": {"shift": True, "time_warp": False, "magnitude_warp": False},
    "time warp only": {"shift": False, "time_warp": True, "magnitude_warp": False, "per_axis": False},
    "magnitude warp only (gravity kept)": {"shift": False, "time_warp": False, "magnitude_warp": True,
                                           "keep_gravity": True},
    "magnitude warp only (standard, gravity scaled)": {"shift": False, "time_warp": False,
                                                       "magnitude_warp": True, "keep_gravity": False},
    "all, standard magnitude warp": {"shift": True, "time_warp": True, "magnitude_warp": True,
                                     "per_axis": False, "keep_gravity": False},
    "all, per-axis time warp (ssl-wearables)": {"shift": True, "time_warp": True, "magnitude_warp": True,
                                               "per_axis": True, "keep_gravity": True},
}


def distortion_effect(dp: DataProcessing, people: dict, n: int, variant: dict, seed: int) -> dict:
    """Caption change between original and distorted windows for one variant
    (the same window sample for every variant: the sample uses its own seed)."""
    pick_rng = np.random.default_rng(seed)
    index = [(pid, i) for pid, ws in people.items() for i in np.flatnonzero(np.asarray(ws.y) >= 0)]
    pick = pick_rng.choice(len(index), size=min(n, len(index)), replace=False)
    rng = np.random.default_rng(seed + 1)
    originals, distorted, offsets = [], [], []
    for k in pick:
        pid, i = index[k]
        ws = people[pid]
        originals.append(np.asarray(ws.X[i]))
        w, offset = A.shift(ws.X, ws.t, i, rng) if variant["shift"] else (np.asarray(ws.X[i], np.float64), 0)
        if variant["time_warp"]:
            w = A.time_warp(w, rng, per_axis=variant["per_axis"])
        if variant["magnitude_warp"]:
            w = A.magnitude_warp(w, rng, keep_gravity=variant["keep_gravity"])
        distorted.append(np.asarray(w, dtype=np.float32))
        offsets.append(offset)
    ind_o = dp.features_to_indicators_batch(dp.compute_caption_features_batch(np.stack(originals)))
    ind_d = dp.features_to_indicators_batch(dp.compute_caption_features_batch(np.stack(distorted)))
    so, sd = slot_values(ind_o), slot_values(ind_d)
    changed = so != sd
    return {
        "variant": variant,
        "n_windows": int(len(pick)),
        "share_windows_caption_changed": float((ind_o != ind_d).any(axis=1).mean()),
        "mean_slots_changed": float(changed.sum(axis=1).mean()),
        "n_slots": int(changed.shape[1]),
        "share_shifted": float(np.mean(np.asarray(offsets) != 0)),
        "slot_change_rate": [float(v) for v in changed.mean(axis=0)],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    args = parser.parse_args(argv)
    start = time.time()

    dp = DataProcessing(data_dir="data/capture24", split_dir="data/splits", processed_dir=pc.DEFAULT_PROCESSED_DIR)
    dp.load_percentiles(PERCENTILES_PATH)
    split = dp.load_split()
    rng = np.random.default_rng(SEED)
    train_all = labelled_indicators(dp, split["train"])
    val = labelled_indicators(dp, split["validation"])
    train = train_all[np.sort(rng.choice(len(train_all), size=min(DECODER_TRAIN_WINDOWS, len(train_all)),
                                         replace=False))]
    print(f"indicators: {len(train_all)} training ({len(train)} sampled), {len(val)} validation "
          f"[{time.time() - start:.0f}s]")

    metrics: dict = {
        "seed": SEED, "decoder_train_windows": int(len(train)), "validation_windows": int(len(val)),
        "decodability_margin": T.DECODABILITY_MARGIN, "ridge_relative_lambda": T.RIDGE_RELATIVE_LAMBDA,
        "decode_threshold": T.DECODE_THRESHOLD, "tables": {},
    }
    for kind in T.TABLE_KINDS:
        table = T.statement_table(kind, seed=SEED)
        metrics["tables"][kind] = {
            "spec": T.table_spec(kind, SEED), "summary": T.table_summary(table),
            "decoding": T.decoding_score(table, train, val),
        }
        print(f"{kind}: macro-F1 {metrics['tables'][kind]['decoding']['macro_f1']:.4f} [{time.time() - start:.0f}s]")
    clip_f1 = metrics["tables"]["clip"]["decoding"]["macro_f1"]
    slot_f1 = metrics["tables"]["slot"]["decoding"]["macro_f1"]
    metrics["slot_codes_count"] = bool(slot_f1 >= clip_f1 - T.DECODABILITY_MARGIN)
    metrics["slot_codes"] = T.table_texts("slot")

    people = {pid: pc.load_processed(pid) for pid in split["train"]}
    metrics["distortion"] = {"params": A.AUGMENT_PARAMS, "variants": {
        name: distortion_effect(dp, people, DISTORTION_WINDOWS, variant, SEED)
        for name, variant in DISTORTION_VARIANTS.items()
    }}
    metrics["git_commit"] = pc.git_commit()
    metrics["git_state"] = pc.git_state()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "report.md").write_text(build_report(metrics), encoding="utf-8")
    print(f"Wrote {out} in {time.time() - start:.0f}s; slot codes count: {metrics['slot_codes_count']}")
    return 0


def build_report(m: dict) -> str:
    from scripts.caption_audit import slot_name

    t = m["tables"]
    lines = [
        "# Target tables and distortions (M1 checks)",
        "",
        "Generated by `src/scripts/check_targets.py`. Training and validation people only.",
        "",
        "## 1. Can the caption be read back from its vector?",
        "",
        f"Ridge decoder from caption vector to the 175 statement indicators, fit on {m['decoder_train_windows']} "
        f"labelled training windows, scored on {m['validation_windows']} labelled validation windows "
        f"(threshold {m['decode_threshold']}). Rule fixed before running: slot codes count iff their macro-F1 "
        f">= CLIP's - {m['decodability_margin']}.",
        "",
        "| table | macro-F1 | exact caption | statements scored | mean cosine between rows | max | condition number |",
        "|---|---|---|---|---|---|---|",
    ]
    for kind, v in t.items():
        d, s = v["decoding"], v["summary"]
        lines.append(f"| {kind} | {d['macro_f1']:.4f} | {100 * d['exact_caption_match']:.1f}% | "
                     f"{d['n_statements_scored']} | {s['offdiag_cosine_mean']:.3f} | {s['offdiag_cosine_max']:.3f} | "
                     f"{s['condition_number']:.0f} |")
    lines += ["", f"**Slot codes count: {'yes' if m['slot_codes_count'] else 'NO'}.**", "",
              "## 2. How much do the distortions change captions?", "",
              "Captions recomputed on the distorted window with the training cut points. The same "
              f"{m['distortion']['variants']['used']['n_windows']} labelled training windows for every row. "
              "Used: shift, then time warp with one curve shared by the axes, then magnitude warp on the "
              "movement only (gravity kept).", "",
              "| distortion | caption changed | mean slots changed (of 37) | shifted |",
              "|---|---|---|---|"]
    for name, d in m["distortion"]["variants"].items():
        shifted = f"{100 * d['share_shifted']:.1f}%" if d["variant"]["shift"] else "-"
        lines.append(f"| {'**used**' if name == 'used' else name} | {100 * d['share_windows_caption_changed']:.1f}% | "
                     f"{d['mean_slots_changed']:.2f} | {shifted} |")
    rates = m["distortion"]["variants"]["used"]["slot_change_rate"]
    lines += ["", "Slots that change most often (used setting):", "", "| slot | change rate |", "|---|---|"]
    for k in np.argsort(rates)[::-1][:10]:
        lines.append(f"| {slot_name(int(k))} | {100 * rates[k]:.1f}% |")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
