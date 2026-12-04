"""Caption audit on the TRAINING people (proposal: 'Caption audit', Appendix A).

"The caption audit counts distinct and unique captions and measures their
entropy, how often captions are shared within a class, and the overlap
between everyday classes of one intensity class, adapting [anon2026languagegains]";
"statements close to a label prompt in the frozen text encoder are flagged".

Input: the statement indicators (DataProcessing.features_to_indicators_batch,
175 columns) of every window of the 80 training people, from the feature
cache and the fitted percentiles (provenance checked). Validation and test
people are never read.

Parts
-----
1. Diversity (labelled windows; unlabelled and all windows reported separately):
   distinct captions, share of windows whose caption occurs once, caption
   entropy in bits and normalised by log2(number of windows), statement
   frequencies (incl. never-occurring statements), mean statements per caption.
2. Per class (WillettsSpecific2018): windows, people, distinct captions, share
   of windows whose exact caption also occurs in another class, within-class
   sharing (caption occurs at least twice in the class; and in at least two
   people of the class), event prevalences.
3. Pairs of everyday classes within one intensity class (Walmsley2020 label
   of the window, y_walmsley): windows of class A and intensity I against
   windows of class B and intensity I.
   (a) exact-caption overlap: share of A's windows whose caption occurs among
       B's windows, and vice versa;
   (b) distribution distance: slot overlap (mean over the 37 caption slots of
       the overlap coefficient sum_l min(p_A(l), p_B(l)) of the level
       distributions; 1 = identical marginals) and nearest-neighbour slot
       Hamming distance (number of the 37 slots that differ) from A queries to
       other people's A windows vs to other people's B windows (and B->B, B->A);
   (c) separability from captions alone: pooled out-of-fold balanced accuracy
       of a 2-class logistic regression on the 175 indicators, grouped 5-fold
       cross-validation by person.
4. Text-encoder proximity: every statement and the label prompts (class names,
   'The person is ...' templates) through a frozen CLIP text encoder; a
   statement is flagged for a prompt when its cosine similarity to that prompt
   is at least TEXT_FLAG_Z standard deviations above the mean similarity of all
   175 statements to that prompt (statement unusually close to that label).

PRE-REGISTERED (fixed in this file before the audit was run on real data)
------------------------------------------------------------------------
* Prediction rule: for each within-intensity pair with enough data (each class
  >= MIN_PAIR_WINDOWS windows from >= MIN_PAIR_PEOPLE people in that intensity
  class), "captions cannot separate A and B" iff the pooled out-of-fold
  balanced accuracy of (c) is below CANNOT_SEPARATE_BACC = 0.60.
  Pairs below the data minimum are reported but get no prediction.
* Flag rule of part 4: z >= TEXT_FLAG_Z = 3.0.
* Text model: TEXT_MODEL = openai/clip-vit-large-patch14, frozen (confirmed by
  the researcher on 2026-12-02; the proposal says only "a frozen, pretrained
  CLIP text encoder"). The first audit run used openai/clip-vit-base-patch32
  provisionally; it stays available as a secondary check
  (--secondary-text-model).

SECONDARY (added 2026-12-02, after the first audit run; not pre-registered)
--------------------------------------------------------------------------
* Sensitivity of (c): the same logistic regression with StratifiedGroupKFold
  (grouped by person, class-stratified folds; shuffled with SECONDARY_CV_SEEDS)
  instead of GroupKFold. Several "cannot separate" pairs involve a class with
  only ~5 people, where the fold assignment can matter. The pre-registered
  prediction is still made from the primary GroupKFold result only.

Run from the repository root:

    ./venv/bin/python src/scripts/caption_audit.py                 # writes results/caption_audit/
    ./venv/bin/python src/scripts/caption_audit.py --skip-text     # without the text encoder
    ./venv/bin/python src/scripts/caption_audit.py --secondary-text-model   # also CLIP ViT-B/32
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/

import numpy as np

import feature_cache as fc
import processed_cache as pc
import windowing as W
from caption_features import UNDEFINED_FEATURE_GROUPS
from data_processing import (
    ALL_STATEMENTS,
    EVENT_STATEMENTS,
    LEVEL_NAMES,
    N_NUMERIC_FEATURES,
    UNDEFINED_GROUP_NAMES,
    UNDEFINED_OFFSET,
    UNDEFINED_STATEMENTS,
    DataProcessing,
)

# --- pre-registered constants (see module docstring) ----------------------- #
CANNOT_SEPARATE_BACC = 0.60
MIN_PAIR_WINDOWS = 200
MIN_PAIR_PEOPLE = 5
TEXT_MODEL = "openai/clip-vit-large-patch14"
TEXT_FLAG_Z = 3.0
SECONDARY_TEXT_MODEL = "openai/clip-vit-base-patch32"
"""Optional cross-check (--secondary-text-model); the provisional model of the first audit run."""
FIRST_RUN = {
    "results_commit": "9610b11",
    "code_commit": "99c1345",
    "date": "2026-12-01",
    "text_model": SECONDARY_TEXT_MODEL,
    "n_flags": 0,
    "n_statements": 173,
    "balanced_accuracy": {
        ("sedentary", "sitting", "vehicle"): 0.759427013553513,
        ("light", "standing", "household-chores"): 0.7261367789570835,
        ("light", "standing", "manual-work"): 0.4171616146179677,
        ("light", "standing", "walking"): 0.7020357521919705,
        ("light", "standing", "mixed-activity"): 0.5527491458167155,
        ("light", "household-chores", "manual-work"): 0.39977357607811226,
        ("light", "household-chores", "walking"): 0.6554249999999999,
        ("light", "household-chores", "mixed-activity"): 0.6761944868831038,
        ("light", "manual-work", "walking"): 0.3906480268510985,
        ("light", "manual-work", "mixed-activity"): 0.3879571412249666,
        ("light", "walking", "mixed-activity"): 0.62592889235099,
        ("moderate-vigorous", "manual-work", "walking"): 0.6712758395328408,
        ("moderate-vigorous", "manual-work", "mixed-activity"): 0.7042351008629016,
        ("moderate-vigorous", "manual-work", "sports"): 0.6152674840271688,
        ("moderate-vigorous", "manual-work", "bicycling"): 0.7709155498538058,
        ("moderate-vigorous", "walking", "mixed-activity"): 0.49822167794588335,
        ("moderate-vigorous", "walking", "sports"): 0.7233651341385026,
        ("moderate-vigorous", "walking", "bicycling"): 0.9100206107439962,
        ("moderate-vigorous", "mixed-activity", "sports"): 0.6953320880553606,
        ("moderate-vigorous", "mixed-activity", "bicycling"): 0.8524361361835548,
        ("moderate-vigorous", "sports", "bicycling"): 0.8308465277439228,
    },
}
"""The first audit run (results/caption_audit/metrics.json at commit 9610b11),
before the captions changed to 175 statements with NaN-aware percentiles and
before ViT-L/14 was adopted; reported in the 'Audit history' section."""
SECONDARY_CV_SEEDS = (0, 1, 2)
"""Shuffle seeds of the secondary StratifiedGroupKFold sensitivity analysis."""

# --- computational settings (do not affect the prediction rule) ------------ #
SEED = 0
CV_FOLDS = 5
LOGREG_C = 1.0
MAX_WINDOWS_PER_CLASS_CV = 20_000      # random subsample per class for the logistic regression
NN_QUERIES = 1_000                     # query windows per class for nearest-neighbour distances
NN_REFERENCE = 5_000                   # reference windows per class
N_SLOTS = N_NUMERIC_FEATURES + len(EVENT_STATEMENTS)   # 37
UNDEFINED_SLOT = len(LEVEL_NAMES)                       # slot value 5: feature undefined
EVENT_COLUMNS = slice(N_NUMERIC_FEATURES * len(LEVEL_NAMES), UNDEFINED_OFFSET)

PERCENTILES_PATH = Path("data/splits/feature_percentiles.npy")
OUTPUT_DIR = Path("results/caption_audit")

CLASS_PHRASES: dict[str, str] = {
    "sleep": "sleeping",
    "sitting": "sitting",
    "standing": "standing",
    "household-chores": "doing household chores",
    "manual-work": "doing manual work",
    "walking": "walking",
    "mixed-activity": "doing a mixed activity",
    "vehicle": "in a vehicle",
    "sports": "doing sports",
    "bicycling": "bicycling",
}
"""Activity phrases for 'The person is <phrase>.' (the proposal's example:
'The person is in a vehicle.')."""


# --------------------------------------------------------------------------- #
# Caption identities and diversity
# --------------------------------------------------------------------------- #

def caption_ids(indicators: np.ndarray) -> tuple[np.ndarray, int]:
    """Integer id per window such that equal ids <=> identical captions.

    Returns:
        (ids (N,) int64 in 0..n_distinct-1, n_distinct).
    """
    indicators = np.ascontiguousarray(np.asarray(indicators, dtype=np.uint8))
    if indicators.shape[0] == 0:
        return np.zeros(0, np.int64), 0
    packed = np.packbits(indicators, axis=1)
    rows = np.ascontiguousarray(packed).view(np.dtype((np.void, packed.shape[1]))).ravel()
    _, ids = np.unique(rows, return_inverse=True)
    ids = ids.astype(np.int64).ravel()
    return ids, int(ids.max()) + 1


def entropy_bits(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=np.float64)
    counts = counts[counts > 0]
    if counts.size == 0:
        return 0.0
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def diversity(indicators: np.ndarray) -> dict:
    """Distinct/unique captions, entropy and statements per caption."""
    ids, n_distinct = caption_ids(indicators)
    n = int(ids.size)
    counts = np.bincount(ids, minlength=n_distinct)
    h = entropy_bits(counts)
    return {
        "n_windows": n,
        "n_distinct_captions": n_distinct,
        "share_distinct": n_distinct / n if n else None,
        "share_windows_with_unique_caption": float((counts[ids] == 1).mean()) if n else None,
        "n_captions_occurring_once": int((counts == 1).sum()),
        "largest_caption_count": int(counts.max()) if n else 0,
        "entropy_bits": h,
        "max_entropy_bits": float(np.log2(n)) if n > 1 else 0.0,
        "normalised_entropy": h / np.log2(n) if n > 1 else None,
        "mean_statements_per_caption": float(np.asarray(indicators).sum(axis=1).mean()) if n else None,
    }


def statement_frequencies(indicators: np.ndarray) -> np.ndarray:
    """(175,) share of windows containing each statement."""
    return np.asarray(indicators, dtype=np.float64).mean(axis=0)


def slots(indicators: np.ndarray) -> np.ndarray:
    """(N, 37) int8 slot values: level index 0-4 of the 34 numeric statements
    (UNDEFINED_SLOT = 5 where the feature's group is undefined), then 0/1 for
    the 3 events."""
    indicators = np.asarray(indicators)
    numeric = indicators[:, : N_NUMERIC_FEATURES * len(LEVEL_NAMES)].reshape(-1, N_NUMERIC_FEATURES, len(LEVEL_NAMES))
    levels = numeric.argmax(axis=2)
    for g, name in enumerate(UNDEFINED_GROUP_NAMES):
        cols = [c for c in UNDEFINED_FEATURE_GROUPS[name] if c < N_NUMERIC_FEATURES]
        undefined = indicators[:, UNDEFINED_OFFSET + g].astype(bool)
        levels[np.ix_(undefined, cols)] = UNDEFINED_SLOT
    return np.concatenate([levels, indicators[:, EVENT_COLUMNS]], axis=1).astype(np.int8)


# --------------------------------------------------------------------------- #
# Per class
# --------------------------------------------------------------------------- #

def per_class(ids: np.ndarray, indicators: np.ndarray, y: np.ndarray, person: np.ndarray,
              class_names: tuple[str, ...] = W.ACTIVITY_CLASSES) -> dict:
    """Per-class caption statistics on labelled windows (y >= 0)."""
    out = {}
    classes_of_caption: dict[int, set] = {}
    for c in np.unique(y):
        for i in np.unique(ids[y == c]):
            classes_of_caption.setdefault(int(i), set()).add(int(c))
    n_classes_of = np.zeros(int(ids.max()) + 1 if ids.size else 0, dtype=np.int64)
    for i, cs in classes_of_caption.items():
        n_classes_of[i] = len(cs)
    for c, name in enumerate(class_names):
        mask = y == c
        n = int(mask.sum())
        if n == 0:
            out[name] = {"n_windows": 0}
            continue
        cid = ids[mask]
        uniq, inverse, counts = np.unique(cid, return_inverse=True, return_counts=True)
        # number of distinct people per caption within the class
        pairs = np.unique(np.stack([inverse, person[mask]], axis=1), axis=0)
        people_per_caption = np.bincount(pairs[:, 0], minlength=uniq.size)
        events = np.asarray(indicators[mask][:, EVENT_COLUMNS], dtype=np.float64).mean(axis=0)
        undefined = np.asarray(indicators[mask][:, UNDEFINED_OFFSET:], dtype=np.float64).mean(axis=0)
        out[name] = {
            "n_windows": n,
            "n_people": int(np.unique(person[mask]).size),
            "n_distinct_captions": int(uniq.size),
            "share_windows_caption_in_other_class": float((n_classes_of[cid] > 1).mean()),
            "share_windows_caption_shared_in_class": float((counts[inverse] >= 2).mean()),
            "share_windows_caption_shared_across_people_in_class": float((people_per_caption[inverse] >= 2).mean()),
            "entropy_bits": entropy_bits(counts),
            "event_prevalence": {s: float(v) for s, v in zip(EVENT_STATEMENTS, events)},
            "undefined_prevalence": {
                UNDEFINED_STATEMENTS[g]: float(v) for g, v in zip(UNDEFINED_GROUP_NAMES, undefined)
            },
        }
    return out


# --------------------------------------------------------------------------- #
# Pair comparisons
# --------------------------------------------------------------------------- #

def exact_overlap(ids_a: np.ndarray, ids_b: np.ndarray) -> tuple[float, float]:
    """(share of A's windows whose caption occurs among B's, and vice versa)."""
    if ids_a.size == 0 or ids_b.size == 0:
        return float("nan"), float("nan")
    return float(np.isin(ids_a, ids_b).mean()), float(np.isin(ids_b, ids_a).mean())


def slot_overlap(slots_a: np.ndarray, slots_b: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean over slots of sum_l min(p_A(l), p_B(l)) (l: 5 levels and 'undefined');
    also the (37,) per-slot values."""
    per_slot = np.empty(slots_a.shape[1])
    for k in range(slots_a.shape[1]):
        pa = np.bincount(slots_a[:, k], minlength=UNDEFINED_SLOT + 1) / len(slots_a)
        pb = np.bincount(slots_b[:, k], minlength=UNDEFINED_SLOT + 1) / len(slots_b)
        per_slot[k] = np.minimum(pa, pb).sum()
    return float(per_slot.mean()), per_slot


def nn_hamming(query: np.ndarray, query_person: np.ndarray, ref: np.ndarray, ref_person: np.ndarray,
               chunk: int = 256) -> np.ndarray:
    """Per query window, the smallest number of differing slots to a reference
    window of ANOTHER person (NaN if there is none)."""
    out = np.full(len(query), np.nan)
    for start in range(0, len(query), chunk):
        q = query[start: start + chunk]
        d = (q[:, None, :] != ref[None, :, :]).sum(axis=2).astype(np.float64)
        d[query_person[start: start + chunk, None] == ref_person[None, :]] = np.inf
        best = d.min(axis=1) if d.shape[1] else np.full(len(q), np.inf)
        out[start: start + chunk] = np.where(np.isfinite(best), best, np.nan)
    return out


def _sample(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    return np.sort(rng.choice(n, size=min(n, k), replace=False))


def nn_distances(slots_a, person_a, slots_b, person_b, rng: np.random.Generator) -> dict:
    """Mean NN slot-Hamming distance (other people only): A->A, A->B, B->B, B->A.

    Query and reference samples of the same class are disjoint windows. Both
    reference sets have the same size (the NN distance shrinks as the
    reference set grows, so unequal sizes would bias within vs between)."""
    na, nb = len(slots_a), len(slots_b)
    qn_a, qn_b = min(NN_QUERIES, na // 2), min(NN_QUERIES, nb // 2)
    ref_size = min(NN_REFERENCE, na - qn_a, nb - qn_b)

    def split(n, qn):
        order = rng.permutation(n)
        return np.sort(order[:qn]), np.sort(order[qn: qn + ref_size])

    qa, ra = split(na, qn_a)
    qb, rb = split(nb, qn_b)
    res = {
        "a_to_a": nn_hamming(slots_a[qa], person_a[qa], slots_a[ra], person_a[ra]),
        "a_to_b": nn_hamming(slots_a[qa], person_a[qa], slots_b[rb], person_b[rb]),
        "b_to_b": nn_hamming(slots_b[qb], person_b[qb], slots_b[rb], person_b[rb]),
        "b_to_a": nn_hamming(slots_b[qb], person_b[qb], slots_a[ra], person_a[ra]),
    }
    out = {k: float(np.nanmean(v)) if np.isfinite(v).any() else None for k, v in res.items()}
    out["reference_size"] = int(ref_size)
    return out


def separability(x: np.ndarray, label: np.ndarray, groups: np.ndarray, rng: np.random.Generator,
                 folds: int = CV_FOLDS, max_per_class: int = MAX_WINDOWS_PER_CLASS_CV,
                 cv: str = "group", cv_seed: int | None = None) -> dict:
    """Pooled out-of-fold balanced accuracy of a balanced 2-class logistic
    regression on the indicators, k-fold by person.

    cv="group" (pre-registered): GroupKFold. cv="stratified_group" (secondary
    sensitivity analysis): StratifiedGroupKFold, shuffled with cv_seed. The
    per-class subsample is drawn from rng in the same way for both.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

    keep = np.concatenate([
        np.flatnonzero(label == c)[_sample(int((label == c).sum()), max_per_class, rng)] for c in (0, 1)
    ])
    x, label, groups = np.asarray(x[keep], dtype=np.float32), label[keep], groups[keep]
    n_groups = np.unique(groups).size
    k = min(folds, n_groups)
    if k < 2:
        return {"balanced_accuracy": None, "fold_balanced_accuracy": [], "n_windows": int(len(label))}
    pred = np.empty_like(label)
    fold_scores = []
    if cv == "group":
        splitter = GroupKFold(n_splits=k)
    elif cv == "stratified_group":
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=cv_seed)
    else:
        raise ValueError(cv)
    for train, test in splitter.split(x, label, groups):
        if np.unique(label[train]).size < 2:
            pred[test] = label[train][0]
        else:
            model = LogisticRegression(C=LOGREG_C, class_weight="balanced", max_iter=2000)
            model.fit(x[train], label[train])
            pred[test] = model.predict(x[test])
        if np.unique(label[test]).size == 2:
            fold_scores.append(float(balanced_accuracy_score(label[test], pred[test])))
    return {
        "balanced_accuracy": float(balanced_accuracy_score(label, pred)),
        "fold_balanced_accuracy": fold_scores,
        "n_windows": int(len(label)),
        "n_folds": k,
        "cv": cv,
        "cv_seed": cv_seed,
    }


def intensity_pairs(y: np.ndarray, y_int: np.ndarray, person: np.ndarray) -> list[dict]:
    """Within each intensity class, every pair of everyday classes present in it."""
    pairs = []
    for i, iname in enumerate(W.INTENSITY_CLASSES):
        cell = y_int == i
        present = [c for c in range(len(W.ACTIVITY_CLASSES)) if np.any(cell & (y == c))]
        for ai, a in enumerate(present):
            for b in present[ai + 1:]:
                ma, mb = cell & (y == a), cell & (y == b)
                info = {
                    "intensity": iname,
                    "a": W.ACTIVITY_CLASSES[a], "b": W.ACTIVITY_CLASSES[b],
                    "n_a": int(ma.sum()), "n_b": int(mb.sum()),
                    "people_a": int(np.unique(person[ma]).size), "people_b": int(np.unique(person[mb]).size),
                }
                info["enough_data"] = bool(
                    min(info["n_a"], info["n_b"]) >= MIN_PAIR_WINDOWS
                    and min(info["people_a"], info["people_b"]) >= MIN_PAIR_PEOPLE
                )
                pairs.append(info)
    return pairs


def compare_pair(info: dict, ids, ind, slot_values, y, y_int, person, rng, secondary_cv: bool = True) -> dict:
    i = W.INTENSITY_CLASSES.index(info["intensity"])
    a, b = W.ACTIVITY_CLASSES.index(info["a"]), W.ACTIVITY_CLASSES.index(info["b"])
    ma, mb = (y_int == i) & (y == a), (y_int == i) & (y == b)
    out = dict(info)
    out["exact_a_in_b"], out["exact_b_in_a"] = exact_overlap(ids[ma], ids[mb])
    out["slot_overlap"], per_slot = slot_overlap(slot_values[ma], slot_values[mb])
    out["least_overlapping_slots"] = [
        {"slot": int(k), "overlap": float(per_slot[k])} for k in np.argsort(per_slot)[:3]
    ]
    out["nn"] = nn_distances(slot_values[ma], person[ma], slot_values[mb], person[mb], rng)
    if info["enough_data"]:
        both = ma | mb
        x_ab, label_ab, groups_ab = ind[both], (y[both] == b).astype(np.int64), person[both]
        rng_secondary = copy.deepcopy(rng)       # same subsample; primary random stream unchanged
        sep = separability(x_ab, label_ab, groups_ab, rng)
        out["separability"] = sep
        bacc = sep["balanced_accuracy"]
        out["prediction_cannot_separate"] = None if bacc is None else bool(bacc < CANNOT_SEPARATE_BACC)
        if secondary_cv:
            runs = [
                separability(x_ab, label_ab, groups_ab, copy.deepcopy(rng_secondary),
                             cv="stratified_group", cv_seed=seed)
                for seed in SECONDARY_CV_SEEDS
            ]
            baccs = [r["balanced_accuracy"] for r in runs if r["balanced_accuracy"] is not None]
            out["secondary_stratified_group_kfold"] = {
                "label": "SECONDARY sensitivity analysis (not pre-registered): StratifiedGroupKFold by person",
                "seeds": list(SECONDARY_CV_SEEDS),
                "balanced_accuracy": baccs,
                "mean": float(np.mean(baccs)) if baccs else None,
                "min": float(np.min(baccs)) if baccs else None,
                "max": float(np.max(baccs)) if baccs else None,
                "n_below_threshold": int(sum(v < CANNOT_SEPARATE_BACC for v in baccs)),
                "fold_balanced_accuracy": [r["fold_balanced_accuracy"] for r in runs],
            }
        else:
            out["secondary_stratified_group_kfold"] = None
    else:
        out["separability"] = None
        out["prediction_cannot_separate"] = None
        out["secondary_stratified_group_kfold"] = None
    return out


# --------------------------------------------------------------------------- #
# Text-encoder proximity
# --------------------------------------------------------------------------- #

def label_prompts() -> list[tuple[str, str, str]]:
    """(class, kind, prompt): the class name and the 'The person is ...' template."""
    prompts = []
    for name in W.ACTIVITY_CLASSES:
        prompts.append((name, "name", name.replace("-", " ")))
        prompts.append((name, "template", f"The person is {CLASS_PHRASES[name]}."))
    return prompts


def embed_texts(texts: list[str], model_name: str = TEXT_MODEL) -> np.ndarray:
    """L2-normalised CLIP text embeddings (frozen text tower + projection, CPU).

    CLIPTextModelWithProjection gives the same embeddings as
    CLIPModel.get_text_features without loading the vision tower."""
    import torch
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(model_name)
    model = CLIPTextModelWithProjection.from_pretrained(model_name).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    with torch.no_grad():
        tokens = tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
        if tokens["input_ids"].shape[1] > tokenizer.model_max_length:
            raise ValueError("A text exceeds the CLIP context length")
        emb = model(**tokens).text_embeds
        emb = torch.nn.functional.normalize(emb, dim=-1)
    return emb.cpu().numpy().astype(np.float64)


def proximity_flags(similarity: np.ndarray, z_threshold: float = TEXT_FLAG_Z) -> tuple[np.ndarray, np.ndarray]:
    """z-scores of statement-prompt similarities per prompt (column) and the flag matrix.

    Args:
        similarity: (n_statements, n_prompts) cosine similarities.
    """
    mean = similarity.mean(axis=0, keepdims=True)
    std = similarity.std(axis=0, keepdims=True)
    z = (similarity - mean) / np.where(std > 0, std, 1.0)
    return z, z >= z_threshold


def text_proximity(model_name: str = TEXT_MODEL, embed=embed_texts) -> dict:
    prompts = label_prompts()
    statements = list(ALL_STATEMENTS)
    emb = embed(statements + [p[2] for p in prompts], model_name)
    s_emb, p_emb = emb[: len(statements)], emb[len(statements):]
    sim = s_emb @ p_emb.T
    z, flags = proximity_flags(sim)
    flagged = []
    for si, pi in zip(*np.nonzero(flags)):
        flagged.append({
            "statement": statements[si], "class": prompts[pi][0], "prompt_kind": prompts[pi][1],
            "prompt": prompts[pi][2], "cosine": float(sim[si, pi]), "z": float(z[si, pi]),
        })
    flagged.sort(key=lambda r: -r["z"])
    max_z = [
        {"prompt": prompts[j][2], "statement": statements[int(z[:, j].argmax())],
         "z": float(z[:, j].max()), "cosine": float(sim[int(z[:, j].argmax()), j])}
        for j in range(len(prompts))
    ]
    top = np.argsort(sim, axis=None)[::-1][: max(1, int(round(0.01 * sim.size)))]
    return {
        "model": model_name,
        "embedding_dim": int(emb.shape[1]),
        "n_statements": len(statements),
        "prompts": [{"class": c, "kind": k, "prompt": p} for c, k, p in prompts],
        "z_threshold": TEXT_FLAG_Z,
        "similarity_summary": {
            "min": float(sim.min()), "median": float(np.median(sim)), "max": float(sim.max()),
        },
        "flagged": flagged,
        "max_z_per_prompt": max_z,
        "top_1_percent_pairs": [
            {"statement": statements[i // sim.shape[1]], "prompt": prompts[i % sim.shape[1]][2],
             "cosine": float(sim.flat[i])} for i in top
        ],
        "max_cosine_per_statement": {
            statements[i]: {"cosine": float(sim[i].max()), "prompt": prompts[int(sim[i].argmax())][2]}
            for i in range(len(statements))
        },
    }


# --------------------------------------------------------------------------- #
# Data loading and the full audit
# --------------------------------------------------------------------------- #

def load_training(dp: DataProcessing, processed_dir: Path = pc.DEFAULT_PROCESSED_DIR) -> dict:
    """Indicators, labels, intensity labels and person index of all training windows."""
    split = dp.load_split()
    train = split["train"]
    forbidden = set(split["validation"]) | set(split["test"])
    parts = {"ind": [], "y": [], "y_int": [], "person": []}
    for k, pid in enumerate(train):
        if pc.is_test_pid(pid) or pid in forbidden:
            raise ValueError(f"Refusing to audit non-training participant {pid}")
        feats = np.asarray(fc.load_or_compute_features(pid, processed_dir, write=False))
        ws = pc.load_processed(pid, processed_dir)
        if len(ws) != len(feats):
            raise ValueError(f"{pid}: {len(feats)} feature rows but {len(ws)} windows")
        parts["ind"].append(dp.features_to_indicators_batch(feats))
        parts["y"].append(np.asarray(ws.y, dtype=np.int64))
        parts["y_int"].append(np.asarray(ws.y_walmsley, dtype=np.int64))
        parts["person"].append(np.full(len(ws), k, dtype=np.int64))
    data = {key: np.concatenate(v) for key, v in parts.items()}
    data["pids"] = list(train)
    return data


def run_audit(data: dict, with_text: bool = True, secondary_text: bool = False,
              secondary_cv: bool = True) -> dict:
    rng = np.random.default_rng(SEED)
    ind, y, y_int, person = data["ind"], data["y"], data["y_int"], data["person"]
    labelled = y >= 0
    ids_all, _ = caption_ids(ind)
    metrics: dict = {
        "people": {"n_training_people": len(data["pids"]), "validation_or_test_people_read": False},
        "preregistered": {
            "cannot_separate_balanced_accuracy_below": CANNOT_SEPARATE_BACC,
            "min_pair_windows": MIN_PAIR_WINDOWS, "min_pair_people": MIN_PAIR_PEOPLE,
            "text_model": TEXT_MODEL, "text_flag_z": TEXT_FLAG_Z,
        },
        "text_model": TEXT_MODEL if with_text else None,
        "secondary": {
            "label": "not pre-registered; added 2026-12-02 after the first audit run",
            "stratified_group_kfold_seeds": list(SECONDARY_CV_SEEDS) if secondary_cv else None,
            "text_model": SECONDARY_TEXT_MODEL if (with_text and secondary_text) else None,
        },
        "settings": {
            "seed": SEED, "cv_folds": CV_FOLDS, "logreg_C": LOGREG_C,
            "max_windows_per_class_cv": MAX_WINDOWS_PER_CLASS_CV,
            "nn_queries": NN_QUERIES, "nn_reference": NN_REFERENCE,
        },
    }
    metrics["diversity"] = {
        "labelled": diversity(ind[labelled]),
        "unlabelled": diversity(ind[~labelled]),
        "all": diversity(ind),
    }
    freq_lab, freq_all = statement_frequencies(ind[labelled]), statement_frequencies(ind)
    metrics["statements"] = {
        "n_statements": len(ALL_STATEMENTS),
        "reachable_labelled": int((freq_lab > 0).sum()),
        "reachable_all": int((freq_all > 0).sum()),
        "never_occurring_labelled": [s for s, f in zip(ALL_STATEMENTS, freq_lab) if f == 0],
        "never_occurring_all": [s for s, f in zip(ALL_STATEMENTS, freq_all) if f == 0],
        "frequency_labelled": {s: float(f) for s, f in zip(ALL_STATEMENTS, freq_lab)},
        "frequency_all": {s: float(f) for s, f in zip(ALL_STATEMENTS, freq_all)},
    }
    metrics["per_class"] = per_class(ids_all[labelled], ind[labelled], y[labelled], person[labelled])

    slot_values = slots(ind)
    pairs = intensity_pairs(y, y_int, person)
    metrics["intensity_cells"] = {
        iname: {
            W.ACTIVITY_CLASSES[c]: int(((y_int == i) & (y == c)).sum()) for c in range(len(W.ACTIVITY_CLASSES))
            if ((y_int == i) & (y == c)).any()
        }
        for i, iname in enumerate(W.INTENSITY_CLASSES)
    }
    metrics["labelled_windows_without_intensity"] = int((labelled & (y_int < 0)).sum())
    metrics["pairs"] = [
        compare_pair(p, ids_all, ind, slot_values, y, y_int, person, rng, secondary_cv=secondary_cv) for p in pairs
    ]
    metrics["predictions_cannot_separate"] = [
        f"{p['a']} vs {p['b']} ({p['intensity']})" for p in metrics["pairs"] if p["prediction_cannot_separate"]
    ]
    if with_text:
        try:
            metrics["text_proximity"] = text_proximity(TEXT_MODEL)
        except Exception as error:                    # noqa: BLE001 - reported, not fatal
            metrics["text_proximity"] = {"model": TEXT_MODEL, "error": f"{type(error).__name__}: {error}"}
        if secondary_text:
            try:
                metrics["text_proximity_secondary"] = text_proximity(SECONDARY_TEXT_MODEL)
            except Exception as error:                # noqa: BLE001 - reported, not fatal
                metrics["text_proximity_secondary"] = {
                    "model": SECONDARY_TEXT_MODEL, "error": f"{type(error).__name__}: {error}"}
    return metrics


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def _pct(v) -> str:
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.1f}%"


def _f(v, digits: int = 3) -> str:
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{digits}f}"


def slot_name(k: int) -> str:
    from data_processing import NUMERIC_TEMPLATES
    if k < N_NUMERIC_FEATURES:
        return NUMERIC_TEMPLATES[k].format(level="...")
    return EVENT_STATEMENTS[k - N_NUMERIC_FEATURES]


def audit_history(m: dict) -> list[str]:
    """Report lines on how this audit differs from the first run (FIRST_RUN)."""
    tp = m.get("text_proximity") or {}
    flags = tp.get("flagged") or []
    flagged_statements = sorted({r["statement"] for r in flags})
    lines = [
        f"- **Text model.** The first audit run ({FIRST_RUN['date']}, results commit "
        f"`{FIRST_RUN['results_commit']}`) used `{FIRST_RUN['text_model']}` as the text model and flagged "
        f"{FIRST_RUN['n_flags']} statement-prompt pairs. The researcher adopted `{TEXT_MODEL}` afterwards "
        "(2026-12-02), after that first run; it is the main model below"
        + (f" and flags {len(flags)} pairs, all for "
           + ", ".join(f"\"{st}\"" for st in flagged_statements) if flags else "")
        + ". The ViT-B/32 result is kept as the secondary cross-check.",
        f"- **Recomputed primary numbers.** The pre-registered separability numbers were recomputed after the "
        f"captions changed ({FIRST_RUN['n_statements']} -> {len(ALL_STATEMENTS)} statements: explicit "
        "\"undefined\" statements and NaN-aware percentiles). The pre-registered predictions did not change, "
        "but the balanced accuracies moved:",
        "",
        "| intensity | A | B | first run | this run | change | prediction (first / this) |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in m["pairs"]:
        before = FIRST_RUN["balanced_accuracy"].get((p["intensity"], p["a"], p["b"]))
        sep = p["separability"]
        now = sep["balanced_accuracy"] if sep else None
        if before is None or now is None:
            continue
        pred = lambda v: "cannot separate" if v < CANNOT_SEPARATE_BACC else "separable"   # noqa: E731
        lines.append(
            f"| {p['intensity']} | {p['a']} | {p['b']} | {before:.3f} | {now:.3f} | {now - before:+.3f} | "
            f"{pred(before)} / {pred(now)} |"
        )
    return lines


def build_report(m: dict) -> str:
    d = m["diversity"]
    lines = [
        "# Caption audit (training people)",
        "",
        f"{m['people']['n_training_people']} training people; validation and test people not read. "
        f"Captions = the {len(ALL_STATEMENTS)} statement indicators from the cached caption features and the fitted "
        "training percentiles. Generated by `src/scripts/caption_audit.py`; aggregate numbers only.",
        "",
        "## Pre-registered rule",
        "",
        f"Within each intensity class (Walmsley2020 label of the window), a pair of everyday classes "
        f"with at least {MIN_PAIR_WINDOWS} windows from at least {MIN_PAIR_PEOPLE} people each is "
        f"predicted as **\"captions cannot separate these\"** iff the pooled out-of-fold balanced "
        f"accuracy of a 2-class logistic regression on the indicators (grouped {CV_FOLDS}-fold CV by "
        f"person) is below **{CANNOT_SEPARATE_BACC}**. The rule was fixed in the code before the audit "
        "was run on real data.",
        "",
        "## Audit history (disclosure)",
        "",
        *audit_history(m),
        "",
        "## 1. Diversity",
        "",
        "| windows | n | distinct captions | windows with a unique caption | largest caption count "
        "| entropy (bits) | max (log2 n) | normalised entropy | statements per caption |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key in ("labelled", "unlabelled", "all"):
        v = d[key]
        lines.append(
            f"| {key} | {v['n_windows']} | {v['n_distinct_captions']} ({_pct(v['share_distinct'])}) | "
            f"{_pct(v['share_windows_with_unique_caption'])} | {v['largest_caption_count']} | "
            f"{_f(v['entropy_bits'], 2)} | {_f(v['max_entropy_bits'], 2)} | {_f(v['normalised_entropy'])} | "
            f"{_f(v['mean_statements_per_caption'], 2)} |"
        )
    st = m["statements"]
    lines += [
        "",
        f"Reachable statements: {st['reachable_labelled']} of {st['n_statements']} on labelled windows, "
        f"{st['reachable_all']} on all windows.",
        "",
        "Never occurring (all windows): " + ("; ".join(f"`{s}`" for s in st["never_occurring_all"]) or "none"),
        "",
        "Statement frequencies (share of ALL labelled windows, including those where the feature is "
        "undefined; levels very low / low / medium / high / very high). For the roll features and the "
        "dominant frequency and its power share, the five level shares add up to 100% minus the "
        "'undefined' column; divide by (1 - undefined) for the shares among the windows where the feature "
        "is defined:",
        "",
        "| feature | very low | low | medium | high | very high | undefined |",
        "|---|---|---|---|---|---|---|",
    ]
    freq = list(st["frequency_labelled"].values())
    group_of = {c: g for g, name in enumerate(UNDEFINED_GROUP_NAMES) for c in UNDEFINED_FEATURE_GROUPS[name]}
    for k in range(N_NUMERIC_FEATURES):
        row = freq[k * 5: k * 5 + 5]
        undefined = _pct(freq[UNDEFINED_OFFSET + group_of[k]]) if k in group_of else "-"
        lines.append(f"| {slot_name(k)} | " + " | ".join(_pct(v) for v in row) + f" | {undefined} |")
    lines += ["", "| event | share of labelled windows |", "|---|---|"]
    for j, s in enumerate(EVENT_STATEMENTS):
        lines.append(f"| {s} | {_pct(freq[N_NUMERIC_FEATURES * 5 + j])} |")
    lines += ["", "| undefined statement (replaces the level statements of its features) "
              "| share of labelled windows | share of all windows |", "|---|---|---|"]
    freq_all = list(st["frequency_all"].values())
    for g, name in enumerate(UNDEFINED_GROUP_NAMES):
        lines.append(f"| {UNDEFINED_STATEMENTS[name]} | {_pct(freq[UNDEFINED_OFFSET + g])} | "
                     f"{_pct(freq_all[UNDEFINED_OFFSET + g])} |")

    lines += [
        "",
        "## 2. Per class",
        "",
        "Exact caption = all statements identical (29-37 per caption). 'In another class': the window's exact caption "
        "also occurs in a window of another class. 'Shared in class': it occurs at least twice in the "
        "class; 'across people': in at least two people of the class.",
        "",
        "| class | windows | people | distinct captions | caption in another class | shared in class "
        "| shared across people | still period | large angle shift | rhythmic movement "
        "| roll undefined | no dominant rhythm |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, v in m["per_class"].items():
        if not v.get("n_windows"):
            lines.append(f"| {name} | 0 | | | | | | | | | | |")
            continue
        ev = list(v["event_prevalence"].values())
        und = list(v.get("undefined_prevalence", {}).values()) or [None, None]
        lines.append(
            f"| {name} | {v['n_windows']} | {v['n_people']} | {v['n_distinct_captions']} | "
            f"{_pct(v['share_windows_caption_in_other_class'])} | {_pct(v['share_windows_caption_shared_in_class'])} | "
            f"{_pct(v['share_windows_caption_shared_across_people_in_class'])} | "
            f"{_pct(ev[0])} | {_pct(ev[1])} | {_pct(ev[2])} | {_pct(und[0])} | {_pct(und[1])} |"
        )

    lines += [
        "",
        "## 3. Everyday classes within one intensity class",
        "",
        "Labelled windows per intensity class and everyday class "
        f"({m['labelled_windows_without_intensity']} labelled windows have no intensity label):",
        "",
        "| intensity | classes (windows) |",
        "|---|---|",
    ]
    for iname, cells in m["intensity_cells"].items():
        lines.append(f"| {iname} | " + ", ".join(f"{c} ({n})" for c, n in cells.items()) + " |")
    lines += [
        "",
        "(a) exact overlap: share of A's windows whose exact caption occurs among B's windows (and B in A). "
        "(b) slot overlap: mean over the 37 slots of sum_l min(p_A, p_B) over the 5 levels and "
        "'undefined' (1 = same marginal level distributions); NN: mean number of differing slots to the nearest window of another person "
        f"(up to {NN_QUERIES} queries per class; equal-size reference sets of up to {NN_REFERENCE} "
        "windows per class, see the ref. column; within < between means the classes' captions are "
        "distinguishable locally). (c) balanced accuracy of "
        "captions-only logistic regression, grouped CV by person.",
        "",
        "| intensity | A | B | n A / B (people) | A in B | B in A | slot overlap | NN A->A / A->B | NN B->B / B->A "
        "| NN ref. | balanced acc. | prediction |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for p in m["pairs"]:
        nn = p["nn"]
        sep = p["separability"]
        bacc = sep["balanced_accuracy"] if sep else None
        pred = ("**cannot separate**" if p["prediction_cannot_separate"]
                else ("separable" if p["prediction_cannot_separate"] is False else "no prediction (too little data)"))
        lines.append(
            f"| {p['intensity']} | {p['a']} | {p['b']} | {p['n_a']} ({p['people_a']}) / {p['n_b']} ({p['people_b']}) | "
            f"{_pct(p['exact_a_in_b'])} | {_pct(p['exact_b_in_a'])} | {_f(p['slot_overlap'])} | "
            f"{_f(nn['a_to_a'], 2)} / {_f(nn['a_to_b'], 2)} | {_f(nn['b_to_b'], 2)} / {_f(nn['b_to_a'], 2)} | "
            f"{nn['reference_size']} | {_f(bacc)} | {pred} |"
        )
    lines += ["", "**Pre-registered predictions, captions cannot separate:** "
              + (", ".join(m["predictions_cannot_separate"]) or "none"), ""]
    below = [p for p in m["pairs"] if p["separability"] and p["separability"]["balanced_accuracy"] is not None
             and p["separability"]["balanced_accuracy"] < 0.5]
    if below:
        lines += [
            "Balanced accuracy below chance (0.5) in: "
            + ", ".join(f"{p['a']} vs {p['b']} ({p['intensity']}; {min(p['people_a'], p['people_b'])} people "
                        f"in the smaller class)" for p in below)
            + ". With grouped CV each fold holds out whole people, so with few people in one class the "
            "model learns person-specific captions that do not transfer; these predictions follow the "
            "pre-registered rule but reflect too few people as much as caption overlap.",
            "",
        ]

    secondary_pairs = [p for p in m["pairs"] if p.get("secondary_stratified_group_kfold")]
    if secondary_pairs:
        seeds = secondary_pairs[0]["secondary_stratified_group_kfold"]["seeds"]
        lines += [
            "### Secondary sensitivity analysis: StratifiedGroupKFold (not pre-registered)",
            "",
            "**Secondary, added after the first audit run; it does not change the pre-registered predictions "
            "above.** Same windows, same logistic regression, but class-stratified folds that still hold out "
            f"whole people (`StratifiedGroupKFold`, {CV_FOLDS} folds, shuffled with seeds "
            f"{', '.join(map(str, seeds))}). It checks whether the GroupKFold result of pairs with few people "
            "in one class depends on how people fall into folds.",
            "",
            "| intensity | A | B | people A / B | primary: GroupKFold bal. acc. | primary prediction "
            "| secondary: StratifiedGroupKFold bal. acc. mean [min, max] | secondary seeds below "
            f"{CANNOT_SEPARATE_BACC} |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for p in secondary_pairs:
            sec = p["secondary_stratified_group_kfold"]
            pred = "**cannot separate**" if p["prediction_cannot_separate"] else "separable"
            lines.append(
                f"| {p['intensity']} | {p['a']} | {p['b']} | {p['people_a']} / {p['people_b']} | "
                f"{_f(p['separability']['balanced_accuracy'])} | {pred} | "
                f"{_f(sec['mean'])} [{_f(sec['min'])}, {_f(sec['max'])}] | "
                f"{sec['n_below_threshold']} of {len(sec['balanced_accuracy'])} |"
            )
        lines.append("")

    lines += ["## 4. Text-encoder proximity", ""]
    tp = m.get("text_proximity")
    if tp is None:
        lines.append("Skipped (--skip-text).")
    elif "error" in tp:
        lines.append(f"Not run ({tp.get('model')}): {tp['error']}")
    else:
        ss = tp["similarity_summary"]
        lines += [
            f"Model: `{tp['model']}` (frozen text tower and projection, {tp.get('embedding_dim', '?')}-d; "
            "confirmed by the researcher as the project's CLIP text encoder). All "
            f"{tp['n_statements']} statements against {len(tp['prompts'])} label prompts (class name and "
            "'The person is ...' per class). Cosine similarity: min "
            f"{ss['min']:.3f}, median {ss['median']:.3f}, max {ss['max']:.3f}.",
            "",
            f"Flag rule: z >= {tp['z_threshold']} where z standardises a statement's similarity to one "
            f"prompt over all {tp['n_statements']} statements (the statement is unusually close to that label prompt).",
            "",
            "| statement | prompt | cosine | z |",
            "|---|---|---|---|",
        ]
        for r in tp["flagged"]:
            lines.append(f"| {r['statement']} | {r['prompt']} | {r['cosine']:.3f} | {r['z']:.2f} |")
        if not tp["flagged"]:
            lines.append("| (none) | | | |")
        lines += ["", "Closest statement to each prompt (highest z):", "",
                  "| prompt | statement | cosine | z |", "|---|---|---|---|"]
        for r in tp["max_z_per_prompt"]:
            lines.append(f"| {r['prompt']} | {r['statement']} | {r['cosine']:.3f} | {r['z']:.2f} |")
        lines += ["", "Top 1% of statement-prompt pairs by cosine similarity:", "",
                  "| statement | prompt | cosine |", "|---|---|---|"]
        for r in tp["top_1_percent_pairs"]:
            lines.append(f"| {r['statement']} | {r['prompt']} | {r['cosine']:.3f} |")
    ts = m.get("text_proximity_secondary")
    if ts is not None:
        lines += ["", f"### Secondary text model: `{ts.get('model')}` (cross-check only)", ""]
        if "error" in ts:
            lines.append(f"Not run: {ts['error']}")
        else:
            main_flags = {(r["statement"], r["prompt"]) for r in (tp or {}).get("flagged", [])}
            sec_flags = {(r["statement"], r["prompt"]) for r in ts["flagged"]}
            ss2 = ts["similarity_summary"]
            lines += [
                f"Same prompts and flag rule. Cosine similarity: min {ss2['min']:.3f}, median "
                f"{ss2['median']:.3f}, max {ss2['max']:.3f}. Flagged pairs: {len(sec_flags)} "
                f"({len(sec_flags & main_flags)} also flagged by the main model).",
                "",
                "| statement | prompt | cosine | z |",
                "|---|---|---|---|",
            ]
            for r in ts["flagged"]:
                lines.append(f"| {r['statement']} | {r['prompt']} | {r['cosine']:.3f} | {r['z']:.2f} |")
            if not ts["flagged"]:
                lines.append("| (none) | | | |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--skip-text", action="store_true", help="skip the CLIP text-encoder part")
    parser.add_argument("--secondary-text-model", action="store_true",
                        help=f"also run the text part with {SECONDARY_TEXT_MODEL} (secondary check)")
    args = parser.parse_args(argv)

    start = time.time()
    dp = DataProcessing(data_dir="data/capture24", split_dir="data/splits", processed_dir=pc.DEFAULT_PROCESSED_DIR)
    dp.load_percentiles(PERCENTILES_PATH)            # provenance + staleness checked
    data = load_training(dp)
    print(f"Loaded {len(data['y'])} windows of {len(data['pids'])} training people in {time.time() - start:.0f}s")
    metrics = run_audit(data, with_text=not args.skip_text, secondary_text=args.secondary_text_model)
    metrics["percentiles_meta"] = {
        k: dp.percentiles_meta.get(k) for k in (
            "sha256", "feature_params_hash", "window_params_hash", "caption_rules_hash", "n_windows",
            "n_windows_undefined", "nan_aware",
        )
    }
    metrics["git_commit"] = pc.git_commit()
    metrics["git_state"] = pc.git_state()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "report.md").write_text(build_report(metrics), encoding="utf-8")
    print(f"Wrote {out / 'report.md'} and {out / 'metrics.json'} in {time.time() - start:.0f}s")
    print("Predicted 'captions cannot separate':", metrics["predictions_cannot_separate"] or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
