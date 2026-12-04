"""Caption audit: diversity, per-class sharing, pair overlap, separability, text flags."""

import numpy as np
import pytest

import scripts.caption_audit as ca
from data_processing import ALL_STATEMENTS, N_NUMERIC_FEATURES, UNDEFINED_OFFSET

N_STAT = len(ALL_STATEMENTS)


def indicators_from_slots(slot_values: np.ndarray) -> np.ndarray:
    """(N, 37) slots -> (N, 175) indicators. Slot value 5 (undefined) is allowed
    for whole undefined groups (roll 20-23 and 29; rhythm 32, 33)."""
    n = len(slot_values)
    ind = np.zeros((n, N_STAT), np.uint8)
    numeric = slot_values[:, :N_NUMERIC_FEATURES]
    rows, feats = np.nonzero(numeric < 5)
    ind[rows, feats * 5 + numeric[rows, feats]] = 1
    ind[:, N_NUMERIC_FEATURES * 5:UNDEFINED_OFFSET] = slot_values[:, N_NUMERIC_FEATURES:]
    ind[:, UNDEFINED_OFFSET] = numeric[:, 20] == 5
    ind[:, UNDEFINED_OFFSET + 1] = numeric[:, 32] == 5
    return ind


def random_slots(n: int, rng, shift: int = 0) -> np.ndarray:
    levels = np.clip(rng.integers(0, 5, size=(n, N_NUMERIC_FEATURES)) + shift, 0, 4)
    events = rng.integers(0, 2, size=(n, 3))
    return np.concatenate([levels, events], axis=1).astype(np.int8)


def test_caption_ids_and_diversity():
    rng = np.random.default_rng(0)
    base = random_slots(4, rng)
    # captions: A x4, B x2, C x1, D x1
    ind = indicators_from_slots(base[[0, 0, 0, 0, 1, 1, 2, 3]])
    ids, n = ca.caption_ids(ind)
    assert n == 4 and len(set(ids[:4])) == 1 and ids[4] == ids[5] and ids[0] != ids[4]
    d = ca.diversity(ind)
    assert d["n_distinct_captions"] == 4
    assert d["share_windows_with_unique_caption"] == pytest.approx(2 / 8)
    p = np.array([4, 2, 1, 1]) / 8
    assert d["entropy_bits"] == pytest.approx(-(p * np.log2(p)).sum())
    assert d["normalised_entropy"] == pytest.approx(d["entropy_bits"] / 3.0)
    assert d["largest_caption_count"] == 4
    assert d["mean_statements_per_caption"] == pytest.approx(ind.sum(1).mean())


def with_undefined(s: np.ndarray, rng) -> np.ndarray:
    s = s.copy()
    roll = rng.random(len(s)) < 0.2
    s[np.ix_(roll, [20, 21, 22, 23, 29])] = 5
    rhythm = rng.random(len(s)) < 0.3
    s[np.ix_(rhythm, [32, 33])] = 5
    return s


def test_slots_roundtrip():
    rng = np.random.default_rng(1)
    s = with_undefined(random_slots(50, rng), rng)
    assert (s == 5).any()
    np.testing.assert_array_equal(ca.slots(indicators_from_slots(s)), s)


def test_slot_overlap_counts_undefined_as_a_level():
    a = np.zeros((10, 37), np.int8)
    b = a.copy()
    b[:, [32, 33]] = ca.UNDEFINED_SLOT                  # all undefined vs all 'very low'
    overall, per_slot = ca.slot_overlap(a, b)
    assert per_slot[32] == per_slot[33] == 0.0 and overall == pytest.approx(35 / 37)


def test_per_class_reports_undefined_prevalence():
    rng = np.random.default_rng(10)
    s = random_slots(4, rng)
    s[np.ix_([0, 1], [32, 33])] = 5
    ind = indicators_from_slots(s)
    ids, _ = ca.caption_ids(ind)
    res = ca.per_class(ids, ind, np.array([0, 0, 0, 0]), np.array([0, 1, 2, 3]))
    assert res["sleep"]["undefined_prevalence"]["There is no dominant rhythm."] == pytest.approx(0.5)
    assert set(res["sleep"]["event_prevalence"]) == {
        "There is a still period.", "There is a large shift in wrist angle.", "There is sustained rhythmic movement."}


def test_per_class_sharing():
    rng = np.random.default_rng(2)
    base = random_slots(3, rng)
    # class 0: caption 0 (person 0), caption 0 (person 1), caption 1 (person 0)
    # class 1: caption 1 (person 2), caption 2 (person 2), caption 2 (person 2)
    ind = indicators_from_slots(base[[0, 0, 1, 1, 2, 2]])
    y = np.array([0, 0, 0, 1, 1, 1])
    person = np.array([0, 1, 0, 2, 2, 2])
    ids, _ = ca.caption_ids(ind)
    res = ca.per_class(ids, ind, y, person)
    c0, c1 = res["sleep"], res["sitting"]
    assert c0["n_windows"] == 3 and c0["n_people"] == 2 and c0["n_distinct_captions"] == 2
    assert c0["share_windows_caption_in_other_class"] == pytest.approx(1 / 3)
    assert c0["share_windows_caption_shared_in_class"] == pytest.approx(2 / 3)
    assert c0["share_windows_caption_shared_across_people_in_class"] == pytest.approx(2 / 3)
    assert c1["share_windows_caption_shared_in_class"] == pytest.approx(2 / 3)
    assert c1["share_windows_caption_shared_across_people_in_class"] == 0.0
    assert res["standing"] == {"n_windows": 0}


def test_exact_and_slot_overlap():
    a = np.array([1, 1, 2, 3])
    b = np.array([1, 4])
    assert ca.exact_overlap(a, b) == (pytest.approx(0.5), pytest.approx(0.5))
    rng = np.random.default_rng(3)
    s = random_slots(2000, rng)
    same, _ = ca.slot_overlap(s[:1000], s[1000:])
    assert same > 0.9
    shifted = s.copy()
    shifted[:, :N_NUMERIC_FEATURES] = 4
    diff, per_slot = ca.slot_overlap(s, shifted)
    assert diff < same and per_slot.shape == (37,)


def test_nn_hamming_excludes_same_person():
    q = np.zeros((1, 37), np.int8)
    ref = np.stack([np.zeros(37, np.int8), np.ones(37, np.int8)])
    ref[1, :3] = 0                                     # 34 differing slots
    assert ca.nn_hamming(q, np.array([0]), ref, np.array([0, 1]))[0] == 34
    assert ca.nn_hamming(q, np.array([0]), ref, np.array([1, 1]))[0] == 0
    assert np.isnan(ca.nn_hamming(q, np.array([0]), ref, np.array([0, 0]))[0])


def test_separability_separable_and_not():
    rng = np.random.default_rng(4)
    n = 600
    person = np.repeat(np.arange(12), n // 12)
    label = rng.integers(0, 2, n)
    sa = random_slots(n, rng)
    s_sep = sa.copy()
    s_sep[:, 0] = np.where(label == 1, 4, 0)            # one slot gives the label away
    good = ca.separability(indicators_from_slots(s_sep), label, person, np.random.default_rng(0))
    assert good["balanced_accuracy"] > 0.95 and good["n_folds"] == 5
    bad = ca.separability(indicators_from_slots(sa), label, person, np.random.default_rng(0))
    assert bad["balanced_accuracy"] < 0.6


def test_intensity_pairs_and_data_minimum():
    y = np.array([1] * 300 + [7] * 300 + [7] * 10 + [5] * 50)
    y_int = np.array([1] * 300 + [1] * 300 + [2] * 10 + [2] * 50)
    person = np.arange(len(y)) % 10
    pairs = ca.intensity_pairs(y, y_int, person)
    names = {(p["intensity"], p["a"], p["b"]): p for p in pairs}
    assert names[("sedentary", "sitting", "vehicle")]["enough_data"]
    assert not names[("light", "walking", "vehicle")]["enough_data"]
    assert len(pairs) == 2


def test_proximity_flags():
    sim = np.full((20, 2), 0.5)
    sim[3, 0] = 0.9
    z, flags = ca.proximity_flags(sim, z_threshold=3.0)
    assert flags[3, 0] and flags.sum() == 1
    assert z.shape == sim.shape


def test_label_prompts_cover_classes():
    prompts = ca.label_prompts()
    assert len(prompts) == 20
    assert ("vehicle", "template", "The person is in a vehicle.") in prompts


def test_run_audit_end_to_end_without_text():
    rng = np.random.default_rng(5)
    n = 2400
    person = np.repeat(np.arange(24), n // 24)
    y = rng.choice([1, 7, -1], size=n)                 # sitting, vehicle, unlabelled
    y_int = np.where(y >= 0, 1, -1)                    # sedentary
    s = with_undefined(random_slots(n, rng), rng)
    s[:, 1] = np.where(y == 7, 4, s[:, 1])             # vehicle: slot 1 always 'very high'
    data = {"ind": indicators_from_slots(s), "y": y, "y_int": y_int, "person": person,
            "pids": [f"P{i:03d}" for i in range(1, 25)]}
    m = ca.run_audit(data, with_text=False)
    assert m["diversity"]["labelled"]["n_windows"] == int((y >= 0).sum())
    assert m["diversity"]["unlabelled"]["n_windows"] == int((y < 0).sum())
    assert m["statements"]["reachable_all"] <= N_STAT
    (pair,) = m["pairs"]
    assert (pair["a"], pair["b"], pair["intensity"]) == ("sitting", "vehicle", "sedentary")
    assert pair["separability"]["balanced_accuracy"] > 0.6
    assert pair["prediction_cannot_separate"] is False
    sec = pair["secondary_stratified_group_kfold"]
    assert sec["seeds"] == list(ca.SECONDARY_CV_SEEDS) and len(sec["balanced_accuracy"]) == len(ca.SECONDARY_CV_SEEDS)
    assert sec["min"] <= sec["mean"] <= sec["max"] and sec["mean"] > 0.6
    assert m["text_model"] is None
    report = ca.build_report(m)
    assert "Pre-registered" in report and "sitting" in report and "Skipped" in report
    assert "Wrist roll is undefined." in report and "175 statement indicators" in report
    assert "| roll undefined | no dominant rhythm |" in report
    assert "StratifiedGroupKFold (not pre-registered)" in report
    assert "29-37 per caption" in report and "32-37" not in report
    # the level shares of features that can be undefined are shares of all labelled windows
    assert "| feature | very low | low | medium | high | very high | undefined |" in report
    roll_row = next(line for line in report.splitlines() if line.startswith("| The mean of wrist roll"))
    undefined_share = m["statements"]["frequency_labelled"]["Wrist roll is undefined."]
    assert roll_row.rstrip(" |").endswith(f"{100 * undefined_share:.1f}%")
    # disclosure of the text-model change and of the recomputed primary numbers
    assert "## Audit history (disclosure)" in report
    assert ca.SECONDARY_TEXT_MODEL in report and ca.TEXT_MODEL in report
    assert "| sedentary | sitting | vehicle | 0.759 |" in report


def test_audit_history_lists_flagged_statements():
    m = {"pairs": [], "text_proximity": {"flagged": [
        {"statement": "There is a still period.", "prompt": "sitting"},
        {"statement": "There is a still period.", "prompt": "The person is sleeping."}]}}
    text = "\n".join(ca.audit_history(m))
    assert 'flags 2 pairs, all for "There is a still period."' in text
    assert "173 -> 175 statements" in text


def test_secondary_cv_leaves_primary_unchanged():
    rng = np.random.default_rng(4)
    n = 600
    person = np.repeat(np.arange(12), n // 12)
    y = np.where(person < 3, 4, 2)                     # manual-work (3 people) vs standing
    y_int = np.full(n, 2)                              # light
    ind = indicators_from_slots(random_slots(n, rng))
    info = {"intensity": "light", "a": "standing", "b": "manual-work", "n_a": 450, "n_b": 150,
            "people_a": 9, "people_b": 3, "enough_data": True}
    slot_values = ca.slots(ind)
    ids, _ = ca.caption_ids(ind)
    with_sec = ca.compare_pair(info, ids, ind, slot_values, y, y_int, person, np.random.default_rng(0))
    without = ca.compare_pair(info, ids, ind, slot_values, y, y_int, person, np.random.default_rng(0),
                              secondary_cv=False)
    assert with_sec["separability"] == without["separability"]
    assert without["secondary_stratified_group_kfold"] is None
    assert with_sec["secondary_stratified_group_kfold"]["label"].startswith("SECONDARY")


def test_stratified_group_folds_hold_out_whole_people():
    rng = np.random.default_rng(5)
    person = np.repeat(np.arange(10), 30)
    label = (person < 4).astype(np.int64)
    ind = indicators_from_slots(random_slots(len(person), rng))
    res = ca.separability(ind, label, person, np.random.default_rng(0), cv="stratified_group", cv_seed=1)
    assert res["cv"] == "stratified_group" and res["n_folds"] == 5 and res["balanced_accuracy"] is not None
    with pytest.raises(ValueError):
        ca.separability(ind, label, person, np.random.default_rng(0), cv="kfold")


def test_text_proximity_records_model_with_stub_encoder():
    def fake_embed(texts, model_name):
        rng = np.random.default_rng(len(model_name))
        e = rng.normal(size=(len(texts), 8))
        return e / np.linalg.norm(e, axis=1, keepdims=True)

    tp = ca.text_proximity("some/model", embed=fake_embed)
    assert tp["model"] == "some/model" and tp["embedding_dim"] == 8 and tp["n_statements"] == N_STAT


def test_load_training_refuses_non_training(monkeypatch, dp):
    monkeypatch.setattr(dp, "load_split", lambda: {"seed": 1, "train": ["P101"], "validation": [], "test": []})
    with pytest.raises(ValueError, match="non-training"):
        ca.load_training(dp)


def test_preregistered_constants():
    assert ca.CANNOT_SEPARATE_BACC == 0.60
    assert ca.TEXT_FLAG_Z == 3.0
    assert ca.TEXT_MODEL == "openai/clip-vit-large-patch14"
    assert ca.SECONDARY_TEXT_MODEL == "openai/clip-vit-base-patch32"


def test_nn_distances_use_equal_reference_sizes(monkeypatch):
    monkeypatch.setattr(ca, "NN_QUERIES", 50)
    monkeypatch.setattr(ca, "NN_REFERENCE", 400)
    rng = np.random.default_rng(6)
    a, b = random_slots(150, rng), random_slots(3000, rng)
    res = ca.nn_distances(a, np.arange(150) % 5, b, np.arange(3000) % 7, np.random.default_rng(0))
    assert res["reference_size"] == 100                 # 150 - 50 queries, not 400
    assert set(res) == {"a_to_a", "a_to_b", "b_to_b", "b_to_a", "reference_size"}
