"""Target tables, slot codes, caption vectors and the decoding check."""

import hashlib

import numpy as np
import pytest

import targets as T
from caption_leakage import find_label_word_leaks
from data_processing import ALL_STATEMENTS


def fake_embed(texts, model_name):
    """Deterministic stand-in for CLIP: one random vector per distinct text."""
    out = []
    for text in texts:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")
        out.append(np.random.default_rng(seed).normal(size=T.TEXT_DIM))
    return np.asarray(out)


def test_slot_codes_are_deterministic_distinct_and_clean():
    words = frozenset({"abandons"})
    a = T.slot_codes(seed=3, words=words)
    b = T.slot_codes(seed=3, words=words)
    assert a == b
    assert len(a) == len(set(a)) == T.N_STATEMENTS
    assert all(len(c) == T.SLOT_CODE_LENGTH and c.isalpha() and c.islower() for c in a)
    assert not find_label_word_leaks(a)
    assert T.slot_codes(seed=4, words=words) != a


def test_slot_codes_skip_dictionary_words():
    rng = np.random.default_rng(0)
    first = "".join(rng.choice(np.array(list(T.SLOT_ALPHABET)), size=T.SLOT_CODE_LENGTH))
    codes = T.slot_codes(seed=0, n=3, words=frozenset({first}))
    assert first not in codes


def test_random_table_unit_rows_and_seeded():
    a, b, c = T.random_table(0), T.random_table(0), T.random_table(1)
    assert a.shape == (T.N_STATEMENTS, T.TEXT_DIM)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_statement_table_cache_and_shape(tmp_path):
    calls = []

    def counting_embed(texts, model_name):
        calls.append(len(texts))
        return fake_embed(texts, model_name)

    t1 = T.statement_table("clip", target_dir=tmp_path, embed=counting_embed)
    t2 = T.statement_table("clip", target_dir=tmp_path, embed=counting_embed)
    assert calls == [T.N_STATEMENTS]                      # second call read the cache
    assert np.array_equal(t1, t2) and t1.dtype == np.float32
    assert np.allclose(np.linalg.norm(t1, axis=1), 1.0, atol=1e-5)
    slot = T.statement_table("slot", target_dir=tmp_path, embed=counting_embed)
    assert not np.array_equal(slot, t1)


def test_tampered_cache_is_rebuilt(tmp_path):
    T.statement_table("random", seed=5, target_dir=tmp_path)
    npy = next(tmp_path.glob("random_*.npy"))
    np.save(npy, np.zeros((T.N_STATEMENTS, T.TEXT_DIM), np.float32))
    again = T.statement_table("random", seed=5, target_dir=tmp_path)
    assert np.allclose(np.linalg.norm(again, axis=1), 1.0, atol=1e-5)


def test_table_spec_depends_on_kind_and_seed():
    assert T.spec_hash(T.table_spec("random", 0)) != T.spec_hash(T.table_spec("random", 1))
    assert T.table_spec("clip", 0) == T.table_spec("clip", 7)      # seed only matters for random
    with pytest.raises(ValueError):
        T.table_spec("words", 0)


def test_wrong_embedding_shape_is_refused(tmp_path):
    with pytest.raises(ValueError):
        T.statement_table("clip", target_dir=tmp_path, embed=lambda texts, m: np.ones((len(texts), 10)))


def test_caption_vector_is_mean_of_rows():
    table = T.random_table(0).astype(np.float32)
    ind = np.zeros((2, T.N_STATEMENTS), np.uint8)
    ind[0, 4] = 1
    ind[1, [1, 2, 3]] = 1
    vec = T.caption_vectors(ind, table)
    assert np.allclose(vec[0], table[4])
    assert np.allclose(vec[1], table[[1, 2, 3]].mean(axis=0), atol=1e-6)
    with pytest.raises(ValueError):
        T.caption_vectors(np.zeros((1, T.N_STATEMENTS)), table)


def test_decoder_reads_captions_back_from_random_table():
    rng = np.random.default_rng(0)
    ind = (rng.random((3000, T.N_STATEMENTS)) < 0.2).astype(np.uint8)
    ind[:, 0] = 1                                          # no empty caption
    res = T.decoding_score(T.random_table(0), ind[:2000], ind[2000:])
    assert res["macro_f1"] > 0.99
    assert res["n_statements_scored"] == T.N_STATEMENTS


def test_statement_f1():
    true = np.array([[1, 0, 0], [1, 1, 0]])
    pred = np.array([[1, 1, 0], [0, 1, 0]])
    f1 = T.statement_f1(true, pred)
    assert f1[0] == pytest.approx(2 / 3)
    assert f1[1] == pytest.approx(2 / 3)
    assert np.isnan(f1[2])


def test_no_statement_or_code_exceeds_clip_context():
    try:
        counts = T.clip_token_counts(list(ALL_STATEMENTS) + T.slot_codes())
    except Exception as error:                             # tokenizer not available offline
        pytest.skip(f"CLIP tokenizer unavailable: {error}")
    assert max(counts) <= 77
