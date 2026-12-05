"""Target tables of the caption-based arms: one vector per statement, 175 rows.

Every caption-based arm uses the same code; only the table changes
(model_design.md section 1):

    "clip"   each statement's text through the frozen CLIP ViT-L/14 text tower
    "slot"   a random letter code per statement (e.g. 'qzvkerwm') through the
             same CLIP: same encoder, no word meaning (proposal Q2)
    "random" a fixed random unit vector per statement, no text encoder (Q2)

A caption's vector is the mean of the rows of the statements it contains
(caption_vectors). CLIP never runs during training: tables are computed once
and cached in data/targets/ with a meta file that is checked on loading.

Slot codes are lower-case letters only: the label-word check
(caption_leakage) rejects every digit as a possible clock time, so codes
like 'f1c4q2v3' would fail it. Each code must also pass that check, must not
be a dictionary word, and all codes are distinct.

The slot codes count only if they keep the caption information: a linear
decoder from caption vector to the 175 indicators (ridge regression,
decoding_check) must score within DECODABILITY_MARGIN macro-F1 of the CLIP
table on validation windows (proposal: otherwise the slot-code arm is
reported but gets no vote).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from data_processing import ALL_STATEMENTS, caption_rules_hash

TEXT_MODEL = "openai/clip-vit-large-patch14"
TEXT_DIM = 768
N_STATEMENTS = len(ALL_STATEMENTS)
TABLE_KINDS = ("clip", "slot", "random")
SLOT_CODE_SEED = 0
"""One fixed set of slot codes for all training seeds (it is a property of the arm)."""
SLOT_CODE_LENGTH = 8
SLOT_ALPHABET = "abcdefghijklmnopqrstuvwxyz"
WORD_LIST = Path("/usr/share/dict/words")
DEFAULT_TARGET_DIR = Path("data/targets")
TABLE_CODE_VERSION = 1
"""Bump when the way a table is built changes (invalidates cached tables)."""

RIDGE_RELATIVE_LAMBDA = 1e-4
"""Ridge penalty of the decoder, relative to the mean diagonal of C^T C."""
DECODE_THRESHOLD = 0.5
DECODABILITY_MARGIN = 0.01
"""Slot codes count if their decoder macro-F1 >= CLIP's minus this margin."""


# --------------------------------------------------------------------------- #
# Text encoder
# --------------------------------------------------------------------------- #

def clip_text_embeddings(texts: list[str], model_name: str = TEXT_MODEL) -> np.ndarray:
    """L2-normalised CLIP text embeddings (frozen text tower + projection, CPU),
    float64 (len(texts), dim). Refuses any text longer than CLIP's context.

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


def clip_token_counts(texts: list[str], model_name: str = TEXT_MODEL) -> list[int]:
    """Number of CLIP tokens of each text (including start and end tokens)."""
    from transformers import CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(model_name)
    return [len(ids) for ids in tokenizer(texts)["input_ids"]]


# --------------------------------------------------------------------------- #
# Slot codes
# --------------------------------------------------------------------------- #

def load_word_list(path: Path = WORD_LIST) -> frozenset[str]:
    """Lower-cased dictionary words (empty set if the list is missing)."""
    try:
        return frozenset(w.strip().lower() for w in path.read_text(encoding="utf-8", errors="ignore").split())
    except OSError:
        return frozenset()


def slot_codes(seed: int = SLOT_CODE_SEED, n: int = N_STATEMENTS, length: int = SLOT_CODE_LENGTH,
               words: frozenset[str] | None = None, forbidden=None) -> list[str]:
    """n distinct random lower-case codes; each passes the label-word check and
    is not a dictionary word. Deterministic for a seed."""
    from caption_leakage import build_forbidden_words, find_label_word_leaks

    words = load_word_list() if words is None else words
    forbidden = build_forbidden_words() if forbidden is None else forbidden
    rng = np.random.default_rng(seed)
    letters = np.array(list(SLOT_ALPHABET))
    codes: list[str] = []
    seen: set[str] = set()
    while len(codes) < n:
        code = "".join(rng.choice(letters, size=length))
        if code in seen or code in words:
            continue
        if find_label_word_leaks([code], forbidden=forbidden):
            continue
        seen.add(code)
        codes.append(code)
    return codes


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #

def random_table(seed: int, n: int = N_STATEMENTS, dim: int = TEXT_DIM) -> np.ndarray:
    """(n, dim) Gaussian rows scaled to length 1, fixed by the seed."""
    rows = np.random.default_rng(seed).normal(size=(n, dim))
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def table_texts(kind: str) -> list[str] | None:
    """The texts that go through CLIP for a table kind (None for 'random')."""
    if kind == "clip":
        return list(ALL_STATEMENTS)
    if kind == "slot":
        return slot_codes()
    if kind == "random":
        return None
    raise ValueError(f"unknown table kind {kind!r}; expected one of {TABLE_KINDS}")


def table_spec(kind: str, seed: int = 0, model_name: str = TEXT_MODEL) -> dict:
    """Everything that determines a table; its hash names the cache file."""
    if kind not in TABLE_KINDS:
        raise ValueError(f"unknown table kind {kind!r}")
    texts = table_texts(kind)
    return {
        "kind": kind,
        "seed": seed if kind == "random" else None,
        "slot_code_seed": SLOT_CODE_SEED if kind == "slot" else None,
        "model": model_name if kind != "random" else None,
        "dim": TEXT_DIM,
        "n_statements": N_STATEMENTS,
        "caption_rules_hash": caption_rules_hash(),
        "texts_sha256": hashlib.sha256(json.dumps(texts).encode()).hexdigest() if texts else None,
        "code_version": TABLE_CODE_VERSION,
    }


def spec_hash(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def statement_table(kind: str, seed: int = 0, target_dir: str | Path = DEFAULT_TARGET_DIR,
                    model_name: str = TEXT_MODEL, embed=clip_text_embeddings,
                    use_cache: bool = True) -> np.ndarray:
    """(175, 768) float32 table with unit rows, row k = statement k of ALL_STATEMENTS.

    Args:
        kind: "clip", "slot" or "random".
        seed: seed of the random table (ignored for "clip" and "slot").
        embed: text encoder (texts, model_name) -> (n, dim); replaceable in tests.
    """
    spec = table_spec(kind, seed, model_name)
    name = f"{kind}_{spec_hash(spec)}"
    path = Path(target_dir) / f"{name}.npy"
    meta_path = Path(target_dir) / f"{name}.meta.json"
    if use_cache and path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        data = path.read_bytes()
        if meta.get("spec") == spec and meta.get("sha256") == hashlib.sha256(data).hexdigest():
            return np.load(path)
    texts = table_texts(kind)
    rows = random_table(seed) if texts is None else embed(texts, model_name)
    rows = np.asarray(rows, dtype=np.float64)
    if rows.shape != (N_STATEMENTS, TEXT_DIM):
        raise ValueError(f"table has shape {rows.shape}, expected {(N_STATEMENTS, TEXT_DIM)}")
    table = (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)
    if use_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, table)
        meta = {"spec": spec, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "texts": texts}
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return table


# --------------------------------------------------------------------------- #
# Caption vectors and the decoding check
# --------------------------------------------------------------------------- #

def caption_vectors(indicators: np.ndarray, table: np.ndarray) -> np.ndarray:
    """(N, dim) mean of the table rows of each caption's statements.

    Raises:
        ValueError: if a caption has no statement.
    """
    ind = np.asarray(indicators, dtype=np.float32)
    counts = ind.sum(axis=1, keepdims=True)
    if np.any(counts == 0):
        raise ValueError("a caption without statements has no vector")
    return (ind @ np.asarray(table, dtype=np.float32)) / counts


def fit_ridge_decoder(vectors: np.ndarray, indicators: np.ndarray,
                      relative_lambda: float = RIDGE_RELATIVE_LAMBDA) -> np.ndarray:
    """Linear decoder (dim + 1, 175) from caption vectors to indicators,
    least squares with a ridge penalty (bias not penalised)."""
    x = np.asarray(vectors, dtype=np.float64)
    y = np.asarray(indicators, dtype=np.float64)
    xb = np.hstack([x, np.ones((len(x), 1))])
    gram = xb.T @ xb
    lam = relative_lambda * np.trace(gram[:-1, :-1]) / x.shape[1]
    penalty = lam * np.eye(gram.shape[0])
    penalty[-1, -1] = 0.0
    return np.linalg.solve(gram + penalty, xb.T @ y)


def decode(vectors: np.ndarray, weights: np.ndarray, threshold: float = DECODE_THRESHOLD) -> np.ndarray:
    xb = np.hstack([np.asarray(vectors, dtype=np.float64), np.ones((len(vectors), 1))])
    return (xb @ weights >= threshold).astype(np.uint8)


def statement_f1(true: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """(175,) F1 of each statement column (NaN where it never occurs and is never predicted)."""
    true, pred = np.asarray(true, bool), np.asarray(pred, bool)
    tp = (true & pred).sum(0).astype(np.float64)
    fp = (~true & pred).sum(0)
    fn = (true & ~pred).sum(0)
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), np.nan)


def decoding_score(table: np.ndarray, train_ind: np.ndarray, val_ind: np.ndarray) -> dict:
    """Ridge decoder fit on training captions, scored on validation captions.

    Macro-F1 is over the statements that occur in the training captions
    (the ones a decoder can learn)."""
    weights = fit_ridge_decoder(caption_vectors(train_ind, table), train_ind)
    pred = decode(caption_vectors(val_ind, table), weights)
    f1 = statement_f1(val_ind, pred)
    occurring = np.asarray(train_ind).any(axis=0)
    scored = f1[occurring]
    return {
        "macro_f1": float(np.nanmean(scored)),
        "n_statements_scored": int(occurring.sum()),
        "exact_caption_match": float((pred == np.asarray(val_ind, np.uint8)).all(axis=1).mean()),
        "per_statement_f1": [None if np.isnan(v) else float(v) for v in f1],
    }


def table_summary(table: np.ndarray) -> dict:
    """How similar the rows are: off-diagonal cosine similarities and the rank."""
    t = np.asarray(table, dtype=np.float64)
    sim = t @ t.T
    off = sim[~np.eye(len(t), dtype=bool)]
    sv = np.linalg.svd(t, compute_uv=False)
    return {
        "offdiag_cosine_mean": float(off.mean()),
        "offdiag_cosine_min": float(off.min()),
        "offdiag_cosine_max": float(off.max()),
        "rank": int((sv > sv[0] * 1e-6).sum()),
        "condition_number": float(sv[0] / sv[-1]),
    }
