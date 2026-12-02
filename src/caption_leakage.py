"""Label-word test for rule-written captions (proposal Section 3.3 and Appendix A).

Captions must contain no activity names and no time-of-day information. This
module builds a forbidden-word set from

    (a) the class names of all six label schemes in the CAPTURE-24 annotation
        dictionary (split at hyphens, '+' and punctuation; compounds such as
        'sitstand' and 'lowactivity' are also split into known parts),
    (b) the content words of all raw annotation strings (stopwords, numbers,
        'MET' and compendium codes such as '7030' are dropped), and
    (c) hand-listed synonyms and time words (HAND_LISTED_SYNONYMS),

and checks every statement in three ways:

    1. stem match: a word whose Porter stem is a forbidden stem
       ('walked' ~ 'walking');
    2. substring match: a word that contains a forbidden stem of at least
       MIN_SUBSTRING_STEM letters, which catches unseparated compounds such as
       'bedtime', 'workday', 'carride' or 'SleepState';
    3. numbers: any digit, including clock times such as '11pm' or '10:30'.

Unavoidable stem matches are allowed only through ALLOW_LIST, and documented
substring near-misses only through NEAR_MISSES; both match exact lower-cased
words (allowing 'period' does not allow 'periodically') and every entry
carries a written justification.
"""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

import pandas as pd

DEFAULT_DICTIONARY_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "capture24" / "annotation-label-dictionary.csv"
)

LABEL_SCHEME_PREFIX = "label:"

STOPWORDS: frozenset[str] = frozenset(
    """
    a about above after again all also am an and any are as at be been before being
    below between both but by can could did do does doing down during each either etc
    for from further had has have having he her here hers him his how i if in into is it
    its itself just may me more most my no nor not of off on once one only or other others
    our out over own per same she should so some such than that the their them then there
    these they this those through to too two under until up upon us very via was we were
    what when where which while who whom why will with within without would you your
    versa vice e g met non
    """.split()
)

# (c) Hand-listed synonyms of activity classes plus time-of-day / clock words.
HAND_LISTED_SYNONYMS: tuple[str, ...] = (
    # vehicle / transport
    "car", "drive", "driving", "drove", "driver", "bus", "train", "commute",
    "commuting", "travel", "bike", "cycle", "cycling", "cyclist", "ride", "riding", "rode",
    # sleep / rest (irregular past tenses are not reached by stemming)
    "nap", "sleep", "asleep", "slept", "sleeper", "sleepy", "rest", "resting",
    "lie", "lying", "lay", "bed", "bedtime", "sofa", "couch",
    # locomotion and posture
    "run", "running", "ran", "jog", "jogging", "jogger", "walk", "walker",
    "sit", "sat", "seated", "stand", "stood",
    # chores, work, sport, meals
    "chores", "housework", "sport", "exercise", "workout", "gym", "swim",
    "office", "work", "worker", "eat", "ate", "meal", "lunch", "breakfast", "dinner",
    # time of day ("no time of day")
    "morning", "evening", "night", "nighttime", "afternoon", "day", "daytime",
    "midday", "lunchtime", "hour", "time", "clock", "noon", "midnight", "minute",
    "dawn", "dusk", "today", "tonight", "daily", "am", "pm",
    "weekday", "weekend", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday",
)

# Shortest forbidden stem that is searched for inside longer words. Shorter stems
# ('car', 'bed', 'sit', 'ate', ...) are only matched as whole-word stems, since as
# substrings they would match ordinary words ('scare', 'rate').
MIN_SUBSTRING_STEM = 4

# Statement words whose stem collides with a forbidden stem but are kept on purpose.
# Keys are exact lower-cased words (not stems: 'period' does not allow
# 'periodically'); values are the justification.
ALLOW_LIST: dict[str, str] = {
    "low": (
        "Level word required by the proposal's five-level scale ('very low'..'very high'). "
        "It collides only with the compound scheme name 'sitstand+lowactivity' "
        "(WillettsMET2018). It appears in captions of every activity as a level of a "
        "signal statistic, never as an activity, so it cannot name a class."
    ),
    "mean": (
        "Name of the statistic (arithmetic mean). It collides only with 'means' in "
        "'single means of transports' / 'single means to work', where it denotes a "
        "method, not an activity. It is in every caption (all channels have a mean "
        "statement), so its presence carries no label information."
    ),
    "period": (
        "Used in the event statement 'There is a still period.' (wording from the "
        "proposal). It collides only with 'periods' in 'child care only active periods', "
        "where the activity content is 'child care' / 'active'; 'period' itself names a "
        "stretch of the signal, not an activity or a time of day."
    ),
}

# Words that contain a forbidden stem as a substring but are kept on purpose.
# Exact lower-cased words; they are exempt from the substring rule only.
NEAR_MISSES: dict[str, str] = {
    "movement": (
        "Used in 'The number of movement peaks/drops is ...' and 'There is sustained rhythmic "
        "movement.' (signal wording from the proposal). It contains the stem 'move' of the "
        "annotation word 'moving' ('moving away light items', 'moving and lifting loads'), but "
        "Porter keeps 'movement' as its own stem, so the stem test does not match it. It names a "
        "property of the acceleration signal, not an activity. The channel formerly called "
        "'overall movement' is now 'acceleration magnitude', which removed most occurrences."
    ),
}

_WORD_RE = re.compile(r"[a-z]+")
_CAMEL_RE = re.compile(r"([a-z])([A-Z])")
CLOCK_TIME_RE = re.compile(r"\b\d{1,2}(:\d{2})?\s*(am|pm)\b|\b\d{1,2}:\d{2}\b", re.IGNORECASE)
_DIGITS_RE = re.compile(r"\d+")


# --------------------------------------------------------------------------- #
# Porter stemmer (M.F. Porter, 1980, "An algorithm for suffix stripping").
# Small deterministic implementation so the test has no NLP dependency.
# --------------------------------------------------------------------------- #

def _is_consonant(word: str, i: int) -> bool:
    char = word[i]
    if char in "aeiou":
        return False
    if char == "y":
        return i == 0 or not _is_consonant(word, i - 1)
    return True


def _measure(stem: str) -> int:
    """Number of VC sequences in [C](VC)^m[V]."""
    pattern = "".join("c" if _is_consonant(stem, i) else "v" for i in range(len(stem)))
    collapsed = re.sub(r"c+", "c", re.sub(r"v+", "v", pattern))
    return collapsed.count("vc")


def _has_vowel(stem: str) -> bool:
    return any(not _is_consonant(stem, i) for i in range(len(stem)))


def _ends_double_consonant(word: str) -> bool:
    return len(word) >= 2 and word[-1] == word[-2] and _is_consonant(word, len(word) - 1)


def _ends_cvc(word: str) -> bool:
    return (
        len(word) >= 3
        and _is_consonant(word, len(word) - 3)
        and not _is_consonant(word, len(word) - 2)
        and _is_consonant(word, len(word) - 1)
        and word[-1] not in "wxy"
    )


def _replace_suffix(word: str, rules: Iterable[tuple[str, str]], min_measure: int) -> str:
    """Applies the first rule whose suffix matches, if measure(stem) > min_measure."""
    for suffix, replacement in rules:
        if word.endswith(suffix):
            stem = word[: -len(suffix)]
            if _measure(stem) > min_measure:
                return stem + replacement
            return word
    return word


_STEP2_RULES = (
    ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
    ("izer", "ize"), ("bli", "ble"), ("alli", "al"), ("entli", "ent"), ("eli", "e"),
    ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"), ("ator", "ate"),
    ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"), ("ousness", "ous"),
    ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble"), ("logi", "log"),
)
_STEP3_RULES = (
    ("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"),
    ("ical", "ic"), ("ful", ""), ("ness", ""),
)
_STEP4_SUFFIXES = (
    "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent",
    "ion", "ou", "ism", "ate", "iti", "ous", "ive", "ize",
)


def porter_stem(word: str) -> str:
    """Returns the Porter stem of a lowercase word (e.g. 'walking' -> 'walk')."""
    word = word.lower()
    if len(word) <= 2:
        return word

    # Step 1a
    if word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("ies"):
        word = word[:-2]
    elif word.endswith("ss"):
        pass
    elif word.endswith("s"):
        word = word[:-1]

    # Step 1b
    if word.endswith("eed"):
        if _measure(word[:-3]) > 0:
            word = word[:-1]
    else:
        for suffix in ("ed", "ing"):
            if word.endswith(suffix) and _has_vowel(word[: -len(suffix)]):
                word = word[: -len(suffix)]
                if word.endswith(("at", "bl", "iz")):
                    word += "e"
                elif _ends_double_consonant(word) and word[-1] not in "lsz":
                    word = word[:-1]
                elif _measure(word) == 1 and _ends_cvc(word):
                    word += "e"
                break

    # Step 1c
    if word.endswith("y") and _has_vowel(word[:-1]):
        word = word[:-1] + "i"

    # Steps 2 and 3
    word = _replace_suffix(word, _STEP2_RULES, 0)
    word = _replace_suffix(word, _STEP3_RULES, 0)

    # Step 4 (longest matching suffix decides; 'ion' needs a preceding s or t)
    for suffix in sorted(_STEP4_SUFFIXES, key=len, reverse=True):
        if word.endswith(suffix):
            stem = word[: -len(suffix)]
            if _measure(stem) > 1 and (suffix != "ion" or stem.endswith(("s", "t"))):
                word = stem
            break

    # Step 5a
    if word.endswith("e"):
        stem = word[:-1]
        measure = _measure(stem)
        if measure > 1 or (measure == 1 and not _ends_cvc(stem)):
            word = stem

    # Step 5b
    if _measure(word) > 1 and _ends_double_consonant(word) and word.endswith("l"):
        word = word[:-1]

    return word


# --------------------------------------------------------------------------- #
# Forbidden-word set
# --------------------------------------------------------------------------- #

def tokenize(text: str) -> list[str]:
    """Lowercases text and splits it into alphabetic words.

    Hyphens, '+', '/', ';', digits and punctuation all separate words, so
    'household-chores' -> ['household', 'chores'] and '7030 sleeping;MET 0.95'
    -> ['sleeping', 'met']. 'child(ren)' is read as 'children', and camelCase
    is split ('SleepState' -> ['sleep', 'state']).
    """
    text = _CAMEL_RE.sub(r"\1 \2", text).lower().replace("(ren)", "ren")
    return _WORD_RE.findall(text)


def content_words(text: str) -> list[str]:
    """Words of text without stopwords, 'MET', codes/numbers and single letters."""
    return [word for word in tokenize(text) if len(word) >= 2 and word not in STOPWORDS]


# Word endings that must not be split off as if they were words
# ('standing' is not 'stand' + 'ing').
_SUFFIX_FRAGMENTS = frozenset(
    "ing ings ity ities ous ate ated ates ed er ers ly ment ments ness tion tions "
    "able ible ive al ic ism ist ence ance ant ent".split()
)


def split_compound(word: str, known_stems: set[str]) -> list[str]:
    """Splits an unseparated compound such as 'sitstand' into known parts.

    Every split point with both parts at least 3 letters (and neither part a
    plain word ending such as 'ing' or 'ity') is scored by how many
    parts have a known stem. The best split is kept if both parts are known,
    or if one part is known, at least 5 letters long and longer than the other.
    Ties go to the split with the longer known part. Returns [] when no split
    qualifies.

    Examples (with the CAPTURE-24 vocabulary): 'sitstand' -> ['sit', 'stand'],
    'lowactivity' -> ['low', 'activity'].
    """
    best: tuple[int, int, list[str]] | None = None
    for i in range(3, len(word) - 2):
        left, right = word[:i], word[i:]
        if left in _SUFFIX_FRAGMENTS or right in _SUFFIX_FRAGMENTS:
            continue
        left_known = porter_stem(left) in known_stems
        right_known = porter_stem(right) in known_stems
        score = int(left_known) + int(right_known)
        if score == 0:
            continue
        known_len = max(len(left) if left_known else 0, len(right) if right_known else 0)
        if score == 1:
            other_len = len(right) if left_known else len(left)
            if known_len < 5 or known_len <= other_len:
                continue
        candidate = (score, known_len, [left, right])
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    return best[2] if best is not None else []


@dataclass(frozen=True)
class ForbiddenWords:
    """Forbidden stems with the source words (and their origin) that produced them."""

    sources: dict[str, frozenset[str]]

    def __contains__(self, stem: str) -> bool:
        return stem in self.sources

    def __len__(self) -> int:
        return len(self.sources)

    def matched(self, stem: str) -> str:
        """Human-readable list of the forbidden words behind a stem."""
        return "/".join(sorted(self.sources[stem]))


def build_forbidden_words(
    dictionary: str | Path | pd.DataFrame = DEFAULT_DICTIONARY_PATH,
    synonyms: Iterable[str] = HAND_LISTED_SYNONYMS,
) -> ForbiddenWords:
    """Builds the forbidden-stem set from the annotation dictionary and synonyms.

    Args:
        dictionary: Path to annotation-label-dictionary.csv, or the loaded
            DataFrame. It must have an 'annotation' column and one or more
            'label:<scheme>' columns.
        synonyms: Hand-listed extra words (activity synonyms and time words).

    Returns:
        ForbiddenWords mapping each forbidden Porter stem to its source words.

    Raises:
        FileNotFoundError: If a dictionary path is given and does not exist.
        KeyError: If the dictionary has no 'annotation' or no 'label:' columns.
    """
    if isinstance(dictionary, pd.DataFrame):
        df = dictionary
    else:
        path = Path(dictionary)
        if not path.exists():
            raise FileNotFoundError(f"Annotation dictionary not found at {path}")
        df = pd.read_csv(path)

    if "annotation" not in df.columns:
        raise KeyError("Annotation dictionary has no 'annotation' column.")
    scheme_cols = [col for col in df.columns if col.startswith(LABEL_SCHEME_PREFIX)]
    if not scheme_cols:
        raise KeyError("Annotation dictionary has no 'label:<scheme>' columns.")

    sources: dict[str, set[str]] = {}

    def add(word: str) -> None:
        sources.setdefault(porter_stem(word), set()).add(word)

    # (b) content words of the raw annotation strings
    for annotation in df["annotation"].dropna().astype(str):
        for word in content_words(annotation):
            add(word)

    # (c) hand-listed synonyms and time words (tokenize, not content_words:
    # 'am' and 'pm' must not be dropped as stopwords)
    for word in synonyms:
        for part in tokenize(word):
            add(part)

    # (a) class names of all schemes, with compounds split into known parts
    class_words: list[str] = []
    for col in scheme_cols:
        for name in df[col].dropna().astype(str).unique():
            class_words.extend(content_words(name))
    for word in class_words:
        add(word)
    known_stems = set(sources)
    for word in class_words:
        for part in split_compound(word, known_stems):
            if part not in STOPWORDS:
                add(part)

    return ForbiddenWords({stem: frozenset(words) for stem, words in sources.items()})


# --------------------------------------------------------------------------- #
# Leak detection
# --------------------------------------------------------------------------- #

def _validate_exceptions(name: str, exceptions: dict[str, str]) -> set[str]:
    for word, justification in exceptions.items():
        if not isinstance(justification, str) or not justification.strip():
            raise ValueError(f"{name} entry '{word}' needs a written justification.")
    return {word.lower() for word in exceptions}


def _scan(statements: Iterable[str], forbidden: ForbiddenWords) -> list[tuple[str, str, str, str]]:
    """Returns every hit as (statement, word, matched_forbidden, kind).

    kind is 'stem' (whole-word stem match), 'substring' (word contains a
    forbidden stem of >= MIN_SUBSTRING_STEM letters), 'clock time' or 'number'.
    """
    long_stems = sorted(
        (stem for stem in forbidden.sources if len(stem) >= MIN_SUBSTRING_STEM),
        key=lambda stem: (-len(stem), stem),
    )
    hits = []
    for statement in statements:
        clock_spans = []
        for match in CLOCK_TIME_RE.finditer(statement):
            clock_spans.append(match.span())
            hits.append((statement, match.group(0), "time of day", "clock time"))
        for match in _DIGITS_RE.finditer(statement):
            if not any(start <= match.start() < end for start, end in clock_spans):
                hits.append((statement, match.group(0), "digits", "number"))
        for word in tokenize(statement):
            stem = porter_stem(word)
            # Function words cannot name an activity ('at' shares the stem of 'ate'),
            # unless the word itself is listed ('am', 'pm').
            if word in STOPWORDS and word not in forbidden.sources.get(stem, ()):
                continue
            if stem in forbidden:
                hits.append((statement, word, forbidden.matched(stem), "stem"))
                continue
            for long_stem in long_stems:
                if long_stem in word:
                    matched = f"contains '{long_stem}' ({forbidden.matched(long_stem)})"
                    hits.append((statement, word, matched, "substring"))
                    break
    return hits


def find_label_word_hits(
    statements: Iterable[str], forbidden: ForbiddenWords
) -> list[tuple[str, str, str]]:
    """Returns every (statement, word, matched_forbidden) hit, ignoring ALLOW_LIST and NEAR_MISSES."""
    return [hit[:3] for hit in _scan(statements, forbidden)]


def find_label_word_leaks(
    statements: Iterable[str],
    forbidden: ForbiddenWords | None = None,
    dictionary: str | Path | pd.DataFrame = DEFAULT_DICTIONARY_PATH,
    allow_list: dict[str, str] | None = None,
    near_misses: dict[str, str] | None = None,
) -> list[tuple[str, str, str]]:
    """Finds statement words that match a forbidden label word, and any numbers.

    Args:
        statements: Statements, headings, prompts or whole captions to check.
        forbidden: Precomputed forbidden set; built from `dictionary` if None.
        dictionary: Annotation dictionary used when `forbidden` is None.
        allow_list: Exact word -> justification, exempting whole-word stem
            matches; defaults to ALLOW_LIST. Pass {} to disable.
        near_misses: Exact word -> justification, exempting substring matches;
            defaults to NEAR_MISSES. Pass {} to disable.

    Returns:
        List of (statement, word, matched_forbidden) tuples. For numbers,
        matched_forbidden is 'time of day' (clock times) or 'digits'. Empty if
        no leaks.

    Raises:
        ValueError: If an allow-list or near-miss entry has an empty justification.
    """
    if forbidden is None:
        forbidden = build_forbidden_words(dictionary)
    allowed = _validate_exceptions("Allow-list", ALLOW_LIST if allow_list is None else allow_list)
    near = _validate_exceptions("Near-miss", NEAR_MISSES if near_misses is None else near_misses)
    leaks = []
    for statement, word, matched, kind in _scan(statements, forbidden):
        if kind == "stem" and word in allowed:
            continue
        if kind == "substring" and word in near:
            continue
        leaks.append((statement, word, matched))
    return leaks
