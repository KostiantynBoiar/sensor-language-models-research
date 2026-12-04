"""Label-word test: stemmer, forbidden-word set, leak detection and allow-list."""

import pandas as pd
import pytest

from caption_leakage import (
    ALLOW_LIST,
    HAND_LISTED_SYNONYMS,
    MIN_SUBSTRING_STEM,
    NEAR_MISSES,
    build_forbidden_words,
    content_words,
    find_label_word_hits,
    find_label_word_leaks,
    porter_stem,
    split_compound,
    tokenize,
)
from data_processing import DataProcessing
from scripts.data_validation import DataValidator


@pytest.fixture
def forbidden(synthetic_dictionary):
    return build_forbidden_words(synthetic_dictionary)


# --- stemmer ---------------------------------------------------------------- #

@pytest.mark.parametrize(
    "word, stem",
    [
        # reference examples from Porter (1980)
        ("caresses", "caress"), ("ponies", "poni"), ("cats", "cat"), ("agreed", "agre"),
        ("plastered", "plaster"), ("motoring", "motor"), ("hopping", "hop"),
        ("filing", "file"), ("happy", "happi"), ("relational", "relat"),
        ("triplicate", "triplic"), ("adjustment", "adjust"), ("generalization", "gener"),
        # words that matter here
        ("walking", "walk"), ("walked", "walk"), ("sitting", "sit"), ("sleeping", "sleep"),
        ("changing", "chang"), ("change", "chang"), ("periods", "period"), ("means", "mean"),
    ],
)
def test_porter_stem(word, stem):
    assert porter_stem(word) == stem


def test_movement_and_moving_have_different_stems():
    # Documented decision: Porter keeps 'movement' (m('mov') = 1 blocks '-ement'),
    # so 'movement' (in 'movement peaks' and 'rhythmic movement') does not match 'moving' in the dictionary.
    assert porter_stem("movement") == "movement"
    assert porter_stem("moving") == "move"


# --- forbidden words -------------------------------------------------------- #

def test_tokenize_splits_scheme_names():
    assert tokenize("household-chores") == ["household", "chores"]
    assert tokenize("sitstand+lowactivity") == ["sitstand", "lowactivity"]
    assert tokenize("5170 sitting playing with child(ren)") == ["sitting", "playing", "with", "children"]
    assert tokenize("SleepState: x-axis") == ["sleep", "state", "x", "axis"]


def test_synonyms_are_not_dropped_as_stopwords(forbidden):
    # 'am' is an English stopword but a time-of-day word here.
    assert "am" in forbidden and "pm" in forbidden


def test_content_words_drop_stopwords_codes_and_met():
    assert content_words("7030 sleeping;MET 0.95") == ["sleeping"]
    assert content_words("walking not as the single means of transports e.g. from car") == [
        "walking", "single", "means", "transports", "car",
    ]


def test_split_compound():
    known = {porter_stem(w) for w in ["sitting", "standing", "activity", "walking"]}
    assert split_compound("sitstand", known) == ["sit", "stand"]
    assert split_compound("lowactivity", known) == ["low", "activity"]
    assert split_compound("standing", known) == []
    assert split_compound("activity", known) == []


def test_forbidden_contains_all_sources(forbidden):
    for word in ["sleep", "sitstand", "lowactivity", "low", "stand", "household", "chores",
                 "sedentary", "screen", "moderate", "vigorous", "light", "gym",  # class names
                 "office", "administrative", "automobile", "truck", "linens",    # annotation words
                 "car", "nap", "morning", "clock", "hour"]:                       # synonyms
        assert porter_stem(word) in forbidden, word
    for word in ["met", "the", "of", "not"]:
        assert porter_stem(word) not in forbidden, word


def test_forbidden_requires_columns():
    with pytest.raises(KeyError):
        build_forbidden_words(pd.DataFrame({"annotation": ["sleeping"]}))
    with pytest.raises(KeyError):
        build_forbidden_words(pd.DataFrame({"label:x": ["sleep"]}))


def test_required_synonyms_are_listed():
    required = """car nap drive driving bike cycle cycling run running walk sleep asleep sit
    stand chores sport exercise commute bus train office work morning evening night
    afternoon day hour time clock""".split()
    assert set(required) <= set(HAND_LISTED_SYNONYMS)


# --- leak detection --------------------------------------------------------- #

@pytest.mark.parametrize(
    "statement, word",
    [
        ("The person is walking.", "walking"),
        ("Sleep: the variability is low.", "sleep"),
        ("The wearer is in the car.", "car"),
        ("This happened in the morning.", "morning"),
        ("The person walked quickly.", "walked"),
        ("Sitting with low movement.", "sitting"),
        ("A short nap.", "nap"),
        ("Light activity.", "light"),
        ("The movement was sedentary-screen like.", "sedentary"),
    ],
)
def test_detects_planted_leaks(forbidden, statement, word):
    leaks = find_label_word_leaks([statement], forbidden=forbidden)
    assert (statement, word) in [(s, w) for s, w, _ in leaks]


def test_leak_reports_matched_source(forbidden):
    [(statement, word, matched)] = find_label_word_leaks(["They walked."], forbidden=forbidden)
    assert (statement, word) == ("They walked.", "walked")
    assert "walking" in matched.split("/")


def test_old_event_wording_would_leak(forbidden):
    leaks = find_label_word_leaks(["There is a large change in wrist angle."], forbidden=forbidden)
    assert [w for _, w, _ in leaks] == ["change"]


@pytest.mark.parametrize(
    "probe",
    [
        "cyclists", "bedtime", "lunchtime", "nighttime", "daytime", "midday", "11pm",
        "10:30", "at 23:00", "slept", "sat", "stood", "ran", "drove", "ate", "lay",
        "sleeper", "sleepy", "walker", "driver", "jogger", "worker", "housework",
        "workout", "workday", "SleepState", "carride", "sofa", "couch", "Tuesday",
    ],
)
def test_detects_reviewer_probes(forbidden, probe):
    statement = f"The wrist signal is {probe}."
    assert find_label_word_leaks([statement], forbidden=forbidden), probe


@pytest.mark.parametrize(
    "statement, token, matched",
    [
        ("Recorded at 7 am.", "7 am", "time of day"),
        ("Recorded at 7AM.", "7AM", "time of day"),
        ("Between 10:30 and noon.", "10:30", "time of day"),
        ("The window index is 42.", "42", "digits"),
        ("There are 3 peaks.", "3", "digits"),
    ],
)
def test_numbers_and_clock_times_are_leaks(forbidden, statement, token, matched):
    leaks = find_label_word_leaks([statement], forbidden=forbidden)
    assert (statement, token, matched) in leaks


def test_clock_time_reported_once(forbidden):
    leaks = find_label_word_leaks(["at 23:00"], forbidden=forbidden)
    assert [(w, m) for _, w, m in leaks] == [("23:00", "time of day")]


@pytest.mark.parametrize("word", ["bedtime", "workday", "carride", "housework"])
def test_substring_rule_catches_compounds(forbidden, word):
    [(_, hit, matched)] = find_label_word_leaks([word], forbidden=forbidden, allow_list={})
    assert hit == word and (matched.startswith("contains") or porter_stem(word) in forbidden)


def test_short_stems_are_not_substring_matched(forbidden):
    # 'car' (3 letters) must not flag 'scarce'; 'eat' must not flag 'repeat'.
    assert MIN_SUBSTRING_STEM == 4
    assert find_label_word_leaks(["scarce repeat"], forbidden=forbidden) == []


@pytest.mark.parametrize(
    "word, allowed_as, detected",
    [
        ("periodically", "period", True),   # Porter: periodically -> period (forbidden)
        ("periods", "period", True),
        ("meaning", "mean", True),          # meaning -> mean (forbidden)
        ("means", "mean", True),
        ("lower", "low", False),            # lower -> lower: stem not forbidden, too short to substring-match
    ],
)
def test_allow_list_is_exact_word(forbidden, word, allowed_as, detected):
    assert allowed_as in ALLOW_LIST
    assert find_label_word_leaks([allowed_as], forbidden=forbidden) == []
    # Allowing a word never allows its variants: a variant is a leak exactly
    # when its own stem is forbidden.
    assert (porter_stem(word) in forbidden) == detected
    assert bool(find_label_word_leaks([word], forbidden=forbidden)) == detected


def test_stopwords_do_not_match_through_stems(forbidden):
    # 'ate' stems to 'at'; the preposition 'at' must not be a leak, 'ate' must.
    assert find_label_word_leaks(["Recorded at rest of wrist."], forbidden=forbidden) == [
        ("Recorded at rest of wrist.", "rest", "rest/resting")
    ]
    assert [w for _, w, _ in find_label_word_leaks(["They ate."], forbidden=forbidden)] == ["ate"]


def test_near_misses_are_exact_word(forbidden):
    assert find_label_word_leaks(["movement"], forbidden=forbidden) == []
    assert find_label_word_leaks(["movements"], forbidden=forbidden) != []
    assert find_label_word_leaks(["movement"], forbidden=forbidden, near_misses={}) != []


def test_near_misses_need_justification(forbidden):
    with pytest.raises(ValueError):
        find_label_word_leaks(["x"], forbidden=forbidden, near_misses={"movement": ""})


def test_allow_list_entries(forbidden):
    statement = "The mean of the x-axis is low."
    assert {w for _, w, _ in find_label_word_hits([statement], forbidden)} == {"mean", "low"}
    assert find_label_word_leaks([statement], forbidden=forbidden) == []
    assert {w for _, w, _ in find_label_word_leaks([statement], forbidden=forbidden, allow_list={})} == {"mean", "low"}


def test_allow_list_needs_justification(forbidden):
    with pytest.raises(ValueError):
        find_label_word_leaks(["x"], forbidden=forbidden, allow_list={"low": " "})


def test_allow_list_is_justified():
    assert ALLOW_LIST, "allow-list should document the known collisions"
    for word, justification in ALLOW_LIST.items():
        assert len(justification.split()) >= 10, word


def test_all_statements_clean_synthetic(forbidden):
    assert find_label_word_leaks(DataProcessing.all_statements(), forbidden=forbidden) == []


@pytest.mark.data
def test_all_statements_clean_real_dictionary(real_dictionary):
    forbidden = build_forbidden_words(real_dictionary)
    assert find_label_word_leaks(DataProcessing.all_statements(), forbidden=forbidden) == []
    hit_words = {w for _, w, _ in find_label_word_hits(DataProcessing.all_statements(), forbidden)}
    assert hit_words == set(ALLOW_LIST) | set(NEAR_MISSES), (
        "ALLOW_LIST and NEAR_MISSES should contain exactly the real collisions"
    )


@pytest.mark.data
def test_movement_near_miss_against_real_dictionary(real_dictionary):
    forbidden = build_forbidden_words(real_dictionary)
    assert set(NEAR_MISSES) == {"movement"}
    assert len(NEAR_MISSES["movement"].split()) >= 10
    # Porter keeps 'movement' distinct from 'moving' ...
    assert porter_stem("movement") not in forbidden
    assert porter_stem("moving") == "move" and "moving" in forbidden.sources["move"]
    # ... but the substring rule sees 'move' inside it, so the exemption is load-bearing.
    statement = "The number of movement peaks is low."
    hits = [h for h in find_label_word_hits([statement], forbidden) if h[1] == "movement"]
    assert hits and "move" in hits[0][2]
    assert find_label_word_leaks([statement], forbidden=forbidden) == []
    assert [h[1] for h in find_label_word_leaks([statement], forbidden=forbidden, near_misses={})] == [
        "movement"
    ]


@pytest.mark.data
def test_real_dictionary_vocabulary(real_dictionary):
    df = pd.read_csv(real_dictionary)
    assert len(df) == 206
    forbidden = build_forbidden_words(real_dictionary)
    for word in ["sitstand", "sit", "stand", "lowactivity", "low", "moving", "changing", "periods"]:
        assert porter_stem(word) in forbidden, word


def test_validator_step(data_dir, split_dir):
    validator = DataValidator(data_dir=str(data_dir), split_dir=str(split_dir))
    res = validator.validate_caption_label_words()
    assert res.passed and res.leaks == []
    assert res.n_statements == 175
    failing = validator.validate_caption_label_words(extra_texts=["Activity: walking"])
    assert not failing.passed
    assert {w for _, w, _ in failing.leaks} == {"activity", "walking"}
