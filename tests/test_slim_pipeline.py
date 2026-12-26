"""Unit tests for Slim corpus utilities, rollout parser, privacy shield, and CLI."""

from __future__ import annotations

import nltk
import pytest

from rhymelm.cli.slim import extract_llama_cli_response, generate_gguf
from rhymelm.eval.uniqueness import ngrams, words
from rhymelm.ingest.slim_corpus import clean_lyric_text
from rhymelm.rl.train_slim import (
    clean_generated_verse,
    fast_copy_span_6,
    parse_think_and_verse,
    score_rollout,
)


@pytest.fixture(scope="module")
def cmu():
    nltk.download("cmudict", quiet=True)
    from nltk.corpus import cmudict
    return cmudict.dict()


SAMPLE_VERSE = """\
Clockin' double overtime beneath the flickering halogen
Counting every copper coin to cover what the dollar spends
Landlord banging on the frame before the sun can settle in
Stacking up the paper trail while trying not to meddle in
Quiet in the hallway when the heater starts to rattle loud
Walking past the corner store beneath a heavy winter cloud
Pockets feeling lighter than the promises they handed down
Built a little shelter from the rubble of a stranded town
Never had a cushion when the engine started sputtering
Kept my collar lifted while the neighborhood was muttering
Check clears every Friday then it vanishes by Saturday
Writing down the cadence till the pressure finds another way
Coffee getting colder on the counter by the windowpane
Tracing every milestone on the mileage of a rental train
Nobody was watching when I carried all the heavy weight
Still I keep the rhythm locked and never let the levy break"""


def test_clean_lyric_text_fixes_noise_preserves_slang():
    raw = "No , I\u2019m tryna keep it real\nhttps://example.com/beat\n01:23\n\n\nLookin'  up !\n"
    cleaned = clean_lyric_text(raw)
    assert cleaned == "No, I'm tryna keep it real\nLookin' up!"


def test_parse_think_and_verse_variants():
    # Standard <think>...</think>
    t, v, unc = parse_think_and_verse("<think>\nplan here\n</think>\nBar one\nBar two")
    assert t == "plan here"
    assert v == "Bar one\nBar two"
    assert not unc

    # Template pre-injected <think>, so output starts with plan and closes </think>
    t2, v2, unc2 = parse_think_and_verse("plan here\n</think>\nBar one\nBar two")
    assert t2 == "plan here"
    assert v2 == "Bar one\nBar two"
    assert not unc2

    # Unclosed <think> caught as failure (both explicit tag and template-injected)
    _, v3, unc3 = parse_think_and_verse("<think>\nendless rambling")
    assert unc3 and v3 == ""
    _, v4, unc4 = parse_think_and_verse("endless rambling without closing tag", prompt_had_think=True)
    assert unc4 and v4 == ""


def test_score_rollout_fluency_and_privacy(cmu):
    raw = f"<think>\nStructure: 16 bars\n</think>\n{SAMPLE_VERSE}"
    ok = score_rollout(raw, "Overtime", cmu, set(), set(), set(), think_tokens=40, mean_ref_lp=-2.2)
    assert ok["valid"]
    assert ok["reward"] > 2.0

    # Fluency floor penalizes gibberish logprob
    gib = score_rollout(raw, "Overtime", cmu, set(), set(), set(), think_tokens=40, mean_ref_lp=-5.5)
    assert gib["reward"] < ok["reward"] - 1.0

    # 8-gram copy shield rejects immediately (contiguous 6-grams spanning 8 words)
    ws = words(SAMPLE_VERSE)
    priv6 = {tuple(ws[i:i + 6]) for i in range(3)}
    assert fast_copy_span_6(ws, priv6) >= 8
    leak = score_rollout(raw, "Overtime", cmu, set(), priv6, set(), think_tokens=40)
    assert not leak["valid"]
    assert leak["reason"] == "privacy_leak"


def test_clean_generated_verse_stops_on_meta():
    txt = "Bar one\nBar two\nTitle: Another\nBar three"
    assert clean_generated_verse(txt) == "Bar one\nBar two"


def test_cli_negative_missing_gguf(tmp_path):
    with pytest.raises(FileNotFoundError):
        generate_gguf(tmp_path / "does_not_exist.gguf", "Test")


def test_extract_llama_cli_response_strips_banner_and_stats():
    raw = (
        "Loading model...\nbuild : b13712\n\n"
        '> Write a 16-bar rap verse titled "Night".\n'
        "Bar one line\nBar two line\n\n"
        "[ Prompt: 495.8 t/s | Generation: 38.9 t/s ]\n\nExiting...\n"
    )
    verse, tps = extract_llama_cli_response(raw, 'Write a 16-bar rap verse titled "Night".')
    assert verse == "Bar one line\nBar two line"
    assert tps == 38.9
