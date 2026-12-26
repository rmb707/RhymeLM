"""Unit tests for the Slim phonetic verifier and blueprint extractor."""

from __future__ import annotations

import nltk
import pytest

from rhymelm.eval.uniqueness import ngrams, words
from rhymelm.rl.phonetics import (
    analyze_verse,
    extract_rhyme_blueprint,
    line_syllables,
    word_phones,
)


@pytest.fixture(scope="module")
def cmu():
    nltk.download("cmudict", quiet=True)
    from nltk.corpus import cmudict
    return cmudict.dict()


GOOD_MULTI_VERSE = """\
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

SLOP_VERSE = """\
In this concrete jungle underneath the neon lights
Shadows whisper softly through the velvet of the night
We rise from the ashes with our broken wings in flight
A symphony of silence in the labyrinth of sight
Heavy lies the crown upon my battle scars tonight
Chasing ghosts through shattered glass until the morning light
Tapestry of obsidian and crimson painted skies
Echoes in the hallway where the silent screams arise
Forged in fire steady as the clockwork starts to turn
Neon glow illuminating every bridge I burn
Unbreakable crescendo as the phantom starts to fade
Ink on the page remembers every promise that we made
Underneath the streetlight where the neon dreams collide
Baptized in fire with a canvas open wide
Kaleidoscope of sorrow that I carry deep inside
Phoenix rising upward on the rhythm of the tide"""

CRUTCH_WEAK_VERSE = """\
Look at me
You can see
I am free
Let it be
Look at you
What to do
It is true
Me and you
Every day
Find a way
What I say
Come to play
In the night
See the light
Make it right
Win the fight"""


def test_slang_and_oov_pronunciations(cmu):
    assert word_phones("tryna", cmu)
    assert word_phones("lookin'", cmu)
    assert word_phones("trappin'", cmu)
    assert word_phones("norfbay", cmu)  # OOV fallback
    assert line_syllables("Clockin' double overtime beneath the halogen", cmu) >= 10


def test_good_verse_beats_slop_and_crutch(cmu):
    good = analyze_verse(GOOD_MULTI_VERSE, cmu, prompt_title="Overtime")
    slop = analyze_verse(SLOP_VERSE, cmu, prompt_title="Overtime")
    crutch = analyze_verse(CRUTCH_WEAK_VERSE, cmu, prompt_title="Overtime")

    assert good["valid"]
    assert good["lines"] == 16
    assert good["rich_multi2"] > 0.35
    assert good["slop_hits"] == 0
    assert slop["slop_hits"] >= 10
    assert good["reward"] > slop["reward"] + 1.5
    assert good["reward"] > crutch["reward"] + 0.5


def test_negative_privacy_leak_disqualified(cmu):
    priv_doc = words(GOOD_MULTI_VERSE.splitlines()[0] + " " + GOOD_MULTI_VERSE.splitlines()[1])
    priv8 = set(ngrams(priv_doc, 8))
    res = analyze_verse(GOOD_MULTI_VERSE, cmu, priv8=priv8, priv_docs=[priv_doc])
    assert not res["valid"]
    assert res["reason"] == "privacy_leak"
    assert res["reward"] <= -2.0


def test_negative_private_name_disqualified(cmu):
    verse = GOOD_MULTI_VERSE.replace("Landlord", "Zorgblatt")
    res = analyze_verse(verse, cmu, private_names={"Zorgblatt"})
    assert not res["valid"]
    assert res["reason"] == "privacy_leak"


def test_negative_meta_headers_and_short_verse_disqualified(cmu):
    meta = "[Verse 1]\n" + GOOD_MULTI_VERSE
    res = analyze_verse(meta, cmu)
    assert not res["valid"]
    assert res["reason"] == "format_meta"

    short = "\n".join(GOOD_MULTI_VERSE.splitlines()[:5])
    res_short = analyze_verse(short, cmu)
    assert not res_short["valid"]
    assert res_short["reason"] == "bar_count"


def test_extract_rhyme_blueprint_deterministic(cmu):
    bp = extract_rhyme_blueprint(GOOD_MULTI_VERSE, cmu)
    assert "Structure: 16 bars" in bp
    assert "Multi-vowel chains:" in bp
    assert "bars 1-4:" in bp


def test_trope_saturation_penalizes_generic_rap_bot(cmu):
    good = analyze_verse(GOOD_MULTI_VERSE, cmu, prompt_title="Overtime")
    assert good["trope_hits"] <= 1
    generic = "\n".join([
        "Shadows in the silence while the sirens scream loud",
        "Crown upon my throne above a wicked dark cloud",
        "Blade inside my veins with the ashes on my soul",
        "Legacy of fire while the echoes take control",
        "Demons in the darkness while the soldiers march tight",
        "Grind inside the empire with the weapon in sight",
        "Chains around the ghost when the mercy runs dry",
        "Venom on the mic with the battle cry high",
        "Shadows in the void where the bullets hit stone",
        "Scars upon the warrior standin' all alone",
        "Flames inside my flow when the hustle gets cold",
        "Darkness in the booth with a destiny bold",
        "Silence in the shadows when the thunder breaks loose",
        "Echoes of the crown while the chains feel loose",
        "Soldiers in the ashes with the venom and flame",
        "King of this empire remember the name",
    ])
    res = analyze_verse(generic, cmu, prompt_title="Overtime")
    assert res["trope_hits"] >= 15
    assert good["reward"] > res["reward"] + 1.5
