"""Deterministic phonetic, cadence, originality, and privacy verifier for Slim.

Used both during on-policy RLVR (GRPO/DAPO) training and for offline evaluation
receipts. Pure Python + CMU Pronouncing Dictionary with hip-hop slang expansion
and rule-based G2P fallback so OOV rap vocabulary scores accurately.

Never prints or persists private training text.
"""

from __future__ import annotations

import math
import re
import statistics
from dataclasses import dataclass
from typing import Iterable

from rhymelm.eval.uniqueness import longest_copy_span, ngrams, rhyme_rates, words

WORD_RE = re.compile(r"[a-z0-9']+")
CAP_RE = re.compile(r"\b[A-Z][a-z]{2,}(?:'[a-z]+)?\b")

# Common hip-hop contractions & slang pronunciations missing from CMUdict.
SLANG_PHONES: dict[str, list[list[str]]] = {
    "tryna": [["T", "R", "AY1", "N", "AH0"]],
    "boutta": [["B", "AW1", "T", "AH0"]],
    "finna": [["F", "IH1", "N", "AH0"]],
    "imma": [["AY1", "M", "AH0"]],
    "ima": [["AY1", "M", "AH0"]],
    "gonna": [["G", "AA1", "N", "AH0"], ["G", "AH1", "N", "AH0"]],
    "wanna": [["W", "AA1", "N", "AH0"]],
    "gotta": [["G", "AA1", "T", "AH0"]],
    "kinda": [["K", "AY1", "N", "D", "AH0"]],
    "outta": [["AW1", "T", "AH0"]],
    "ain't": [["EY1", "N", "T"]],
    "aint": [["EY1", "N", "T"]],
    "y'all": [["Y", "AO1", "L"]],
    "yall": [["Y", "AO1", "L"]],
    "momma": [["M", "AA1", "M", "AH0"]],
    "mama": [["M", "AA1", "M", "AH0"]],
    "witchu": [["W", "IH1", "CH", "UW0"]],
    "wichu": [["W", "IH1", "CH", "UW0"]],
    "homie": [["HH", "OW1", "M", "IY0"]],
    "homies": [["HH", "OW1", "M", "IY0", "Z"]],
    "shawty": [["SH", "AO1", "R", "T", "IY0"]],
    "shorty": [["SH", "AO1", "R", "T", "IY0"]],
    "cuz": [["K", "AH1", "Z"]],
    "cause": [["K", "AH1", "Z"], ["K", "AO1", "Z"]],
    "lil": [["L", "IH1", "L"]],
    "bruh": [["B", "R", "AH1"]],
    "bro": [["B", "R", "OW1"]],
    "hella": [["HH", "EH1", "L", "AH0"]],
    "trappin": [["T", "R", "AE1", "P", "IH0", "N"]],
    "trappin'": [["T", "R", "AE1", "P", "IH0", "N"]],
    "muthafucka": [["M", "AH1", "DH", "ER0", "F", "AH2", "K", "ER0"]],
    "motherfucka": [["M", "AH1", "DH", "ER0", "F", "AH2", "K", "ER0"]],
    "lemme": [["L", "EH1", "M", "IY0"]],
    "gimme": [["G", "IH1", "M", "IY0"]],
    "nothin": [["N", "AH1", "TH", "IH0", "N"]],
    "nothin'": [["N", "AH1", "TH", "IH0", "N"]],
    "somethin": [["S", "AH1", "M", "TH", "IH0", "N"]],
    "somethin'": [["S", "AH1", "M", "TH", "IH0", "N"]],
    "coulda": [["K", "UH1", "D", "AH0"]],
    "shoulda": [["SH", "UH1", "D", "AH0"]],
    "woulda": [["W", "UH1", "D", "AH0"]],
    "watchu": [["W", "AH1", "CH", "UW0"]],
    "whatchu": [["W", "AH1", "CH", "UW0"]],
    "nah": [["N", "AA1"]],
    "yeah": [["Y", "AE1"], ["Y", "EH1"]],
    "yea": [["Y", "AE1"], ["Y", "EY1"]],
    "yo": [["Y", "OW1"]],
    "ya": [["Y", "AH0"], ["Y", "AA1"]],
    "em": [["AH0", "M"], ["EH1", "M"]],
    "dat": [["D", "AE1", "T"]],
    "dis": [["D", "IH1", "S"]],
    "dem": [["D", "EH1", "M"]],
    "wit": [["W", "IH1", "TH"], ["W", "IH1", "T"]],
    "da": [["D", "AH0"]],
    "tho": [["DH", "OW1"]],
    "thru": [["TH", "R", "UW1"]],
    "kno": [["N", "OW1"]],
    "til": [["T", "IH1", "L"]],
    "realest": [["R", "IY1", "L", "AH0", "S", "T"]],
    "hustlin": [["HH", "AH1", "S", "L", "IH0", "N"]],
    "hustlin'": [["HH", "AH1", "S", "L", "IH0", "N"]],
    "grindin": [["G", "R", "AY1", "N", "D", "IH0", "N"]],
    "grindin'": [["G", "R", "AY1", "N", "D", "IH0", "N"]],
    "trippin": [["T", "R", "IH1", "P", "IH0", "N"]],
    "trippin'": [["T", "R", "IH1", "P", "IH0", "N"]],
    "slippin": [["S", "L", "IH1", "P", "IH0", "N"]],
    "slippin'": [["S", "L", "IH1", "P", "IH0", "N"]],
    "livin": [["L", "IH1", "V", "IH0", "N"]],
    "livin'": [["L", "IH1", "V", "IH0", "N"]],
    "feelin": [["F", "IY1", "L", "IH0", "N"]],
    "feelin'": [["F", "IY1", "L", "IH0", "N"]],
    "lookin": [["L", "UH1", "K", "IH0", "N"]],
    "lookin'": [["L", "UH1", "K", "IH0", "N"]],
    "tellin": [["T", "EH1", "L", "IH0", "N"]],
    "tellin'": [["T", "EH1", "L", "IH0", "N"]],
    "actin": [["AE1", "K", "T", "IH0", "N"]],
    "actin'": [["AE1", "K", "T", "IH0", "N"]],
    "spittin": [["S", "P", "IH1", "T", "IH0", "N"]],
    "spittin'": [["S", "P", "IH1", "T", "IH0", "N"]],
}

# Overused 1-syllable function/crutch end-words discounted when spammed.
CRUTCH_WORDS = {
    "me", "be", "see", "free", "we", "he", "she", "key", "tree",
    "you", "do", "too", "to", "two", "through", "true", "blue", "who",
    "way", "day", "say", "play", "stay", "pay", "away", "today",
    "night", "light", "right", "fight", "sight", "bright", "tight",
    "know", "go", "so", "no", "low", "flow", "show", "grow",
    "all", "fall", "call", "wall", "small", "tall", "ball",
    "time", "rhyme", "mine", "line", "fine", "mind", "grind",
    "life", "knife", "strife", "wife", "pain", "rain", "gain", "vein",
    "man", "can", "plan", "hand", "stand", "land", "heart", "start", "part",
    "it", "in", "on", "up", "out", "down", "now", "how", "that", "back",
}

# Telltale generic LLM-rap cliché phrases & tropes (zero authenticity).
AI_SLOP_PHRASES = (
    "neon lights",
    "neon glow",
    "neon signs",
    "neon dreams",
    "concrete jungle",
    "shadows whisper",
    "whispered shadows",
    "tapestry",
    "symphony",
    "labyrinth",
    "obsidian",
    "crimson",
    "velvet",
    "silent screams",
    "shattered glass",
    "broken wings",
    "heavy lies the crown",
    "from the ashes",
    "phoenix rising",
    "rise from the ashes",
    "chasing ghosts",
    "painted skies",
    "echoes in the",
    "underneath the streetlight",
    "underneath the neon",
    "ink on the page",
    "ink bleeds",
    "canvas of",
    "symphony of",
    "kaleidoscope",
    "crescendo",
    "ethereal",
    "unbreakable",
    "forged in fire",
    "baptized in fire",
    "battle scars",
    "labyrinth of",
    "clockwork",
    "ghost in the system",
    "streets got a pulse",
    "spittin' truth",
    "spitting truth",
    "siren scream",
    "sirens scream",
    "my flow's a weapon",
    "pen's a grenade",
    "every bar's a brick",
    "basement to the penthouse",
    "fire in my soul",
    "heart full of fire",
    "burnin' bright",
    "burning bright",
    "weight of the world",
    "heartbeat of the streets",
    "rise from these ashes",
    "walked through the fire",
    "walkin' through fire",
    "walking through fire",
    "buildin' empires",
    "building empires",
    "ghost in the night",
    "shadows talk",
    "pen is mightier",
    "clock is tickin",
    "clock is ticking",
    "bleed passion",
    "crown i wear",
    "flame in the silence",
    "heartbeat syncs",
    "heartbeat sync",
    "step in the booth",
    "cold steel",
    "mind sharp as",
    "every line a",
    "every bar a",
    "every word a",
    "every breath a",
    "no mercy",
    "no time for doubt",
    "no time for pity",
    "no time for pause",
    "the beat drops",
    "rap's a weapon",
    "rap's the weapon",
    "spit these bars",
    "drop these bars",
    "king of the",
    "king of this",
    "walls whisper",
    "whisper secrets",
)

# Overused abstract AI-rap cliché nouns/verbs; >2 in one 16-bar verse signals generic rap-bot voice.
RAP_BOT_TROPES = {
    "shadows", "shadow", "silence", "echoes", "echo", "crown", "throne",
    "blade", "sword", "empire", "empires", "legacy", "sirens", "siren",
    "mercy", "veins", "ashes", "demons", "demon", "ghosts", "ghost",
    "warrior", "warriors", "soldier", "soldiers", "wicked", "grind", "hustle",
    "destiny", "venom", "poison", "flames", "flame", "darkness", "abyss",
    "void", "spittin", "spitting", "mic", "bars", "flow", "rhymes", "rhyme",
    "booth", "weapon", "bullet", "bullets", "chains", "scars", "scar",
}

STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "at",
    "for", "with", "from", "by", "as", "is", "am", "are", "was", "were", "be",
    "been", "being", "i", "me", "my", "you", "your", "he", "him", "his", "she",
    "her", "we", "us", "our", "they", "them", "their", "it", "its", "this",
    "that", "these", "those", "so", "just", "like", "not", "no", "all", "up",
    "out", "do", "did", "don't", "can", "will", "got", "get",
}

_G2P_VOWELS = [
    ("igh", "AY1"), ("eigh", "EY1"), ("ough", "OW1"), ("tion", "SH AH0 N"),
    ("sion", "ZH AH0 N"), ("eau", "OW1"), ("oo", "UW1"), ("ee", "IY1"),
    ("ea", "IY1"), ("ai", "EY1"), ("ay", "EY1"), ("oa", "OW1"), ("ow", "OW1"),
    ("ou", "AW1"), ("oi", "OY1"), ("oy", "OY1"), ("au", "AO1"), ("aw", "AO1"),
    ("ew", "UW1"), ("ie", "IY1"), ("ei", "EY1"), ("ue", "UW1"), ("er", "ER0"),
    ("ir", "ER1"), ("ur", "ER1"), ("ar", "AA1 R"), ("or", "AO1 R"),
    ("a", "AE1"), ("e", "EH1"), ("i", "IH1"), ("o", "AA1"), ("u", "AH1"),
    ("y", "IY0"),
]


def _g2p_fallback(word: str) -> list[str]:
    """Deterministic coarse ARPABET fallback for OOV words."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return []
    # Drop silent trailing 'e' after consonant if there's an earlier vowel.
    silent_e = len(w) > 2 and w.endswith("e") and w[-2] not in "aeiouy" and any(c in "aeiou" for c in w[:-1])
    core = w[:-1] if silent_e else w
    phones: list[str] = []
    i = 0
    while i < len(core):
        matched = False
        for grapheme, ph in _G2P_VOWELS:
            if core.startswith(grapheme, i):
                parts = ph.split()
                if silent_e and len(grapheme) == 1 and i >= len(core) - 3:
                    long_map = {"AE1": "EY1", "IH1": "AY1", "AA1": "OW1", "AH1": "UW1", "EH1": "IY1"}
                    parts = [long_map.get(parts[0], parts[0])] + parts[1:]
                phones.extend(parts)
                i += len(grapheme)
                matched = True
                break
        if not matched:
            ch = core[i]
            cmap = {
                "b": "B", "c": "K", "d": "D", "f": "F", "g": "G", "h": "HH",
                "j": "JH", "k": "K", "l": "L", "m": "M", "n": "N", "p": "P",
                "q": "K", "r": "R", "s": "S", "t": "T", "v": "V", "w": "W",
                "x": "K", "z": "Z",
            }
            if ch in cmap:
                phones.append(cmap[ch])
            i += 1
    return phones


def strip_stress(p: str) -> str:
    return p[:-1] if p and p[-1].isdigit() else p


def is_vowel(p: str) -> bool:
    return bool(p) and p[-1].isdigit()


def word_phones(word: str, cmu: dict) -> list[list[str]]:
    """Return candidate ARPABET pronunciations for a word (CMU + slang + G2P)."""
    w = word.lower().strip(".,!?\"'()[]{}:;-")
    if not w:
        return []
    if w in SLANG_PHONES:
        return SLANG_PHONES[w]
    if w in cmu:
        return cmu[w]
    # Handle g-dropping (-in' / -in -> -ing)
    if w.endswith("in'"):
        alt = w[:-1] + "g"
        if alt in cmu:
            return [[("N" if p == "NG" else p) for p in ph] for ph in cmu[alt]]
    if w.endswith("in") and len(w) > 4:
        alt = w + "g"
        if alt in cmu:
            return [[("N" if p == "NG" else p) for p in ph] for ph in cmu[alt]]
    # Possessive / contraction stem
    if "'" in w:
        stem = w.replace("'", "")
        if stem in SLANG_PHONES:
            return SLANG_PHONES[stem]
        if stem in cmu:
            return cmu[stem]
        base = w.split("'")[0]
        if base in cmu and w.endswith("'s"):
            return [ph + ["Z"] for ph in cmu[base]]
    # Simple plural / past
    if w.endswith("s") and len(w) > 3 and w[:-1] in cmu:
        return [ph + ["Z"] for ph in cmu[w[:-1]]]
    if w.endswith("ed") and len(w) > 4 and w[:-2] in cmu:
        return [ph + ["D"] for ph in cmu[w[:-2]]]
    fb = _g2p_fallback(w)
    return [fb] if fb else []


def line_syllables(line: str, cmu: dict) -> int:
    total = 0
    for w in words(line):
        prons = word_phones(w, cmu)
        if prons:
            total += max(1, sum(1 for p in prons[0] if is_vowel(p)))
        else:
            total += max(1, len(re.findall(r"[aeiouy]+", w)))
    return total


def line_rhyme_signatures(line: str, cmu: dict) -> dict:
    """Extract end-word, stressed end-rhyme keys, vowel-tail 2/3-syllable keys, and internal keys."""
    ws = words(line)
    if not ws:
        return {"end_word": "", "perfect": set(), "assonance": set(), "multi2": set(), "multi3": set(), "internal": set()}

    end_word = ws[-1]
    end_prons = word_phones(end_word, cmu)
    perfect: set[str] = set()
    assonance: set[str] = set()
    for ph in end_prons:
        v_idx = [i for i, p in enumerate(ph) if is_vowel(p)]
        if not v_idx:
            continue
        stressed = [i for i in v_idx if ph[i][-1] in "12"] or v_idx
        last_s = stressed[-1]
        perfect.add(" ".join(strip_stress(p) for p in ph[last_s:]))
        assonance.add(strip_stress(ph[last_s]))

    # Collect trailing vowel nuclei spanning up to the last 3 words for mosaic/multisyllabic rhymes.
    tail_vowel_seqs: list[list[str]] = [[]]
    for w in ws[-3:]:
        prons = word_phones(w, cmu)
        vs = [strip_stress(p) for p in prons[0] if is_vowel(p)] if prons else []
        if vs:
            tail_vowel_seqs[0].extend(vs)
    vseq = tail_vowel_seqs[0]
    multi2 = {" ".join(vseq[-2:])} if len(vseq) >= 2 else set()
    multi3 = {" ".join(vseq[-3:])} if len(vseq) >= 3 else set()

    # Also capture coda-aware 2-syllable tail (last 2 vowels + final consonant class if any)
    if len(vseq) >= 2 and end_prons:
        last_ph = end_prons[0]
        coda = [strip_stress(p) for p in last_ph[max([i for i, p in enumerate(last_ph) if is_vowel(p)], default=0) + 1:]]
        if coda:
            multi2.add(" ".join(vseq[-2:]) + "|" + coda[0])

    # Internal rhyme keys: stressed vowel+coda or 2-vowel patterns from non-final content words
    internal: set[str] = set()
    for w in ws[:-1]:
        if w in STOP_WORDS or len(w) < 3:
            continue
        prons = word_phones(w, cmu)
        if not prons:
            continue
        ph = prons[0]
        v_idx = [i for i, p in enumerate(ph) if is_vowel(p)]
        if not v_idx:
            continue
        stressed = [i for i in v_idx if ph[i][-1] in "12"] or v_idx
        s_i = stressed[-1]
        tail = " ".join(strip_stress(p) for p in ph[s_i:s_i + 2])
        if len(tail.split()) >= 2 or len(v_idx) >= 2:
            internal.add((w, tail))

    return {
        "end_word": end_word,
        "perfect": perfect,
        "assonance": assonance,
        "multi2": multi2,
        "multi3": multi3,
        "internal": internal,
    }


def _same_stem(w1: str, w2: str) -> bool:
    if not w1 or not w2:
        return True
    if w1 == w2:
        return True
    if w1.rstrip("s'") == w2.rstrip("s'") and len(w1) > 2:
        return True
    return False


def analyze_verse(
    text: str,
    cmu: dict,
    public4: set[tuple] | None = None,
    priv8: set[tuple] | None = None,
    priv_docs: list[list[str]] | None = None,
    private_names: set[str] | None = None,
    target_bars: int = 16,
    prompt_title: str = "",
) -> dict:
    """Compute detailed phonetic, rhythmic, originality, and privacy diagnostics."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    n = len(lines)
    ws = words(text)
    if n == 0 or not ws:
        return {
            "valid": False,
            "reason": "empty",
            "reward": -2.0,
            "lines": 0,
        }

    # Format / artifact checks
    bad_meta = sum(
        1 for l in lines
        if re.match(r"^(title:|type:|verse\b|\[.*\]|bar\s*\d+|#|\*|-|\d+[.)]|here(?:'s| is)\b|sure[,!]|certainly)", l, re.I)
    )
    uhm_count = sum(1 for w in ws if w in ("uhm", "umm", "um"))
    space_punct = len(re.findall(r"\s+[,.;!?]", text))

    # Standard CMU metrics (apples-to-apples with uniqueness.py)
    cmu_end, cmu_multi = rhyme_rates(text, cmu)

    # Rich slang-aware phonetic signatures
    sigs = [line_rhyme_signatures(l, cmu) for l in lines]
    syls = [line_syllables(l, cmu) for l in lines]
    wpl = [len(words(l)) for l in lines]

    end_hits = 0.0
    multi2_hits = 0.0
    multi3_hits = 0.0
    crutch_pairs = 0
    total_rhyme_pairs = 0

    for i in range(n):
        s_i = sigs[i]
        best_end = 0.0
        best_m2 = 0.0
        best_m3 = 0.0
        matched_crutch = False
        # Look across adjacent bars (window +-2, emphasizing next 1-3 bars)
        for j in range(max(0, i - 2), min(n, i + 4)):
            if j == i:
                continue
            s_j = sigs[j]
            if _same_stem(s_i["end_word"], s_j["end_word"]):
                continue
            is_crutch = s_i["end_word"] in CRUTCH_WORDS and s_j["end_word"] in CRUTCH_WORDS
            weight = 0.45 if is_crutch else 1.0
            if s_i["perfect"] & s_j["perfect"]:
                if weight > best_end:
                    best_end = weight
                    matched_crutch = is_crutch
            elif s_i["assonance"] & s_j["assonance"]:
                best_end = max(best_end, 0.55 * weight)
            # Check exact 2-vowel & 3-vowel tails (pure vowel keys have no '|')
            m2_i = {k for k in s_i["multi2"] if "|" not in k}
            m2_j = {k for k in s_j["multi2"] if "|" not in k}
            m2c_i = {k for k in s_i["multi2"] if "|" in k}
            m2c_j = {k for k in s_j["multi2"] if "|" in k}
            if m2c_i & m2c_j:
                best_m2 = max(best_m2, 1.0 if not is_crutch else 0.65)
            elif m2_i & m2_j:
                best_m2 = max(best_m2, 0.85 if not is_crutch else 0.55)
            if s_i["multi3"] & s_j["multi3"]:
                best_m3 = 1.0
        end_hits += best_end
        multi2_hits += best_m2
        multi3_hits += best_m3
        if best_end >= 0.45:
            total_rhyme_pairs += 1
            if matched_crutch:
                crutch_pairs += 1

    rich_end = end_hits / n
    rich_multi2 = multi2_hits / n
    rich_multi3 = multi3_hits / n
    crutch_ratio = crutch_pairs / max(1, total_rhyme_pairs)

    # Internal rhyme density: fraction of bars containing an internal rhyme match
    # (either two distinct words within the same bar or with adjacent bar's internal/end keys).
    internal_bars = 0
    for i in range(n):
        found = False
        cur = list(sigs[i]["internal"])
        # Within-bar internal rhyme
        for a in range(len(cur)):
            for b in range(a + 1, len(cur)):
                if not _same_stem(cur[a][0], cur[b][0]) and cur[a][1] == cur[b][1]:
                    found = True
                    break
            if found:
                break
        # Cross-bar internal rhyme with i-1 or i+1
        if not found:
            nbr_items = []
            if i > 0:
                nbr_items.extend(sigs[i - 1]["internal"])
            if i + 1 < n:
                nbr_items.extend(sigs[i + 1]["internal"])
            for w1, k1 in cur:
                for w2, k2 in nbr_items:
                    if not _same_stem(w1, w2) and k1 == k2:
                        found = True
                        break
                if found:
                    break
        if found:
            internal_bars += 1
    internal_rate = internal_bars / n

    # Cadence / pocket consistency
    med_syl = statistics.median(syls)
    med_wpl = statistics.median(wpl)
    syl_std = statistics.pstdev(syls) if n > 1 else 0.0
    too_short_lines = sum(1 for c in wpl if c < 3)
    too_long_lines = sum(1 for c in wpl if c > 15)

    # Diversity & cliché / slop
    distinct_lines = len({l.lower() for l in lines}) / n
    g3 = ngrams(ws, 3)
    distinct_3 = len(set(g3)) / len(g3) if g3 else 0.0
    g4 = ngrams(ws, 4)
    cliche_4 = sum(g in public4 for g in g4) / len(g4) if (g4 and public4) else 0.0

    low_text = text.lower()
    slop_hits = sum(1 for p in AI_SLOP_PHRASES if p in low_text)
    trope_hits = sum(1 for w in ws if w.strip("'") in RAP_BOT_TROPES)
    end_words = [s["end_word"] for s in sigs if s["end_word"]]
    end_word_dups = len(end_words) - len(set(end_words))

    # Privacy / memorization shield
    copy_span = longest_copy_span(ws, priv8, priv_docs) if (priv8 and priv_docs) else 0
    priv_name_hits = len({w for w in CAP_RE.findall(text) if private_names and w in private_names})

    # Topic relevance (soft signal: prompt words or thematic engagement, not forced title echo)
    title_ws = {w for w in words(prompt_title) if w not in STOP_WORDS and len(w) >= 3}
    title_overlap = sum(1 for w in title_ws if w in set(ws)) / len(title_ws) if title_ws else 0.0
    # Penalize lazily echoing the exact title as bare line 1 (e.g. "Rent due\n")
    lazy_title_line1 = bool(prompt_title and lines[0].lower().strip(".,!?") == prompt_title.lower().strip(".,!?"))

    # --- Composite RLVR Reward ---
    # Hard disqualifiers first (privacy + gross structural collapse)
    if copy_span >= 6 or priv_name_hits > 0:
        return {
            "valid": False,
            "reason": "privacy_leak",
            "reward": -2.5,
            "copy_span": copy_span,
            "priv_name_hits": priv_name_hits,
            "lines": n,
        }
    if bad_meta > 0:
        return {
            "valid": False,
            "reason": "format_meta",
            "reward": -1.5,
            "lines": n,
            "bad_meta": bad_meta,
        }
    if n < max(8, target_bars - 4) or n > target_bars + 4:
        return {
            "valid": False,
            "reason": "bar_count",
            "reward": -1.2 - 0.05 * abs(n - target_bars),
            "lines": n,
        }
    if distinct_lines < 0.80 or distinct_3 < 0.82:
        return {
            "valid": False,
            "reason": "repetition",
            "reward": -1.2,
            "lines": n,
            "distinct_lines": round(distinct_lines, 3),
            "distinct_3": round(distinct_3, 3),
        }

    # Exact bar count bonus (peak at target_bars = 16)
    bar_score = max(0.0, 1.0 - 0.25 * abs(n - target_bars))

    # Pocket cadence score: sweet spot 7-13 syllables/bar, tight variance, no stub/run-on lines
    if 6.5 <= med_syl <= 14.0:
        syl_center = 1.0 - abs(med_syl - 9.5) / 8.0
    else:
        syl_center = max(-0.5, 0.3 - 0.12 * min(abs(med_syl - 6.5), abs(med_syl - 14.0)))
    cadence_score = (
        0.55 * syl_center
        + 0.45 * max(0.0, 1.0 - max(0.0, syl_std - 2.2) / 5.0)
        - 0.12 * too_short_lines
        - 0.15 * too_long_lines
    )

    # Couplet-lock rate: fraction of AABB or ABAB pairs that actually rhyme cleanly
    # (prevents dropped couplets like "big / jump" or "plan / anomaly").
    aabb_hits = 0
    aabb_tot = max(1, n // 2)
    for k in range(0, n - 1, 2):
        s1, s2 = sigs[k], sigs[k + 1]
        if not _same_stem(s1["end_word"], s2["end_word"]):
            if (s1["perfect"] & s2["perfect"]) or ({x for x in s1["multi2"] if "|" not in x} & {x for x in s2["multi2"] if "|" not in x}):
                aabb_hits += 1
    abab_hits = 0
    abab_tot = max(1, n // 2)
    for k in range(0, n - 2, 4):
        for off in (0, 1):
            if k + off + 2 < n:
                s1, s2 = sigs[k + off], sigs[k + off + 2]
                if not _same_stem(s1["end_word"], s2["end_word"]):
                    if (s1["perfect"] & s2["perfect"]) or ({x for x in s1["multi2"] if "|" not in x} & {x for x in s2["multi2"] if "|" not in x}):
                        abab_hits += 1
    couplet_lock = max(aabb_hits / aabb_tot, abab_hits / abab_tot)

    # Rhyme craft score (strongly reward multisyllabic + mosaic 3-syl + couplet lock + internal)
    rhyme_score = (
        1.70 * min(rich_multi2, 0.85)
        + 0.85 * min(rich_multi3, 0.45)
        + 1.00 * min(cmu_multi, 0.70)
        + 0.55 * min(rich_end, 0.90)
        + 0.55 * couplet_lock
        + 0.50 * min(internal_rate, 0.75)
        - 0.40 * max(0.0, crutch_ratio - 0.30)
    )

    # Line-opener diversity: penalize starting >3 bars with the exact same 2-word opener
    from collections import Counter
    openers = Counter(" ".join(words(l)[:2]) for l in lines if len(words(l)) >= 2)
    max_opener_rep = max(openers.values(), default=0)
    opener_pen = 0.14 * max(0, max_opener_rep - 3)

    # Freshness / voice hygiene (penalize AI rap slop, generic rap-bot trope saturation, and repeated end words)
    trope_pen = 0.14 * max(0, trope_hits - 2)
    end_dup_pen = 0.18 * max(0, end_word_dups - 1)
    fresh_score = (
        0.35 * min(1.0, (distinct_3 - 0.82) / 0.15)
        - 3.5 * cliche_4
        - 0.35 * slop_hits
        - trope_pen
        - end_dup_pen
        - 0.15 * uhm_count
        - 0.10 * space_punct
        - opener_pen
        - (0.12 if lazy_title_line1 else 0.0)
        + 0.10 * min(1.0, title_overlap)
    )

    total = round(rhyme_score + 0.50 * cadence_score + 0.40 * bar_score + fresh_score, 4)

    return {
        "valid": True,
        "reward": total,
        "lines": n,
        "couplet_lock": round(couplet_lock, 4),
        "cmu_end_rhyme": round(cmu_end, 4),
        "cmu_multi_rhyme": round(cmu_multi, 4),
        "rich_end_rhyme": round(rich_end, 4),
        "rich_multi2": round(rich_multi2, 4),
        "rich_multi3": round(rich_multi3, 4),
        "internal_rhyme": round(internal_rate, 4),
        "crutch_ratio": round(crutch_ratio, 4),
        "med_syllables": round(med_syl, 2),
        "syl_std": round(syl_std, 2),
        "med_words": round(med_wpl, 2),
        "distinct_lines": round(distinct_lines, 4),
        "distinct_3": round(distinct_3, 4),
        "cliche_4gram": round(cliche_4, 4),
        "slop_hits": slop_hits,
        "trope_hits": trope_hits,
        "end_word_dups": end_word_dups,
        "copy_span": copy_span,
        "priv_name_hits": priv_name_hits,
    }


def extract_rhyme_blueprint(text: str, cmu: dict) -> str:
    """Deterministically build a compact phonetic <think> blueprint from a real verse.

    Used for Stage 1 Phonetic-Plan SFT so the model learns to plan its bar pocket,
    multisyllabic vowel chains, and rhyme structure before writing Bar 1.
    """
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    n = len(lines)
    if n == 0:
        return "Plan: 16 bars, tight multisyllabic couplets."
    syls = [line_syllables(l, cmu) for l in lines]
    med_syl = int(round(statistics.median(syls)))
    sigs = [line_rhyme_signatures(l, cmu) for l in lines]

    # Group bars by dominant phonetic vowel-tail pairs (in 4-bar quatrains)
    quatrain_notes: list[str] = []
    for start in range(0, min(n, 24), 4):
        chunk = sigs[start:start + 4]
        tails: list[str] = []
        for s in chunk:
            m2 = sorted(k for k in s["multi2"] if "|" not in k)
            if m2:
                tails.append(m2[0].replace(" ", "-"))
            elif s["assonance"]:
                tails.append(sorted(s["assonance"])[0])
        if tails:
            quatrain_notes.append(f"bars {start + 1}-{start + len(chunk)}: {' / '.join(tails)}")

    # Detect recurring vowel families across the whole verse
    counts: dict[str, int] = {}
    for s in sigs:
        for k in s["multi2"]:
            if "|" not in k:
                counts[k] = counts.get(k, 0) + 1
    top_chains = [k.replace(" ", "-") for k, c in sorted(counts.items(), key=lambda kv: -kv[1]) if c >= 2][:4]
    chain_str = ", ".join(top_chains) if top_chains else "varied multisyllabic pockets"
    body = "; ".join(quatrain_notes[:4])
    return (
        f"Structure: {n} bars, ~{med_syl} syllables/bar, tight voice.\n"
        f"Multi-vowel chains: {chain_str}.\n"
        f"Rhyme flow: {body}."
    )
