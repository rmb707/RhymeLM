"""Build Slim's peak-curated, topic-aligned SFT dataset and privacy shield from Rob's 20-year lyrics.

Upgrades over v1 raw ingest:
  1. Strips chorus/hook markup (X2, (x2), [Verse], [Chorus]) and formatting noise.
  2. Filters to Rob's PEAK high-craft verses (no filler "uhm", no line loops,
     dense multisyllabic/end rhymes, tight hip-hop pocket >= 6.5 syl/bar).
  3. Fixes title-topic alignment via corpus TF-IDF keywords so arbitrary Apple Notes
     filenames ("Track 17", "Aye — 263", "Yo") never train the model to ignore the
     user's prompt topic.
  4. Preserves the exact test.jsonl / val.jsonl document split for apples-to-apples eval.

All lyric files go strictly under gitignored data/private/slim_sft/.
Only aggregate counts are written to reports/slim_corpus_stats.json.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

from rhymelm.eval.publish_samples import private_names
from rhymelm.eval.uniqueness import ngrams, words
from rhymelm.ingest.build_corpus import redact
from rhymelm.ingest.obsidian import SMART
from rhymelm.rl.phonetics import STOP_WORDS, analyze_verse, extract_rhyme_blueprint

SYSTEM_PROMPT = (
    "You are Slim, a grounded hip-hop lyricist writing original 16-bar rap verses. "
    "Put the listener in a real physical scene with concrete everyday details (specific objects, "
    "times, places, receipts, dialogue) and tight multisyllabic AABB couplets (9-12 syllables per bar) "
    "with internal rhymes. Never use generic rap clichés (shadows, silence, echoes, blade, crown, "
    "throne, sirens, cold steel, grind, legacy, empire, ghost, ashes, chains, demons, flames, "
    "heartbeat syncs, spittin' fire, my flow, step in the booth). Output ONLY 16 lines with no "
    "title, headers, numbering, or commentary."
)

GENERIC_TITLE_RE = re.compile(
    r"^(track\s*\d+|new\s*note|untitled|note|rap|verse|freestyle|aye|yo|yuh|yeah|yea|"
    r"look|uhm|hmm|mm|ahh|huh|ass+|idk|test|beat|type\s*beat|https?|free\b|\d+)",
    re.I,
)

SECTION_MARKER_RE = re.compile(
    r"^(?:\(?x\s*\d+\)?|\[[^\]]{1,40}\]|(?:verse|chorus|hook|bridge|intro|outro)\s*\d*:?)$",
    re.I,
)

TOPIC_STOP = STOP_WORDS | {
    "im", "i'm", "dont", "don't", "aint", "ain't", "cant", "can't", "wont", "won't",
    "yeah", "yea", "yo", "uh", "uhh", "uhm", "shit", "fuck", "fuckin", "fucking",
    "bitch", "bitches", "nigga", "niggas", "bro", "man", "like", "know", "got",
    "get", "gotta", "gonna", "wanna", "tryna", "cause", "cuz", "just", "really",
    "never", "always", "every", "thing", "things", "something", "nothing", "make",
    "made", "take", "took", "come", "came", "back", "right", "look", "feel", "felt",
    "said", "say", "tell", "told", "keep", "kept", "need", "want", "see", "seen",
    "been", "being", "even", "still", "more", "most", "much", "very", "here", "there",
    "when", "where", "what", "why", "how", "who", "they", "them", "their", "then",
    "than", "that", "that's", "this", "with", "from", "into", "over", "down", "away",
    "around", "through", "about", "could", "would", "should", "might", "gotta",
}


def clean_lyric_text(text: str) -> str:
    """Fix punctuation/whitespace noise and strip section markers while preserving slang/voice."""
    text = unicodedata.normalize("NFKC", text).translate(SMART)
    text, _ = redact(text)
    cleaned_lines: list[str] = []
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if re.match(r"^(https?://|www\.|[-=_*]{3,}$)", ln, re.I):
            continue
        if SECTION_MARKER_RE.fullmatch(ln):
            continue
        # Strip inline repeat markers like "(x2)" or "x2" at end of line
        ln = re.sub(r"\s*\(?x\s*\d+\)?\s*$", "", ln, flags=re.I).strip()
        ln = re.sub(r"\s+([,.;!?])", r"\1", ln)
        ln = re.sub(r"\s{2,}", " ", ln)
        if not ln or re.fullmatch(r"\[?\d{1,2}:\d{2}(?::\d{2})?\]?", ln):
            continue
        cleaned_lines.append(ln)
    return "\n".join(cleaned_lines)


def compute_idf(docs: list[dict]) -> dict[str, float]:
    df: Counter[str] = Counter()
    n = max(1, len(docs))
    for d in docs:
        ws = {w for w in words(d["text"]) if len(w) >= 4 and w not in TOPIC_STOP and w.isalpha()}
        for w in ws:
            df[w] += 1
    return {w: math.log((n + 1) / (c + 1)) + 1.0 for w, c in df.items()}


def extract_topic_prompt(title: str, verse: str, idf: dict[str, float], priv_names: set[str], n_bars: int, idx: int) -> str:
    """Build a topic-aligned user prompt so the model always attends closely to the prompt."""
    clean_title = re.sub(r"\s*[—–-]\s*\d+\s*$", "", (title or "").strip()).strip()
    title_ws = [w for w in words(clean_title) if len(w) >= 3 and w not in TOPIC_STOP]
    verse_set = set(words(verse))

    # Keep original song title only when it is non-generic, non-private, and echoed in the verse
    title_has_priv = any(w.capitalize() in priv_names for w in title_ws)
    good_title = (
        bool(clean_title)
        and 3 <= len(clean_title) <= 38
        and not GENERIC_TITLE_RE.match(clean_title)
        and not title_has_priv
        and any(w in verse_set for w in title_ws)
    )

    # Extract top 3 TF-IDF thematic keywords from the verse itself (excluding private names)
    tf = Counter(
        w for w in words(verse)
        if len(w) >= 4 and w not in TOPIC_STOP and w.isalpha() and w.capitalize() not in priv_names
    )
    ranked = sorted(tf.items(), key=lambda kv: -(kv[1] * idf.get(kv[0], 1.0)))
    kws = [w for w, _ in ranked[:3]]

    if good_title and kws:
        templates = [
            f'Write a {n_bars}-bar rap verse titled "{clean_title}" touching on {", ".join(kws[:2])}.',
            f'Write a {n_bars}-bar rap verse titled "{clean_title}".',
        ]
        return templates[idx % len(templates)]
    if good_title:
        return f'Write a {n_bars}-bar rap verse titled "{clean_title}".'
    if len(kws) >= 2:
        theme = " / ".join(w.title() for w in kws[:2])
        templates = [
            f'Write a {n_bars}-bar rap verse titled "{theme}".',
            f'Write a {n_bars}-bar rap verse about {", ".join(kws)}.',
            f'Drop {n_bars} bars centered on {kws[0]} and {kws[1]}.',
        ]
        return templates[idx % len(templates)]
    return f"Write a {n_bars}-bar rap verse with multisyllabic rhymes."


def slice_peak_windows(doc: dict, cmu: dict) -> list[dict]:
    """Extract only high-craft, non-repetitive, dense-rhyme 12-to-16-bar verse windows."""
    lines = [l.strip() for l in doc["text"].splitlines() if l.strip()]
    if len(lines) < 12:
        return []
    step = 16 if len(lines) >= 32 else 12
    cands = []
    for start in range(0, max(1, len(lines) - 11), step):
        sl = lines[start:start + 16]
        if len(sl) < 12:
            continue
        vtext = "\n".join(sl)
        ws = words(vtext)
        uhm = sum(1 for w in ws if w in ("uhm", "umm", "um"))
        if uhm > 0:
            continue
        m = analyze_verse(vtext, cmu, target_bars=len(sl))
        if not m.get("valid"):
            continue
        if (
            m["distinct_lines"] >= 0.87
            and m["distinct_3"] >= 0.87
            and m["med_syllables"] >= 6.5
            and (m["rich_multi2"] + m["rich_end_rhyme"]) >= 0.45
        ):
            cands.append((m["reward"], len(sl), vtext))

    # Cap at top 4 windows per super-long doc so no single note dominates
    cands.sort(key=lambda x: -x[0])
    out = []
    for idx, (rew, n_bars, vtext) in enumerate(cands[:4]):
        out.append({
            "id": f"{doc['id']}-w{idx}",
            "parent_id": doc["id"],
            "title": doc["title"],
            "n_bars": n_bars,
            "reward": rew,
            "text": vtext,
        })
    return out


def make_sft_example(
    user_msg: str,
    verse: str,
    cmu: dict,
    include_think: bool,
    n_bars: int = 16,
) -> dict:
    if include_think:
        bp = extract_rhyme_blueprint(verse, cmu)
        assistant_msg = f"<think>\n{bp}\n</think>\n{verse}"
    else:
        assistant_msg = verse
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ],
        "mode": "think" if include_think else "direct",
        "n_bars": n_bars,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus-dir", default="data/private/corpus")
    ap.add_argument("--public-corpus", default="lyrics_raw.csv")
    ap.add_argument("--out-dir", default="data/private/slim_sft")
    ap.add_argument("--stats-out", default="reports/slim_corpus_stats.json")
    args = ap.parse_args()

    import nltk
    nltk.download("cmudict", quiet=True)
    nltk.download("words", quiet=True)
    from nltk.corpus import cmudict
    cmu = cmudict.dict()

    cdir = Path(args.corpus_dir)
    splits = {}
    for s in ("train", "val", "test"):
        rows = [json.loads(l) for l in open(cdir / f"{s}.jsonl", encoding="utf-8")]
        for r in rows:
            r["text"] = clean_lyric_text(r["text"])
        splits[s] = [r for r in rows if len(words(r["text"])) >= 12]

    priv_names = set(private_names(cdir, args.public_corpus))
    idf = compute_idf(splits["train"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_counts = {}
    for split_name in ("train", "val"):
        examples: list[dict] = []
        rewards: list[float] = []
        idx = 0
        for doc in splits[split_name]:
            wins = slice_peak_windows(doc, cmu)
            for w in wins:
                user_msg = extract_topic_prompt(w["title"], w["text"], idf, priv_names, w["n_bars"], idx)
                rewards.append(w["reward"])
                # Balanced 50/50 think + direct examples (or every window in think + every 2nd direct)
                examples.append(make_sft_example(user_msg, w["text"], cmu, True, w["n_bars"]))
                idx += 1
                if idx % 2 == 0:
                    examples.append(make_sft_example(user_msg, w["text"], cmu, False, w["n_bars"]))
                    idx += 1

        out_path = out_dir / f"sft_{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        sft_counts[split_name] = {
            "examples": len(examples),
            "think": sum(1 for e in examples if e["mode"] == "think"),
            "direct": sum(1 for e in examples if e["mode"] == "direct"),
            "exact_16bar": sum(1 for e in examples if e["n_bars"] == 16),
            "mean_window_reward": round(statistics.mean(rewards), 4) if rewards else 0.0,
        }

    all_priv_docs = [words(d["text"]) for s in ("train", "val", "test") for d in splits[s]]
    priv_6 = sorted({" ".join(g) for d in all_priv_docs for g in ngrams(d, 6)})
    shield = {
        "n_docs": len(all_priv_docs),
        "n_6grams": len(priv_6),
        "n_private_names": len(priv_names),
        "private_6grams": priv_6,
        "private_names": sorted(priv_names),
    }
    (out_dir / "private_shield.json").write_text(json.dumps(shield), encoding="utf-8")

    test_slices = []
    for d in splits["test"]:
        if d.get("kind") == "lyrics":
            ls = [x.strip() for x in d["text"].splitlines() if x.strip()]
            if len(ls) >= 16:
                test_slices.append(analyze_verse("\n".join(ls[:16]), cmu, target_bars=16))
    valid_test = [m for m in test_slices if m.get("valid")]
    avg = lambda k: round(statistics.mean(m[k] for m in valid_test), 4) if valid_test else 0.0

    stats = {
        "curation": "peak_high_craft_v2",
        "sources": {
            "obsidian_train_docs": len(splits["train"]),
            "val_docs": len(splits["val"]),
            "test_docs": len(splits["test"]),
            "total_train_words": sum(len(words(d["text"])) for d in splits["train"]),
        },
        "sft": sft_counts,
        "privacy_shield": {
            "docs_indexed": len(all_priv_docs),
            "unique_6grams": len(priv_6),
            "private_proper_nouns": len(priv_names),
        },
        "rob_heldout_16bar": {
            "docs": len(valid_test),
            "cmu_end_rhyme": avg("cmu_end_rhyme"),
            "cmu_multi_rhyme": avg("cmu_multi_rhyme"),
            "rich_end_rhyme": avg("rich_end_rhyme"),
            "rich_multi2": avg("rich_multi2"),
            "rich_multi3": avg("rich_multi3"),
            "internal_rhyme": avg("internal_rhyme"),
            "med_syllables": avg("med_syllables"),
            "reward": avg("reward"),
        },
    }
    Path(args.stats_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.stats_out).write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
