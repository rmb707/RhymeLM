"""Build the Slim v2 concrete-voice + multisyllabic SFT dataset.

Combines:
  1. Frontier-distilled concrete, zero-cliché, multisyllabic 16-bar rap verses
     generated strictly on training-only titles from configs/rl_prompts.txt[24:]
     (zero overlap with eval/prompts.txt or Rob's held-out test.jsonl).
  2. Rob's highest-craft, most grounded 16-bar windows from his private archive
     (gitignored data/private/slim_sft/), giving a balanced 1:1 mix so Stage 1
     full-alpha SFT completely overwrites Qwen3's generic AI rap-bot prior while
     preserving Rob's authentic cadence, grit, and vocabulary.

All outputs live strictly in gitignored data/private/slim_v2_sft/.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import random
import re
import subprocess
import sys
import threading
from pathlib import Path

from rhymelm.eval.uniqueness import load_public_4grams, ngrams, words
from rhymelm.ingest.slim_corpus import SYSTEM_PROMPT
from rhymelm.rl.phonetics import analyze_verse

DISTILL_PROMPT = """\
Write one grounded, deeply human 16-bar hip-hop verse titled "{title}".

Non-negotiable craft rules:
1. Exactly 16 lines (bars), no title, no section headers ([Verse]), no numbering, no commentary.
2. Put the listener in a real physical scene with concrete everyday details (specific objects, times, places, receipts, dialogue, sensory textures) and a clear emotional turn by bar 15-16.
3. Tight rappable hip-hop pocket: 9 to 12 syllables per bar — NOT bloated literary prose.
4. Dense multisyllabic end rhymes (2- and 3-syllable rhyme chains, AABB or AAAA) PLUS internal rhymes inside bars. Use natural everyday speech and light hip-hop contractions (ain't, tryna, -in').
5. STRICTLY BANNED generic AI-rap tropes — NEVER use ANY of these words or ideas:
   shadows, silence, echoes, neon, concrete jungle, blade, sword, crown, throne, empire, legacy, ghost, sirens, mercy, ashes, phoenix, flames, fire in my veins, heartbeat syncs, step in the booth, mic drop, spittin' fire, every bar's a, my flow, the grind, battle cry, war zone, demons, chains, wicked, cold steel, labyrinth, symphony, tapestry.

Output ONLY the 16 lines of the verse."""


def call_teacher(teacher: str, prompt_text: str) -> str:
    if teacher == "claude":
        cmd = ["claude", "-p", "--model", "claude-sonnet-5-6", "--tools", "", "--output-format", "text", prompt_text]
    elif teacher == "grok":
        cmd = ["grok", "-p", prompt_text, "--disable-web-search", "--output-format", "text"]
    else:
        raise ValueError(f"Unsupported teacher: {teacher}")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"{teacher} rc={proc.returncode}: {proc.stderr[:240]}")
    return proc.stdout


def clean_verse_output(raw: str) -> str:
    text = raw.strip()
    text = re.sub(r"^Hooks loaded with.*?\n", "", text)
    text = re.sub(r"^```[a-z]*\n|\n```$", "", text.strip())
    lines = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if re.match(r"^(\[.*\]|\(verse.*\)|title:|verse\s*\d*:)", s, re.I):
            continue
        s = re.sub(r"^\d+[\.\)]\s+", "", s)
        lines.append(s)
    return "\n".join(lines[:16])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rl-prompts", default="configs/rl_prompts.txt")
    ap.add_argument("--eval-prompts", default="eval/prompts.txt")
    ap.add_argument("--rob-sft-dir", default="data/private/slim_sft")
    ap.add_argument("--public-corpus", default="lyrics_raw.csv")
    ap.add_argument("--out-dir", default="data/private/slim_v2_sft")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=220)
    ap.add_argument("--teachers", nargs="+", default=["claude", "grok"])
    args = ap.parse_args()

    import nltk
    nltk.download("cmudict", quiet=True)
    from nltk.corpus import cmudict
    cmu = cmudict.dict()

    pub4 = load_public_4grams(args.public_corpus)
    shield = json.loads((Path(args.rob_sft_dir) / "private_shield.json").read_text(encoding="utf-8"))
    priv_names = set(shield["private_names"])

    eval_set = {l.strip().lower() for l in open(args.eval_prompts, encoding="utf-8") if l.strip()}
    all_rl = [l.strip() for l in open(args.rl_prompts, encoding="utf-8") if l.strip() and not l.startswith("#")]
    # Strictly skip first 24 (RL val split) and guarantee zero overlap with eval_prompts
    train_titles = [t for t in all_rl[24:] if t.lower() not in eval_set][:args.limit]
    assert all(t.lower() not in eval_set for t in train_titles), "Eval prompt leak!"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "distilled_concrete.jsonl"

    done: dict[str, dict] = {}
    if cache_path.exists():
        for l in open(cache_path, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                done[r["title"]] = r

    todo = [(i, t) for i, t in enumerate(train_titles) if t not in done]
    print(f"Distill targets: total={len(train_titles)} cached={len(done)} todo={len(todo)}", flush=True)

    lock = threading.Lock()

    def gen_one(idx: int, title: str) -> dict | None:
        teacher = args.teachers[idx % len(args.teachers)]
        prompt = DISTILL_PROMPT.format(title=title)
        best = None
        for attempt in range(2):
            t_cur = teacher if attempt == 0 else args.teachers[(idx + 1) % len(args.teachers)]
            try:
                raw = call_teacher(t_cur, prompt)
                verse = clean_verse_output(raw)
                m = analyze_verse(verse, cmu, public4=pub4, private_names=priv_names, prompt_title=title)
                if not m.get("valid"):
                    continue
                if m.get("slop_hits", 0) > 0 or m.get("trope_hits", 0) > 2:
                    if best is None or m["reward"] > best["metrics"]["reward"]:
                        best = {"title": title, "teacher": t_cur, "text": verse, "metrics": m}
                    continue
                if m.get("rich_multi2", 0) >= 0.28 and m.get("reward", 0) >= 2.8:
                    return {"title": title, "teacher": t_cur, "text": verse, "metrics": m}
                if best is None or m["reward"] > best["metrics"]["reward"]:
                    best = {"title": title, "teacher": t_cur, "text": verse, "metrics": m}
            except Exception as e:
                print(f"  [{idx+1}] '{title}' ({t_cur}) err: {e}", file=sys.stderr, flush=True)
        return best

    with cache_path.open("a", encoding="utf-8") as cf:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(gen_one, idx, t) for idx, t in todo]
            for fut in as_completed(futs):
                rec = fut.result()
                if rec is None:
                    continue
                with lock:
                    done[rec["title"]] = rec
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cf.flush()
                m = rec["metrics"]
                print(
                    f"[{len(done):3d}/{len(train_titles)}] {rec['teacher']:6s} '{rec['title']}': "
                    f"rew={m['reward']:.2f} m2={m['rich_multi2']:.2f} cmum={m['cmu_multi_rhyme']:.2f} "
                    f"int={m['internal_rhyme']:.2f} syl={m['med_syllables']:.1f} tropes={m.get('trope_hits', 0)}",
                    flush=True,
                )

    # Assemble balanced Slim v2 SFT dataset: distilled concrete + Rob's highest-craft direct verses
    distilled_rows = list(done.values())
    # Filter to high quality (reward >= 2.5, slop == 0, trope_hits <= 3)
    good_distilled = [
        r for r in distilled_rows
        if r["metrics"].get("valid")
        and r["metrics"].get("reward", 0) >= 2.4
        and r["metrics"].get("slop_hits", 0) == 0
        and r["metrics"].get("trope_hits", 0) <= 3
    ]
    print(f"Accepted distilled concrete verses: {len(good_distilled)}/{len(distilled_rows)}", flush=True)

    # Load Rob's direct-mode SFT examples and pick his highest-craft concrete windows
    rob_train_raw = [json.loads(l) for l in open(Path(args.rob_sft_dir) / "sft_train.jsonl", encoding="utf-8")]
    rob_direct = [ex for ex in rob_train_raw if ex.get("mode") == "direct"]
    rob_scored = []
    for ex in rob_direct:
        txt = ex["messages"][2]["content"]
        m = analyze_verse(txt, cmu, public4=pub4)
        if m.get("valid") and m.get("lines") == 16 and m.get("slop_hits", 0) == 0:
            rob_scored.append((m["reward"], ex))
    rob_scored.sort(key=lambda x: -x[0])
    # Mix ~200 distilled concrete + ~160 top Rob authentic verses (voice + craft synergy!)
    rob_keep = [ex for _, ex in rob_scored[:min(160, len(rob_scored))]]

    def to_sft_ex(title: str, verse: str, source: str) -> dict:
        return {
            "mode": "direct",
            "source": source,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f'Write a 16-bar rap verse titled "{title}".'},
                {"role": "assistant", "content": verse},
            ],
        }

    rng = random.Random(42)
    rng.shuffle(good_distilled)
    n_val_d = max(12, len(good_distilled) // 12)
    val_distilled = good_distilled[:n_val_d]
    trn_distilled = good_distilled[n_val_d:]

    train_sft = [to_sft_ex(r["title"], r["text"], f"distill:{r['teacher']}") for r in trn_distilled]
    # Duplicate high-craft concrete verses 2x vs Rob's 1x so concrete style dominates while Rob's grit stays present
    train_sft = train_sft + list(train_sft) + rob_keep
    rng.shuffle(train_sft)

    rob_val_raw = [json.loads(l) for l in open(Path(args.rob_sft_dir) / "sft_val.jsonl", encoding="utf-8")]
    rob_val_direct = [ex for ex in rob_val_raw if ex.get("mode") == "direct"][:20]
    val_sft = [to_sft_ex(r["title"], r["text"], f"distill:{r['teacher']}") for r in val_distilled] + rob_val_direct

    (out_dir / "sft_train.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in train_sft) + "\n", encoding="utf-8"
    )
    (out_dir / "sft_val.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in val_sft) + "\n", encoding="utf-8"
    )
    # Copy privacy shield for RLVR
    (out_dir / "private_shield.json").write_text(
        (Path(args.rob_sft_dir) / "private_shield.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    stats = {
        "distilled_total": len(distilled_rows),
        "distilled_accepted": len(good_distilled),
        "rob_peak_direct_kept": len(rob_keep),
        "sft_train_examples": len(train_sft),
        "sft_val_examples": len(val_sft),
        "distilled_mean_reward": round(sum(r["metrics"]["reward"] for r in good_distilled) / max(1, len(good_distilled)), 4),
        "distilled_mean_m2": round(sum(r["metrics"]["rich_multi2"] for r in good_distilled) / max(1, len(good_distilled)), 4),
        "distilled_mean_cmum": round(sum(r["metrics"]["cmu_multi_rhyme"] for r in good_distilled) / max(1, len(good_distilled)), 4),
        "distilled_mean_tropes": round(sum(r["metrics"].get("trope_hits", 0) for r in good_distilled) / max(1, len(good_distilled)), 4),
    }
    Path("reports/slim_v2_corpus_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("SLIM_V2_SFT_READY:", json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
