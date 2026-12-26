"""Generate Slim v1 benchmark receipts and combined scoreboard across all systems.

Compares Slim (base -> SFT -> RLVR think & direct) against:
  - Nov 11 RhymeLM baselines (v1, v2, v3-dpo, v3-guided, v3-guided32, qwen3-8b-base)
  - Frontier models (claude-opus-5.5, codex-gpt-6.1-sol, grok-4.7)
  - Rob's held-out 20-year lyrics (aggregate numbers only; zero text published)

Writes:
  receipts/slim_benchmarks.json   full side-by-side table (CMU + rich phonetics + leak counts)
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
from pathlib import Path

from rhymelm.eval.uniqueness import load_public_4grams, score as uniqueness_score, reference_row
from rhymelm.rl.phonetics import analyze_verse


def rich_summary(sample_file: Path, cmu: dict, pub4: set[tuple]) -> tuple[str, dict]:
    rows = [json.loads(l) for l in open(sample_file, encoding="utf-8") if l.strip()]
    sys_name = rows[0]["system"] if rows else sample_file.stem
    ms = [analyze_verse(r["text"], cmu, public4=pub4, prompt_title=r.get("prompt", "")) for r in rows]
    valid = [m for m in ms if m.get("valid")]
    avg = lambda k: round(statistics.mean(m[k] for m in valid), 4) if valid else 0.0
    return sys_name, {
        "valid_16bar": f"{len(valid)}/{len(ms)}",
        "valid_rate": round(len(valid) / max(1, len(ms)), 4),
        "reward": avg("reward"),
        "cmu_end_rhyme": avg("cmu_end_rhyme"),
        "cmu_multi_rhyme": avg("cmu_multi_rhyme"),
        "rich_end_rhyme": avg("rich_end_rhyme"),
        "rich_multi2": avg("rich_multi2"),
        "rich_multi3": avg("rich_multi3"),
        "internal_rhyme": avg("internal_rhyme"),
        "med_syllables": avg("med_syllables"),
        "slop_hits": avg("slop_hits"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--samples", nargs="+", default=["reports/samples/*.jsonl"])
    ap.add_argument("--public-corpus", default="lyrics_raw.csv")
    ap.add_argument("--private-corpus", default="data/private/corpus/train.jsonl")
    ap.add_argument("--reference", default="data/private/corpus/test.jsonl")
    ap.add_argument("--out", default="receipts/slim_benchmarks.json")
    args = ap.parse_args()

    import nltk
    nltk.download("cmudict", quiet=True)
    from nltk.corpus import cmudict
    cmu = cmudict.dict()

    files = sorted({f for pat in args.samples for f in glob.glob(pat)})
    priv = args.private_corpus if Path(args.private_corpus).exists() else None
    uniq = uniqueness_score(files, args.public_corpus, priv, leak_span=8)
    if args.reference and Path(args.reference).exists():
        uniq["reference"] = reference_row(args.reference, args.public_corpus)
        uniq["reference"]["name"] = "rob-heldout"

    pub4 = load_public_4grams(args.public_corpus)
    rich = {}
    for f in files:
        name, stats = rich_summary(Path(f), cmu, pub4)
        rich[name] = stats

    if args.reference and Path(args.reference).exists():
        ref_docs = [json.loads(l) for l in open(args.reference, encoding="utf-8") if json.loads(l).get("kind") == "lyrics"]
        ms = []
        for d in ref_docs:
            ls = [x.strip() for x in d["text"].splitlines() if x.strip()]
            if len(ls) >= 16:
                ms.append(analyze_verse("\n".join(ls[:16]), cmu, public4=pub4, prompt_title=d.get("title", "")))
        valid = [m for m in ms if m.get("valid")]
        avg = lambda k: round(statistics.mean(m[k] for m in valid), 4) if valid else 0.0
        rich["rob-heldout (16-bar)"] = {
            "valid_16bar": f"{len(valid)}/{len(ms)}",
            "valid_rate": round(len(valid) / max(1, len(ms)), 4),
            "reward": avg("reward"),
            "cmu_end_rhyme": avg("cmu_end_rhyme"),
            "cmu_multi_rhyme": avg("cmu_multi_rhyme"),
            "rich_end_rhyme": avg("rich_end_rhyme"),
            "rich_multi2": avg("rich_multi2"),
            "rich_multi3": avg("rich_multi3"),
            "internal_rhyme": avg("internal_rhyme"),
            "med_syllables": avg("med_syllables"),
            "slop_hits": avg("slop_hits"),
        }

    out = {"uniqueness": uniq, "phonetics": rich}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"{'system':28} {'valid':>6} {'rew':>6} {'cmu_m':>6} {'m2':>6} {'m3':>6} {'int':>6} {'end':>6} {'xsim':>6} {'copy':>5}")
    for name in sorted(rich, key=lambda k: -rich[k]["reward"]):
        r = rich[name]
        u = uniq["systems"].get(name, {})
        print(
            f"{name:28} {r['valid_16bar']:>6} {r['reward']:6.3f} {r['cmu_multi_rhyme']:6.3f} "
            f"{r['rich_multi2']:6.3f} {r['rich_multi3']:6.3f} {r['internal_rhyme']:6.3f} "
            f"{r['rich_end_rhyme']:6.3f} {u.get('cross_model_sim', 0.0):6.4f} {u.get('copy_span_max', 0):5}"
        )


if __name__ == "__main__":
    main()
