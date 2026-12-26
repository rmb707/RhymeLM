"""Run blind multi-family judge panel over a shuffled judge_panel packet.

Reads reports/judging/<round>/packet.jsonl (anonymous letters only — never sees
system names) and writes reports/judging/<round>/votes-<judge>.jsonl.

Supported judges:
  - local-coder       (local Muse Glimmer 1.5 30B via `local-llm ask`)
  - claude-sonnet-5-6 (Anthropic Claude Sonnet 5.6 via `claude -p --model claude-sonnet-5-6 --tools ""`)
  - codex-gpt-6.1-sol (OpenAI Codex GPT-6.1-Sol via `codex exec -m gpt-6.1-sol`)
  - grok              (xAI Grok via `grok -p`)

Usage:
    python -m rhymelm.eval.run_judges --round r2 --judge local-coder --workers 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import re
import subprocess
import sys
import threading
from pathlib import Path

PROMPT_TMPL = """\
You are judging anonymous 16-bar hip-hop verses written for the song title "{prompt}".
Rank ALL letters ({letters}) from BEST to WORST on two separate criteria:
  1. originality: fresh lived imagery, distinct human voice, unexpected angles (penalize generic AI rap clichés like neon lights/concrete jungle/shadows whisper).
  2. craft: multisyllabic rhymes, internal rhymes, rhythmic pocket/cadence, consistent couplets, coherent arc from bar 1 to bar 16.

Return ONLY one single-line JSON object with exact keys:
{{"prompt": "{prompt}", "originality": [...], "craft": [...], "note": "<one short sentence>"}}
Every letter in [{letters}] must appear ONCE in both "originality" and "craft".

Verses:
{verses_block}
"""


def extract_json(raw: str) -> dict | None:
    text = raw.strip()
    # Strip markdown fences or think blocks if present
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    for m in re.finditer(r"\{[^{}]*\"originality\"[^{}]*\"craft\"[^{}]*\}", text, re.S):
        try:
            return json.loads(m.group(0))
        except Exception:
            continue
    # Fallback: parse last brace block
    start = text.rfind("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except Exception:
            return None
    return None


def call_judge(judge: str, prompt_text: str) -> str:
    if judge == "local-coder":
        cmd = ["local-llm", "ask", "--model", "local-coder", "--think", "low", prompt_text]
    elif judge == "grok":
        cmd = ["grok", "-p", prompt_text, "--disable-web-search", "--output-format", "text"]
    elif judge in ("claude-sonnet-5-6", "claude-opus-5-6"):
        cmd = [
            "claude", "-p", "--model", judge,
            "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
            "--tools", "", "--output-format", "text", prompt_text,
        ]
    elif judge == "codex-gpt-6.1-sol":
        cmd = ["codex", "-a", "never", "exec", "--ephemeral", "-s", "read-only", "-m", "gpt-6.1-sol", "--skip-git-repo-check", prompt_text]
    else:
        raise ValueError(f"Unsupported judge: {judge}")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"{judge} failed ({proc.returncode}): {proc.stderr[:300]}")
    return proc.stdout


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--round", required=True)
    ap.add_argument(
        "--judge",
        required=True,
        choices=["local-coder", "grok", "claude-sonnet-5-6", "claude-opus-5-6", "codex-gpt-6.1-sol"],
    )
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    pub = Path("reports/judging") / args.round
    packet = [json.loads(l) for l in open(pub / "packet.jsonl", encoding="utf-8") if l.strip()]
    if args.limit:
        packet = packet[:args.limit]

    out_path = pub / f"votes-{args.judge}.jsonl"
    done = set()
    if out_path.exists():
        for l in open(out_path, encoding="utf-8"):
            if l.strip():
                done.add(json.loads(l)["prompt"])

    todo = [(i, item) for i, item in enumerate(packet, 1) if item["prompt"] not in done]
    lock = threading.Lock()

    def judge_one(idx: int, item: dict) -> tuple[int, str, dict | None]:
        prompt = item["prompt"]
        letters = sorted(item["verses"].keys())
        verses_block = "\n\n".join(f"=== {L} ===\n{item['verses'][L]}" for L in letters)
        jp = PROMPT_TMPL.format(
            prompt=prompt,
            letters=", ".join(f'"{L}"' for L in letters),
            verses_block=verses_block,
        )
        for attempt in range(2):
            try:
                raw = call_judge(args.judge, jp)
                cand = extract_json(raw)
                if (
                    cand
                    and sorted(cand.get("originality", [])) == letters
                    and sorted(cand.get("craft", [])) == letters
                ):
                    return idx, prompt, {
                        "prompt": prompt,
                        "originality": cand["originality"],
                        "craft": cand["craft"],
                        "note": str(cand.get("note", ""))[:240],
                    }
            except Exception as e:
                print(f"  [{idx}/{len(packet)}] {prompt} attempt {attempt + 1} err: {e}", file=sys.stderr, flush=True)
        return idx, prompt, None

    with out_path.open("a", encoding="utf-8") as f:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(judge_one, idx, item) for idx, item in todo]
            for fut in as_completed(futs):
                idx, prompt, vote = fut.result()
                if vote is None:
                    print(f"  [{idx}/{len(packet)}] SKIPPED {prompt} (invalid JSON after 2 tries)", file=sys.stderr, flush=True)
                    continue
                with lock:
                    f.write(json.dumps(vote, ensure_ascii=False) + "\n")
                    f.flush()
                print(f"[{idx}/{len(packet)}] {args.judge} judged '{prompt}': orig[0]={vote['originality'][0]} craft[0]={vote['craft'][0]}", flush=True)


if __name__ == "__main__":
    main()
