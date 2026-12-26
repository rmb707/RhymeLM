"""Slim CLI: generate 16-bar rap verses locally via llama.cpp GGUF or Hugging Face.

Examples:
    python -m rhymelm.cli.slim "Graveyard Shift" --gguf checkpoints/slim-v2/slim-v2-qwen3-8b-q4_k_m.gguf
    python -m rhymelm.cli.slim "Paper Trail" --gguf checkpoints/slim-v2/slim-v2-qwen3-8b-q4_k_m.gguf --mode direct --score
    python -m rhymelm.cli.slim "Cold Case" --hf checkpoints/slim/merged_bf16 --show-think
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from rhymelm.ingest.slim_corpus import SYSTEM_PROMPT
from rhymelm.rl.train_slim import clean_generated_verse, parse_think_and_verse


LLAMA_STATS_RE = re.compile(r"\[\s*Prompt:\s*([\d.]+)\s*t/s\s*\|\s*Generation:\s*([\d.]+)\s*t/s\s*\]")


def extract_llama_cli_response(stdout: str, user_msg: str) -> tuple[str, float | None]:
    """Strip llama-cli banner/prompt echo/footer and extract measured gen tok/s."""
    gen_tps = None
    m = LLAMA_STATS_RE.search(stdout)
    if m:
        gen_tps = float(m.group(2))
    text = stdout
    marker = f"> {user_msg}"
    if marker in text:
        text = text.split(marker, 1)[1]
    if "[ Prompt:" in text:
        text = text.split("[ Prompt:", 1)[0]
    text = re.sub(r"\n?Exiting\.\.\.\s*$", "", text.strip())
    return text.strip(), gen_tps


def find_llama_cli(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    for cand in ("llama-cli", "/opt/homebrew/bin/llama-cli", "/usr/local/bin/llama-cli"):
        found = shutil.which(cand) or (cand if Path(cand).exists() else None)
        if found:
            return found
    raise FileNotFoundError(
        "llama-cli not found on PATH. Install llama.cpp (`brew install llama.cpp`) or pass --llama-bin."
    )


def generate_gguf(
    gguf_path: Path,
    title: str,
    mode: str = "direct",
    temperature: float = 0.85,
    top_p: float = 0.92,
    max_tokens: int = 320,
    seed: int | None = None,
    llama_bin: str | None = None,
    extra_prompt: str = "",
) -> dict:
    if not gguf_path.exists():
        raise FileNotFoundError(f"GGUF file not found: {gguf_path}")
    exe = find_llama_cli(llama_bin)
    user_msg = f'Write a 16-bar rap verse titled "{title}".'
    if extra_prompt:
        user_msg += f" {extra_prompt.strip()}"

    cmd = [
        exe,
        "-m", str(gguf_path),
        "-sys", SYSTEM_PROMPT,
        "-p", user_msg,
        "-n", str(max_tokens),
        "--temp", str(temperature),
        "--top-p", str(top_p),
        "--repeat-penalty", "1.08",
        "--single-turn",
        "--simple-io",
        "--no-display-prompt",
        "--log-disable",
    ]
    if seed is not None:
        cmd.extend(["-s", str(seed)])
    if mode == "direct":
        cmd.extend(["--reasoning", "off", "--reasoning-budget", "0"])

    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    elapsed = round(time.time() - t0, 2)
    raw, gen_tps = extract_llama_cli_response(proc.stdout, user_msg)
    think, verse, _ = parse_think_and_verse(raw)
    verse = clean_generated_verse(verse, max_bars=18)
    res = {
        "title": title,
        "mode": mode,
        "backend": "llama.cpp",
        "model": str(gguf_path),
        "seconds": elapsed,
        "think": think,
        "verse": verse,
    }
    if gen_tps is not None:
        res["tok_per_sec"] = gen_tps
    return res


def generate_hf(
    model_path: str,
    title: str,
    mode: str = "think",
    temperature: float = 0.85,
    top_p: float = 0.92,
    max_tokens: int = 440,
    seed: int | None = None,
    extra_prompt: str = "",
) -> dict:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed

    if seed is not None:
        set_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    kwargs = {"dtype": dtype, "trust_remote_code": True}
    if getattr(cfg, "model_type", "") == "qwen3_5":
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_path, **kwargs).to(device).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs).to(device).eval()

    user_msg = f'Write a 16-bar rap verse titled "{title}".'
    if extra_prompt:
        user_msg += f" {extra_prompt.strip()}"
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]
    enable_think = mode == "think"
    try:
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_think)
    except TypeError:
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if enable_think and not prompt.rstrip().endswith("<think>"):
        prompt += "<think>\n"

    enc = tok(prompt, return_tensors="pt").to(device)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **enc, do_sample=True, max_new_tokens=max_tokens,
            temperature=temperature, top_p=top_p,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
    elapsed = round(time.time() - t0, 2)
    gen_ids = out[0, enc["input_ids"].shape[1]:]
    raw = tok.decode(gen_ids, skip_special_tokens=True)
    think, verse, _ = parse_think_and_verse(raw)
    verse = clean_generated_verse(verse, max_bars=18)
    return {
        "title": title,
        "mode": mode,
        "backend": f"transformers:{device}",
        "model": model_path,
        "seconds": elapsed,
        "tokens": int(gen_ids.shape[0]),
        "tok_per_sec": round(int(gen_ids.shape[0]) / max(0.01, elapsed), 1),
        "think": think,
        "verse": verse,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Slim: local 16-bar rap lyricist CLI")
    ap.add_argument("title", help="Song title or topic")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--gguf", type=Path, help="Path to local Slim .gguf file")
    src.add_argument("--hf", help="Path or Hugging Face repo ID for merged Slim model")
    ap.add_argument("--mode", choices=["direct", "think"], default="direct")
    ap.add_argument("--direction", default="", help="Optional rhyme scheme or vibe hint")
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--top-p", type=float, default=0.92)
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--llama-bin", default=None)
    ap.add_argument("--show-think", action="store_true")
    ap.add_argument("--score", action="store_true", help="Print phonetic & cadence diagnostics")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.gguf:
        res = generate_gguf(
            args.gguf, args.title, mode=args.mode, temperature=args.temperature,
            top_p=args.top_p, max_tokens=args.max_tokens, seed=args.seed,
            llama_bin=args.llama_bin, extra_prompt=args.direction,
        )
    else:
        res = generate_hf(
            args.hf, args.title, mode=args.mode, temperature=args.temperature,
            top_p=args.top_p, max_tokens=args.max_tokens, seed=args.seed,
            extra_prompt=args.direction,
        )

    if args.score:
        import nltk
        nltk.download("cmudict", quiet=True)
        from nltk.corpus import cmudict
        from rhymelm.rl.phonetics import analyze_verse
        res["score"] = analyze_verse(res["verse"], cmudict.dict(), prompt_title=args.title)

    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    if args.show_think and res.get("think"):
        print(f"[plan]\n{res['think']}\n")
    print(res["verse"])
    if args.score:
        s = res["score"]
        print(
            f"\n--- slim metrics ({res['seconds']}s) ---\n"
            f"bars={s.get('lines')}  end={s.get('cmu_end_rhyme')}  multi2={s.get('rich_multi2')}  "
            f"multi3={s.get('rich_multi3')}  cmu_multi={s.get('cmu_multi_rhyme')}  internal={s.get('internal_rhyme')}  "
            f"slop={s.get('slop_hits')}  tropes={s.get('trope_hits')}  med_syl={s.get('med_syllables')}  reward={s.get('reward')}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
