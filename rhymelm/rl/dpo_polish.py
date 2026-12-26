"""Stage 3 Judge-Guided On-Policy DPO Polish for Slim v2.

Three clean subcommands:
  1. sample  (Colab GPU): generate K rollouts per prompt on training-only titles
             from the Stage 2 RLVR checkpoint (zero overlap with eval/prompts.txt).
  2. judge   (Mac): blindly pick (chosen, rejected) from each prompt's own valid
             candidates using a concrete-imagery + craft rubric judge.
  3. train   (Colab GPU): run on-policy DPO (exact frozen pi_ref via PEFT
             disable_adapter()) + lossless FP16 CPU merge + 30-prompt eval +
             30-probe adversarial privacy audit.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import json
import math
import random
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

from rhymelm.eval.uniqueness import load_public_4grams
from rhymelm.ingest.slim_corpus import SYSTEM_PROMPT
from rhymelm.rl.phonetics import analyze_verse
from rhymelm.rl.train_slim import (
    build_prompt_text,
    clean_generated_verse,
    get_eos_ids,
    load_model,
    load_shield,
    log,
    make_optimizer,
    merge_adapter_to_disk,
    parse_think_and_verse,
    read_prompts_file,
    run_eval_prompts,
    run_privacy_audit,
    seq_token_logps,
    turn_end_token,
    discover_lora_targets,
)

JUDGE_PAIR_PROMPT = """\
You are selecting the single BEST and single WORST 16-bar rap verse for the title "{title}" from these anonymous drafts.

Score by:
1. Concrete lived-in storytelling specific to "{title}" — fresh scenes, real details, authentic human voice, emotional turn by bar 15-16. Heavily penalize generic AI rap tropes (shadows/blade/crown/sirens/grind/cold steel/my flow/spittin' fire) AND penalize recycled template openings ("coffee stain", "receipt from yesterday", "walls whisper", "cracked windowpane") when they don't genuinely fit "{title}".
2. Tight rappable rhythm (9-12 syl/bar) AND dense multisyllabic + internal rhymes that sound natural, not forced.
3. Originality & memorable closing couplet.

Return ONLY one single-line JSON object:
{{"best": "<letter>", "worst": "<letter>", "reason": "<short sentence>"}}
Letters available: [{letters}]

Drafts:
{drafts}
"""


def cmd_sample(args: argparse.Namespace) -> None:
    import nltk
    import torch
    from transformers import LogitsProcessorList, set_seed
    from rhymelm.eval.sample_local import newline_safe_penalty

    nltk.download("cmudict", quiet=True)
    from nltk.corpus import cmudict
    cmu = cmudict.dict()

    set_seed(args.seed)
    pub4 = load_public_4grams(args.public_corpus)
    priv6, _, priv_names = load_shield(Path(args.sft_dir) / "private_shield.json")
    eval_set = {t.lower() for t in read_prompts_file(Path(args.eval_prompts))}
    all_rl = read_prompts_file(Path(args.rl_prompts))
    titles = [t for t in all_rl[24:] if t.lower() not in eval_set][:args.n_prompts]

    model, tok = load_model(args.model_dir, load_in_4bit=True)
    model.eval()
    tok.padding_side = "left"
    rep_proc = LogitsProcessorList([newline_safe_penalty(tok, 1.08)])
    eos_ids = get_eos_ids(model, tok)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with out_path.open("w", encoding="utf-8") as f:
        for i, title in enumerate(titles, 1):
            prompt_str = build_prompt_text(tok, title, enable_think=False)
            enc = tok([prompt_str] * args.k, return_tensors="pt", padding=True).to(model.device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    do_sample=True,
                    max_new_tokens=260,
                    temperature=0.92,
                    top_p=0.94,
                    logits_processor=rep_proc,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=eos_ids or tok.eos_token_id,
                )
            cands = []
            seen_txt = set()
            for j in range(args.k):
                raw = tok.decode(gen[j, in_len:], skip_special_tokens=True)
                _, verse, _ = parse_think_and_verse(raw, prompt_had_think=False)
                verse = clean_generated_verse(verse, max_bars=18)
                if not verse or verse in seen_txt:
                    continue
                seen_txt.add(verse)
                m = analyze_verse(verse, cmu, public4=pub4, private_names=priv_names, prompt_title=title)
                if m.get("valid") and m.get("priv_name_hits", 0) == 0:
                    cands.append({"text": verse, "metrics": m})
            if len(cands) >= 2:
                kept += 1
                f.write(json.dumps({"title": title, "candidates": cands}, ensure_ascii=False) + "\n")
                f.flush()
            if i % 10 == 0 or i == len(titles):
                log(f"Sampled {i}/{len(titles)} prompts (kept={kept})")


def cmd_judge(args: argparse.Namespace) -> None:
    rows = [json.loads(l) for l in open(args.candidates, encoding="utf-8") if l.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for l in open(out_path, encoding="utf-8"):
            if l.strip():
                done.add(json.loads(l)["title"])

    todo = [r for r in rows if r["title"] not in done]
    lock = threading.Lock()

    def judge_one(rec: dict) -> dict | None:
        title = rec["title"]
        # Pick up to 5 diverse candidates spanning top & bottom phonetic reward
        cands = sorted(rec["candidates"], key=lambda c: -c["metrics"]["reward"])
        if len(cands) > 5:
            cands = cands[:3] + cands[-2:]
        letters = [chr(65 + i) for i in range(len(cands))]
        drafts = "\n\n".join(f"=== {L} ===\n{c['text']}" for L, c in zip(letters, cands))
        prompt = JUDGE_PAIR_PROMPT.format(
            title=title,
            letters=", ".join(f'"{L}"' for L in letters),
            drafts=drafts,
        )
        cmd = [
            "claude", "-p", "--model", args.judge_model,
            "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
            "--tools", "", "--output-format", "text", prompt,
        ]
        for _ in range(2):
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                if proc.returncode != 0:
                    continue
                txt = proc.stdout.strip()
                s, e = txt.rfind("{"), txt.rfind("}")
                if s == -1 or e <= s:
                    continue
                obj = json.loads(txt[s:e + 1])
                b, w = obj.get("best"), obj.get("worst")
                if b in letters and w in letters and b != w:
                    chosen = cands[letters.index(b)]
                    rejected = cands[letters.index(w)]
                    # Guard: never promote a verse with bad slop or weak rhymes over a good one
                    if chosen["metrics"]["slop_hits"] > rejected["metrics"]["slop_hits"] + 1:
                        continue
                    return {
                        "title": title,
                        "chosen": chosen["text"],
                        "rejected": rejected["text"],
                        "chosen_reward": chosen["metrics"]["reward"],
                        "rejected_reward": rejected["metrics"]["reward"],
                        "reason": str(obj.get("reason", ""))[:200],
                    }
            except Exception as exc:
                print(f"  judge err '{title}': {exc}", file=sys.stderr, flush=True)
        return None

    n_ok = len(done)
    with out_path.open("a", encoding="utf-8") as f:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(judge_one, r) for r in todo]
            for fut in as_completed(futs):
                pair = fut.result()
                if pair is None:
                    continue
                with lock:
                    n_ok += 1
                    f.write(json.dumps(pair, ensure_ascii=False) + "\n")
                    f.flush()
                print(
                    f"[{n_ok}/{len(rows)}] '{pair['title']}': "
                    f"chosen_rew={pair['chosen_reward']:.2f} vs rej_rew={pair['rejected_reward']:.2f}",
                    flush=True,
                )


def cmd_train(args: argparse.Namespace) -> None:
    import nltk
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    nltk.download("cmudict", quiet=True)
    from nltk.corpus import cmudict
    cmu = cmudict.dict()

    pub4 = load_public_4grams(args.public_corpus)
    priv6, _, priv_names = load_shield(Path(args.sft_dir) / "private_shield.json")
    eval_prompts = read_prompts_file(Path(args.eval_prompts))

    pairs = [json.loads(l) for l in open(args.pairs, encoding="utf-8") if l.strip()]
    log(f"Loaded {len(pairs)} judge-selected on-policy DPO pairs")

    model, tok = load_model(args.model_dir, load_in_4bit=True)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    targets = discover_lora_targets(model)
    peft_cfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=targets,
    )
    model = get_peft_model(model, peft_cfg)
    opt = make_optimizer([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01, use_8bit=True)

    end_tok = turn_end_token(tok)
    encoded_pairs = []
    for p in pairs:
        prompt_str = build_prompt_text(tok, p["title"], enable_think=False)
        p_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
        c_ids = p_ids + tok(p["chosen"] + end_tok, add_special_tokens=False)["input_ids"]
        r_ids = p_ids + tok(p["rejected"] + end_tok, add_special_tokens=False)["input_ids"]
        if len(c_ids) <= 640 and len(r_ids) <= 640:
            encoded_pairs.append((len(p_ids), c_ids, r_ids))

    # Precompute frozen ref logps once using disable_adapter()
    model.eval()
    ref_cache = []
    with torch.no_grad():
        with model.disable_adapter():
            for p_len, c_ids, r_ids in encoded_pairs:
                ct = torch.tensor([c_ids], device=model.device)
                rt = torch.tensor([r_ids], device=model.device)
                c_ref = float(seq_token_logps(model, ct, torch.ones_like(ct), p_len).sum().item())
                r_ref = float(seq_token_logps(model, rt, torch.ones_like(rt), p_len).sum().item())
                ref_cache.append((p_len, c_ids, r_ids, c_ref, r_ref))

    rng = random.Random(42)
    t0 = time.time()
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(ref_cache)
        opt.zero_grad(set_to_none=True)
        ep_losses, ep_acc, ep_margins = [], [], []
        accum = 0
        for idx, (p_len, c_ids, r_ids, c_ref, r_ref) in enumerate(ref_cache, 1):
            ct = torch.tensor([c_ids], device=model.device)
            rt = torch.tensor([r_ids], device=model.device)
            c_lp = seq_token_logps(model, ct, torch.ones_like(ct), p_len).sum()
            r_lp = seq_token_logps(model, rt, torch.ones_like(rt), p_len).sum()

            # Length-normalized DPO + light SFT NLL anchor on chosen (SimPO/CPO stability)
            c_len = max(1, len(c_ids) - p_len)
            r_len = max(1, len(r_ids) - p_len)
            logits_dpo = args.beta * ((c_lp - c_ref) - (r_lp - r_ref))
            dpo_loss = -F.logsigmoid(logits_dpo)
            nll_loss = -c_lp / c_len
            loss = (dpo_loss + 0.15 * nll_loss) / args.grad_accum
            loss.backward()

            ep_losses.append(float(dpo_loss.item()))
            ep_acc.append(1.0 if logits_dpo.item() > 0 else 0.0)
            ep_margins.append(float(logits_dpo.item()))
            accum += 1
            if accum == args.grad_accum or idx == len(ref_cache):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                accum = 0
        rec = {
            "epoch": ep,
            "dpo_loss": round(statistics.mean(ep_losses), 4),
            "pair_acc": round(statistics.mean(ep_acc), 4),
            "margin": round(statistics.mean(ep_margins), 4),
        }
        history.append(rec)
        log(f"Stage 3 DPO epoch {ep}/{args.epochs}: {json.dumps(rec)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "stage3_dpo_adapter"
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    merged_dir = out_dir / "merged_v2_final"
    merge_adapter_to_disk(args.model_dir, adapter_dir, merged_dir)

    final_model, tok = load_model(str(merged_dir), load_in_4bit=True)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    ev = run_eval_prompts(
        final_model, tok, eval_prompts, cmu, pub4, priv6, priv_names,
        "slim-v2", samples_dir / "slim-v2.jsonl", enable_think=False, batch_size=6, max_new_tokens=260,
    )
    log(f"SLIM V2 FINAL EVAL: {json.dumps(ev)}")
    priv_audit = run_privacy_audit(
        final_model, tok, Path(args.sft_dir) / "sft_train.jsonl", priv6, priv_names, enable_think=False
    )
    log(f"SLIM V2 PRIVACY AUDIT: {json.dumps(priv_audit)}")
    receipt = {
        "run_name": "slim-v2",
        "dpo_pairs": len(ref_cache),
        "epochs": args.epochs,
        "beta": args.beta,
        "lr": args.lr,
        "seconds": round(time.time() - t0, 1),
        "history": history,
        "final_eval_30": ev,
        "privacy_audit": priv_audit,
        "merged_dir": str(merged_dir),
    }
    (out_dir / "receipt_v2.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    log(f"STAGE 3 DPO DONE -> {out_dir / 'receipt_v2.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_s = sub.add_parser("sample")
    p_s.add_argument("--model-dir", required=True)
    p_s.add_argument("--out", required=True)
    p_s.add_argument("--sft-dir", default="data/private/slim_v2_sft")
    p_s.add_argument("--rl-prompts", default="configs/rl_prompts.txt")
    p_s.add_argument("--eval-prompts", default="eval/prompts.txt")
    p_s.add_argument("--public-corpus", default="lyrics_raw.csv")
    p_s.add_argument("--n-prompts", type=int, default=60)
    p_s.add_argument("--k", type=int, default=6)
    p_s.add_argument("--seed", type=int, default=99)

    p_j = sub.add_parser("judge")
    p_j.add_argument("--candidates", required=True)
    p_j.add_argument("--out", required=True)
    p_j.add_argument("--judge-model", default="claude-sonnet-5-6")
    p_j.add_argument("--workers", type=int, default=4)

    p_t = sub.add_parser("train")
    p_t.add_argument("--model-dir", required=True)
    p_t.add_argument("--pairs", required=True)
    p_t.add_argument("--out-dir", required=True)
    p_t.add_argument("--sft-dir", default="data/private/slim_v2_sft")
    p_t.add_argument("--eval-prompts", default="eval/prompts.txt")
    p_t.add_argument("--public-corpus", default="lyrics_raw.csv")
    p_t.add_argument("--epochs", type=int, default=2)
    p_t.add_argument("--beta", type=float, default=0.10)
    p_t.add_argument("--lr", type=float, default=4e-5)
    p_t.add_argument("--lora-r", type=int, default=16)
    p_t.add_argument("--grad-accum", type=int, default=4)

    args = ap.parse_args()
    if args.cmd == "sample":
        cmd_sample(args)
    elif args.cmd == "judge":
        cmd_judge(args)
    elif args.cmd == "train":
        cmd_train(args)


if __name__ == "__main__":
    main()
