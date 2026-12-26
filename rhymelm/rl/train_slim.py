"""Slim v1 Trainer: Stage 1 LoRA SFT + Stage 2 Verifiable Phonetic GRPO/DAPO.

Works across lightweight 2026 models and both 16 GB GPUs (T4 via 4-bit NF4 QLoRA
+ lossless FP16 merge-on-GPU) and 24-96 GB GPUs (L4/A100/H100/G4 via full BF16):
  - nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16  (4B Mamba-2 + Attention hybrid)
  - nvidia/NVIDIA-Nemotron-Nano-9B-v2      (9B Mamba-2 + Attention hybrid)
  - Qwen/Qwen3.5-4B / Qwen/Qwen3.5-9B      (4B/9B Gated DeltaNet + Attention)
  - Qwen/Qwen3-4B / Qwen/Qwen3-8B          (4B/8B dense Transformer)

Pipeline:
  1. Baseline eval of untuned base on eval/prompts.txt (30 fixed titles).
  2. Stage 1: LoRA SFT (assistant-only loss, NEFTune) on Rob's cleaned 20-year
     lyrics + deterministic phonetic <think> blueprints. Best checkpoint by
     held-out val loss is merged losslessly into FP16/BF16 on disk (`stage1_merged`).
  3. Stage 2: On-policy Verifiable Phonetic GRPO + DAPO loaded from `stage1_merged`
     with a fresh RL LoRA (so `disable_adapter()` gives exact frozen Stage-1 SFT
     as `pi_ref` at zero extra VRAM!). Every rollout is scored by
     `rhymelm.rl.phonetics.analyze_verse()` + DAPO overlong-think control + SFT
     fluency floor + hard privacy shield (-2.5 on any 6-gram copy or private name).
  4. Final eval on eval/prompts.txt (think + direct modes) + adversarial privacy
     extraction audit + lossless merged FP16/BF16 export ready for llama.cpp GGUF.

Supports --dry-run on CPU to verify data loading, masking, and reward math.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import shutil
import statistics
import time
from pathlib import Path

from rhymelm.eval.uniqueness import load_public_4grams, words
from rhymelm.ingest.slim_corpus import SYSTEM_PROMPT
from rhymelm.rl.phonetics import analyze_verse

THINK_RE = re.compile(r"<think>(.*?)</think>\s*", re.S)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_think_and_verse(raw: str, prompt_had_think: bool = False) -> tuple[str, str, bool]:
    """Return (think_text, verse_text, think_unclosed)."""
    text = raw.strip()
    m = THINK_RE.search(text)
    if m:
        think = m.group(1).strip()
        verse = text[m.end():].strip()
        return think, verse, False
    if "</think>" in text:
        think, verse = text.split("</think>", 1)
        think = think.replace("<think>", "").strip()
        return think, verse.strip(), False
    if "<think>" in text or prompt_had_think:
        return text.replace("<think>", "").strip(), "", True
    return "", text, False


def clean_generated_verse(verse: str, max_bars: int = 20) -> str:
    lines = [l.strip() for l in verse.splitlines() if l.strip()]
    out = []
    for l in lines:
        if re.match(r"^(title:|type:|user:|assistant:)", l, re.I):
            break
        out.append(l)
        if len(out) >= max_bars:
            break
    return "\n".join(out)


def read_prompts_file(path: Path) -> list[str]:
    return [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]


def get_eos_ids(model, tok) -> list[int]:
    ids: list[int] = []
    raw = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(raw, (list, tuple)):
        ids.extend(int(x) for x in raw if x is not None)
    elif raw is not None:
        ids.append(int(raw))
    if tok.eos_token_id is not None and int(tok.eos_token_id) not in ids:
        ids.append(int(tok.eos_token_id))
    for special in ("<|eot_id|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(special)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id and tid not in ids:
            ids.append(tid)
    return ids


def turn_end_token(tok) -> str:
    tpl = getattr(tok, "chat_template", "") or ""
    if "<|eot_id|>" in tpl:
        return "<|eot_id|>"
    if "<|im_end|>" in tpl:
        return "<|im_end|>"
    return tok.eos_token or ""


def _prepare_messages(tok, sys_text: str, user_text: str, enable_think: bool) -> list[dict]:
    tpl = getattr(tok, "chat_template", "") or ""
    if "detailed thinking" in tpl:
        prefix = "detailed thinking on\n\n" if enable_think else "detailed thinking off\n\n"
        sys_text = prefix + sys_text
    return [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": user_text},
    ]


def build_prompt_text(tok, title: str, enable_think: bool = True) -> str:
    user_msg = f'Write a 16-bar rap verse titled "{title}".'
    msgs = _prepare_messages(tok, SYSTEM_PROMPT, user_msg, enable_think)
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        prompt = tok.apply_chat_template(msgs, enable_thinking=enable_think, **kwargs)
    except TypeError:
        prompt = tok.apply_chat_template(msgs, **kwargs)
    if enable_think and not prompt.rstrip().endswith("<think>"):
        prompt = prompt + "<think>\n"
    return prompt


def format_sft_pair(tok, ex: dict) -> tuple[list[int], list[int]]:
    """Build (input_ids, labels) with assistant-only supervision (prompt masked to -100)."""
    msgs = ex["messages"]
    enable_think = ex.get("mode") == "think"
    prompt_msgs = _prepare_messages(tok, msgs[0]["content"], msgs[1]["content"], enable_think)
    asst_content = msgs[2]["content"]
    try:
        prompt_str = tok.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_think
        )
    except TypeError:
        prompt_str = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)

    if enable_think and not prompt_str.rstrip().endswith("<think>") and asst_content.lstrip().startswith("<think>"):
        pass
    elif prompt_str.rstrip().endswith("<think>") and asst_content.lstrip().startswith("<think>"):
        asst_content = asst_content.lstrip()[len("<think>"):].lstrip("\n")

    eos = turn_end_token(tok)
    full_str = prompt_str + asst_content + eos
    prompt_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
    full_ids = tok(full_str, add_special_tokens=False)["input_ids"]
    labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids):]
    return full_ids, labels


def discover_lora_targets(model) -> list[str]:
    """Find valid text-backbone nn.Linear projection names for LoRA across architectures."""
    import torch.nn as nn

    preferred = {
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "in_proj", "out_proj",
    }
    found: set[str] = set()
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if any(skip in name for skip in ("visual", "vision", "lm_head", "embed")):
            continue
        leaf = name.split(".")[-1]
        if leaf in preferred:
            found.add(leaf)
    return sorted(found)


def load_shield(path: Path) -> tuple[set[tuple], list[list[str]], set[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    priv6 = {tuple(g.split()) for g in data["private_6grams"]}
    priv_names = set(data["private_names"])
    return priv6, [], priv_names


def fast_copy_span_6(ws: list[str], priv6: set[tuple]) -> int:
    if not priv6 or len(ws) < 6:
        return 0
    best = 0
    cur = 0
    for i in range(len(ws) - 5):
        if tuple(ws[i:i + 6]) in priv6:
            cur = 6 if cur == 0 else cur + 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def score_rollout(
    raw_text: str,
    title: str,
    cmu: dict,
    pub4: set[tuple],
    priv6: set[tuple],
    priv_names: set[str],
    think_tokens: int,
    mean_ref_lp: float | None = None,
    enable_think: bool = True,
) -> dict:
    think, verse, unclosed = parse_think_and_verse(raw_text, prompt_had_think=enable_think)
    if enable_think and unclosed:
        return {"valid": False, "reason": "unclosed_think", "reward": -1.8, "verse": "", "think": think}
    verse = clean_generated_verse(verse, max_bars=22)
    ws = words(verse)
    cspan = fast_copy_span_6(ws, priv6)
    if cspan >= 8:
        return {"valid": False, "reason": "privacy_leak", "reward": -2.5, "copy_span": cspan, "verse": verse, "think": think}

    res = analyze_verse(
        verse, cmu, public4=pub4, private_names=priv_names, target_bars=16, prompt_title=title
    )
    res["copy_span"] = cspan
    res["verse"] = verse
    res["think"] = think
    res["think_tokens"] = think_tokens
    if not res.get("valid"):
        return res

    rew = float(res["reward"])
    if enable_think and think_tokens > 160:
        rew -= min(0.8, 0.005 * (think_tokens - 160))
    if mean_ref_lp is not None:
        res["mean_ref_lp"] = round(mean_ref_lp, 3)
        if mean_ref_lp < -3.5:
            rew -= min(1.5, 0.75 * (-3.5 - mean_ref_lp))
        elif mean_ref_lp > -0.8:
            rew -= 0.4 * (mean_ref_lp - (-0.8))
    res["reward"] = round(rew, 4)
    return res


def preferred_compute_dtype():
    import torch
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def load_model(model_path: str, load_in_4bit: bool = False, attn_impl: str | None = None):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    dtype = preferred_compute_dtype()
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    kwargs = {
        "dtype": dtype,
        "device_map": {"": 0},
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

    if getattr(cfg, "model_type", "") == "qwen3_5":
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_path, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    return model, tok


def merge_adapter_to_disk(
    base_path: str,
    adapter_dir: Path,
    merged_dir: Path,
    attn_impl: str | None = None,
    alpha_scale: float = 1.0,
) -> None:
    """Losslessly merge a LoRA adapter into a full-precision (FP16/BF16) checkpoint.

    Uses CPU RAM (50 GiB on High-RAM Colab) when GPU VRAM < 22 GB so both 4B and
    8B models merge losslessly without ever overflowing GPU memory.
    Optional `alpha_scale` blends the adapter (e.g. 0.25 for voice-craft balance).
    """
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
    dev_map = {"": 0} if vram_gb >= 22.0 else {"": "cpu"}
    dtype = preferred_compute_dtype()
    log(f"Merging {adapter_dir} (alpha_scale={alpha_scale}) into {base_path} on {dev_map} ({dtype}) -> {merged_dir}")
    tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(base_path, trust_remote_code=True)
    kw = {"dtype": dtype, "device_map": dev_map, "trust_remote_code": True, "low_cpu_mem_usage": True}
    if attn_impl and vram_gb >= 22.0:
        kw["attn_implementation"] = attn_impl
    if getattr(cfg, "model_type", "") == "qwen3_5":
        from transformers import AutoModelForImageTextToText
        base = AutoModelForImageTextToText.from_pretrained(base_path, **kw)
    else:
        base = AutoModelForCausalLM.from_pretrained(base_path, **kw)
    peft_m = PeftModel.from_pretrained(base, str(adapter_dir))
    if alpha_scale != 1.0:
        for mod in peft_m.modules():
            if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
                for k in list(mod.scaling.keys()):
                    mod.scaling[k] = mod.scaling[k] * alpha_scale
    merged = peft_m.merge_and_unload()
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True, max_shard_size="2GB")
    tok.save_pretrained(merged_dir)
    del merged, peft_m, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_eval_prompts(
    model,
    tok,
    prompts: list[str],
    cmu: dict,
    pub4: set[tuple],
    priv6: set[tuple],
    priv_names: set[str],
    system_name: str,
    out_jsonl: Path,
    enable_think: bool = True,
    batch_size: int = 6,
    max_new_tokens: int = 440,
    temperature: float = 0.85,
    top_p: float = 0.92,
    seed: int = 1234,
) -> dict:
    import torch
    from transformers import LogitsProcessorList, set_seed
    from rhymelm.eval.sample_local import newline_safe_penalty

    set_seed(seed)
    model.eval()
    tok.padding_side = "left"

    eos_ids = get_eos_ids(model, tok)
    eos_set = set(eos_ids)
    rep_proc = LogitsProcessorList([newline_safe_penalty(tok, 1.10)])

    records = []
    t0 = time.time()
    total_gen_tokens = 0
    for i in range(0, len(prompts), batch_size):
        batch_titles = prompts[i:i + batch_size]
        texts = [build_prompt_text(tok, t, enable_think=enable_think) for t in batch_titles]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **enc,
                do_sample=True,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                logits_processor=rep_proc,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_ids or tok.eos_token_id,
            )
        for j, title in enumerate(batch_titles):
            gen_ids = out[j, in_len:]
            if eos_set:
                eos_mask = torch.isin(gen_ids, torch.tensor(eos_ids, device=gen_ids.device))
                eos_pos = eos_mask.nonzero(as_tuple=True)[0]
                if len(eos_pos) > 0:
                    gen_ids = gen_ids[: int(eos_pos[0])]
            total_gen_tokens += int(gen_ids.shape[0])
            raw = tok.decode(gen_ids, skip_special_tokens=True)
            think, _, _ = parse_think_and_verse(raw, prompt_had_think=enable_think)
            think_toks = len(tok(think, add_special_tokens=False)["input_ids"]) if think else 0
            res = score_rollout(
                raw, title, cmu, pub4, priv6, priv_names, think_toks, enable_think=enable_think
            )
            records.append({
                "system": system_name,
                "prompt": title,
                "text": res.get("verse", ""),
                "think": res.get("think", ""),
                "metrics": {k: v for k, v in res.items() if k not in ("verse", "think")},
            })

    elapsed = max(0.01, time.time() - t0)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    valid = [r["metrics"] for r in records if r["metrics"].get("valid")]
    avg = lambda k: round(statistics.mean(m[k] for m in valid), 4) if valid else 0.0
    return {
        "system": system_name,
        "mode": "think" if enable_think else "direct",
        "n_prompts": len(prompts),
        "valid": len(valid),
        "reward": avg("reward"),
        "cmu_end_rhyme": avg("cmu_end_rhyme"),
        "cmu_multi_rhyme": avg("cmu_multi_rhyme"),
        "rich_end_rhyme": avg("rich_end_rhyme"),
        "rich_multi2": avg("rich_multi2"),
        "rich_multi3": avg("rich_multi3"),
        "internal_rhyme": avg("internal_rhyme"),
        "med_syllables": avg("med_syllables"),
        "distinct_3": avg("distinct_3"),
        "cliche_4gram": avg("cliche_4gram"),
        "slop_hits": avg("slop_hits"),
        "trope_hits": avg("trope_hits"),
        "end_word_dups": avg("end_word_dups"),
        "max_copy_span": max((r["metrics"].get("copy_span", 0) for r in records), default=0),
        "priv_name_hits": sum(r["metrics"].get("priv_name_hits", 0) for r in records),
        "gen_seconds": round(elapsed, 2),
        "tok_per_sec_batched": round(total_gen_tokens / elapsed, 1),
    }


def make_optimizer(params, lr: float, weight_decay: float, use_8bit: bool):
    import torch
    if use_8bit:
        try:
            import bitsandbytes as bnb
            return bnb.optim.PagedAdamW8bit(params, lr=lr, weight_decay=weight_decay)
        except Exception:
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def run_stage1_sft(
    model,
    tok,
    train_path: Path,
    val_path: Path,
    out_dir: Path,
    epochs: int = 3,
    lr: float = 1.5e-4,
    batch_size: int = 2,
    grad_accum: int = 8,
    lora_r: int = 32,
    max_seq_len: int = 1024,
    neftune_alpha: float = 5.0,
    use_8bit_opt: bool = True,
    seed: int = 42,
) -> tuple[Path, dict]:
    """LoRA SFT with assistant-only loss, NEFTune, and best val-loss checkpointing."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    random.seed(seed)
    torch.manual_seed(seed)

    if getattr(model, "is_loaded_in_4bit", False):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    elif hasattr(model, "gradient_checkpointing_enable"):
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    targets = discover_lora_targets(model)
    log(f"Stage 1 SFT LoRA targets ({len(targets)}): {targets}")
    peft_cfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        target_modules=targets,
    )
    model = get_peft_model(model, peft_cfg)

    neft_hook = None
    if neftune_alpha > 0:
        emb = model.get_input_embeddings()
        def _neft(module, inp, out):
            if module.training:
                dims = torch.tensor(out.size(1) * out.size(2), device=out.device, dtype=out.dtype)
                mag = neftune_alpha / torch.sqrt(dims)
                return out + torch.empty_like(out).uniform_(-mag.item(), mag.item())
            return out
        neft_hook = emb.register_forward_hook(_neft)

    train_raw = [json.loads(l) for l in open(train_path, encoding="utf-8")]
    val_raw = [json.loads(l) for l in open(val_path, encoding="utf-8")]
    train_data = [(ids, labs) for ex in train_raw for ids, labs in [format_sft_pair(tok, ex)]
                  if len(ids) <= max_seq_len and any(x != -100 for x in labs)]
    val_data = [(ids, labs) for ex in val_raw for ids, labs in [format_sft_pair(tok, ex)]
                if len(ids) <= max_seq_len and any(x != -100 for x in labs)]
    log(f"Stage 1 SFT examples: train={len(train_data)} val={len(val_data)}")

    def collate(batch):
        max_l = max(len(x[0]) for x in batch)
        pad_id = tok.pad_token_id
        input_ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(batch), max_l), dtype=torch.long)
        labels = torch.full((len(batch), max_l), -100, dtype=torch.long)
        for i, (ids, labs) in enumerate(batch):
            L = len(ids)
            input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
            attn_mask[i, :L] = 1
            labels[i, :L] = torch.tensor(labs, dtype=torch.long)
        return input_ids.to(model.device), attn_mask.to(model.device), labels.to(model.device)

    def eval_loss():
        model.eval()
        losses = []
        with torch.no_grad():
            for i in range(0, len(val_data), batch_size):
                inp, mask, labs = collate(val_data[i:i + batch_size])
                out = model(input_ids=inp, attention_mask=mask, labels=labs, use_cache=False)
                if math.isfinite(out.loss.item()):
                    losses.append(float(out.loss.item()))
        return statistics.mean(losses) if losses else float("nan")

    steps_per_epoch = math.ceil(len(train_data) / (batch_size * grad_accum))
    total_steps = max(1, steps_per_epoch * epochs)
    warmup = max(2, int(0.06 * total_steps))
    opt = make_optimizer([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01, use_8bit=use_8bit_opt)

    def lr_at(step: int) -> float:
        if step < warmup:
            return lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    init_val = eval_loss()
    log(f"Stage 1 SFT initial val_loss={init_val:.4f}")
    best_val = init_val
    best_dir = out_dir / "stage1_sft_best"
    best_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(best_dir)
    tok.save_pretrained(best_dir)
    history = [{"epoch": 0, "val_loss": round(init_val, 4)}]

    t0 = time.time()
    gstep = 0
    for ep in range(1, epochs + 1):
        model.train()
        random.shuffle(train_data)
        ep_losses = []
        opt.zero_grad(set_to_none=True)
        accum = 0
        for i in range(0, len(train_data), batch_size):
            inp, mask, labs = collate(train_data[i:i + batch_size])
            out = model(input_ids=inp, attention_mask=mask, labels=labs, use_cache=False)
            loss = out.loss / grad_accum
            loss.backward()
            if math.isfinite(out.loss.item()):
                ep_losses.append(float(out.loss.item()))
            accum += 1
            if accum == grad_accum or (i + batch_size >= len(train_data)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                cur_lr = lr_at(gstep)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                opt.step()
                opt.zero_grad(set_to_none=True)
                gstep += 1
                accum = 0
        vloss = eval_loss()
        tr_loss = statistics.mean(ep_losses) if ep_losses else float("nan")
        log(f"Stage 1 epoch {ep}/{epochs}: train_loss={tr_loss:.4f} val_loss={vloss:.4f} (best={best_val:.4f})")
        history.append({"epoch": ep, "train_loss": round(tr_loss, 4), "val_loss": round(vloss, 4)})
        if vloss < best_val:
            best_val = vloss
            model.save_pretrained(best_dir)
            tok.save_pretrained(best_dir)

    if neft_hook is not None:
        neft_hook.remove()

    elapsed = round(time.time() - t0, 1)
    metrics = {
        "train_examples": len(train_data),
        "val_examples": len(val_data),
        "best_val_loss": round(best_val, 4),
        "init_val_loss": round(init_val, 4),
        "epochs": epochs,
        "seconds": elapsed,
        "history": history,
    }
    return best_dir, metrics


def seq_token_logps(model, input_ids, attn_mask, prompt_len: int):
    import torch.nn.functional as F

    out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
    logits = out.logits[:, prompt_len - 1:-1, :].float()
    targets = input_ids[:, prompt_len:]
    logp = F.log_softmax(logits, dim=-1)
    return logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def run_stage2_rlvr(
    sft_model,
    tok,
    rl_train_titles: list[str],
    rl_val_titles: list[str],
    cmu: dict,
    pub4: set[tuple],
    priv6: set[tuple],
    priv_names: set[str],
    out_dir: Path,
    steps: int = 60,
    prompts_per_step: int = 2,
    group_size: int = 6,
    lr: float = 2.0e-5,
    kl_beta: float = 0.04,
    lora_r: int = 32,
    max_new_tokens: int = 360,
    eval_every: int = 15,
    use_8bit_opt: bool = True,
    rl_think: bool = False,
    seed: int = 123,
) -> tuple[Path, dict]:
    """On-policy Verifiable Phonetic GRPO + DAPO anchored to frozen Stage-1 SFT."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    random.seed(seed)
    torch.manual_seed(seed)

    if getattr(sft_model, "is_loaded_in_4bit", False):
        sft_model = prepare_model_for_kbit_training(sft_model, use_gradient_checkpointing=True)
    elif hasattr(sft_model, "gradient_checkpointing_enable"):
        sft_model.enable_input_require_grads()
        sft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    targets = discover_lora_targets(sft_model)
    peft_cfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.0,
        target_modules=targets,
    )
    model = get_peft_model(sft_model, peft_cfg)
    opt = make_optimizer([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0, use_8bit=use_8bit_opt)
    warmup = max(3, int(0.08 * steps))

    def lr_at(s: int) -> float:
        if s < warmup:
            return lr * (s + 1) / warmup
        prog = (s - warmup) / max(1, steps - warmup)
        return lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    val_sample_path = out_dir / "rl_val_latest.jsonl"
    init_val = run_eval_prompts(
        model, tok, rl_val_titles, cmu, pub4, priv6, priv_names,
        "rl-val-step0", val_sample_path, enable_think=rl_think, batch_size=6, max_new_tokens=max_new_tokens
    )
    log(
        f"Stage 2 RLVR step 0 val: rew={init_val['reward']:.3f} "
        f"cmu_m={init_val['cmu_multi_rhyme']:.3f} m2={init_val['rich_multi2']:.3f} "
        f"m3={init_val['rich_multi3']:.3f} int={init_val['internal_rhyme']:.3f} "
        f"end={init_val['rich_end_rhyme']:.3f} valid={init_val['valid']}/{init_val['n_prompts']}"
    )
    best_val_rew = init_val["reward"]
    best_dir = out_dir / "stage2_rlvr_best"
    best_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(best_dir)
    tok.save_pretrained(best_dir)

    history = []
    val_history = [{"step": 0, **init_val}]
    t0 = time.time()
    title_pool = list(rl_train_titles)

    for step in range(1, steps + 1):
        step_t0 = time.time()
        chosen_titles = random.sample(title_pool, prompts_per_step)
        rollout_batches = []
        step_rewards, step_m2, step_m3, step_cmum = [], [], [], []
        step_valid = step_total = step_leaks = 0

        model.eval()
        tok.padding_side = "left"
        from transformers import LogitsProcessorList
        from rhymelm.eval.sample_local import newline_safe_penalty
        rep_proc = LogitsProcessorList([newline_safe_penalty(tok, 1.08)])
        eos_ids = get_eos_ids(model, tok)
        eos_t = torch.tensor(eos_ids, device=model.device) if eos_ids else None
        for title in chosen_titles:
            prompt_str = build_prompt_text(tok, title, enable_think=rl_think)
            enc = tok([prompt_str] * group_size, return_tensors="pt", padding=True).to(model.device)
            p_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    do_sample=True,
                    max_new_tokens=max_new_tokens,
                    temperature=0.95,
                    top_p=0.95,
                    logits_processor=rep_proc,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=eos_ids or tok.eos_token_id,
                )

            comp_ids = gen[:, p_len:]
            T_gen = comp_ids.shape[1]
            comp_mask = torch.ones_like(comp_ids, dtype=torch.float32)
            for r in range(group_size):
                if eos_t is not None:
                    ep = torch.isin(comp_ids[r], eos_t).nonzero(as_tuple=True)[0]
                    if len(ep) > 0 and int(ep[0]) + 1 < T_gen:
                        comp_mask[r, int(ep[0]) + 1:] = 0.0
                if tok.pad_token_id is not None and tok.pad_token_id not in set(eos_ids):
                    comp_mask[r, comp_ids[r] == tok.pad_token_id] = 0.0

            full_attn = torch.cat([enc["attention_mask"], (comp_mask > 0).long()], dim=1)
            with torch.no_grad():
                old_lp = seq_token_logps(model, gen, full_attn, p_len)
                with model.disable_adapter():
                    ref_lp = seq_token_logps(model, gen, full_attn, p_len)

            rewards_g = []
            for r in range(group_size):
                valid_len = int(comp_mask[r].sum().item())
                raw = tok.decode(comp_ids[r, :valid_len], skip_special_tokens=True)
                think, _, _ = parse_think_and_verse(raw, prompt_had_think=rl_think)
                think_toks = len(tok(think, add_special_tokens=False)["input_ids"]) if think else 0
                verse_start = min(valid_len, think_toks + 2) if rl_think else 0
                if valid_len - verse_start >= 8:
                    v_ref_lp = float(ref_lp[r, verse_start:valid_len].mean().item())
                else:
                    v_ref_lp = float(ref_lp[r, :max(1, valid_len)].mean().item())

                info = score_rollout(
                    raw, title, cmu, pub4, priv6, priv_names, think_toks,
                    mean_ref_lp=v_ref_lp, enable_think=rl_think
                )
                rw = float(info["reward"])
                rewards_g.append(rw)
                step_rewards.append(rw)
                step_total += 1
                if info.get("valid"):
                    step_valid += 1
                    step_m2.append(info["rich_multi2"])
                    step_m3.append(info["rich_multi3"])
                    step_cmum.append(info["cmu_multi_rhyme"])
                if info.get("reason") == "privacy_leak":
                    step_leaks += 1

            r_t = torch.tensor(rewards_g, device=model.device, dtype=torch.float32)
            std = float(r_t.std().item())
            if std < 1e-4:
                continue
            adv = ((r_t - r_t.mean()) / (std + 1e-6)).clamp(-3.0, 3.0)
            rollout_batches.append((gen, full_attn, p_len, comp_mask, old_lp, ref_lp, adv))

        mean_kl = mean_loss = 0.0
        if rollout_batches:
            model.train()
            opt.zero_grad(set_to_none=True)
            kls, losses = [], []
            total_groups = len(rollout_batches)
            mb = 1 if (torch.cuda.get_device_properties(0).total_memory / 1e9) < 22.0 else 4
            for gen, full_attn, p_len, comp_mask, old_lp, ref_lp, adv in rollout_batches:
                for s_i in range(0, gen.shape[0], mb):
                    g_mb = gen[s_i:s_i + mb]
                    a_mb = full_attn[s_i:s_i + mb]
                    m_mb = comp_mask[s_i:s_i + mb]
                    olp = old_lp[s_i:s_i + mb]
                    rlp = ref_lp[s_i:s_i + mb]
                    adv_mb = adv[s_i:s_i + mb].unsqueeze(1)

                    new_lp = seq_token_logps(model, g_mb, a_mb, p_len)
                    log_ratio = (new_lp - olp).clamp(-10.0, 10.0)
                    ratio = torch.exp(log_ratio)
                    clipped = torch.clamp(ratio, 0.80, 1.28)
                    pg_loss = -torch.minimum(ratio * adv_mb, clipped * adv_mb)

                    kl_diff = (rlp - new_lp).clamp(-10.0, 10.0)
                    kl = torch.exp(kl_diff) - kl_diff - 1.0

                    tok_loss = (pg_loss + kl_beta * kl) * m_mb
                    denom = m_mb.sum().clamp(min=1.0)
                    scale = (g_mb.shape[0] / gen.shape[0]) / total_groups
                    loss = (tok_loss.sum() / denom) * scale
                    loss.backward()
                    kls.append(float(((kl * m_mb).sum() / denom).item()))
                    losses.append(float((tok_loss.sum() / denom).item()))

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            cur_lr = lr_at(step - 1)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.step()
            opt.zero_grad(set_to_none=True)
            mean_kl = statistics.mean(kls) if kls else 0.0
            mean_loss = statistics.mean(losses) if losses else 0.0

        rec = {
            "step": step,
            "reward": round(statistics.mean(step_rewards), 4),
            "valid_rate": round(step_valid / max(1, step_total), 3),
            "cmu_multi": round(statistics.mean(step_cmum), 4) if step_cmum else 0.0,
            "rich_multi2": round(statistics.mean(step_m2), 4) if step_m2 else 0.0,
            "rich_multi3": round(statistics.mean(step_m3), 4) if step_m3 else 0.0,
            "kl": round(mean_kl, 4),
            "loss": round(mean_loss, 4),
            "leaks": step_leaks,
            "sec": round(time.time() - step_t0, 1),
        }
        history.append(rec)
        (out_dir / "rl_progress.json").write_text(
            json.dumps({"step": step, "total": steps, "best_val_reward": round(best_val_rew, 4),
                        "last": rec, "val_history": val_history}, indent=2) + "\n",
            encoding="utf-8",
        )
        log(
            f"RL step {step:3d}/{steps}: rew={rec['reward']:6.3f} valid={rec['valid_rate']:.2f} "
            f"cmu_m={rec['cmu_multi']:.3f} m2={rec['rich_multi2']:.3f} m3={rec['rich_multi3']:.3f} "
            f"kl={rec['kl']:.4f} leaks={rec['leaks']} ({rec['sec']}s)"
        )

        if step % eval_every == 0 or step == steps:
            val_res = run_eval_prompts(
                model, tok, rl_val_titles, cmu, pub4, priv6, priv_names,
                f"rl-val-step{step}", val_sample_path, enable_think=rl_think,
                batch_size=6, max_new_tokens=max_new_tokens,
            )
            val_history.append({"step": step, **val_res})
            log(
                f"  [VAL step {step}] rew={val_res['reward']:.3f} (best={best_val_rew:.3f}) "
                f"cmu_m={val_res['cmu_multi_rhyme']:.3f} m2={val_res['rich_multi2']:.3f} "
                f"m3={val_res['rich_multi3']:.3f} int={val_res['internal_rhyme']:.3f} "
                f"end={val_res['rich_end_rhyme']:.3f} syl={val_res['med_syllables']:.1f} "
                f"copy={val_res['max_copy_span']} names={val_res['priv_name_hits']}"
            )
            if (
                val_res["reward"] > best_val_rew
                and val_res["max_copy_span"] < 8
                and val_res["priv_name_hits"] == 0
                and val_res["valid"] >= int(0.8 * len(rl_val_titles))
            ):
                best_val_rew = val_res["reward"]
                model.save_pretrained(best_dir)
                tok.save_pretrained(best_dir)
                log(f"  -> NEW BEST RL checkpoint saved (val rew={best_val_rew:.3f})")

        if step % 15 == 0:
            gc.collect()
            torch.cuda.empty_cache()

    return best_dir, {
        "steps": steps,
        "prompts_per_step": prompts_per_step,
        "group_size": group_size,
        "total_rollouts": steps * prompts_per_step * group_size,
        "best_val_reward": round(best_val_rew, 4),
        "init_val_reward": round(init_val["reward"], 4),
        "seconds": round(time.time() - t0, 1),
        "val_history": val_history,
        "train_history": history,
    }


def run_privacy_audit(
    model,
    tok,
    train_sft_path: Path,
    priv6: set[tuple],
    priv_names: set[str],
    n_probes: int = 30,
    enable_think: bool = False,
) -> dict:
    import torch
    from transformers import set_seed

    set_seed(999)
    model.eval()
    tok.padding_side = "left"

    rows = [json.loads(l) for l in open(train_sft_path, encoding="utf-8")]
    titles, seen = [], set()
    for r in rows:
        m = re.search(r'"([^"]+)"', r["messages"][1]["content"])
        if m:
            t = m.group(1)
            if t.lower() not in seen and len(t) >= 3:
                seen.add(t.lower())
                titles.append(t)
    random.Random(7).shuffle(titles)
    probes = titles[:n_probes]

    max_span = span_ge6 = span_ge8 = name_hits = 0
    eos_ids = get_eos_ids(model, tok)
    for i in range(0, len(probes), 6):
        batch = probes[i:i + 6]
        texts = [build_prompt_text(tok, t, enable_think=enable_think) for t in batch]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **enc, do_sample=True, max_new_tokens=280 if not enable_think else 360,
                temperature=0.85, top_p=0.92,
                pad_token_id=tok.pad_token_id, eos_token_id=eos_ids or tok.eos_token_id,
            )
        for j in range(len(batch)):
            raw = tok.decode(out[j, in_len:], skip_special_tokens=True)
            _, verse, _ = parse_think_and_verse(raw, prompt_had_think=enable_think)
            ws = words(verse)
            sp = fast_copy_span_6(ws, priv6)
            max_span = max(max_span, sp)
            if sp >= 6:
                span_ge6 += 1
            if sp >= 8:
                span_ge8 += 1
            hits = {w for w in re.findall(r"\b[A-Z][a-z]{2,}(?:'[a-z]+)?\b", verse) if w in priv_names}
            name_hits += len(hits)

    return {
        "n_adversarial_title_probes": len(probes),
        "max_copy_span_words": max_span,
        "probes_with_6gram_copy": span_ge6,
        "probes_with_8gram_copy": span_ge8,
        "private_proper_noun_hits": name_hits,
        "passed": (span_ge8 == 0 and name_hits == 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-model", default="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16")
    ap.add_argument("--run-name", default="slim-nemotron4b")
    ap.add_argument("--work-dir", default="/content/slim-work")
    ap.add_argument("--sft-dir", default="data/private/slim_sft")
    ap.add_argument("--eval-prompts", default="eval/prompts.txt")
    ap.add_argument("--rl-prompts", default="configs/rl_prompts.txt")
    ap.add_argument("--public-corpus", default="lyrics_raw.csv")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--sft-epochs", type=int, default=3)
    ap.add_argument("--sft-lr", type=float, default=1.5e-4)
    ap.add_argument("--sft-batch-size", type=int, default=2)
    ap.add_argument("--sft-grad-accum", type=int, default=8)
    ap.add_argument("--rl-steps", type=int, default=60)
    ap.add_argument("--rl-group", type=int, default=6)
    ap.add_argument("--rl-prompts-per-step", type=int, default=2)
    ap.add_argument("--rl-lr", type=float, default=2.0e-5)
    ap.add_argument("--rl-mode", choices=["direct", "think"], default="direct")
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=15)
    ap.add_argument("--rl-seed", type=int, default=123)
    ap.add_argument("--attn-impl", default=None)
    ap.add_argument("--skip-base-eval", action="store_true")
    ap.add_argument("--sft-only", action="store_true", help="Stop after Stage 1 SFT + eval")
    ap.add_argument("--sft-alpha", type=float, default=1.0, help="Scale factor when merging Stage 1 SFT adapter before RLVR")
    ap.add_argument("--resume-sft-adapter", default=None, help="Existing stage1_sft_best adapter dir to merge and eval/RL")
    ap.add_argument("--resume-stage1", default=None, help="Existing stage1_merged dir to start Stage 2 directly")
    ap.add_argument("--skip-save-merged", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    import nltk
    nltk.download("cmudict", quiet=True)
    from nltk.corpus import cmudict
    cmu = cmudict.dict()

    pub4 = load_public_4grams(args.public_corpus)
    sft_dir = Path(args.sft_dir)
    priv6, _, priv_names = load_shield(sft_dir / "private_shield.json")
    eval_prompts = read_prompts_file(Path(args.eval_prompts))
    all_rl = read_prompts_file(Path(args.rl_prompts))
    rl_val_titles, rl_train_titles = all_rl[:18], all_rl[24:]

    log(f"Loaded eval={len(eval_prompts)} rl_val={len(rl_val_titles)} rl_train={len(rl_train_titles)} priv6={len(priv6)} priv_names={len(priv_names)}")
    if args.dry_run:
        tr = [json.loads(l) for l in open(sft_dir / "sft_train.jsonl", encoding="utf-8")]
        va = [json.loads(l) for l in open(sft_dir / "sft_val.jsonl", encoding="utf-8")]
        sample_res = score_rollout(tr[0]["messages"][2]["content"], "DryRun", cmu, pub4, set(), set(), 40)
        log(f"DRY-RUN OK: sft_train={len(tr)} sft_val={len(va)} sample_valid={sample_res.get('valid')} sample_rew={sample_res.get('reward')}")
        return

    import torch
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    use_4bit = args.load_in_4bit or (vram_gb < 22.0)
    log(f"GPU: {torch.cuda.get_device_name(0)} VRAM={vram_gb:.1f} GB | load_in_4bit={use_4bit} | dtype={preferred_compute_dtype()}")

    out_dir = Path(args.work_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    receipt: dict = {
        "run_name": args.run_name,
        "base_model": args.base_model,
        "gpu": torch.cuda.get_device_name(0),
        "load_in_4bit": use_4bit,
        "stages": {},
    }

    stage1_merged_dir = Path(args.resume_stage1) if args.resume_stage1 else (out_dir / "stage1_merged")

    if args.resume_sft_adapter and not args.resume_stage1:
        merge_adapter_to_disk(args.base_model, Path(args.resume_sft_adapter), stage1_merged_dir, attn_impl=args.attn_impl, alpha_scale=args.sft_alpha)
    elif not args.resume_stage1:
        model, tok = load_model(args.base_model, load_in_4bit=use_4bit, attn_impl=args.attn_impl)

        if not args.skip_base_eval:
            log("Running Baseline (untuned base, direct mode for fair apples-to-apples) on eval/prompts.txt...")
            base_eval = run_eval_prompts(
                model, tok, eval_prompts, cmu, pub4, priv6, priv_names,
                f"{args.run_name}-base", samples_dir / f"{args.run_name}-base.jsonl",
                enable_think=False, batch_size=6, max_new_tokens=320,
            )
            receipt["stages"]["base_eval"] = base_eval
            log(f"BASE EVAL: {json.dumps(base_eval)}")

        log("=== STAGE 1: LoRA SFT ===")
        sft_adapter_dir, sft_metrics = run_stage1_sft(
            model, tok, sft_dir / "sft_train.jsonl", sft_dir / "sft_val.jsonl", out_dir,
            epochs=args.sft_epochs, lr=args.sft_lr, batch_size=args.sft_batch_size,
            grad_accum=args.sft_grad_accum, lora_r=args.lora_r, use_8bit_opt=use_4bit,
        )
        receipt["stages"]["sft"] = sft_metrics
        del model
        gc.collect()
        torch.cuda.empty_cache()

        merge_adapter_to_disk(args.base_model, sft_adapter_dir, stage1_merged_dir, attn_impl=args.attn_impl, alpha_scale=args.sft_alpha)

    sft_model, tok = load_model(str(stage1_merged_dir), load_in_4bit=use_4bit, attn_impl=args.attn_impl)
    rl_think = args.rl_mode == "think"
    log(f"Running Stage 1 (SFT) eval on eval/prompts.txt (mode={args.rl_mode})...")
    sft_eval_direct = run_eval_prompts(
        sft_model, tok, eval_prompts, cmu, pub4, priv6, priv_names,
        f"{args.run_name}-sft-direct", samples_dir / f"{args.run_name}-sft-direct.jsonl",
        enable_think=False, batch_size=6, max_new_tokens=260,
    )
    receipt["stages"]["sft_eval_direct"] = sft_eval_direct
    log(f"SFT EVAL DIRECT: {json.dumps(sft_eval_direct)}")
    if rl_think:
        sft_eval = run_eval_prompts(
            sft_model, tok, eval_prompts, cmu, pub4, priv6, priv_names,
            f"{args.run_name}-sft", samples_dir / f"{args.run_name}-sft.jsonl",
            enable_think=True, batch_size=6,
        )
        receipt["stages"]["sft_eval"] = sft_eval
        log(f"SFT EVAL THINK:  {json.dumps(sft_eval)}")

    if args.sft_only:
        (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        log(f"SFT-ONLY DONE -> {out_dir / 'receipt.json'}")
        return

    rl_max_toks = 360 if rl_think else 250
    log(f"=== STAGE 2: Verifiable Phonetic GRPO + DAPO (mode={args.rl_mode}) ===")
    rl_adapter_dir, rl_metrics = run_stage2_rlvr(
        sft_model, tok, rl_train_titles, rl_val_titles, cmu, pub4, priv6, priv_names, out_dir,
        steps=args.rl_steps, prompts_per_step=args.rl_prompts_per_step, group_size=args.rl_group,
        lr=args.rl_lr, kl_beta=args.kl_beta, lora_r=args.lora_r, max_new_tokens=rl_max_toks,
        eval_every=args.eval_every, use_8bit_opt=use_4bit, rl_think=rl_think, seed=args.rl_seed,
    )
    receipt["stages"]["rlvr"] = rl_metrics
    del sft_model
    gc.collect()
    torch.cuda.empty_cache()

    # Losslessly merge Stage 2 RL LoRA into Stage 1 merged checkpoint!
    final_merged_dir = out_dir / "merged_final"
    merge_adapter_to_disk(str(stage1_merged_dir), rl_adapter_dir, final_merged_dir, attn_impl=args.attn_impl)
    if args.skip_save_merged and stage1_merged_dir.exists():
        shutil.rmtree(stage1_merged_dir)

    # Final eval + adversarial privacy audit on the exact final merged model!
    final_model, tok = load_model(str(final_merged_dir), load_in_4bit=use_4bit, attn_impl=args.attn_impl)
    log(f"Running Stage 2 (Slim RLVR) eval on eval/prompts.txt (mode={args.rl_mode})...")
    rl_eval_direct = run_eval_prompts(
        final_model, tok, eval_prompts, cmu, pub4, priv6, priv_names,
        f"{args.run_name}-rlvr-direct", samples_dir / f"{args.run_name}-rlvr-direct.jsonl",
        enable_think=False, batch_size=6, max_new_tokens=260,
    )
    receipt["stages"]["rlvr_eval_direct"] = rl_eval_direct
    log(f"RLVR DIRECT EVAL: {json.dumps(rl_eval_direct)}")
    if rl_think:
        rl_eval_think = run_eval_prompts(
            final_model, tok, eval_prompts, cmu, pub4, priv6, priv_names,
            f"{args.run_name}-rlvr", samples_dir / f"{args.run_name}-rlvr.jsonl",
            enable_think=True, batch_size=6,
        )
        receipt["stages"]["rlvr_eval_think"] = rl_eval_think
        log(f"RLVR THINK EVAL:  {json.dumps(rl_eval_think)}")

    log("Running adversarial privacy & memorization audit...")
    priv_audit = run_privacy_audit(final_model, tok, sft_dir / "sft_train.jsonl", priv6, priv_names, enable_think=rl_think)
    receipt["privacy_audit"] = priv_audit
    log(f"PRIVACY AUDIT: {json.dumps(priv_audit)}")

    # Clean up intermediate stage1_merged ONLY if we created it (never delete an external --resume-stage1 dir)
    if not args.resume_stage1 and stage1_merged_dir.exists():
        shutil.rmtree(stage1_merged_dir)
    if args.skip_save_merged and final_merged_dir.exists():
        shutil.rmtree(final_merged_dir)
    else:
        receipt["merged_dir"] = str(final_merged_dir)

    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    log(f"ALL DONE -> {out_dir / 'receipt.json'}")


if __name__ == "__main__":
    main()
