# Provenance

Models, data, and libraries used by **Slim v2** and **Slim v1** (`rhymelm/ingest/slim_corpus.py`,
`rhymelm/ingest/slim_v2_distill.py`, `rhymelm/rl/train_slim.py`, `rhymelm/rl/dpo_polish.py`,
`rhymelm/rl/export_gguf.py`, `rhymelm/eval`) and the earlier Nov 11 RhymeLM baseline
(`rhymelm/training/sft_qlora.py`).

## Models

| Model | Role | Licence | Notes |
|---|---|---|---|
| [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | **Slim v2 & v1 base model** | Apache-2.0 | Selected after 6-model Colab shootout (`30/30` zero-shot valid, `51.2 tok/s` 4-bit batched) |
| [Qwen/Qwen3-8B-Base](https://huggingface.co/Qwen/Qwen3-8B-Base) (`49e3418f...`) | Nov 11 baseline (`v1–v3`) | Apache-2.0 | Base LLM for the original Nov 11 QLoRA/DPO experiments |
| [Systran/faster-whisper-large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) (`edaa852e...`) | Voice-memo transcription | MIT | Transcribed Rob's private audio memos into text |

### Lightweight 2026 Candidates Evaluated & Rejected (2026-12-25)

| Candidate | Outcome | Measured Finding |
|---|---|---|
| `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | Blocked | Requires `mamba-ssm` wheel unavailable for Python 3.13 + CUDA 13.0 on Colab |
| `Qwen/Qwen3.5-4B` | Too slow on T4 | Fell back to slow reference PyTorch without `causal_conv1d` / `flash-linear-attention` |
| `nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1` | Rejected | `0/30` valid zero-shot; `4/30` after SFT (function-calling tone and line repetition) |
| `nvidia/Llama-3.1-Nemotron-Nano-8B-v1` | Rejected | `1/3` valid zero-shot with stiff corporate phrasing |
| `Qwen/Qwen3-4B` | Runner-up | `2/3` valid zero-shot (`34.5 tok/s`), no speed advantage over `Qwen3-8B` in 4-bit |

## Data

| Data | Licence | In repo? |
|---|---|---|
| Rob's 20-year personal lyrics (Obsidian notes, voice memos, Apple Notes audit) | All rights reserved (Rob) | **Never.** Lives in gitignored `data/private/` |
| Training-only preference pairs (`dpo_pairs_gold.jsonl`, 67 pairs, zero eval overlap) | Internal training artifact | **Never.** Lives in gitignored `data/private/` |
| CMU Pronouncing Dictionary (via NLTK) | BSD-style | Downloaded at runtime |
| `lyrics_raw.csv` (Kaggle "Rap Lyrics for NLP") | Third-party copyrighted | Public cliché-rate reference only; never used as training targets |

Every committed sample in `reports/samples/` passed `rhymelm/eval/publish_samples.py`
(zero verbatim spans >= 8 words against the private corpus, zero private proper nouns).
Both **Slim v2** and **Slim v1** passed a 30-probe adversarial title-extraction audit
(`0` 6-gram copies, `0` 8-gram copies, `0` private proper nouns).

## Export, Runtime & Code Licence

- **Slim v2 (`Q4_K_M`)**: `4,794.9 MB` (`5,027,791,232` bytes), SHA-256 `8a9d36cb2153e0a2d468471c42fc5ca2e42f5aeb3675476ca812c21a582658fd`, hosted at [huggingface.co/rmb707/Slim-v2](https://huggingface.co/rmb707/Slim-v2) ([`receipts/gguf_manifest.json`](receipts/gguf_manifest.json)). Measured on Apple M5 Pro Metal (`llama.cpp` `b13712`): `1,070.6 tok/s` prefill (`pp128`), `35.3 tok/s` decode (`tg256`).
- **Slim v1 (`Q4_K_M`)**: `4,794.9 MB` (`5,027,791,232` bytes), SHA-256 `4945b04ac8a1f98562603ba7871e0540a8f06e15352f28c560cab86cbc477bfc`. Measured on Apple M5 Pro Metal (`llama.cpp` `b13712`): `1,128.2 tok/s` prefill (`pp128`), `40.4 tok/s` decode (`tg256`).
- Repository code, verifier, documentation, and benchmark receipts are licensed under **MIT + NO CLAUDE License (MITNC-1.0)** (`LICENSE`); `Qwen/Qwen3-8B` base weights are Apache-2.0.
