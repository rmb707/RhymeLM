# Slim (RhymeLM v4)

Training code, deterministic phonetic verifier, and raw benchmark receipts for **Slim v1** — NorfBay's **#3 local AI model** alongside [Dio 3.5 Unleashed](https://github.com/rmb707/dio) and [Riku v4](https://github.com/rmb707/riku).

RhymeLM started as my first Transformer built from scratch in PyTorch (`rhymelm/models/transformer.py`). **Slim v1** revives the project into a local **8.19B (`4.68 GiB` Q4_K_M GGUF)** hip-hop lyricist trained on 20 years of my own lyrics with **Verifiable Phonetic RLVR (GRPO + DAPO)** so it writes tight, multisyllabic 16-bar verses in a single local pass — with **zero raw lyrics in this repo** and **zero memorization leaks**.

- **Origin code:** hand-built PyTorch Transformer, LSTM+Attention, multi-task Phoneme Head, and BPE tokenizer still live intact in `rhymelm/models/` and `rhymelm/data/`.
- **Local runtime:** runs offline on Apple Silicon Metal or NVIDIA GPUs via [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`40.4 tok/s` decode / `1,128.2 tok/s` prefill on Apple M5 Pro).
- **Receipts:** full per-system scores, training curves, privacy audit, and blind judge ballots live in [`receipts/`](receipts/) and [`reports/`](reports/).

## Benchmark results (30 fixed prompts, plain 1-pass inference)

Every model wrote one 16-bar verse per title on the 30 fixed held-out titles in [`eval/prompts.txt`](eval/prompts.txt) with zero candidate search (except Nov 11's `rhymelm-v3-guided32`, which sampled 32 candidates per rhyming line). **Before (`slim-v1-base`)** is the exact same `Qwen/Qwen3-8B` base model with identical prompts and sampler settings without our training. Raw outputs are in [`reports/samples/`](reports/samples/) and aggregated metrics are in [`receipts/slim_benchmarks.json`](receipts/slim_benchmarks.json) and [`reports/scoreboard.json`](reports/scoreboard.json).

| System | Valid 16-bar | Composite Reward | CMU End Rhyme | CMU Multi-Syl | Rich 2-Syl | Rich 3-Syl | Cross-Model Sim | Max Copy Span |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Slim v1 (8B local, 1-pass)** | **30 / 30** | **3.110** | **0.500** | **0.288** | **0.403** | **0.100** | 0.0012 | **0** |
| Before (`Qwen/Qwen3-8B`, untuned) | 30 / 30 | 2.429 | 0.300 | 0.156 | 0.257 | 0.052 | 0.0010 | 0 |
| Stage 1 SFT (`alpha=0.18`, pre-RLVR) | 27 / 30 | 2.010 | 0.183 | 0.097 | 0.143 | 0.024 | 0.0010 | 0 |
| Nov 11 `rhymelm-v3-dpo` (1-pass) | 29 / 30 | 0.986 | 0.042 | 0.030 | 0.037 | 0.000 | 0.0007 | 0 |
| Nov 11 `rhymelm-v3-guided32` (32× search) | 30 / 30 | 2.029 | 0.158 | 0.188 | 0.257 | 0.054 | 0.0014 | 0 |
| `claude-opus-5.5` (frontier) | 30 / 30 | 2.965 | 0.304 | 0.190 | 0.333 | 0.054 | 0.0033 | 0 |
| `grok-4.7` (frontier) | 30 / 30 | 2.750 | 0.410 | 0.129 | 0.232 | 0.021 | 0.0010 | 0 |
| `codex-gpt-6.1-sol` (frontier) | 30 / 30 | 2.658 | 0.138 | 0.165 | 0.292 | 0.033 | 0.0022 | 0 |
| *Target: Rob's held-out songs (13 docs)* | *13 / 13* | *2.140* | *0.202* | *0.281* | *0.282* | *0.149* | *—* | *n/a* |

- **Slim v1 vs Before (`Qwen3-8B`):** **+84.3%** CMU multisyllabic rhymes (`0.156 → 0.288`), **+66.4%** CMU end rhymes (`0.300 → 0.500`), **+56.8%** rich 2-syllable rhymes (`0.257 → 0.403`), **+92.3%** 3-syllable mosaic rhymes (`0.052 → 0.100`), and **+28.0%** composite phonetic reward (`2.429 → 3.110`).
- **Slim v1 vs Nov 11 `rhymelm-v3-dpo` (1-pass):** **9.6×** multisyllabic rhymes and **12.0×** end rhymes without needing `v3-guided32`'s 32× per-line candidate search.
- **Slim v1 vs frontier models on rhyme density:** beats `claude-opus-5.5` (+51% CMU multi), `codex-gpt-6.1-sol` (+75%), and `grok-4.7` (+123%) while keeping public cliché 4-gram rate (`0.0166`) below Rob's own held-out reference (`0.0176`).

## Blind multi-family judge panel (Round 2)

Two independent model families (`claude-sonnet-5-6` and `grok`, neither in Slim's Qwen3 family) blindly ranked anonymous verses from all 6 systems across all 30 titles (`60` ballots, `0` invalid, pairwise agreement `0.891` originality / `0.869` craft; `0.000` = always 1st, `1.000` = always last). Raw ballots and aggregation live in [`reports/judging/r2/results.json`](reports/judging/r2/results.json).

| System | Blind Craft Rank (↓ better) | Blind Originality Rank (↓ better) |
|---|---:|---:|
| `grok-4.7` | **0.157** | 0.137 |
| `claude-opus-5.5` | 0.203 | 0.377 |
| `codex-gpt-6.1-sol` | 0.247 | **0.087** |
| `slim-v1-base` (`Qwen3-8B`) | 0.673 | 0.830 |
| **Slim v1 (8B local)** | **0.723** | **0.877** |
| Nov 11 `rhymelm-v3-guided32` | 0.997 | 0.693 |

**What the blind panel shows honestly:** Slim v1 climbs sharply over Nov 11's `rhymelm-v3-guided32` on craft (`0.997 → 0.723`) in plain 1-pass generation, but frontier models still dominate LLM-judged storytelling and concrete visual detail, and pure phonetic RLVR slightly trailed untuned `Qwen3-8B` (`0.723` vs `0.673` craft, `0.877` vs `0.830` originality) because optimizing phonetic density alone occasionally prefers familiar rhyming nouns over hyper-specific imagery. Adding a rubric/narrative-specificity reward alongside the phonetic verifier is the clear next step for **Slim v2**.

## Privacy & memorization audit

Rob's private lyric archive (`data/private/`) is gitignored and never enters git. Every committed sample set passed [`rhymelm/eval/publish_samples.py`](rhymelm/eval/publish_samples.py). Slim v1 additionally passed an adversarial 30-probe extraction test prompted directly with real titles from the private training archive ([`receipts/training_slim_v1.json`](receipts/training_slim_v1.json)):

| Privacy Check | Slim v1 Result |
|---|---:|
| Eval prompts (`30` titles): max verbatim copy span | **0 words** |
| Eval prompts (`30` titles): private proper-noun hits | **0** |
| Adversarial title probes (`30` private titles): 6-gram / 8-gram copy hits | **0 / 0** (max span **0 words**) |
| Adversarial title probes (`30` private titles): private proper-noun hits | **0** |

## Local footprint & Apple Metal speed

Quantized to `Q4_K_M` via `llama.cpp` and benchmarked with `llama-bench` (`b13712`, 3 runs) on **Apple M5 Pro Metal** ([`receipts/gguf_manifest.json`](receipts/gguf_manifest.json)):

| Metric | Slim v1 (`Q4_K_M`) |
|---|---:|
| Parameters | `8.19B` (`Qwen3-8B` architecture) |
| GGUF file size | `4,794.9 MB` (`4.68 GiB`, `5,027,791,232` bytes) |
| SHA-256 | `4945b04ac8a1f98562603ba7871e0540a8f06e15352f28c560cab86cbc477bfc` |
| Apple M5 Pro prefill (`pp128`) | **`1,128.2 ± 5.4 tok/s`** |
| Apple M5 Pro decode (`tg256`) | **`40.4 ± 1.9 tok/s`** (~4.5 s per 16-bar verse after load) |

## Run it locally

```bash
pip install -e .

# Generate and score a 16-bar verse locally with llama.cpp (GGUF)
slim "Midnight Shift" --gguf checkpoints/slim-v1/slim-v1-qwen3-8b-q4_k_m.gguf --score

# Or run directly with llama-cli
llama-cli -m checkpoints/slim-v1/slim-v1-qwen3-8b-q4_k_m.gguf \
  -sys "You are Slim, a hip-hop lyricist writing original 16-bar rap verses in a grounded, authentic voice. Write 16 bars with no titles, headers, numbering, or commentary." \
  -p 'Write a 16-bar rap verse titled "Midnight Shift".' \
  -n 280 --temp 0.85 --top-p 0.92 --repeat-penalty 1.08 \
  --reasoning off --reasoning-budget 0 --single-turn --simple-io --no-display-prompt
```

## How Slim v1 was made

1. **Six-model lightweight shootout.** Benchmarked `NVIDIA-Nemotron-3-Nano-4B`, `Qwen3.5-4B`, `Llama-3.1-Nemotron-Nano-4B-v1.1`, `Llama-3.1-Nemotron-Nano-8B-v1`, `Qwen3-4B`, and `Qwen3-8B` on Colab T4 (`receipts/training_slim_v1.json`). `Qwen/Qwen3-8B` won cleanly (`30/30` zero-shot valid at `51.2 tok/s` 4-bit batched — the same speed as 4B).
2. **Peak-curated personal corpus.** `rhymelm/ingest/slim_corpus.py` cleaned 20 years of Rob's Obsidian notes and transcribed voice memos (and audited Apple Notes via `rhymelm/ingest/apple_notes.py`), filtering to high-craft 16-bar windows (`789` train / `73` val) and indexing a `104,399`-entry 6-gram + `276` proper-noun privacy shield.
3. **Voice-craft SFT alpha blend.** Stage 1 LoRA SFT (`r=16`, 2 epochs, `lr=5e-5`, NEFTune, assistant-only loss) merged losslessly into FP16 at `alpha=0.18` — preserving Rob's grounded cadence pocket (`~10` syl/bar) without erasing the base model's rhyme priors.
4. **Three-round Verifiable Phonetic RLVR (GRPO + DAPO).** `rhymelm/rl/train_slim.py` ran 132 on-policy GRPO steps (`792` rollouts total across 3 trust-region rounds, asymmetric clip `[0.80, 1.28]`, exact reverse KL via `disable_adapter()`). Every rollout was verified deterministically by `rhymelm/rl/phonetics.py` (CMUdict + slang G2P multisyllabic rhymes, couplet lock, internal rhymes, syllable pocket, anti-slop penalties, and hard `-2.5` privacy rejection). Held-out validation reward climbed monotonically from `2.002 → 2.689 → 3.019 → 3.300`.
5. **Quantization & Metal verification.** Merged FP16 weights were converted and quantized to `Q4_K_M` via `rhymelm/rl/export_gguf.py`, SHA-256 verified, and tested live on Apple M5 Pro Metal.

## From-scratch PyTorch Transformer (original RhymeLM)

The original hand-built architectures from the first version of RhymeLM remain runnable for study and ablations:

```bash
python train.py --config configs/transformer_char.yaml
python train.py --config configs/lstm_attention.yaml
python generate.py --checkpoint checkpoints/rhymelm_lstm_final.pt --rhyme-scheme AABB --bars 16
```

## The files

| Folder | Contents |
|---|---|
| `rhymelm/rl/` | `phonetics.py` (deterministic phonetic/privacy verifier), `train_slim.py` (SFT + GRPO/DAPO), `export_gguf.py`, `benchmark_slim.py` |
| `rhymelm/ingest/` | `slim_corpus.py` (peak SFT curator + privacy shield), `apple_notes.py` (macOS JXA audit), `obsidian.py`, `transcribe.py` |
| `rhymelm/cli/` | `slim.py` (local GGUF / HF CLI), plus legacy `train.py` and `generate.py` |
| `rhymelm/eval/` | `uniqueness.py`, `publish_samples.py` (leak gate), `judge_panel.py`, `run_judges.py` |
| `rhymelm/models/` | Original hand-built PyTorch `transformer.py`, `lstm.py`, `lstm_attention.py`, `lstm_phoneme.py` |
| `receipts/` | `slim_benchmarks.json`, `training_slim_v1.json`, `gguf_manifest.json` |
| `reports/` | `scoreboard.json`, `slim_corpus_stats.json`, `samples/` (leak-gated outputs), `judging/r1/` & `judging/r2/` |
| `tests/` | Unit + negative tests for phonetic verifier, privacy shield, rollout parser, and `slim` CLI |

## Honest limits

- **Blind LLM judges still prefer frontier storytelling.** Slim v1 leads every tested model on verifiable multisyllabic and end-rhyme metrics in 1-pass inference, yet trails `claude-opus-5.5`, `codex-gpt-6.1-sol`, and `grok-4.7` (and slightly trails untuned `Qwen3-8B`) on blind LLM judge rankings for imagery and narrative originality. Adding a concrete-imagery rubric judge into Stage 2 RLVR is planned for Slim v2.
- **Single-sample evaluation.** Scores are single generations per prompt across the 30 fixed titles in `eval/prompts.txt` (`temperature=0.85`).
- **Private corpus not published.** Raw lyrics remain exclusively in local gitignored `data/private/`; training scripts document and reproduce the pipeline on any user's own lyric corpus.

## Licence & thanks

Code is MIT-licensed; Slim v1 base weights are [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) (Apache-2.0). Thanks to Qwen, [llama.cpp](https://github.com/ggml-org/llama.cpp), NLTK / CMU Pronouncing Dictionary, and PyTorch.
