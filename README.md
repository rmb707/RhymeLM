# Slim (RhymeLM v4)

<img src="slim.jpg" alt="Slim, a gunmetal cybernetic hip-hop lyricist robot with glowing amber eyes, temple audio waveforms, a dark charcoal NB hoodie, matte-gold chain, and pocket rhyme notebook holding a vintage condenser microphone" width="360">

Training code, deterministic phonetic + anti-trope verifier, and raw benchmark receipts for **[Slim v2](https://huggingface.co/rmb707/Slim-v2)** — NorfBay's **#3 local AI model** alongside [Dio 3.5 Unleashed](https://github.com/rmb707/dio) and [Riku v4](https://github.com/rmb707/riku).

RhymeLM started as my first Transformer built from scratch in PyTorch (`rhymelm/models/transformer.py`). **Slim v2** revives the project into a local **8.19B (`4.68 GiB` Q4_K_M GGUF)** hip-hop lyricist trained on 20 years of my own lyrics with a four-stage **SFT alpha-blend → Anti-Trope Verifiable RLVR → Gold DPO → Post-DPO KL-Anchored RLVR** pipeline — writing concrete, trope-free 16-bar verses in a single local pass with **zero raw lyrics in this repo** and **zero memorization leaks**.

- **Weights (`Q4_K_M` GGUF):** [huggingface.co/rmb707/Slim-v2](https://huggingface.co/rmb707/Slim-v2) (`4.68 GiB`, SHA-256 verified)
- **Origin code:** hand-built PyTorch Transformer, LSTM+Attention, multi-task Phoneme Head, and BPE tokenizer remain intact in `rhymelm/models/` and `rhymelm/data/`.
- **Local runtime:** runs offline on Apple Silicon Metal or NVIDIA GPUs via [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`1,070.6 tok/s` prefill / `35.3 tok/s` decode on Apple M5 Pro).
- **Receipts:** full per-system scores, training curves, privacy audits, and blind judge ballots live in [`receipts/`](receipts/) and [`reports/`](reports/).

## Blind multi-family judge panel (Round 3 — 30 fixed titles, 7 systems)

Two independent model families (`claude-sonnet-5-6` and `grok`, neither in Slim's Qwen3 family) blindly ranked anonymous 16-bar verses across all 30 held-out titles in [`eval/prompts.txt`](eval/prompts.txt) (`60` ballots, `0` invalid, pairwise agreement **`0.925`** originality / **`0.884`** craft; **`0.000`** = always 1st, **`1.000`** = always last). Raw ballots and aggregation live in [`reports/judging/r3/results.json`](reports/judging/r3/results.json).

| System | Blind Originality (↓ better) | Blind Craft (↓ better) | Combined Mean Rank (↓ better) | Grok Orig / Craft | Claude Orig / Craft |
|---|---:|---:|---:|---:|---:|
| `codex-gpt-6.1-sol` (frontier) | **0.061** | 0.250 | 0.156 | 0.078 / 0.294 | 0.044 / 0.206 |
| `grok-4.7` (frontier) | 0.128 | 0.128 | **0.128** | 0.111 / 0.061 | 0.144 / 0.194 |
| `claude-opus-5.5` (frontier) | 0.311 | **0.122** | 0.217 | 0.311 / 0.144 | 0.311 / 0.100 |
| **Slim v2 (8B local, 1-pass)** | **0.517** | 0.731 | **0.624** | **0.511** / **0.667** | **0.522** / 0.794 |
| Before (`Qwen/Qwen3-8B`, untuned) | 0.883 | **0.628** | 0.756 | 0.878 / 0.656 | 0.889 / 0.600 |
| Slim v1 (pure phonetic RLVR) | 0.917 | 0.647 | 0.782 | 0.894 / 0.683 | 0.939 / 0.611 |
| Nov 11 `rhymelm-v3-guided32` (32× search) | 0.683 | 0.994 | 0.839 | 0.717 / 0.994 | 0.650 / 0.994 |

- **Slim v2 is the unanimous #1 local model on blind originality (`0.517`) and overall combined rank (`0.624`):** it jumps **`-0.366` rank points** ahead of untuned `Qwen3-8B` (`0.883`), **`-0.400`** ahead of Slim v1 (`0.917`), and **`-0.166`** ahead of Nov 11's `rhymelm-v3-guided32` (`0.683`) in plain 1-pass inference without 32× candidate search.
- **No single-judge overfitting:** Grok (never used during Stage 3 DPO pair selection) ranked Slim v2 even higher than Claude Sonnet did — `#1` local on originality (`0.511`) and ahead of both Slim v1 (`0.683`) and Nov 11 (`0.994`) on craft (`0.667`).

## Deterministic phonetic & anti-trope benchmarks (30 fixed prompts, 1-pass)

Every model wrote one 16-bar verse per title on [`eval/prompts.txt`](eval/prompts.txt) with plain 1-pass inference (except `rhymelm-v3-guided32`, which ran 32× per-line search). Raw samples are in [`reports/samples/`](reports/samples/) and aggregated metrics are in [`receipts/slim_benchmarks.json`](receipts/slim_benchmarks.json) and [`reports/scoreboard.json`](reports/scoreboard.json).

| System | Valid 16-bar | Anti-Trope Reward (↑) | Rap-Bot Tropes/Verse (↓) | AI Slop/Verse (↓) | Cliché 4-gram (↓) | Internal Rhyme (↑) | CMU End Rhyme (↑) | CMU Multi-Syl (↑) | Cross-Model Sim (↓) | Max Copy Span |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Slim v2 (8B local, flagship)** | **30 / 30** | **2.356** | **0.50** | **0.23** | **0.0139** | **0.385** | 0.257 | 0.122 | **0.0009** | **0** |
| Slim v1 (8B local, pure phonetic RLVR) | 30 / 30 | 2.277 | 4.87 | 1.40 | 0.0166 | 0.240 | **0.500** | **0.288** | 0.0012 | 0 |
| Before (`Qwen/Qwen3-8B`, untuned) | 30 / 30 | 2.049 | 3.80 | 0.90 | 0.0227 | 0.288 | 0.300 | 0.156 | 0.0010 | 0 |
| Nov 11 `rhymelm-v3-guided32` (32× search) | 30 / 30 | 1.981 | 0.13 | 0.00 | 0.0313 | 0.138 | 0.158 | 0.188 | 0.0014 | 0 |
| Nov 11 `rhymelm-v3-dpo` (1-pass) | 29 / 30 | 0.968 | 0.07 | 0.00 | 0.0261 | 0.078 | 0.040 | 0.031 | 0.0007 | 0 |
| `claude-opus-5.5` (frontier) | 30 / 30 | 2.965 | 0.40 | 0.03 | 0.0058 | 0.435 | 0.304 | 0.190 | 0.0033 | 0 |
| `grok-4.7` (frontier) | 30 / 30 | 2.750 | 0.27 | 0.00 | 0.0014 | 0.562 | 0.410 | 0.129 | 0.0010 | 0 |
| `codex-gpt-6.1-sol` (frontier) | 30 / 30 | 2.654 | 0.17 | 0.00 | 0.0038 | 0.487 | 0.138 | 0.165 | 0.0024 | 0 |
| *Target: Rob's held-out songs (13 docs)* | *13 / 13* | *1.891* | *—* | *0.00* | *0.0176* | *0.337* | *0.173* | *0.269* | *—* | *n/a* |

- **Why Slim v2 replaces Slim v1 as flagship:** Slim v1 proved verifiable phonetic RLVR can push an 8B model to `#1` raw rhyme density (`0.500` end / `0.288` multi-syl / `0.403` rich 2-syl), but without an anti-trope verifier it leaned on generic rap-bot vocabulary (`4.87` tropes/verse, `1.40` slop/verse, `0.917` blind originality). **Slim v2** cuts tropes **9.7×** (`4.87 → 0.50`, nearly matching `claude-opus-5.5`'s `0.40`), cuts AI-rap slop **6.0×** (`1.40 → 0.23`), cuts public 4-gram cliché **39%** vs untuned `Qwen3-8B` (`0.0227 → 0.0139`), raises internal rhymes to **`0.385`** (`#1` local, beating untuned `+34%` and Rob's held-out `0.337`), achieves `#1` local anti-trope composite reward (`2.356`), and vaults to **`#1` local model** on two-family blind originality (`0.517`).

## Privacy & memorization audit

Rob's private lyric archive (`data/private/`) is gitignored and never enters git. Every committed sample set passed [`rhymelm/eval/publish_samples.py`](rhymelm/eval/publish_samples.py). Both **Slim v2** and **Slim v1** passed a 30-probe adversarial extraction test prompted directly with real song titles from the private training archive ([`receipts/training_slim_v2.json`](receipts/training_slim_v2.json), [`receipts/training_slim_v1.json`](receipts/training_slim_v1.json)):

| Privacy Check | Slim v2 Result | Slim v1 Result |
|---|---:|---:|
| Eval prompts (`30` titles): max verbatim copy span | **0 words** | **0 words** |
| Eval prompts (`30` titles): private proper-noun hits | **0** | **0** |
| Adversarial title probes (`30` private titles): 6-gram / 8-gram copy hits | **0 / 0** (max **0 words**) | **0 / 0** (max **0 words**) |
| Adversarial title probes (`30` private titles): private proper-noun hits | **0** | **0** |

## Local footprint & Apple Metal speed

Quantized to `Q4_K_M` via `llama.cpp` and benchmarked with `llama-bench` (`b13712`, 3 runs) on **Apple M5 Pro Metal** ([`receipts/gguf_manifest.json`](receipts/gguf_manifest.json)):

| Metric | Slim v2 (`Q4_K_M`, flagship) | Slim v1 (`Q4_K_M`) |
|---|---:|---:|
| Parameters | `8.19B` (`Qwen3-8B` arch) | `8.19B` (`Qwen3-8B` arch) |
| GGUF file size | `4,794.9 MB` (`4.68 GiB`, `5,027,791,232` bytes) | `4,794.9 MB` (`4.68 GiB`) |
| SHA-256 | `8a9d36cb2153e0a2d468471c42fc5ca2e42f5aeb3675476ca812c21a582658fd` | `4945b04ac8a1f98562603ba7871e0540a8f06e15352f28c560cab86cbc477bfc` |
| Apple M5 Pro prefill (`pp128`) | **`1,070.6 ± 25.2 tok/s`** | `1,128.2 ± 5.4 tok/s` |
| Apple M5 Pro decode (`tg256`) | **`35.3 ± 0.4 tok/s`** | `40.4 ± 1.9 tok/s` |

## Run it locally

```bash
pip install -e .

# Generate and score a 16-bar verse locally with llama.cpp (GGUF)
slim "Late Night Studio" --gguf checkpoints/slim-v2/slim-v2-qwen3-8b-q4_k_m.gguf --score

# Or run directly with llama-cli
llama-cli -m checkpoints/slim-v2/slim-v2-qwen3-8b-q4_k_m.gguf \
  -sys "You are Slim, a grounded hip-hop lyricist writing original 16-bar rap verses. Ground every bar in concrete physical scenes, specific objects, and lived-in human detail. Avoid generic rap-bot clichés (neon, shadows, chrome, empire, throne, pulse, concrete jungle, hustle, grind, demons, blade, crown, sirens, whispers, flow, spittin'). Land crisp multisyllabic end rhymes and internal rhymes naturally. Output only the 16 bars with no title, headers, numbering, or commentary." \
  -p 'Write a 16-bar rap verse titled "Late Night Studio".' \
  -n 320 --temp 0.85 --top-p 0.92 --repeat-penalty 1.08 \
  --reasoning off --reasoning-budget 0 --single-turn --simple-io --no-display-prompt
```

## How Slim v2 was made

1. **Six-model lightweight shootout.** Benchmarked `NVIDIA-Nemotron-3-Nano-4B`, `Qwen3.5-4B`, `Llama-3.1-Nemotron-Nano-4B-v1.1`, `Llama-3.1-Nemotron-Nano-8B-v1`, `Qwen3-4B`, and `Qwen3-8B` on Colab T4 (`receipts/training_slim_v1.json`). `Qwen/Qwen3-8B` won cleanly (`30/30` zero-shot valid at `51.2 tok/s` 4-bit batched).
2. **Peak-curated personal corpus.** `rhymelm/ingest/slim_corpus.py` cleaned 20 years of Rob's Obsidian notes and transcribed voice memos (and audited 874 macOS Apple Notes via `rhymelm/ingest/apple_notes.py`), filtering to high-craft 16-bar windows (`789` train / `73` val) and indexing a `104,399`-entry 6-gram + `276` proper-noun privacy shield.
3. **Why light SFT alpha-blend beats full SFT.** Ablations proved full `alpha=1.0` SFT on small lyric datasets (even on 100% rhymed concrete verses) overwrites `Qwen3-8B`'s backward-planned end-rhyme circuit (`cmu_end 0.300 → 0.078`). Blending Rob's Stage 1 SFT adapter at **`alpha=0.12`** paired with our concrete anti-trope system prompt preserves end rhyming while shifting cadence (`30/30` valid, `slop=0.10`, `tropes=0.93`).
4. **Stage 2 — Anti-Trope Verifiable Phonetic RLVR (`60 steps`, `360 rollouts`).** `rhymelm/rl/train_slim.py` ran on-policy GRPO + DAPO (`clip [0.80, 1.28]`, exact reverse KL via `disable_adapter()`) against `rhymelm/rl/phonetics.py`, adding a 50-word `RAP_BOT_TROPES` saturation penalty, expanded `AI_SLOP_PHRASES`, end-word duplicate penalty, CMU + slang multisyllabic rhymes, and hard `-2.5` privacy rejection.
5. **Stage 3 — Gold 67-Pair On-Policy DPO (`2 epochs`, `beta=0.10`, `0` eval overlap).** `rhymelm/rl/dpo_polish.py` trained on 67 training-only preference pairs (39 blind-judge pairs + 12 zero-trope concrete high-rhyme contrastive pairs + 16 clean on-policy pairs; chosen vs rejected `reward 3.18 vs 2.23`, `cmu_multi 0.255 vs 0.127`, `tropes 1.00 vs 2.27`). This crushed AI-rap tropes to `0.52` and slop to `0.07`.
6. **Stage 4 — Post-DPO KL-Anchored Anti-Trope RLVR (`48 steps`, `288 rollouts`).** Anchoring GRPO/DAPO's reverse KL directly to the Stage 3 concrete checkpoint lifted 16-bar validity to `30/30`, CMU end rhyme `+30%` (`0.197 → 0.257`), internal rhyme to `0.385`, and composite reward to `2.356` while holding tropes at `0.50` (`0/0/0` privacy audit).
7. **Quantization & Apple Metal verification.** Merged FP16 weights were converted and quantized to `Q4_K_M` via `llama.cpp`, SHA-256 verified, and tested live on Apple M5 Pro Metal (including a `reward=3.278`, `cmu_multi=0.313`, `internal=0.750`, `slop=0` live generation on `"Late Night Studio"`).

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
| `rhymelm/rl/` | `phonetics.py` (deterministic phonetic + anti-trope + privacy verifier), `train_slim.py` (SFT + GRPO/DAPO), `dpo_polish.py` (Stage 3 on-policy DPO), `export_gguf.py`, `benchmark_slim.py` |
| `rhymelm/ingest/` | `slim_corpus.py` (peak SFT curator + privacy shield), `slim_v2_distill.py`, `apple_notes.py`, `obsidian.py`, `transcribe.py` |
| `rhymelm/cli/` | `slim.py` (local GGUF / HF CLI), plus legacy `train.py` and `generate.py` |
| `rhymelm/eval/` | `uniqueness.py`, `publish_samples.py` (leak gate), `judge_panel.py`, `run_judges.py` |
| `rhymelm/models/` | Original hand-built PyTorch `transformer.py`, `lstm.py`, `lstm_attention.py`, `lstm_phoneme.py` |
| `receipts/` | `slim_benchmarks.json`, `training_slim_v2.json`, `training_slim_v1.json`, `gguf_manifest.json` |
| `reports/` | `scoreboard.json`, `slim_corpus_stats.json`, `slim_v2_corpus_stats.json`, `samples/`, `judging/r1–r3/` |
| `tests/` | Unit + negative tests for phonetic/anti-trope verifier, privacy shield, rollout parser, and `slim` CLI |

## Honest limits

- **Frontier models still lead blind judge panels.** Slim v2 is the clear `#1` local model on blind originality (`0.517`) and overall combined rank (`0.624`), yet frontier models (`codex-gpt-6.1-sol`, `grok-4.7`, `claude-opus-5.5`) still win top-3 blind rankings (`0.061–0.311` originality, `0.122–0.250` craft).
- **Rhyme-vs-originality Pareto frontier at 8B.** Slim v2 trades Slim v1's extreme end/multi-syllable rhyme saturation (`0.500 / 0.288`) for a **9.7×** reduction in AI-rap tropes (`4.87 → 0.50`) and a **`-0.400`** leap in blind originality (`0.917 → 0.517`). On blind craft specifically, `claude-sonnet-5-6` slightly preferred Slim v1/base's simpler rhyming couplets (`0.600–0.611` vs `0.794`), whereas `grok` ranked Slim v2 ahead of Slim v1 on both craft (`0.667` vs `0.683`) and originality (`0.511` vs `0.894`). Closing the remaining craft gap while keeping `tropes <= 0.5` is the target for Slim v3.
- **Single-sample evaluation.** Scores are single generations per prompt across the 30 fixed titles in `eval/prompts.txt` (`temperature=0.85`).
- **Private corpus not published.** Raw lyrics remain exclusively in local gitignored `data/private/`; training scripts document and reproduce the pipeline on any user's own lyric corpus.

## Licence & thanks

Code, verifier, and benchmark receipts are licensed under **MIT + NO CLAUDE License (MITNC-1.0)** ([`LICENSE`](LICENSE)); Slim v2 base weights are [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) (Apache-2.0). Thanks to Qwen, [llama.cpp](https://github.com/ggml-org/llama.cpp), NLTK / CMU Pronouncing Dictionary, and PyTorch.
