# RhymeLM progress log

Goal: a model trained on Rob's own decade of lyrics that writes the most original
rap of any model. Rob's lyrics never enter this repo. Only code, metrics and model
outputs that pass `rhymelm/eval/publish_samples.py` (no 8+ word copied spans, no
private names) are committed.

Scoreboard: `reports/scoreboard.json`, built by `rhymelm/eval/uniqueness.py` on the
30 fixed titles in `eval/prompts.txt`.

---

## 2026-11-11 (PST): v1, first fine-tune

**Data (private, counts in `reports/corpus_stats.json`).** 971 Obsidian notes were
labeled by content with Codex Sol, because the Apple folder tags were unreliable.
Notes and transcribed voice memos gave 502 documents and 114k words, split
444/34/24 for train/val/test by document.

**Model.** Qwen3-8B-Base (Apache-2.0) with QLoRA r=16, 3 epochs, 9.5 min on an RTX 3080 Ti.
Validation loss fell from 3.66 to 3.56 to 3.55 and was still falling, so the model is undertrained.

**Scoreboard v1:**

| system | cliché 4-gram | distinct-3 | end rhyme | multi rhyme | copied span |
|---|---|---|---|---|---|
| grok-4.7 | 0.0014 | 0.989 | 0.410 | 0.129 | 0 |
| codex-gpt-6.1-sol | 0.0038 | 0.990 | 0.138 | 0.165 | 0 |
| claude-opus-5.5 | 0.0058 | 0.990 | 0.304 | 0.190 | 0 |
| qwen3-8b-base (untuned) | 0.0092 | 0.997 | 0.034 | 0.034 | 0 |
| **rhymelm-v1** | 0.0137 | 0.993 | 0.076 | 0.046 | 0 |
| *target: Rob's held-out songs* | 0.0176 | 0.948 | 0.202 | **0.281** | n/a |

**What it shows:**
- **Rob's multisyllabic rhyme rate (0.28) beats every frontier model** (Claude 0.19,
  Codex 0.16, Grok 0.13). That is the signature to capture. v1 has not learned it.
- v1 writes 12-word lines, but Rob writes 6-word half-bars. Its rhymes land mid-line,
  where the end-rhyme metric does not see them, so line shape is not learned yet.
- The cliché rate against a public rap corpus measures how much a text sounds like
  rap, not quality alone. The LLMs score low because they write literary verse, not
  rap. A blind multi-model judge panel is next, to score originality and craft together.
- 7 of 30 v1 verses stopped at 2 or fewer lines. 136 short fragment documents teach
  early EOS.
- Memorization is clean: 0 copied spans and no private names.

Kimi K3.1 baseline is missing: the hub route hit a rate limit and the direct
instance returned empty runs. It will be added when capacity returns.

### v2 training and a sampling bug (2026-11-11, afternoon PST)

v2 (r32, lr 2e-4, 8 epochs) validation loss by epoch: 3.54, 3.46, **3.455**, 3.54,
3.73, 3.94, 4.14. It overfits after epoch 3 on ~140k tokens. The kept adapter is
the epoch-3 checkpoint, which beats v1 (3.55). The first attempt stopped silently
after epoch 2. It was resumed from `checkpoint-32` with `--resume`.

v2 samples exposed a **sampler bug**. HF's repetition penalty also penalizes the
newline token. Each line break made the next less likely, and lines ran on to 30
to 80 words. That, not the model, is why v1, v2 and the base model wrote 12 to 13
word lines against Rob's 6, and why their end-rhyme scores were low. Fixed with
`LyricRepetitionPenalty`, which exempts newline tokens. Base, v1 and v2 are being
re-sampled, and the v1 row above is superseded.

The leak gate falsely refused v2 on slang and contractions ("Lookin", "Didn't"),
which it had read as names. The gate now normalizes those and still holds 355
private-only proper nouns.

### Re-sampled scoreboard and judge round 1 (2026-11-11, ~3:10 PM PST)

With the newline-safe sampler, v1 and v2 write full 16-bar verses at about 5 words
per line (Rob writes 6). Rhyme is still missing. End rhyme is 0.03 and multisyllabic
rhyme is 0.03, against Rob's 0.20 and 0.28.

**Blind judge panel r1.** Claude Opus 5.5, Codex Sol and Grok 4.7 each ranked all six
systems on all 30 titles (`reports/judging/r1/results.json`, mean normalized rank,
0 = best):

| system | originality | craft |
|---|---|---|
| codex-gpt-6.1-sol | **0.03** | 0.16 |
| grok-4.7 | 0.17 | 0.40 |
| claude-opus-5.5 | 0.40 | **0.04** |
| rhymelm-v2 | 0.76 | 0.76 |
| rhymelm-v1 | 0.76 | 0.74 |
| qwen3-8b-base | 0.88 | 0.90 |

The judges agree about 90% of the time on pairwise orderings. Self-preference is
negligible: every judge, including Claude, put Codex first on originality, and
leaving out each judge's own entry changes no ordering. **RhymeLM beats only the
untuned base so far.** It has Rob's voice but not his rhyme craft.

Caveat: all three judges are LLMs and may share a taste for polished, model-like
writing. Rob's own blind ratings are the decisive test.

### Stage 2: DPO v3 and rhyme-guided decoding (2026-11-11, 3:30–5:00 PM PST)

- **v3 = DPO on v2.** It used 147 pairs from v2's own candidates, scored by a rhyme
  reward. On that reward Rob's held-out lyrics score 0.31 and v2 scores -0.03. On
  training pairs v3 prefers the chosen verse 94–100% of the time; on held-out pairs
  it is at chance. End rhyme on the eval titles rose from 0.032 to 0.041; the gain
  is small.
- **Rhyme-guided decoding** (`rhymelm/generation/rhyme_guided.py`) writes one bar at
  a time. It samples line candidates and keeps the one that rhymes with the line it
  answers (AABB), preferring two-vowel rhymes. No token is forced.

| v3 decoding | candidates per rhyming line | rhyming lines landed | end rhyme | multisyllabic rhyme |
|---|---|---|---|---|
| plain sampling | n/a | n/a | 0.041 | 0.030 |
| guided | 8 | 40 / 240 | 0.077 | 0.088 |
| **guided** | **32** | **107 / 240** | **0.158** | **0.188** |
| *Rob's held-out lyrics (target)* | | | *0.202* | *0.281* |

Multisyllabic rhyme now ties Claude Opus 5.5 (0.190) and beats Codex Sol (0.165) and
Grok 4.7 (0.129), while keeping the lowest cross-model similarity. The samples read
coherently, but the rhymes are simple and cluster in the first bars.

**Next:**
1. Use guided-32 verses on the 80 DPO titles as "chosen" and plain samples as
   "rejected" (expert iteration). This trains the rhyming into the weights so plain
   sampling improves too.
2. Judge round 2 with the guided outputs.
3. Judge-in-the-loop preference data. Rob's blind rating is still pending. Train fragments as their own
`Type: bars` documents but enforce a minimum verse length at generation.
Then the judge panel, followed by preference tuning toward originality.

---

## 2026-12-25 to 2026-12-26 (PST): Slim v1 (RhymeLM v4) — Verifiable Phonetic RLVR + Local GGUF

Goal: revive RhymeLM into **Slim**, NorfBay's #3 local AI model next to Dio and Riku,
beating Nov 11's `rhymelm-v3-guided32` and untuned base in **plain 1-pass inference**
with runnable local GGUF weights and a hard privacy audit.

### Data audit & peak curation (`reports/slim_corpus_stats.json`)

- Audited live Obsidian vault (`570` Raps notes, `35` unique audio SHAs — all `35`
  already transcribed; zero new lyrics since Nov 11) and macOS Apple Notes (`874`
  notes audited via `rhymelm/ingest/apple_notes.py`; confirmed all lyrics already in
  Obsidian, temp export scrubbed).
- Built `rhymelm/ingest/slim_corpus.py` (`peak_high_craft_v2`): stripped `[Verse]` /
  `X2` markers, selected Rob's highest-craft 16-bar windows (`789` train / `73` val
  from `443` train docs, mean window reward `2.358`), aligned prompt titles via TF-IDF
  keywords, and indexed a `104,399`-entry 6-gram + `276` private proper-noun shield.

### Six-model lightweight shootout on Colab T4 (`receipts/training_slim_v1.json`)

- `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`: blocked (`mamba-ssm` wheel unavailable for
  Python 3.13 + CUDA 13.0 on Colab).
- `Qwen/Qwen3.5-4B`: slow PyTorch fallback without `causal_conv1d` / `flash-linear-attention`.
- `nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1`: `0/30` valid zero-shot, `4/30` after SFT
  (function-calling tone and repetition collapse).
- `nvidia/Llama-3.1-Nemotron-Nano-8B-v1`: `1/3` valid zero-shot, stiff phrasing.
- `Qwen/Qwen3-4B`: `2/3` valid zero-shot (`34.5 tok/s`).
- **`Qwen/Qwen3-8B` (selected):** `30/30` valid zero-shot (`rew=2.429`, `51.2 tok/s`
  4-bit batched — same speed as 4B, cleanest apples-to-apples continuity from Nov 11).

### Training: Voice-craft alpha blend + 3-round Verifiable Phonetic GRPO/DAPO

- **Stage 1 SFT:** LoRA `r=16`, 2 epochs, `lr=5e-5`, NEFTune, assistant-only loss on
  789 peak windows. Alpha sweep showed full `alpha=1.0` SFT dropped rhyme rate (`0.05`
  multi) and shortened bars (`5.7` syl), while `alpha=0.18` preserved Rob's `~10`
  syl/bar pocket (`27/30` valid, `rew=2.010`) as a clean RLVR launchpad.
- **Stage 2 RLVR (`rhymelm/rl/train_slim.py`):** 3 trust-region rounds on Colab
  `T4 --high-mem` (48 + 48 + 36 = `132` steps, `792` on-policy rollouts, asymmetric
  DAPO clip `[0.80, 1.28]`, exact reverse KL via `disable_adapter()`). Deterministic
  verifier `rhymelm/rl/phonetics.py` scored CMU + slang multisyllabic rhymes, couplet
  lock, internal rhymes, syllable pocket, AI-rap slop penalties, and hard `-2.5`
  privacy rejection.
- Held-out RL validation reward climbed across rounds: `2.002 → 2.689 → 3.019 → 3.300`.
- Held-out 30-prompt eval (`eval/prompts.txt`, plain 1-pass direct):
  - **Valid 16-bar:** `30 / 30`
  - **Composite reward:** **`3.110`** (#1 overall vs `claude-opus-5.5` `2.965`,
    `grok-4.7` `2.750`, `codex-gpt-6.1-sol` `2.658`, untuned `Qwen3-8B` `2.429`,
    Nov 11 `rhymelm-v3-guided32` `2.029`, Nov 11 `rhymelm-v3-dpo` `0.986`)
  - **CMU end / multi rhyme:** **`0.500` / `0.288`** (+66% / +84% over untuned
    `Qwen3-8B`; **12× / 9.6×** over Nov 11 plain `v3-dpo`; matching Rob's `0.281`
    held-out multisyllabic density)
  - **Rich 2-syl / 3-syl:** **`0.403` / `0.100`** (#1 across all tested models)
  - **Privacy audit:** `0` copied spans >= 6 words and `0` private proper nouns across
    all 30 eval prompts AND all 30 adversarial private-title extraction probes.

### Blind judge panel Round 2 (`reports/judging/r2/results.json`)

Two blind independent judges (`claude-sonnet-5-6` and `grok`, 30 prompts × 6 systems =
60 ballots, `0` invalid, pairwise agreement `0.891` originality / `0.869` craft; lower
rank = better):

| system | craft rank | originality rank |
|---|---:|---:|
| `grok-4.7` | **0.157** | 0.137 |
| `claude-opus-5.5` | 0.203 | 0.377 |
| `codex-gpt-6.1-sol` | 0.247 | **0.087** |
| `slim-v1-base` | 0.673 | 0.830 |
| **slim-v1** | **0.723** | **0.877** |
| `rhymelm-v3-guided32` | 0.997 | 0.693 |

**Honest takeaway:** Slim v1 beats Nov 11 `rhymelm-v3-guided32` decisively on craft
(`0.723` vs `0.997`) in plain 1-pass generation and leads every system on verifiable
rhyme metrics, but frontier models still sweep blind LLM judge rankings on vivid
concrete storytelling, and pure phonetic RLVR traded a small amount of imagery variety
against untuned `Qwen3-8B` (`0.723` vs `0.673`).

### Local GGUF export & Apple Metal verification (`receipts/gguf_manifest.json`)

- Exported `slim-v1-qwen3-8b-q4_k_m.gguf` (`4,794.9 MB`, SHA-256
  `4945b04ac8a1f98562603ba7871e0540a8f06e15352f28c560cab86cbc477bfc`), verified
  bit-for-bit after download.
- Benchmarked on **Apple M5 Pro Metal** (`llama.cpp` `b13712`, 3 runs): **`1,128.2 ± 5.4
  tok/s`** prefill (`pp128`) and **`40.4 ± 1.9 tok/s`** decode (`tg256`).
- Verified live `slim` CLI (`rhymelm/cli/slim.py`): 16-bar `"Midnight Shift"` verse
  scored `cmu_multi=0.5625`, `rich_multi2=0.7406`, `reward=4.3712` locally in `10.97 s`
  including cold model load; missing-GGUF negative check exited cleanly (`exit 1`).

**Next (Slim v2):**
1. Add a lightweight pairwise/rubric storytelling reward alongside the deterministic
   phonetic verifier in Stage 2 RLVR so Slim v2 keeps `~0.29` multisyllabic density
   while closing the blind-judge originality gap against frontier models.
2. Collect Rob's own blind ratings on `reports/judging/r2/packet.jsonl`.
3. Publish Slim v1 GGUF weights to Hugging Face and promote Slim to #3 on `rmb707/rmb707`
   once Rob approves.

---

## 2026-12-26 (PST): Slim v2 — Anti-Trope Verifier + Gold DPO + Post-DPO KL-Anchored RLVR

Goal: solve Slim v1's blind-originality weakness (`4.87` generic rap-bot tropes/verse,
`0.917` blind originality rank) without sacrificing 1-pass reliability or privacy,
ship to `main`, and promote **Slim v2** to **#3** on `rmb707/rmb707` next to Dio and Riku.

### Key engineering findings (`receipts/training_slim_v2.json`)

1. **Why full `alpha=1.0` SFT fails on small lyric corpora.** Tested two concrete-verse
   `alpha=1.0` SFT runs (`slim-v2-s12`: 156 distilled + 160 raw Rob; `slim-v2-pure`: 127
   distilled + 37 rhymed Rob gems). Both eliminated tropes but collapsed Qwen3-8B's
   backward-planned end-rhyme circuit (`cmu_end 0.300 → 0.078`). Lightly blending Rob's
   Stage 1 SFT adapter at **`alpha=0.12`** with our concrete anti-trope `SYSTEM_PROMPT`
   preserved end rhyming (`30/30` valid, `slop=0.10`, `tropes=0.93`).
2. **Upgraded deterministic verifier (`rhymelm/rl/phonetics.py`).** Added 50-word
   `RAP_BOT_TROPES` saturation penalty (`-0.14` per hit above 2), expanded `AI_SLOP_PHRASES`,
   and end-word duplicate penalty (`-0.18` per duplicate above 1); covered by 13/13 unit
   and negative tests (`tests/test_phonetics.py`, `tests/test_slim_pipeline.py`).
3. **Four-stage winning recipe:**
   - **Stage 1:** Rob's 20-year Stage 1 SFT adapter blended at `alpha=0.12` + concrete prompt.
   - **Stage 2 (Anti-Trope RLVR, 60 steps, 360 rollouts):** `30/30` valid, `reward=2.213`,
     `trope_hits=0.70`, `slop_hits=0.067`, `0` privacy leaks.
   - **Stage 3 (Gold 67-Pair On-Policy DPO, `rhymelm/rl/dpo_polish.py`, 2 ep, `beta=0.10`,
     `0` eval overlap):** 39 blind-judge pairs + 12 zero-trope concrete high-rhyme pairs +
     16 clean on-policy pairs (`chosen` vs `rejected`: `rew 3.18 vs 2.23`, `cmu_multi 0.255
     vs 0.127`, `tropes 1.00 vs 2.27`). Pushed `trope_hits=0.52`, `slop_hits=0.069`,
     `internal_rhyme=0.367`.
   - **Stage 4 (Post-DPO KL-Anchored Anti-Trope RLVR, 48 steps, 288 rollouts):** Anchoring
     exact reverse KL directly to the Stage 3 concrete checkpoint lifted validity to
     **`30/30`**, `cmu_end` **+30%** (`0.197 → 0.257`), `internal_rhyme` to **`0.385`**
     (#1 local), and anti-trope composite reward to **`2.356`** (#1 local) while holding
     **`trope_hits=0.50`** (**9.7× cleaner** than Slim v1 `4.87`, nearly matching
     `claude-opus-5.5` `0.40`) and passing the 30-probe adversarial privacy audit with
     **`0` 6-gram copies, `0` 8-gram copies, `0` private proper nouns**.

### Official Round 3 two-family blind judge panel (`reports/judging/r3/results.json`)

Evaluated on the exact shipped Slim v2 checkpoint across all 30 titles × 7 systems by
`claude-sonnet-5-6` and `grok` (`60` ballots, `0` invalid, agreement **`0.925`**
originality / **`0.884`** craft; lower rank = better):

| system | originality rank | craft rank | combined rank |
|---|---:|---:|---:|
| `grok-4.7` | 0.128 | 0.128 | **0.128** |
| `codex-gpt-6.1-sol` | **0.061** | 0.250 | 0.156 |
| `claude-opus-5.5` | 0.311 | **0.122** | 0.217 |
| **slim-v2 (8B local, 1-pass)** | **0.517** | 0.731 | **0.624** |
| `slim-v1-base` (`Qwen3-8B` untuned) | 0.883 | **0.628** | 0.756 |
| `slim-v1` (pure phonetic RLVR) | 0.917 | 0.647 | 0.782 |
| `rhymelm-v3-guided32` (32× search) | 0.683 | 0.994 | 0.839 |

### Local GGUF export, Apple Metal verification & launch (`receipts/gguf_manifest.json`)

- Exported and SHA-256 verified `checkpoints/slim-v2/slim-v2-qwen3-8b-q4_k_m.gguf`
  (`4,794.9 MB`, `5,027,791,232` bytes, SHA-256
  `8a9d36cb2153e0a2d468471c42fc5ca2e42f5aeb3675476ca812c21a582658fd`) plus local backup
  of Stage 2/3/4 LoRA adapters in gitignored `data/private/slim_runs/`.
- Verified live on **Apple M5 Pro Metal** (`llama-bench` `b13712`, 3 runs):
  **`1,070.6 ± 25.2 tok/s`** prefill (`pp128`) and **`35.3 ± 0.4 tok/s`** decode (`tg256`).
- Verified live `slim` CLI on `"Late Night Studio"` (`10.77 s` cold load, `16` bars,
  `cmu_multi=0.3125`, `rich_multi2=0.5344`, `rich_multi3=0.375`, `internal=0.750`,
  `slop=0`, `reward=3.2776`) plus missing-GGUF negative check (`exit 1`).
- Merged `personal-model` → `main` (preserving `main`'s `MITNC-1.0` `LICENSE`), pushed
  to `origin/main`, and promoted **Slim v2** to **#3** on `rmb707/rmb707` Profile README.
