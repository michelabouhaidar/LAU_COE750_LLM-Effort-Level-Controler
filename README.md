# LLM Effort-Level Controller

A small RL **controller** that decides how much reasoning effort a frozen LLM should spend on each
question. The controller trains on replay of recorded reasoning traces; the LLM
(Qwen3.5-2B, served locally with vLLM) is never trained.

## How it works

Thinking longer usually gives better answers, but every token costs. For each question the controller picks
**how long the model may think** and **whether to try again**:

- **Levels L / M / H**: three thinking budgets per dataset (GSM8K: 2K / 4K / 16K tokens).
- **Actions**: run at L, M or H; run again at the same level; go up one level; stop (at most 3 runs).
  After several runs the final answer is the one given most often.
- **Reward**: each run costs −λ × its tokens ÷ the average tokens of one H run; stopping earns +1 if the
  final answer is right. λ is the token price (0.02 = cheap … 0.50 = expensive).
- **Gain**: the sum of one question's rewards. Controllers are compared on mean gain; **delta gain** is
  mean gain minus that of a baseline.
- **Replay**: every question was recorded 10 times with answers forced at every budget, so "run at M" looks
  up a recorded answer. Training never calls the model.

The controllers differ in what they see:

| Notebook | Controller | Sees |
|---|---|---|
| `01` | bandit, one run | the question |
| `02` | open loop (PPO), several runs | the question |
| `03a` | closed loop (PPO) | + the answers so far |
| `03b` | closed loop (PPO) | + the reasoning text |
| `03c` | closed loop (PPO), FULL | everything, including the model's signals (confidence, …) |
| `03d` | closed loop (PPO) | the question and the confidence only |
| `04` | closed loop (PPO) | only what a closed API returns |
| `05` | confidence table, no network | the confidence only |

## Results (test set)

Delta gain over the **best fixed plan** (one plan per dataset, chosen on train). ✓ = clearly better, ✗ = clearly
worse (95% paired bootstrap); otherwise no clear difference. +0.02 ≈ 2 more right answers per 100 questions for
the same token bill.

| λ (token price) | 0.02 | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.50 |
|---|---|---|---|---|---|---|---|
| 01 bandit (question only) | −0.002 | −0.005 ✗ | +0.004 | +0.009 ✓ | −0.004 | −0.014 ✗ | −0.001 |
| 02 open loop (question only) | +0.000 | −0.001 | +0.002 | +0.002 | −0.005 | −0.004 | −0.001 |
| 03a sees the answers | +0.008 ✓ | +0.001 | +0.001 | +0.001 | −0.006 | −0.001 | −0.001 |
| 03b + reasoning text | +0.009 ✓ | +0.003 | +0.001 | +0.000 | −0.003 | −0.005 ✗ | −0.004 ✗ |
| **03c sees everything** | **+0.032 ✓** | **+0.021 ✓** | **+0.020 ✓** | **+0.021 ✓** | +0.008 | +0.006 | +0.001 |
| **03d confidence only** | **+0.031 ✓** | **+0.024 ✓** | **+0.021 ✓** | **+0.011 ✓** | +0.003 | +0.007 | −0.002 |
| 04 what an API returns | +0.009 ✓ | +0.002 | +0.002 | +0.003 | −0.004 | −0.002 | −0.001 |
| **05 confidence table** | **+0.028 ✓** | **+0.022 ✓** | **+0.016 ✓** | **+0.026 ✓** | **+0.015 ✓** | **+0.009 ✓** | **+0.003 ✓** |
| confidence rule (hand-written) | +0.009 | +0.014 | +0.020 | +0.022 | +0.011 | +0.001 | 0.000 |
| hindsight best plan (ceiling for 01–02) | +0.029 | +0.029 | +0.034 | +0.039 | +0.030 | +0.026 | +0.011 |

**In short:** a controller saves real thinking cost only if it sees **how sure the model is**. The question or
answer text alone gives little or nothing. Confidence alone is enough: 03d matches 03c, and the simple table of
05 ("retry one level up when confidence is low") is the only method clearly better at every λ. Controllers
limited to a closed API, which hides confidence, lose most of the benefit.

## The pipeline, in order

| Step | What | Where |
|---|---|---|
| 1 | Serve Qwen3.5-2B locally | `VLLM-DOC.md` |
| 2 | Choose the inference config on 100 GSM8K train questions (config sweep): `t0.6_pp1.5` | `generation_gsm8k/`, `GENERATION-DOC.md` §2–3 |
| 3 | MATH pilot (20 questions): trace lengths and accuracy before the long runs | `generation_math/`, `GENERATION-DOC.md` §4 |
| 4 | Record GSM8K, MATH and AMC / AIME with the chosen config: 10 traces per question, answers forced at every cut | `generation_*/`, `GENERATION-DOC.md` §2, 4, 5 |
| 5 | Export the controller CSVs, split by question | `controller_data/` |
| 6 | Embed questions, reasoning and answers (MiniLM, 384 dims) | `controller_data/build_embeddings.py` |
| 7 | Figures of the recordings and the effort levels L / M / H | `figures/`, `GENERATION-DOC.md` §6 |
| 8 | Replay data, baselines and the P(fix \| wrong) table | `rl_training/00_data_and_replay.ipynb` |
| 9 | Which signals predict a right answer and useful extra effort | `feature_analysis/feature_analysis.ipynb` |
| 10 | The controllers: bandits, open loop, closed loop (four state variants), closed API, confidence table | `rl_training/01_` … `05_*.ipynb` |

Every command is in [`USER-DOC.md`](USER-DOC.md), in this order.

## Documentation

| File | Content |
|---|---|
| `README.md` | this overview |
| [`USER-DOC.md`](USER-DOC.md) | every command, in order |
| [`VLLM-DOC.md`](VLLM-DOC.md) | the vLLM server: stack, install, `llm` command, settings, troubleshooting |
| [`GENERATION-DOC.md`](GENERATION-DOC.md) | how the data is recorded, per dataset; the config sweep; splits, CSVs, figures, effort levels |
| [`controller_data/README.md`](controller_data/README.md) | the controller's CSV and embedding files |

## Folders

```
./
├── generation_gsm8k/   GSM8K recording; also the shared code (client, prompt, configs, plots)
├── generation_math/    MATH recording
├── generation_amc23/   AMC / AIME recording, `amc23` (runs the MATH scripts on its own data folder)
├── controller_data/    the controller's CSVs (<set>_controller.csv + <set>_traces.csv) and embeddings/
├── figures/            gsm8k_config_exp/, math_pilot/, amc23/, train_val_test/ (recordings); policies/ (controllers)
├── feature_analysis/   which signals predict right answers and useful extra effort; plots in figures/
├── rl_training/        notebooks 00 (data and replay) … 05 (confidence table); outputs in outputs/
└── requirements.txt    pinned package versions
```

## Data

Every dataset: 10 traces per question, `t0.6_pp1.5` plus a no-reasoning `direct` answer, forced answers
at 256 … 16,384 tokens (AMC / AIME: up to 32,768) plus one at the trace's end. Splits are by question.

| Dataset | train | val | test | accuracy at H (all splits) | direct | L / M / H |
|---|---|---|---|---|---|---|
| GSM8K | 919 | 200 | 200 | 90.3% (16K) | 7.3% | 2K / 4K / 16K |
| MATH | 400 | 99 | 200 | 82.9% (16K) | 15.2% | 4K / 12K / 16K |
| AMC / AIME (`amc23`) | 131 | 44 | 44 | 48.5% (32K) | 1.5% | 12K / 24K / 32K |

`amc23` holds 219 competition questions with integer answers: the 40 AMC 2023 questions, 17 other AMC questions (AMC 2022–2023) and 162 AIME questions (1983–2024).

Question, reasoning and answer embeddings: `all-MiniLM-L6-v2`, 384 dims, in `controller_data/embeddings/`. The notebooks `rl_training/00_` … `05_*.ipynb` run in order; their outputs and saved models are in `rl_training/outputs/`.

**Not in the repository** (too large; rebuilt with the commands in [`USER-DOC.md`](USER-DOC.md)): the recordings
(`generation_*/data/`), the controller CSVs and embeddings (`controller_data/`), and the notebook outputs and saved
models (`rl_training/outputs/`, `feature_analysis/outputs/`). The code, the documentation and every figure are included.
