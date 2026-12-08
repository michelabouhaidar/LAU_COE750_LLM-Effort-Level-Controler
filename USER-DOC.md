# USER-DOC: every command, in order

Run everything from the repo root. Recording commands can be stopped with Ctrl-C and started
again: finished traces are skipped. Server details are in `VLLM-DOC.md`; what each step records and
why is in `GENERATION-DOC.md`; the controllers are explained in the notebooks in `rl_training/`.

```bash
cd ~/Desktop/RL_experiments
```

## 1. Server

GSM8K and MATH (16K reasoning cap):

```bash
LLM_MAX_LEN=17408 LLM_GPU_UTIL=0.90 LLM_MAX_SEQS=64 llm serve
```

AMC / AIME (32K reasoning cap, step 5):

```bash
LLM_MAX_LEN=33792 LLM_GPU_UTIL=0.90 LLM_MAX_SEQS=32 llm serve
```

```bash
llm status
```

```bash
llm stop
```

## 2. Question files

GSM8K and MATH: written once from the Hugging Face copies; existing files are never overwritten. AMC / AIME: the 219-question files are kept with the data (`generation_amc23/data/`); the script checks them.

```bash
~/.venvs/vllm/bin/python generation_gsm8k/src/prepare_data.py
```

```bash
~/.venvs/vllm/bin/python generation_math/src/prepare_math.py
```

```bash
~/.venvs/vllm/bin/python generation_amc23/src/prepare_amc23.py
```

## 3. Choose the config: GSM8K sweep (`config_exp`, 100 GSM8K train questions)

Trial run (5 questions, 1 sample, all configs):

```bash
~/.venvs/vllm/bin/python generation_gsm8k/src/sweep/run_sweep.py run --set config_exp --limit 5 --samples 1
```

The sweep (all configs of `src/sweep/configs.py`, 4 samples per question):

```bash
~/.venvs/vllm/bin/python generation_gsm8k/src/sweep/run_sweep.py run --set config_exp
```

```bash
~/.venvs/vllm/bin/python generation_gsm8k/src/sweep/run_sweep.py report --set config_exp
```

Result: `t0.6_pp1.5` (GENERATION-DOC §3). Every later step uses it, with `direct` as the no-reasoning answer.

## 4. MATH pilot (20 questions)

```bash
~/.venvs/vllm/bin/python generation_math/src/run_math.py run --set math_pilot --configs t0.6_pp1.5 direct --samples 6 --stop-on-loop --concurrency 16
```

```bash
~/.venvs/vllm/bin/python generation_math/src/run_math.py report --set math_pilot --configs t0.6_pp1.5 direct
```

## 5. The recordings (10 traces per question, loop stop on)

GSM8K, once per split (`--set train`, `val`, `test`):

```bash
~/.venvs/vllm/bin/python generation_gsm8k/src/sweep/run_sweep.py run --set train --configs t0.6_pp1.5 direct --samples 10 --cuts 256 512 1024 2048 4096 6144 8192 12288 16384 --stop-on-loop --concurrency 16
```

MATH, once per split (`--set math_train`, `math_val`, `math_test`):

```bash
~/.venvs/vllm/bin/python generation_math/src/run_math.py run --set math_train --configs t0.6_pp1.5 direct --samples 10 --stop-on-loop --concurrency 16
```

AMC / AIME, one recording of all 219 questions (32K server of step 1), split by question at export:

```bash
~/.venvs/vllm/bin/python generation_amc23/src/run_amc23.py run --set amc23 --configs t0.6_pp1.5 direct --stop-on-loop --concurrency 8
```

Reports (generate nothing):

```bash
~/.venvs/vllm/bin/python generation_gsm8k/src/sweep/run_sweep.py report --set train --configs t0.6_pp1.5 direct
```

```bash
~/.venvs/vllm/bin/python generation_math/src/run_math.py report --set math_train --configs t0.6_pp1.5 direct
```

```bash
~/.venvs/vllm/bin/python generation_amc23/src/run_amc23.py report --set amc23 --configs t0.6_pp1.5 direct
```

## 6. Controller CSVs (generate nothing)

Written to `controller_data/<dataset>_<split>_controller.csv` and `_traces.csv`:

```bash
~/.venvs/vllm/bin/python generation_gsm8k/src/export_controller_csv.py
```

```bash
~/.venvs/vllm/bin/python generation_math/src/export_math_csv.py
```

```bash
~/.venvs/vllm/bin/python generation_amc23/src/export_amc23_csv.py
```

## 7. Embeddings (generate nothing)

Question, reasoning and answer embeddings from `all-MiniLM-L6-v2` (384 dims) for the 9 sets, into `controller_data/embeddings/`; then every file is checked:

```bash
~/.venvs/vllm/bin/python controller_data/build_embeddings.py
```

## 8. Figures (generate nothing)

The config sweep, the MATH pilot, AMC / AIME, and the three datasets together with the effort levels (`figures/train_val_test/15_effort_levels.png`):

```bash
~/.venvs/vllm/bin/python generation_gsm8k/src/plot/plot_sweep.py --all
```

## 9. Notebooks (no LLM calls)

Open each notebook in Jupyter with the `~/.venvs/vllm` kernel and run all cells, in this order. Each one reads what the earlier ones wrote and writes to `rl_training/outputs/<notebook>/` (feature analysis: `feature_analysis/outputs/` and `feature_analysis/figures/`). Notebooks 01–04 also draw the action-probability plots into `figures/policies/`.

| Order | Notebook | Time (GPU) |
|---|---|---|
| 1 | `rl_training/00_data_and_replay.ipynb` | about 1 min |
| 2 | `feature_analysis/feature_analysis.ipynb` | under 1 min |
| 3 | `rl_training/01_bandit.ipynb` | a few minutes |
| 4 | `rl_training/02_open_loop.ipynb` | 10–12 min |
| 5 | `rl_training/03a_closed_loop_qa.ipynb` | 10–12 min |
| 6 | `rl_training/03b_closed_loop_qar.ipynb` | 10–12 min |
| 7 | `rl_training/03c_closed_loop_full.ipynb` | 10–12 min |
| 8 | `rl_training/03d_closed_loop_conf.ipynb` | about 9 min |
| 9 | `rl_training/04_closed_loop_api.ipynb` | 10–12 min |
| 10 | `rl_training/05_pfix_confidence.ipynb` | about 1 min |

Each notebook selects its models on validation and then scores them once on test (`RUN_TEST = True`). Trained models are saved; running a notebook again loads them instead of training.
