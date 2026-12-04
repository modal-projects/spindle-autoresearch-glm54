# Reinforcement learning for SEC filing search on GLM-5.4

We trained GLM-5.4 (744B MoE) with GRPO to search 2.12M SEC filing chunks across multiple turns. Score centering raised blind test F4 by 6.1 pp over 16 updates, while standard importance sampling collapsed by 28.8 pp. Filing-aware tools added 7.0 pp on dev queries before shrinking to +1.9 pp (null) on blind test alongside shaped-reward RL, and missed recall outweighed context truncation.

## Task and training setup

All runs search 2,115,106 SEC filing chunks from [Harness-1](https://arxiv.org/abs/2606.02373) (`pat-jj/harness-1-train-data`) in SQLite FTS5, building on [Training search agents with GRPO](https://jasperlu.com/blog/training-search-agents-grpo/). Connected-component splits yield 1,024 train (683/295/46 at 3/5/7 facts), 64 dev, and 64 test queries (32/20/12 each), scored by F4 (16x recall weight, `-0.2` empty penalty).

Basic tools expose `bm25_search`, `grep_corpus` (50 ms/doc), `read_document`, `curate`, `drop_curated`, and `finish` (halting trailing calls). RL trains rank-32 LoRA adapters via Tinker GRPO using 8 tries/query, mean-centered advantages, a fixed `384,000`-token denominator, single-datum multi-turn packing, and lr `1e-4`. Score centering subtracts the expected update over top-64 sampled tokens.

## Score centering gains 6.1 points while standard IS collapses

On the 64K setup (16 queries x 8 tries, seed `42`), score centering gained 6.1 pp on blind test while standard IS collapsed after update 8. Both arms kept ~0.015 sampler-trainer KL, yet standard IS drifted 4x further in log-prob RMS (0.632 vs 0.166) with 46.1% format errors.

![Score centering gains 6.1 pp with flat surprisal while standard IS collapses](figures/fig1_score_centered_vs_is.png)

| Checkpoint (64K) | Dev F4 (delta pp [95% CI], p) | Test F4 (delta pp [95% CI], p) | Best-of-4 | Pass@4 | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| Base GLM-5.4 | 45.7% | 43.7% | 65.7% | 39.1% | n/a |
| Score centering (4 updates) | 46.8% (+1.2 [-4.1, +6.2], p=0.667) | n/a | n/a | n/a | Null |
| Score centering (8 updates) | 49.2% (+3.5 [-2.0, +9.3], p=0.240) | n/a | n/a | n/a | Null |
| Score centering (12 updates) | 50.5% (+4.8 [+0.1, +9.6], p=0.053) | 47.5% (+3.8 [-1.5, +8.9], p=0.167) | 71.3% | 46.9% | Null |
| Score centering (16 updates) | 50.6% (+4.9 [+0.5, +9.5], p=0.037) | 49.8% (+6.1 [+2.0, +10.1], p=0.006) | 71.4% | 50.0% | Supported |
| Standard IS (4 updates) | 43.7% (-2.0 [-6.1, +2.1], p=0.344) | n/a | n/a | n/a | Null |
| Standard IS (8 updates) | 42.3% (-3.4 [-7.2, +0.4], p=0.078) | n/a | n/a | n/a | Null |
| Standard IS (12 updates) | 19.9% (-25.7 [-30.7, -20.6], p<0.001) | 15.0% (-28.8 [-34.9, -23.1], p<0.001) | 34.7% | 15.6% | Degrades |

Score centering held surprisal flat (0.57 to 0.68 vs 0.80 to 1.90 nats) and added +11% server time (531 vs 478 s/update, ~505 MB capture, no router replay). On 5-fact test query `1203_1` (Northwest Biotherapeutics to Stran & Company), score centering hit 98.3% F4 (base 66.0%), while standard IS hit 20.0% with token loops.

```text
Stran Company employees outsideNovNovsalesNovNov reps diversifiedNovNovNovNovNovNovNov NovNovFebNovNovNov25NovNov6NovNov
```

## Filing-aware tools lift dev (+7.0 pp) but shrink on test (+1.9 pp), and context caps explain little

Adding `bm25_filing_search`, `read_filing_neighbors`, and a live budget header raised untrained dev F4 from 43.76% to 50.75% (+7.0 pp, Holm p = 0.005) and cut empty curations from 18.0% to 10.9% (p = 0.006). On blind test, however, the same tool gain shrank to +1.9 pp (46.7% to 48.6%, 95% CI [-1.9, +5.6], p = 0.348).

![Filing-aware tools add 7.0 pp on dev while 128K replay isolates small truncation loss](figures/fig2_harness_v2_and_context_cap.png)

| Untrained setup (64 dev, 64K) | F4 | F1 | Prec/Rec | Gap | Empty | 3/5/7-fact F4 | Verdict vs basic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Question-only BM25 top-5 | 8.5% | 7.6% | 8.1%/8.8% | n/a | n/a | n/a | n/a |
| Question-only BM25 top-10 | 10.4% | 7.2% | 6.7%/11.6% | n/a | n/a | n/a | n/a |
| Question-only BM25 top-25 | 9.9% | 5.7% | 5.1%/12.4% | n/a | n/a | n/a | n/a |
| Basic tools | 43.8% | 45.4% | 54.1%/43.8% | 13.5% | 18.0% | 55.7%/33.3%/29.4% | n/a |
| Filing-aware tools (+ header) | 50.7% | 50.2% | 56.1%/51.2% | 10.7% | 10.9% | 66.6%/36.9%/31.5% | Dev +7.0 pp; test +1.9 pp (Null) |

In a completed 4-arm follow-up with RMS-matched rewards across 16 updates (static F4 on basic and filing-aware tools, plus annealed F-beta discovery and early-retention rewards on filing-aware tools), annealed discovery reached 51.4% blind test F4 (+2.8 pp over filing-aware static F4, 95% CI [-0.8, +6.3], Holm p = 0.909). All seven primary blind F4 contrasts included zero, and zero arms achieved 7-fact pass at 4.

| 128K replay slice | n | 128K F4 | 64K loss [95% CI] | 48K loss [95% CI] | 32K loss [95% CI] | Unsurfaced | Uncurated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All 64 dev | 64 | 47.9% | 1.2 [0.2, 2.6] | 3.4 [1.6, 5.8] | 7.9 [4.7, 11.6] | 38.5% | 13.3% |
| 3-fact dev | 32 | 60.9% | 1.3 [0.0, 3.4] | 2.8 [0.8, 5.2] | 5.9 [2.1, 10.5] | 24.2% | 14.1% |
| 5-fact dev | 20 | 38.6% | 1.2 [-0.1, 3.6] | 5.1 [0.0, 11.4] | 11.2 [4.2, 19.7] | 46.5% | 14.8% |
| 7-fact dev | 12 | 28.8% | 1.2 [0.0, 3.5] | 2.4 [0.0, 5.3] | 7.8 [2.3, 14.0] | 63.1% | 8.6% |
| 7-fact train | 46 | 35.0% | 1.8 [0.4, 3.4] | 3.9 [2.0, 6.1] | 7.9 [5.0, 11.1] | 55.0% | 10.2% |

Replaying 128K trajectories at 48K matched fresh 48K runs within 0.3 pp (44.5% vs 44.8%), so replay isolates context loss cleanly. Missed retrieval dominates hard queries because 55% to 63% of 7-fact gold chunks never surfaced even at 128K.

## Short runs selected on dev and winner fine-tuning failed on blind test

In a 256K sweep (32 queries x 8 tries, reward-span filter `>= 0.05`, 25% 7-fact), picking the peak of ~25 dev checkpoints overfit (+8.8 pp dev to +1.0 pp test). Winner fine-tuning on 222 base traces (RFT) fell below base, whereas 8 base tries raised best-of-N without training.

![Blind test deltas comparing locked 64K RL, 256K RL selected on dev, RFT, and 8 base tries](figures/fig3_search_rl_and_draw_budget.png)

| Held-out test arm vs 4-try base (64 queries) | Mean F4 (delta pp [95% CI], p) | Best-of-N (delta pp [95% CI], p) | Pass@N | Verdict |
| --- | ---: | ---: | ---: | --- |
| Score centering (16 updates, 64K) | 49.8% (+6.1 [+2.0, +10.1], p=0.006) | 71.4% (+5.7 [-0.1, +10.9], p=0.049) | 50.0% | Supported |
| Score centering (12 updates, 64K) | 47.5% (+3.8 [-1.5, +8.9], p=0.167) | 71.3% (+5.6 [-1.4, +12.2], p=0.122) | 46.9% | Null |
| Standard IS (12 updates, 64K) | 15.0% (-28.8 [-34.9, -23.1], p<0.001) | 34.7% (-31.1 [-40.4, -22.2], p<0.001) | 15.6% | Degrades |
| Pure RL (6 updates, 256K) | 46.4% (+1.0 [-4.2, +6.0], p=0.712) | 66.6% (-0.2 [-6.7, +6.3], p=0.954) | 37.5% | Null |
| SFT then RL (8 updates, 256K) | 44.6% (-0.9 [-5.8, +3.9], p=0.735) | 66.4% (-0.3 [-7.8, +7.0], p=0.932) | 35.9% | Null |
| Winner SFT / RFT (64K vs 256K base) | 41.9% (-3.6 [-8.0, +1.0], p=0.129) | 63.1% (-3.6 [-11.0, +3.7], p=0.344) | 34.4% | Null |
| Base 8 tries vs 4 tries (256K) | 44.2% (-1.3 [-3.9, +1.3], p=0.340) | 75.4% (+8.6 [+4.4, +13.6], p<0.001) | 45.3% | Null (best-of-N Supported) |

Four tries of 6-update 256K RL trailed eight base tries by -8.8 pp on best-of-N F4 (p < 0.001), though RL cut generated tokens by 15.3%. Locked 64K score centering raised single-try reliability (+6.1 pp mean F4, +10.9 pp pass at 4, McNemar p = 0.039), while its best-of-4 CI crossed zero.

## Limitations and audit notes

- Single training seed (`seed = 42`) means CIs reflect 64-query variance rather than seed variance across both the stability and shaped-reward grids.
- Unseeded serving caused up to 4.1 pp pod-to-pod base variance (43.8% to 47.8%), so every row pairs a matched base except RFT (64K vs 256K base).
- Selecting the peak of ~25 dev checks overfit (+8.8 pp dev to +1.0 pp test), whereas locking update 16 held (+4.9 pp dev, +6.1 pp test).
- Split audits found zero shared IDs, families, components, or gold chunks (max 5-gram Jaccard 0.036), and filing overlap did not drive gains (+6.1 vs +3.7 pp, p = 0.505).
- Fixed 4,096-token log-prob probes caught stale container rollovers, while `HealingProcessPool` and `--max-parallel` prevent SQLite worker crashes (`BrokenProcessPool`) and KV prefix-cache eviction.
- Tables round live JSONL logs directly, and the standalone package runs `spindle.sample_with_replay` (`--extra score-centered`) with 13 passing offline CPU tests.

<details>
<summary>Evaluation caps, replay rules, and statistical tests</summary>

Evaluations run 4 tries/query on the 64 dev and 64 test queries (plus an 8-try base control), capped at 40 turns, 128 tool calls, 49,152 context tokens, and 2,048 tokens/turn (temperature `1.0`, `top_p = 1.0`, `top_k = 64`, low reasoning effort). Replay scores each trajectory on its last surviving turn.

All tests pair query means (`n = 64`). Stability uses 10,000 bootstraps and sign-flip tests, while tools use 50,000 stratified bootstraps with Holm correction. The 256K sweep uses exact permutation tests with 10-contrast Holm correction, and pass at N uses exact McNemar tests. `Supported` and `Degrades` require 95% CIs excluding zero and adjusted `p < 0.05`.

</details>

## Reproduce

You need Python 3.12, `uv`, and a Tinker-compatible inference and training server. Parameterize endpoints and credentials with `TINKER_BASE_URL`, `TINKER_API_KEY`, and `MODEL`. Training with `--loss score_centered` requires a [Spindle](https://github.com/modal-projects/spindle/blob/main/docs/sampler-replay.md) server and the `--extra score-centered` client extra (`modal-spindle` v0.1.9). On other Tinker servers, omit `--extra score-centered` and pass `--loss importance_sampling`, which works with stock `tinker` alone.

Both `train.py` and `eval.py` default to loading the Hugging Face tokenizer from `--model`. Pass `--tokenizer <hf-tokenizer-id-or-path>` whenever your server's `--model` name is a deployment alias or checkpoint identifier rather than a Hugging Face repository ID.

### Setup and offline checks

Install all required extras in a single `uv sync` command so later steps keep `pytest`, `ruff`, `matplotlib`, `pyarrow`, and `modal-spindle` available (add `--extra modal` if you plan to launch on Modal, or omit `--extra score-centered` if running `--loss importance_sampling` only).

```bash
uv sync --locked --python 3.12 --extra dev --extra figures --extra prep --extra score-centered
uv run --no-sync pytest -q
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .

export TINKER_BASE_URL="https://your-tinker-or-spindle-server"
export TINKER_API_KEY="your-api-key"
export MODEL="your-base-model"
```

### Prepare data

Download the Harness-1 SEC parquet shards (`pat-jj/harness-1-train-data`), build the leak-free `train` (1,024), `dev64` (64), and `test64` (64) splits with the external-content SQLite FTS5 index (`lexical.sqlite3`), and verify zero cross-split leakage. `prepare` builds in a sibling staging directory and refuses to delete a populated `--out-dir` unless you pass `--overwrite`.

```bash
uv run --no-sync python retrieval.py prepare --raw-dir data/raw --out-dir data/sec_full_2m
uv run --no-sync python retrieval.py audit --data-dir data/sec_full_2m
```

### Train

Run matched 16-update score-centered RL (`top_k = 64`, fixed constant denominator `384,000`, episode concurrency cap `16`) or the standard importance sampling control on the identical training schedule. Pass `--harness v2` to enable filing neighbor and company-filtered search tools, and add `--tokenizer <hf-tokenizer-id>` if `--model` is a server alias.

```bash
uv run --no-sync python train.py \
  --model "$MODEL" \
  --data-dir data/sec_full_2m \
  --output-dir runs/sc_v1 \
  --loss score_centered \
  --harness v1 \
  --updates 16 \
  --groups 16 \
  --group-size 8 \
  --lr 1e-4 \
  --max-parallel 16

uv run --no-sync python train.py \
  --model "$MODEL" \
  --data-dir data/sec_full_2m \
  --output-dir runs/is_v1 \
  --loss importance_sampling \
  --harness v1 \
  --updates 12 \
  --groups 16 \
  --group-size 8 \
  --lr 1e-4 \
  --max-parallel 16
```

### Evaluate and regenerate figures

First, evaluate base and trained checkpoints on the 64 development queries (`dev_std64`) or locked held-out test queries (`test64`) with 4 tries per query at the default 49,152-token cap, compare paired runs, and score the question-only BM25 lexical reference. Second, collect 128K-context (`--max-trajectory-tokens 131072`) base trajectories on a 128K+ serving setup (such as the 256K-context setup) before running `eval.py replay`. Third, regenerate all three PNG figures standalone from embedded verified summaries, or pass `--stability-dir`, `--replay-dir`, `--search-rl-dir`, and `--harness-dir` to read raw outputs (missing files raise `FileNotFoundError`).

```bash
uv run --no-sync python eval.py run \
  --data-dir data/sec_full_2m \
  --split test --tier test64 \
  --model "$MODEL" \
  --harness v1 --draws 4 \
  --output-dir runs/eval_test64_base

CKPT=$(uv run --no-sync python -c "import json; print(json.load(open('runs/sc_v1/summary.json'))['final_sampler_path'])")
uv run --no-sync python eval.py run \
  --data-dir data/sec_full_2m \
  --split test --tier test64 \
  --model "$MODEL" --checkpoint "$CKPT" \
  --harness v1 --draws 4 \
  --output-dir runs/eval_test64_sc_u16

uv run --no-sync python eval.py compare runs/eval_test64_base/results.jsonl runs/eval_test64_sc_u16/results.jsonl
uv run --no-sync python eval.py lexical --data-dir data/sec_full_2m --split dev --tier dev_std64

# Collect 128K base trajectories on a 128K+ serving setup, then replay lower caps
uv run --no-sync python eval.py run \
  --data-dir data/sec_full_2m \
  --split dev --tier dev_std64 \
  --model "$MODEL" \
  --harness v1 --draws 4 \
  --max-trajectory-tokens 131072 \
  --output-dir runs/eval_dev64_128k

mkdir -p runs/replay
uv run --no-sync python eval.py replay \
  --results runs/eval_dev64_128k/results.jsonl \
  --data-dir data/sec_full_2m --split dev \
  > runs/replay/truncation_dev64.json

# Regenerate all three PNG figures (imports ../shared/tufte_style.py; pass --replay-dir with
# truncation_dev64.json and truncation_train7.json, plus --stability-dir/--search-rl-dir/--harness-dir for raw logs)
uv run --no-sync python scripts/make_figures.py --out-dir figures
```

### Modal launcher

To run detached training on [Modal](https://modal.com), include `--extra modal` in the `uv sync` command, upload `data/sec_full_2m` to a volume (configured by `SEC_SEARCH_MODAL_VOLUME`, default `sec-search-rl`), and store `TINKER_API_KEY` and `TINKER_BASE_URL` in a Modal secret (`SEC_SEARCH_MODAL_SECRET`, default `tinker`). The Modal image installs `modal-spindle` (`v0.1.9`) alongside `tinker` so `--loss score_centered` runs out of the box.

```bash
uv sync --locked --python 3.12 --extra dev --extra figures --extra prep --extra score-centered --extra modal
uv run --no-sync modal volume create sec-search-rl
uv run --no-sync modal volume put sec-search-rl data/sec_full_2m /sec_full_2m
uv run --no-sync modal secret create tinker TINKER_API_KEY="$TINKER_API_KEY" TINKER_BASE_URL="$TINKER_BASE_URL"
uv run --no-sync modal run --detach train.py --args \
  "--model $MODEL --data-dir /data/sec_full_2m --output-dir /data/runs/sc_v1 --loss score_centered --updates 16"
```

## Package layout

| File | Role |
| --- | --- |
| `pyproject.toml`, `uv.lock` | Python 3.12 metadata, core Tinker and regex dependencies, optional `score-centered`, `prep`, `modal`, `figures`, and `dev` extras, and pytest and ruff settings. |
| `retrieval.py` | SQLite FTS5 BM25 and bounded regex grep index, basic (`v1`) and filing-aware (`v2`) search tools (`read_filing_neighbors`, `bm25_filing_search`, live budget header), 24-worker spawn `HealingProcessPool`, staged `--overwrite`-guarded preparation, connected-component split builder, and fail-closed tier selector. |
| `train.py` | Stock Tinker SDK GRPO trainer supporting `score_centered` (`top_k = 64` via `spindle.sample_with_replay`) and `importance_sampling`, fixed global advantage denominator, episode concurrency cap, single-datum prefix-preserving multi-turn packing, and optional Modal launcher. |
| `eval.py` | Fact-level F4, F1, precision, recall, trajectory recall, and curation gap scoring, native GLM XML tool-call parser, stop-immediately-on-`finish` episode loop, exact lower-cap context replay, and paired bootstrap, sign-flip, McNemar, and Holm tests. |
| `scripts/make_figures.py` | Generates all three PNG figures in `figures/` from raw evaluation JSONL logs or embedded verified summaries using `../shared/tufte_style.py`. |
| `figures/` | Audited PNG figures (`fig1_score_centered_vs_is.png`, `fig2_harness_v2_and_context_cap.png`, `fig3_search_rl_and_draw_budget.png`). |
| `tests/test_smoke.py` | Thirteen offline CPU unit tests covering FTS5 and filing-aware retrieval, `HealingProcessPool` crash recovery, immediate stop on `finish`, F4 and curation-gap scoring, exact context replay, fixed denominator invariance, single-datum multi-turn support packing, sampler factory capture and fallback paths, `--overwrite` staging guards, figure replay schema parity, leak-free splits, and paired statistics. |
