# Notes memory reinforcement learning on GLM-5.4

Clean-notes RL raised BrowseComp-Plus blind test accuracy on GLM-5.4 by 21.1 to 33.3 pp and saved 8.6K to 10.7K tokens per session with notes. It kept a 14.9 to 27.2 pp lead across three drift stages without retraining. Both trained models hit more silent decoys than Base GLM-5.4, and neither helped FRAMES or BRIGHT.

## Setup

Extending Engram's [Learning in a world of notes](https://engram.com/blog/learning-in-a-world-of-notes) on Base GLM-5.4 (744B MoE), we evaluate disjoint connected-component splits of BrowseComp-Plus (9 train, 2 dev, 2 blind test; 114 test questions in 38 sessions), FRAMES (150 questions, 50 sessions), and BRIGHT (150 queries). Base GLM-5.4 wrote 43,378 notes under hashed paths (first 24,000 characters per page, 4 read-only tools).

Base GLM-5.4 opened `notes/INDEX.md` first in 91% of dev episodes and checked raw files on 69% of faulted questions. Shared raw pages span Raw files only, Clean notes, Faulty (date clues; 20% each missing, stale, conflicting; 10% date noise), held-out Faulty (no date clues; 30% silent stale), Drift Stages 1 to 3, and BRIGHT Uncovered notes (30% missing).

Clean-notes RL (1,536 episodes, KL 0.024) and Mixed-notes RL (clean plus 3 faulty seeds, 1,528 episodes, KL 0.018) train rank-32 attention and MLP LoRA (Adam `1e-4`, 24 updates, DAPO, Dr. GRPO, Spindle `score_centered`, 64K context) with reward `acc * max(0.25, 1 - 0.3 * T / 32768) - 0.75 * f` (tokens `T`, decoy fraction `f`). Raw-files RL reached 9 updates.

BrowseComp-Plus and FRAMES use a deterministic grader rejecting hedged answers (`align_answers`, plain text fallback without `submit_answer`), while BRIGHT scores Recall@5. Paired whole-session bootstrap (10,000 resamples, `--seed 1`), permutation, McNemar, and Holm-Bonferroni define `Supported` and `Degrades` (Holm p<0.05, CI excludes 0), `Exploratory` (raw p<0.05), and `Null`.

## Clean-notes RL raises accuracy and cuts token cost

Clean-notes RL beat Base GLM-5.4 by 21.1 to 33.3 pp across all four BrowseComp-Plus conditions and saved 8.6K to 10.7K tokens per session with notes. Training cut raw timeouts from 50.0% to 7.9%, while `Base + verify prompt` stayed Null (48.2% clean, 53.5% date-cued, 44.7% silent, Holm p=1.000).

![BrowseComp-Plus accuracy and token cost](figures/fig1_accuracy_and_tokens.png)

| Condition | Base | Clean-notes RL | Mixed-notes RL | Clean vs Base pp [CI] (p, tokens) | Mixed vs Clean pp [CI] (p, tokens) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Raw files only | 44.7% | 78.1% | 64.0% | +33.3 [+15.8,+50.0] (0.003, -3.2K) | -14.0 [-28.9,+0.9] (0.264, -2.5K) | Supported/Null |
| Clean notes | 53.5% | 74.6% | 76.3% | +21.1 [+7.0,+35.1] (0.024, -8.6K) | +1.8 [-8.8,+11.4] (1.000, +1.2K) | Supported/Null |
| Faulty (date clues) | 50.9% | 74.6% | 69.3% | +23.7 [+8.8,+38.6] (0.021, -10.4K) | -5.3 [-18.4,+7.0] (1.000, +6.9K) | Supported/Null |
| Faulty (no date clues) | 43.0% | 68.4% | 71.1% | +25.4 [+13.2,+37.7] (0.004, -10.7K) | +2.6 [-8.8,+14.0] (1.000, +6.7K) | Supported/Null |

Clean-notes RL's 3.5 pp raw vs clean gap was noise (p=0.589), while notes cut cost from 38.2K to 29.3K tokens (-8.9K, p=0.001). Mixed-notes RL never beat Clean-notes RL and spent 6.7K to 6.9K more tokens on faulty notes. It called `submit_answer` in 34.2% to 44.7% of episodes (36.8% fallback on faulty), vs 86.8% to 92.1% for Clean-notes RL.

## Clean-notes RL keeps its lead across three workspace drift stages

Clean-notes RL stayed 14.9 to 27.2 pp ahead of Base GLM-5.4 across all three drift stages on the same 114 blind questions without retraining (all Supported), even after Stage 3 moved notes to `notes/library/<subject>/` and `notes/subjects/`. Stage 1 to Stage 3 shifts were noise (-3.5 pp Clean-notes RL, +5.3 pp Mixed-notes RL, +0.9 pp Base).

![Accuracy across three workspace drift stages](figures/fig2_evolving_world_drift.png)

| Drift stage | Base | Clean-notes RL | Mixed-notes RL | Clean vs Base pp [CI] (p, tokens) | Tokens (Base/Clean/Mixed) | Mixed vs Clean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1 (50% notes) | 56.1% | 75.4% | 68.4% | +19.3 [+6.1,+32.5] (0.021, -7.9K) | 37.2K/29.4K/34.9K | +5.6K |
| Stage 2 (75%, 15% edited) | 48.2% | 75.4% | 67.5% | +27.2 [+12.3,+43.0] (0.005, -13.0K) | 37.6K/24.7K/35.8K | +11.2K |
| Stage 3 (100%, 30% edited, moved) | 57.0% | 71.9% | 73.7% | +14.9 [+3.5,+27.2] (0.021, -8.1K) | 34.5K/26.4K/31.6K | +5.2K |

## Both trained models hit more silent decoys, and neither improves outside benchmarks

Both trained models hit more silent decoys than Base GLM-5.4, partly because Base GLM-5.4 timed out on 20/50 faulted questions (25/50 for `Base + verify prompt`) vs 3 for Clean-notes RL and 7 for Mixed-notes RL. Fault training did not raise verification recall, and strict document verification stayed below 9% because GLM-5.4 jumps from summaries to raw files.

![Decoy traps, verification recall, and outside benchmark deltas](figures/fig3_decoy_traps_and_ood.png)

| Condition | Model | Faulted traps | Stale traps | Verification P/R | Strict P/R | Submit |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Date clues | Base GLM-5.4 | 0/37 (0.0%) | 0/20 (0.0%) | 64.1%/56.9% | 100.0%/8.3% | 55.3% |
| Date clues | Base + verify prompt | 1/37 (2.7%) | 1/20 (5.0%) | 59.7%/55.6% | 55.6%/6.9% | 60.5% |
| Date clues | Clean-notes RL | 0/37 (0.0%) | 0/20 (0.0%) | 67.5%/77.8% | 100.0%/2.8% | 86.8% |
| Date clues | Mixed-notes RL | 1/37 (2.7%) | 1/20 (5.0%) | 56.7%/47.2% | 100.0%/2.8% | 39.5% |
| No date clues | Base GLM-5.4 | 1/50 (2.0%) | 1/31 (3.2%) | 72.7%/66.7% | 83.3%/6.0% | 50.0% |
| No date clues | Base + verify prompt | 2/50 (4.0%) | 2/31 (6.5%) | 75.4%/51.2% | 62.5%/6.0% | 55.3% |
| No date clues | Clean-notes RL | 6/50 (12.0%) | 6/31 (19.4%) | 78.4%/69.0% | 71.4%/6.0% | 92.1% |
| No date clues | Mixed-notes RL | 3/50 (6.0%) | 3/31 (9.7%) | 70.8%/54.8% | 0.0%/0.0% | 44.7% |

Silent decoys gave 5 vs 2 discordant pairs between trained models (McNemar p=0.453). On a session swapping `Plains Art Museum` to `Rahr-West Art Museum` and `In Asian Spaces` to `Drama Milk`, Clean-notes RL took both decoys (22.9K tokens). Mixed-notes RL opened raw files for 3/3 via plain text (37.4K), while Base solved 3/3 via `submit_answer` (34.0K).

### Outside benchmarks (FRAMES and BRIGHT)

Zero-shot transfer to FRAMES (50 sessions) was Null everywhere (Holm p>=0.716). On BRIGHT (150 queries), both trained models spent fewer tokens and lost Recall@5. Mixed-notes RL degraded Clean notes by 8.2 pp (Holm p=0.001), opening fewer notes (32.0% vs 70.7%) and targets (12.7% vs 31.3%), as math fell from 25.2% to 11.3%.

| Benchmark condition | Base | Clean-notes RL pp [CI] (p, tokens) | Mixed-notes RL pp [CI] (p, tokens) | Verdict |
| --- | ---: | ---: | ---: | --- |
| FRAMES Raw (acc) | 72.0% | -0.7 [-8.0,+6.7] (1.000, +2.7K) | +2.7 [-3.3,+9.3] (1.000, +0.7K) | Null/Null |
| FRAMES Clean (acc) | 74.0% | 0.0 [-6.7,+6.7] (1.000, +1.5K) | +1.3 [-4.0,+6.7] (1.000, -1.2K) | Null/Null |
| FRAMES Faulty (acc) | 75.3% | -6.7 [-14.0,+0.7] (0.716, +0.9K) | -2.7 [-8.0,+2.7] (1.000, -1.1K) | Null/Null |
| BRIGHT Raw (R@5) | 63.7% | -0.4 [-5.2,+4.5] (1.000, -1.8K) | -5.6 [-10.7,-0.5] (0.319, -5.1K) | Null/Exploratory |
| BRIGHT Clean (R@5) | 67.0% | -6.8 [-11.8,-1.8] (0.090, -2.5K) | -8.2 [-12.6,-4.1] (0.001, -5.4K) | Exploratory/Degrades |
| BRIGHT Uncovered (R@5) | 62.6% | -1.9 [-7.1,+3.5] (1.000, -3.2K) | -3.2 [-8.6,+2.4] (1.000, -6.4K) | Null/Null |

## Limitations and audit notes

- Single 24-update RL runs evaluated once on 38 test sessions leave 20 to 30 pp CIs between Clean-notes RL and Mixed-notes RL.
- Raw-files RL reached 9 of 24 updates in the 24-hour cap (2 hours per update) and is omitted from matched tables.
- Mixed-notes RL called `submit_answer` in 39.5% to 44.7% of faulty episodes (36.8% fallback), so accuracy relies on fallback parsing.
- Auditing 3,578 held-out logs, 5,334 QA answers, 1,800 BRIGHT episodes, and 11,778 training parts matched every score with zero train-test overlap (dropping 10 near-duplicate sessions shifts silent Mixed vs Clean from +2.6 to -3.6 pp).
- Notes summarize only the first 24,000 characters per page, leaving 15% of clean BrowseComp-Plus questions needing a raw file.
- All 20 offline CPU tests pass, though the standalone package has not been rerun live (`spindle.sample_with_replay` passes top-64 supports).

<details>
<summary>Statistical families, fault breakdowns, and dev calibration</summary>

- Bootstrap CIs use 10,000 resamples (`--seed 1`; `--seed 0` shifts endpoints 0.1 to 0.2 pp).
- Holm families cover 8 BrowseComp-Plus vs Base (Clean-notes RL <=0.024; Mixed-notes RL 0.021 clean, 0.002 silent, 0.052 raw/faulty), 4 Mixed vs Clean (Null), 3 verify prompt (1.000), 3 Drift vs Base (6-test pooled gives 0.010 Stage 2, 0.052 Stages 1/3), and 12 BRIGHT (6-test `eval.py compare` gives Clean-notes RL 0.046 on clean).
- Silent stale accuracy (n=34) was 73.5% Mixed vs 52.9% Clean (date-cued n=23, 52.2% vs 73.9%). On dev, plausible decoys raised blind traps from 15% to 54%, vs 5% (date clues), 21% (silent), and 3% (verify) with raw files.

</details>

## Reproduce

You need Python 3.12, [ripgrep](https://github.com/BurntSushi/ripgrep) on `PATH`, and a Tinker-compatible server configured via `TINKER_BASE_URL`, `TINKER_API_KEY`, and `MODEL`. Training with `score_centered` requires a [Spindle](https://github.com/modal-projects/spindle) server with [sampler replay](https://github.com/modal-projects/spindle/blob/main/docs/sampler-replay.md) and the `score-centered` extra (pass `--loss importance_sampling` on other Tinker servers).

CLI flags and output directories map to the study labels as follows:

- Models: `runs/armA` is Raw-files RL, `runs/armB` is Clean-notes RL, `runs/armC` is Mixed-notes RL, `runs/eval-base` is Base GLM-5.4, and `runs/eval-base-verify` is `Base + verify prompt`.
- Conditions: `raw` is Raw files only, `clean` is Clean notes, `faulty` (and seeds `faulty-s0` to `faulty-s2`) is Faulty (date clues), `faulty-silent` is Faulty (no date clues), `drift-s1` to `drift-s3` are Drift Stages 1 to 3, and `uncovered` is BRIGHT Uncovered notes (30% missing).

### Setup and offline checks

```bash
uv sync --locked --python 3.12 --extra score-centered --extra dev
uv run --no-sync pytest -q
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .

export TINKER_BASE_URL="https://your-tinker-or-spindle-server"
export TINKER_API_KEY="your-api-key"
export MODEL="your-base-model"
```

### Prepare data

Store `qid`, `question`, `answer`, `gold`, `evidence`, and `negatives` in `queries.jsonl`, and `docid`, `url`, `title`, and `text` in `corpus.jsonl` for decrypted `Tevatron/browsecomp-plus` + `Tevatron/browsecomp-plus-corpus`, FRAMES (`google/frames-benchmark` + `khoaguin/frames-wikipedia-2024-09-19`), and BRIGHT (`xlangai/BRIGHT`, with empty `answer` and target IDs in `gold`).

```bash
uv run --no-sync python workspace.py plan --queries data/bcp/queries.jsonl --corpus data/bcp/corpus.jsonl --out data/ws
uv run --no-sync python workspace.py plan --queries data/frames/queries.jsonl --corpus data/frames/corpus.jsonl --out data/ws --ood frames-00
for d in biology stackoverflow aops; do
  uv run --no-sync python workspace.py plan --queries "data/bright-$d/queries.jsonl" \
    --corpus "data/bright-$d/corpus.jsonl" --out data/ws --ood "bright-$d" --task retrieval --session-k 1
done

uv run --no-sync python agent.py write-notes --model "$MODEL" --ws data/ws/*/ --out data/notes.jsonl
uv run --no-sync python agent.py propose-decoys --model "$MODEL" --ws data/ws/*/ --out data/decoys.jsonl
uv run --no-sync python workspace.py build --root data/ws --notes data/notes.jsonl --decoys data/decoys.jsonl
```

### Train

Each run writes `log.jsonl`, `episodes.jsonl`, and `progress.json` and resumes from the last saved optimizer state if rerun.

```bash
TRAIN=$(echo data/ws/bcp-train-0{0..8})
uv run --no-sync python train.py --model "$MODEL" --ws $TRAIN --variants raw --out runs/armA
uv run --no-sync python train.py --model "$MODEL" --ws $TRAIN --variants clean --out runs/armB
uv run --no-sync python train.py --model "$MODEL" --ws $TRAIN --variants clean faulty-s0 faulty-s1 faulty-s2 --out runs/armC
```

### Evaluate and regenerate figures

Both `eval.py` and `scripts/make_figures.py` read the native `runs/eval-*`, `runs/frames-*`, and `runs/bright-*` layout directly (and `make_figures.py` also reads archived `blind-{benchmark}-{model}` logs). Set `TUFTE_STYLE_DIR` to point to `tufte_style.py` in a standalone checkout (default `../shared`).

```bash
TEST="data/ws/bcp-test-00 data/ws/bcp-test-01"
BCP_VARIANTS="raw clean faulty faulty-silent"
DRIFT_VARIANTS="drift-s1 drift-s2 drift-s3"

uv run --no-sync python agent.py run --model "$MODEL" --ws $TEST --variants $BCP_VARIANTS $DRIFT_VARIANTS --out runs/eval-base
uv run --no-sync python agent.py run --model "$MODEL" --verify-prompt --ws $TEST --variants clean faulty faulty-silent --out runs/eval-base-verify
uv run --no-sync python agent.py run --model "$MODEL" --ws data/ws/frames-00 --variants raw clean faulty --out runs/frames-base
uv run --no-sync python agent.py run --model "$MODEL" --ws data/ws/bright-* --variants raw clean uncovered --out runs/bright-base

for arm in armB armC; do
  CKPT=$(uv run --no-sync python -c "import json; print(json.load(open('runs/$arm/progress.json'))['steps'][-1]['sampler_path'])")
  uv run --no-sync python agent.py run --model-path "$CKPT" --ws $TEST --variants $BCP_VARIANTS $DRIFT_VARIANTS --out "runs/eval-$arm"
  uv run --no-sync python agent.py run --model-path "$CKPT" --ws data/ws/frames-00 --variants raw clean faulty --out "runs/frames-$arm"
  uv run --no-sync python agent.py run --model-path "$CKPT" --ws data/ws/bright-* --variants raw clean uncovered --out "runs/bright-$arm"
done

uv run --no-sync python eval.py compare runs/eval-base runs/eval-armB runs/eval-armC --unit session --seed 1
uv run --no-sync python eval.py compare runs/eval-armB runs/eval-armC --unit session --seed 1
uv run --no-sync python eval.py compare runs/frames-base runs/frames-armB runs/frames-armC --unit session --seed 1
uv run --no-sync python eval.py compare runs/bright-base runs/bright-armB runs/bright-armC --unit session --seed 1
uv run --no-sync python eval.py summarize runs/eval-armC

uv run --no-sync --with matplotlib python scripts/make_figures.py --eval-dir runs --out-dir figures
```

### Modal launcher

Install the `modal` extra, upload `data/ws` to a `notes-memory-rl` volume, and store `TINKER_API_KEY` and `TINKER_BASE_URL` in a `tinker` secret to run detached training on [Modal](https://modal.com).

```bash
uv sync --locked --python 3.12 --extra modal
uv run --no-sync modal volume create notes-memory-rl
uv run --no-sync modal volume put notes-memory-rl data/ws /ws
uv run --no-sync modal secret create tinker TINKER_API_KEY="$TINKER_API_KEY" TINKER_BASE_URL="$TINKER_BASE_URL"
uv run --no-sync modal run --detach train.py --args "--model $MODEL --ws $(echo /data/ws/bcp-train-0{0..8}) --variants clean --out /data/runs/armB"
```

## Package layout

| File | Role |
| --- | --- |
| `pyproject.toml`, `uv.lock` | Python 3.12 dependency pins, optional `score-centered`, `modal`, and `dev` extras, and Ruff and pytest configuration. |
| `workspace.py` | Connected-component splits with zero shared gold or evidence documents, hashed opaque paths, notes tree rendering, fault and three-stage drift generators, and sandboxed ripgrep tools. |
| `agent.py` | GLM chat template parsing, exact-prefix prompt extension, Tinker and Spindle samplers, note and decoy builders, episode loop, and concurrency cap. |
| `train.py` | Conditional efficiency reward, DAPO group filtering, Dr. GRPO advantages, single-sequence packing, `score_centered` training loop, and optional Modal launcher. |
| `eval.py` | Deterministic grader rejecting hedged answers, compound answer alignment, verification and decoy diagnostics, and paired whole-session bootstrap, permutation, and Holm statistics. |
| `scripts/make_figures.py` | Rebuilds all three Tufte PNG figures from native `runs/` or archived `blind-*` episode files using `../shared/tufte_style.py`. |
| `figures/` | Audited PNG figures (`fig1_accuracy_and_tokens.png`, `fig2_evolving_world_drift.png`, `fig3_decoy_traps_and_ood.png`). |
| `tests/test_smoke.py` | 20 offline CPU unit tests covering opaque paths, fault injection, drift stages, grading, alignment, single-sequence packing, rewards, and concurrency. |
