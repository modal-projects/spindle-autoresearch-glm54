# GPU kernel reinforcement learning on GLM-5.4

We trained GLM-5.4 (744B MoE) with rank-32 LoRA RL to write Triton kernels on H100 and B200. Single-turn RL lifted first-try H100 quality, and sequential refinement beat parallel tries on Base. Twelve RL updates stayed flat at four turns, and B200 RL matched H100 RL on confirmed wins.

## Setup

`tasks.py` builds 974 synthetic PyTorch fusion graphs across 18 families (following [DRTriton](https://arxiv.org/abs/2603.21465)). H100 screening for valid baselines and a 5% Triton witness yields 160 harvest and 685 RL tasks. Evaluation uses 24 dev and 64 held-out tasks (24 custom across 8 families, 40 KernelBench at `423217d9`).

`verifier.py` checks AST allowlists, Triton dispatch, and float64 tolerances across prompt, 4x range, reseeded, and hidden shapes with TF32 off. Confirmed wins beat eager PyTorch and graph-free `torch.compile` (`max-autotune-no-cudagraphs`) by 5% across three runs, returning up to 400 tokens of error, timing, and optional roofline feedback.

Base GLM-5.4 starts at 38.3% valid first tries and 37.0% 4-turn success, above smaller models ([Kevin](https://proceedings.iclr.cc/paper_files/paper/2026/file/86ba836d4c5dd859d795a172911745e2-Paper-Conference.pdf), [Dr. Kernel](https://proceedings.mlr.press/v306/liu26fd.html), [DRTriton](https://arxiv.org/abs/2603.21465)). Rank-32 LoRA RL (frozen unembedding, Tinker `score_centered`, `lr=1e-4`, 12 updates) trained Single-turn H100 RL (16 tries), 4-turn H100 RL (4x4), and H100 or B200 4-turn RL from an 18-step Winner-imitation SFT base (134 traces).

## Single-turn H100 RL raises kernel quality, while four-turn RL stays flat

RL on synthetic fusion graphs raised first-try H100 quality (8 tries/task, 512 draws/model), with larger gains on 51 unseen tasks. Across four turns (192 episodes/model), no checkpoint beat Base, and roofline counters matched timing feedback.

![H100 single-try, 4-turn, and feedback contrasts](figures/fig1_h100_single_vs_multiturn.png)

| H100 contrast | Base/Model | All 64 pp [95% CI] | p/Holm/Fam | 51 unseen (p) | Verdict |
|---|---:|---:|---:|---:|---|
| 1-try valid, Single-turn H100 RL | 38.3/48.2% | +10.0 [+5.9,+14.1] | <.001/<.001/<.001 | +11.5 (<.001) | Supported |
| 1-try win, Single-turn H100 RL | 14.3/19.7% | +5.5 [+2.3,+8.8] | .002/.007/.003 | +6.9 (.001) | Supported |
| 1-try win, 4-turn H100 RL | 14.3/19.3% | +5.1 [+2.1,+8.2] | .002/.007/.001 | +6.4 (.002) | Supported |
| 1-try valid, 4-turn H100 RL | 38.3/44.1% | +5.9 [+0.8,+10.9] | .032/.094/.030 | +5.1 (.101) | Exploratory |
| 1-try valid, SFT + 4-turn H100 RL | 38.3/40.8% | +2.5 [-2.7,+7.8] | .385/.385/.356 | +0.2 (1.00) | Null |
| 1-try win, SFT + 4-turn H100 RL | 14.3/15.8% | +1.6 [-1.6,+4.9] | .421/.841/.423 | +1.7 (.490) | Null |
| 4-turn, Single-turn H100 RL | 37.0/34.4% | -2.6 [-7.8,+2.1] | .442/1.00/.347 | -3.3 (.442) | Null |
| 4-turn, 4-turn H100 RL | 37.0/33.9% | -3.1 [-8.3,+1.0] | .302/1.00/.180 | -3.9 (.281) | Null |
| 4-turn, Winner-imitation SFT | 37.0/32.8% | -4.2 [-9.4,+1.0] | .192/1.00/.209 | -5.9 (.124) | Null |
| 4-turn, SFT + 4-turn H100 RL | 37.0/32.8% | -4.2 [-9.9,+1.0] | .209/1.00/.420 | -5.2 (.191) | Null |
| Feedback (Timing/Roofline), Base | 35.9/37.0% | +1.0 [-3.6,+5.7] | .828/n.a./1.00 | +1.3 (.829) | Null |
| Feedback (Timing/Roofline), SFT + 4-turn H100 RL | 35.4/32.8% | -2.6 [-7.8,+2.1] | .427/n.a./.196 | -2.6 (.510) | Null |

Starting RL from Winner-imitation SFT erased the first-try gain, leaving SFT + 4-turn H100 RL null. Without a zero-feedback arm, the ablation isolates only roofline counters over error and timing feedback.

## Sequential refinement beats parallel tries at equal generation budgets

Bundling the 8 single-try draws into disjoint 4-try (128) and 8-try (64) parallel budgets vs 4-turn (192) and 8-turn (128) episodes lifts every model. Base reached 48.4% at 8 turns, and 4-turn H100 RL also passed every check.

![Parallel vs sequential scaling on H100](figures/fig2_serial_vs_parallel_scaling.png)

| Model and H100 budget | Par/Ser | All 64 pp [95% CI] | p/Fam | 51 unseen (p) | Verdict |
|---|---:|---:|---:|---:|---|
| Base, 4 gens | 25.8/37.0% | +11.2 [+5.5,+17.4] | <.001/.002 | +12.7 (.001) | Supported |
| Base, 8 gens | 31.2/48.4% | +17.2 [+9.4,+25.8] | <.001/<.001 | +16.7 (.002) | Supported |
| Single-turn H100 RL, 4 gens | 30.5/34.4% | +3.9 [-1.3,+9.6] | .215/.075 | +3.6 (.365) | Null |
| 4-turn H100 RL, 4 gens | 30.5/33.9% | +3.4 [-0.5,+7.6] | .146/.093 | +2.9 (.310) | Null |
| 4-turn H100 RL, 8 gens | 32.8/44.5% | +11.7 [+4.7,+19.5] | .004/.011 | +9.8 (.028) | Supported |
| SFT + 4-turn H100 RL, 4 gens | 31.2/32.8% | +1.6 [-3.9,+7.3] | .662/.617 | +1.6 (.723) | Null |
| SFT + 4-turn H100 RL, 8 gens | 35.9/42.2% | +6.2 [-0.8,+13.3] | .150/.022 | +7.8 (.135) | Null |

Trained models saw smaller 4-generation gaps because RL raised parallel success (30.5% to 31.2% vs 25.8%) while 4-turn success stayed flat. Equal generations cost more latency, as 4-turn Base episodes used fewer completion tokens (7.1K vs 8.4K) yet ran 2.7x slower (2,245 s vs 820 s).

## Blackwell B200 RL matches H100 RL on confirmed wins, and audits catch bugs

On B200, SFT + 4-turn B200 RL matched SFT + 4-turn H100 RL on confirmed wins, and its raw-reward edge vanished under min-of-three scoring (81% vs 86% confirmation). Against Base, B200 RL lifted min-of-three reward and paired HBM3e bandwidth (`n=51`), while staying launch-bound.

![B200 contrasts and 11 audited showcase kernels](figures/fig3_b200_and_showcase_kernels.png)

| B200 4-turn contrast (SFT + 4-turn models) | Base/Cand | All 64 [95% CI] | p/Holm/Fam | 51 unseen (p) | Verdict |
|---|---:|---:|---:|---:|---|
| Confirmed success, B200 RL vs H100 RL | 30.7/31.2% | +0.5pp [-5.7,+6.8] | 1.00/1.00/1.00 | -0.7pp (1.00) | Null |
| Confirmed success, B200 RL vs Base | 27.6/31.2% | +3.6pp [-1.6,+8.9] | .233/.700/.272 | +4.6pp (.211) | Null |
| Confirmed success, H100 RL vs Base | 27.6/30.7% | +3.1pp [-2.6,+8.9] | .369/.737/.432 | +5.2pp (.170) | Null |
| Raw best reward, B200 RL vs Base | .333/.367 | +.034 [+.007,+.063] | .019/.057/.041 | +.044 (.006) | Exploratory |
| Raw best reward, B200 RL vs H100 RL | .336/.367 | +.030 [+.004,+.060] | .037/.074/.024 | +.038 (.021) | Retracted |
| Min-of-three reward, B200 RL vs Base | .300/.333 | +.033 [+.010,+.058] | .007/.022/.032 | +.040 (.002) | Supported |
| Min-of-three reward, H100 RL vs Base | .300/.321 | +.021 [-.012,+.053] | .215/.430/.235 | +.025 (.177) | Null |
| Min-of-three reward, B200 RL vs H100 RL | .321/.333 | +.012 [-.015,+.043] | .439/.439/.372 | +.016 (.399) | Null |
| Confirmed log speedup, B200 RL vs Base | .180/.203 | +.023 [+.003,+.044] | .033/.097/.041 | +.029 (.024) | Exploratory |
| Paired HBM3e BW% (`n=51`), B200 RL vs Base | 8.2/9.4% | +1.2pp [+0.6,+1.9] | <.001/n.a./<.001 | +1.3pp (<.001) | Supported |
| Paired HBM3e BW% (`n=51`), B200 RL vs H100 RL | 8.8/9.4% | +0.5pp [+0.0,+1.1] | .049/n.a./.065 | +0.6pp (.052) | Exploratory |

Figure 3 ranks 11 audited kernels by minimum compile speedup. CUDA graphs shrink launch-bound gains (`L3/48` drops 2.07x to 1.05x), whereas DeltaNet register fusion on `stateful_delta_across_chunks` holds 2.65x to 2.73x (6.91x to 7.31x graph-free). Audit caught a Single-turn H100 RL `L2/75` GroupNorm bug (`gamma_ptr + g`, 99.7% failure under randomized weights).

Proposed Blackwell adaptation claims failed inspection and are retracted.

- Tile doubling (1024 to 2048) was a task-mix artifact, with null paired log2 block shift vs Base (-0.008, p=0.972) and H100 RL (-0.111, p=0.710).
- Triton emitted `cp.async` on 18.9% of Base H100 kernels, and the paired B200 gap over H100 RL was null (p=0.07).
- Blackwell `tcgen05.mma` is standard compiler lowering for `tf32x3` float32 emulation, appearing in 5 of 7 autotuned Base `L2/9` configs.

## Limitations and audit notes

- Each RL checkpoint is one 12-update run and both SFT-initialized runs share one SFT base, so CIs measure task variance, not seed variance.
- Archived runs used Verifier v3.0 without randomized norm weights, so other GroupNorm or LayerNorm wins were not re-checked under Verifier v3.1 `randomize_norm_affine` (added after removing `L2/75`).
- Thirteen of 40 KernelBench tasks (2 L2, 11 L3) appeared in public logs, 24 custom tasks form triplets across 48 families, and `L2/9` needs the 4x range draw because normal inputs return zero.
- Four of 19 retained kernels (`showcase_kernels/MANIFEST.json`) have caveats (`L2/96` caches weights in `__init__`, `segment_contexts` checks `.contiguous()` once per shape, `segment_mix` needs power-of-two `N >= 16`, `rotary_cache_write` assumes full-permutation `slots` when `n == M`).
- Verifier v3.0 missed autotuned PTX by reading `device_caches` off `@triton.autotune` instead of unwrapping the kernel (fixed in `inspect_triton_kernels`).
- Float32 GEMM wins (`L2/75`, `L2/88`) beat float32 `torch.compile` via three-pass `bf16` emulation (`2.6e-6` to `1.7e-5` RMS error vs float64, 6x to 8x above cuBLAS float32 but within tolerance; plain TF32 at `3.3e-4` failed).

<details>
<summary>Statistical methods, hyperparameters, and audit metadata</summary>

Contrasts come from raw `episodes.jsonl` and `reverify.json` logs across 18,159 pooled Verifier v3.0 runs with zero stale builds. Task-paired stats use 95% bootstrap CIs (20,000 resamples), sign-flip permutations (50,000 draws), and 48-family clustered tests (35 unseen).

Holm adjusts 5 contrasts per single-try H100 metric, 8 for 4-turn H100, and 3 per B200 metric. `Supported` passes all four checks (p<0.05), `Exploratory` passes raw all-64 only, `Null` has p>=0.05, and `Retracted` failed audit. RL used `top_k=64`, denominator `163,840`, dynamic sampling, and single-sequence packing. All 23 CPU tests pass.

</details>

## Reproduce

You need Python 3.12, `uv`, and a Tinker-compatible server. Local GPU verification in `verifier.py` requires an H100 or B200 with `--extra gpu` (`torch`, `triton`, `einops`), or a CPU host can pass `--verifier-cmd` for a remote worker reading a JSON job on stdin and printing `KVERIFY_RESULT <json>`. `--gpu H100` or `--gpu B200` sets only prompt specs and labels. `score_centered` requires a [Spindle](https://github.com/modal-projects/spindle/blob/main/docs/sampler-replay.md) server with sampler replay, while other Tinker servers can pass `--stability none` for `importance_sampling`.

### Setup and offline checks

```bash
uv sync --locked --python 3.12 --extra dev
# Add --extra gpu when running local GPU verification on an H100 or B200 host:
# uv sync --locked --python 3.12 --extra dev --extra gpu
uv run --no-sync pytest -q
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .

export TINKER_BASE_URL="https://your-tinker-or-spindle-server"
export TINKER_API_KEY="your-api-key"
export MODEL="your-base-model"
```

### Prepare data

Without `--kernelbench-dir`, `tasks.py` exports `train_candidates.jsonl` (974) and a 24-task custom `test_64.jsonl`. With KernelBench at commit `423217d9`, it also exports `dev.jsonl` (24) and the full `test_64.jsonl` (64). `train.py` loads `train.jsonl` when present and falls back to `train_candidates.jsonl`. To match the 685-task RL split, screen `train_candidates.jsonl` on H100 with `verifier.py` for valid baselines and a >= 1.05x Triton witness (845 tasks), hold out 160 for SFT harvest, and save 685 tasks to `./data/train.jsonl`.

```bash
# Synthetic training candidates (974 across 18 families) plus 24 custom held-out tasks:
uv run --no-sync python tasks.py --export-dir ./data

# Full dev (24) and held-out test (64) splits with KernelBench pinned to commit 423217d9:
uv run --no-sync python tasks.py --export-dir ./data --kernelbench-dir /path/to/KernelBench
```

### Train

`train.py` runs all four RL arms (`arm1_single_turn` through `arm4_b200_native_rl`). Winner-imitation SFT was trained separately on 90 single-turn winners (>= 1.10x over graph-free compile across 16 tries per task) and 44 multi-turn traces from the 160 harvest tasks using 18 rank-32 LoRA SFT steps (`lr = 5e-5`, batch size 16, assistant tokens only), saving `RFT_STATE_PATH`. Pass `--init-state-path "$RFT_STATE_PATH"` to start from SFT, or omit it to train from Base. `verifier.py` trims feedback to `TOKEN_BUDGET = 400` approximate tokens, with an outer `feedback_tokens = 768` tokenizer cap in `train.py` and `eval.py`.

```bash
# Optional remote GPU verifier worker command (omit when running locally with --extra gpu):
export VERIFIER_CMD=""

# Single-turn H100 RL (16 tries per task x 1 turn, 12 updates)
uv run --no-sync python train.py \
  --model "$MODEL" \
  --arm arm1_single_turn \
  --gpu H100 \
  --verifier-cmd "$VERIFIER_CMD" \
  --dataset-dir ./data \
  --output-dir runs/arm1_single_turn

# 4-turn H100 RL from base (4 episodes x 4 turns, 12 updates)
uv run --no-sync python train.py \
  --model "$MODEL" \
  --arm arm2_multiturn_roofline \
  --gpu H100 \
  --verifier-cmd "$VERIFIER_CMD" \
  --dataset-dir ./data \
  --output-dir runs/arm2_multiturn_roofline

# SFT + 4-turn H100 RL warm-started from a Winner-imitation SFT checkpoint
export RFT_STATE_PATH="tinker://your-rft-state-path"
uv run --no-sync python train.py \
  --model "$MODEL" \
  --arm arm3_rft_multiturn_rl \
  --gpu H100 \
  --init-state-path "$RFT_STATE_PATH" \
  --verifier-cmd "$VERIFIER_CMD" \
  --dataset-dir ./data \
  --output-dir runs/arm3_rft_multiturn_rl

# SFT + 4-turn B200 RL verified on Blackwell B200 from the same SFT checkpoint
uv run --no-sync python train.py \
  --model "$MODEL" \
  --arm arm4_b200_native_rl \
  --gpu B200 \
  --max-parallel 20 \
  --init-state-path "$RFT_STATE_PATH" \
  --verifier-cmd "$VERIFIER_CMD" \
  --dataset-dir ./data \
  --output-dir runs/arm4_b200_native_rl
```

### Evaluate and regenerate figures

`eval.py run` writes confirmation fields to `episodes.jsonl` and `summary.json`. `eval.py compare` runs paired 4-metric Holm contrasts for one pair (10,000 bootstraps and 20,000 permutations by default, vs 20,000 and 50,000 in `scripts/make_figures.py`). Regenerating figures expects `eval_<ckpt>_<proto>_<gpu>/{episodes.jsonl,reverify.json}`, defaults to `HISTORICAL_EXPOSED_TEST_PIDS` in `tasks.py` without `--split-audit`, and imports `../shared/tufte_style.py`.

```bash
# Base model 8 parallel tries evaluation with two fresh re-verification passes per claimed win
uv run --no-sync python eval.py run \
  --model "$MODEL" \
  --protocol p8 \
  --gpu H100 \
  --verifier-cmd "$VERIFIER_CMD" \
  --dataset-dir ./data \
  --output-dir runs/eval_base_p8

# Trained checkpoint evaluation (use --protocol s4, s4_timing_only, or s8 for sequential turns)
uv run --no-sync python eval.py run \
  --model "$MODEL" \
  --sampler-path "tinker://your-sampler-checkpoint" \
  --protocol p8 \
  --gpu H100 \
  --verifier-cmd "$VERIFIER_CMD" \
  --dataset-dir ./data \
  --output-dir runs/eval_arm1_p8

# Paired bootstrap, family-clustered permutation, and Holm-Bonferroni stats (all 64 and 51 unseen)
uv run --no-sync python eval.py compare \
  runs/eval_base_p8/episodes.jsonl \
  runs/eval_arm1_p8/episodes.jsonl

# Standalone GPU verification of one candidate kernel with two independent re-runs
uv run --no-sync python verifier.py --problem ref.py --candidate cand.py --reruns 2

# Regenerate all three Tufte figures from archived campaign evaluation logs and showcase manifest
uv run --with matplotlib python scripts/make_figures.py \
  --eval-dir /path/to/synced_evals \
  --manifest showcase_kernels/MANIFEST.json \
  --out-dir figures
```

## Package layout

| File | Role |
|---|---|
| `tasks.py` | Generates 974 synthetic fusion-graph candidates across 18 families and 24 custom held-out tasks, loads pinned KernelBench splits, and checks split isolation. |
| `verifier.py` | Runs AST allowlists, dispatch checks, float64 and Verifier v3.1 randomized normalization checks, paired timing, roofline and autotune-aware PTX inspection, and three-run confirmation. |
| `train.py` | Stock Tinker SDK trainer for all four RL configurations with `score_centered` loss, dynamic sampling, fixed gradient denominator, concurrency caps, and single-datum trajectory packing. |
| `eval.py` | Runs single-try and multi-turn evaluations (`p8`, `s4`, `s4_timing_only`, `s8`) with double re-verification, min-of-three rewards, paired bootstraps, family-clustered permutations, and Holm corrections. |
| `scripts/make_figures.py` | Recomputes audited contrasts from archived evaluation JSONL files and `MANIFEST.json` to render the three Tufte PNG figures via `../shared/tufte_style.py`. |
| `figures/` | Contains `fig1_h100_single_vs_multiturn.png`, `fig2_serial_vs_parallel_scaling.png`, and `fig3_b200_and_showcase_kernels.png`. |
| `showcase_kernels/` | Contains the 19 audited Triton kernels (9 H100, 10 B200) and `MANIFEST.json`, excluding the removed buggy `L2/75` GroupNorm kernel. |
| `tests/test_smoke.py` | Offline CPU tests covering task generation, split isolation, reward bounds, win gating, the `L2/75` GroupNorm regression, autotuned PTX parsing, trajectory packing, and paired stats. |
| `pyproject.toml` | Python 3.12 package metadata, core and optional `gpu`/`dev` dependencies, and `pytest`, `ruff`, and `ty` settings. |
| `uv.lock` | Locked dependency graph for `uv sync --locked --python 3.12`. |
