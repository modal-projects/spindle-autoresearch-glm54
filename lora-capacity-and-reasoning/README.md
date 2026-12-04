# LoRA capacity and reasoning on GLM-5.4

We measured how LoRA rank, learning rate, and post-training method affect reasoning and forgetting on GLM-5.4 (744B sparse MoE, 8 of 256 active experts), extending [Engram](https://engram.com/blog/lora-size) and [Thinking Machines](https://thinkingmachines.ai/blog/lora/). Rank-1 GRPO lifted single-try accuracy from 64.5% to 89.9% (+0.19% probe NLL), while learning rate and method governed stability and forgetting.

## Experimental setup

Every run attaches LoRA (`alpha = 32`, scaling `32 / rank`) to all attention and MLP layers (routed and shared experts) with frozen unembedding. Reasoning runs take 32 Adam updates (clip `1.0`, 2-step warmup) on `latin`, `trace`, `paths`, and `count` (384/64/256 train/val/test), requiring closed `</think>` and exact `Answer:` at low effort.

Answer-only SFT (`</think>` in prompt) and worked-solution SFT (external traces) use all 384 problems. Winner imitation (RFT) uses 492 verified base traces (815k tokens), while GRPO runs 8x8 `score_centered` rollouts on 118 half-solved problems. Forgetting pairs step-0 trainer NLL across 288 probes (fiction, Python, arXiv) and 64 base-correct traces.

## Rank-1 GRPO lifts reasoning with minimal forgetting

Rank-1 GRPO lifted single-try accuracy from 64.5% to 89.9% (best-of-4 88.3% to 100.0%), improving every family (`trace` +34.4, `count` +33.6, `paths` +27.3, `latin` +6.6 pp) at +0.19% probe NLL (0.18 mbit/tok/pp). Rank 1 tied rank 16 (+2.8 pp, 95% CI [-1.0,+6.9]).

![Rank-1 GRPO vs methods and matched 5e-5 control](figures/fig1_reasoning_methods_and_matched_lr.png)

| Method | Rank (LR) | Single-try (Delta [95% CI]) | Holm p | mbit/tok/pp |
|---|---|---:|---:|---:|
| Answer-only SFT | 1 (2.5e-5) | 53.4% (-11.1 [-14.6,-7.4]) | <0.001 | n/a |
| Answer-only SFT | 4 (5e-5) | 23.0% (-41.4 [-46.7,-35.7]) | <0.001 | n/a |
| Answer-only SFT | 16 (1e-4) | 3.5% (-60.9 [-65.4,-56.3]) | <0.001 | n/a |
| Answer-only SFT | 32 (2.83e-4) | 0.0% (-64.5 [-68.7,-60.3]) | <0.001 | n/a |
| Worked-solution SFT | 1 (1e-4) | 14.9% (-49.5 [-54.8,-44.0]) | <0.001 | n/a |
| Worked-solution SFT | 4 (2e-4) | 12.9% (-51.6 [-57.2,-45.5]) | <0.001 | n/a |
| Worked-solution SFT | 16 (2e-4) | 15.6% (-48.8 [-54.8,-42.7]) | <0.001 | n/a |
| Worked-solution SFT | 32 (2.83e-4) | 16.2% (-48.2 [-53.8,-42.4]) | <0.001 | n/a |
| Winner imitation (RFT) | 1 (2.5e-5) | 64.1% (-0.4 [-3.9,+3.1]) | 0.865 | n/a |
| Winner imitation (RFT) | 4 (5e-5) | 71.9% (+7.4 [+2.0,+12.7]) | 0.030 | 1.04 |
| Winner imitation (RFT) | 16 (1e-4) | 69.1% (+4.7 [-1.0,+10.2]) | 0.216 | 2.88 |
| Winner imitation (RFT) | 32 (1.41e-4) | 67.9% (+3.4 [+0.0,+6.8]) | 0.162 | 5.20 |
| GRPO | 1 (5e-5) | 89.9% (+25.5 [+21.8,+29.2]) | <0.001 | 0.18 |
| GRPO | 4 (1e-4) | 84.0% (+19.5 [+14.3,+24.8]) | <0.001 | 0.44 |
| GRPO | 16 (2e-4) | 87.1% (+22.7 [+17.7,+27.6]) | <0.001 | 2.38 |
| GRPO | 32 (2.83e-4) | 22.1% (-42.4 [-47.6,-37.3]) | <0.001 | n/a |

Learning rate caused the rank-32 GRPO collapse at `2.83e-4`, peaking at 91.2% at update 16 before sampler-trainer KL jumped from 0.011 to 0.299. At `5e-5`, rank 32 stayed stable (KL <= 0.015) and forgot 2.5 to 7x less per pp, trailing rank 1 by 7.2 pp pooled ([-9.5,-5.0], p < 0.001).

| Rank (LR) | Seed | U16/U32 | Best@4 | Probe % | mbit/tok/pp | Trace mbit/tok |
|---|---:|---:|---:|---:|---:|---:|
| 1 (5e-5) | 1 | 79.5/89.9% | 100.0% | +0.186% | 0.181 | +48.1 |
| 32 (5e-5) | 1 | 76.9/85.7% | 99.6% | +0.021% | 0.025 | +10.4 |
| 1 (5e-5) | 2 | 82.1/92.0% | 98.8% | +0.085% | 0.062 | +87.9 |
| 32 (5e-5) | 2 | 73.2/81.7% | 98.0% | +0.004% | 0.026 | +10.3 |
| 32 (2.83e-4) | 1 | 91.2/22.1% | 39.1% | +14.377% | n/a | +1,987.8 |

### Why SFT collapsed

Answer-only SFT cut test answer NLL to 0.99 to 1.13 bit/tok (from 2.38) yet hit 0.0% at rank 32 (99.8% unclosed) by omitting `</think>` and EOS. On `test:count:3:10` (gold `1167`), rank 32 looped immediately.

```text
Answer: 1139Answer: 1139Answer: 1139Answer: 1139Answer: 1139Answer: 1139...
```

Worked-solution SFT copied the 611-token format (<1.2% unclosed) with arithmetic errors and +11.0% to +31.9% Python drift. Across 24 SFT sweeps, trace drift scaled with LR (+1.01, +0.71) over rank (+0.10, +0.04, CIs span zero).

## Learning rate drives forgetting far more than LoRA rank

Memorizing 17k-token (64kb) and 139k-token (512kb) fiction passages at constant LR (15-step warmup) across five 128-passage tiers isolates forgetting cleanly. Across 12 runs passing 98.5% at 64kb, fiction forgetting ratio (probe NLL gain over memorized fraction) tracked LR (+0.80 ± 0.15 SE) over rank (-0.11 ± 0.06 SE, R² = 0.86).

![Forgetting vs LR across 64kb runs and Python reversal](figures/fig2_forgetting_lr_vs_rank.png)

| Corpus/seed | Rank (LR) | Fiction | Python | arXiv | Py-Fic |
|---|---|---:|---:|---:|---:|
| 64kb/381 | 1 (1e-4) | 0.269 | 0.172 | 0.163 | -0.119 |
| 64kb/381 | 1 (2e-4) | 0.369 | 0.252 | 0.196 | -0.074 |
| 64kb/381 | 4 (2e-4) | 0.288 | 0.199 | 0.163 | -0.058 |
| 64kb/381 | 16 (2e-4) | 0.278 | 0.204 | 0.159 | -0.059 |
| 64kb/381 | 32 (2e-4) | 0.263 | 0.186 | 0.143 | -0.064 |
| 64kb/381 | 16 (4e-4) | 0.498 | 0.392 | 0.266 | -0.031 |
| 64kb/381 | 32 (5.66e-4) | 0.596 | 0.533 | 0.357 | +0.263 |
| 64kb/381 | 16 (8e-4) | 1.212 | 3.509 | 1.336 | +1.889 |
| 64kb/719 | 1 (1e-4) | 0.257 | 0.176 | 0.162 | -0.069 |
| 64kb/719 | 1 (2e-4) | 0.238 | 0.165 | 0.126 | -0.051 |
| 64kb/719 | 4 (2e-4) | 0.225 | 0.150 | 0.118 | -0.059 |
| 64kb/719 | 16 (2e-4) | 0.242 | 0.160 | 0.129 | -0.026 |
| 64kb/719 | 16 (8e-4) | n/a | n/a | n/a | +1.535 |
| 512kb/381 | 1 (2e-4) | 0.336 | 0.219 | 0.189 | -0.072 |
| 512kb/381 | 16 (2e-4) | 0.283 | 0.169 | 0.164 | -0.085 |

Python (+1.42 ± 0.32 SE) and arXiv (+1.03 ± 0.26 SE) tracked LR. Python beat fiction (`Py-Fic`, last 100 updates) only at unstable rates (`5.66e-4`, `8e-4`, seed 719 hit 33% then 98.2%). Equal `||B||_F` (50.2 vs 52.2) yielded 3x different Python forgetting, while 512kb cut forgetting per learned bit 8x (0.70 to 0.080).

## Cross-domain forgetting tracks expert overlap, and update-1 norms match Kaiming math

GLM-5.4 stores 75 sparse layers (28 middle layers run twice) where 256 experts share `down_proj.lora_B`. Always-on modules (55.7%) and shared `lora_B` (14.8%) form 70.5% of active rank-1 parameters (11.4M of 125.7M, 112.7 Mb), predicting a 0.55 to 0.80 floor. Forgetting scaled linearly with expert overlap and ruled out any floor.

![Forgetting vs expert overlap and step-1 Kaiming norms](figures/fig3_router_overlap_and_norm.png)

| Check | Scope | Observed | Reference |
|---|---|---:|---:|
| Five-tier R² (98.5%) | 10 stable runs | 0.95 (0.88 to 0.97) | Linear |
| Zero-overlap (98.5%) | 10 runs, 6,400 probes | 0.002 [-0.022,+0.027] | 0.55 to 0.80 floor |
| Zero-overlap (last 100) | 10 runs, 6,400 probes | 0.117 [+0.072,+0.171] | 0.55 to 0.80 floor |
| Within-tier partial R² | 10 stable runs | 0.012 median | Beyond tier means |
| Step-1 untouched RMS | 64kb R1 to R32 (297 to 449) | 0.9984x to 1.0011x (CV 0.95%) | 1.000x Kaiming, 2.43x Xavier |
| Single-seq untouched RMS | R1 256 tok (2,329 pairs) | 1.00056x (CV 0.98%, 68.4% in 1%) | 1.000x Kaiming (0.99%) |

Weighted Jaccard overlap spans 0.25 to 0.59, and untouched pairs fall from 449 at step 1 to at most 3 by step 64. Cosine shifts the zero-overlap ratio to 0.21 (per-token NLL -0.24), while step-1 untouched weights match Kaiming `lora_A` math `(alpha / rank) * ||B||_F / sqrt(3)` within 0.17%.

## Limitations and audit notes

- Main reasoning cells used one seed at low effort (1 draw at R4/R16), where R32 seed spread (85.7% vs 81.7%) matches small rank gaps.
- Memorization clipped every step (raw norms 155 to 910), plateaued at 99.4% to 99.7%, skipped 12 of 24 64kb cells plus R1 at `8e-4`, and ran 512kb on seed 381 only.
- One reflected pair (`train:count:4:98`, `test:count:4:58`, `x -> 5 - x`) entered SFT only (<= 0.21 pp), and `benchmark.py` now deduplicates `train`.
- Zero-adapter trainer and sampler NLL differed up to 2.0% (0.0049 bit/tok in memorization), so forgetting pairs against step-0 trainer NLL.
- A mid-study rollover served stale weights, so we excluded pre-rollover runs and added startup live-logprob checks.

<details>
<summary>Statistical methods and settings</summary>

- Adam uses `beta1 = 0.9`, `beta2 = 0.95`, zero weight decay. Eval uses temp `1.0`, `top_p = 0.95`, 8,192 cap, 4 draws at R1/R32 (answer-only SFT 4 to 6 at R1, 2 at R32).
- GRPO uses `top_k = 64`, `top_p = 1.0`, advantages over `262,144`, `score_centered`, no router replay. Timed-out `train:count:4:85` and `4:98` skipped RFT and GRPO.
- CIs use 256-problem paired bootstraps, sign-flip p-values, 16-cell Holm correction, and prefix/abstract cluster bootstraps.
- Grading strips Markdown and `\boxed{}` and rejects trailing text. Quadratic `(1 - sqrt(1 - m)) / (1 + sqrt(1 - m))` is 0.782 at `m = 0.985` (fiction 0.34x to 0.49x), and all 11 `tests/test_smoke.py` tests pass.

</details>

## Reproduce

You need Python 3.12, `uv`, and the stock Tinker SDK. Matching the historical runs requires a GLM-style chat template opening `<think>` and a backend LoRA recipe covering attention and MLP layers with `alpha = 32` and frozen unembedding (selected automatically when `train.py` calls `create_lora_training_client`).

### Setup and offline checks

```bash
uv sync --locked --python 3.12
uv run --no-sync pytest -q
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .

export TINKER_BASE_URL="https://your-spindle-or-tinker-endpoint"
export TINKER_API_KEY="your-api-key"
export MODEL="your-served-glm-5.4-model"
export TOKENIZER="your-glm-5.4-tokenizer"
```

### Prepare data

```bash
run() {
  uv run --no-sync python train.py "$@" --model "$MODEL" --tokenizer "$TOKENIZER"
}

run prepare_reasoning --base-samples runs/base-samples.json --output runs/prepared
run base_eval --output runs/base

run prepare_forgetting --seed 381 --bits 524288 --output corpora/381
run prepare_forgetting --seed 719 --bits 65536 --output corpora/719
```

### Train

GRPO requires backend support for `score_centered` loss and top-64 sampling support capture with `stability_info` enabled and router replay off (see Spindle's [sampler replay docs](https://github.com/modal-projects/spindle/blob/main/docs/sampler-replay.md) and [Tinker's datum provenance guide](https://tinker-docs.thinkingmachines.ai/tinker/datum/)).

```bash
while read -r mode rank lr; do
  run "$mode" --rank "$rank" --lr "$lr" --seed 1 --steps 32 \
    --base-samples runs/base-samples.json --output "runs/${mode}-r${rank}-s1-${lr}"
done <<'CELLS'
answer_sft 1 2.5e-5
answer_sft 4 5e-5
answer_sft 16 1e-4
answer_sft 32 0.000282842712474619
worked_sft 1 1e-4
worked_sft 4 2e-4
worked_sft 16 2e-4
worked_sft 32 0.000282842712474619
rft 1 2.5e-5
rft 4 5e-5
rft 16 1e-4
rft 32 0.0001414213562373095
grpo 1 5e-5
grpo 4 1e-4
grpo 16 2e-4
grpo 32 0.000282842712474619
CELLS

# Matched 5e-5 GRPO control (rank 1, seed 1 is already trained above)
for cell in "32 1" "1 2" "32 2"; do
  read -r rank seed <<< "$cell"
  run grpo --rank "$rank" --seed "$seed" --lr 5e-5 --steps 32 \
    --base-samples runs/base-samples.json --output "runs/grpo-r${rank}-s${seed}-5e-5"
done
```

To rerun validation LR selection for `answer_sft`, `worked_sft`, and `rft`, sweep `{0.5, 1, 2} * 1e-4 * sqrt(rank / 4)` with `--validation-only` and pick the lowest `val_bits_per_token` in `eval-000032.json`. The block below runs the 64kb and 512kb forgetting sweeps plus the single-sequence update-1 export.

```bash
while read -r seed rank lr bits steps; do
  run forgetting_sft --seed "$seed" --rank "$rank" --lr "$lr" \
    --bits "$bits" --steps "$steps" --corpus "corpora/$seed" \
    --output "runs/forget-${bits}/s${seed}-r${rank}-${lr}"
done <<'CELLS'
381 1 1e-4 65536 700
381 1 2e-4 65536 700
381 4 2e-4 65536 700
381 16 2e-4 65536 700
381 32 2e-4 65536 700
381 16 4e-4 65536 700
381 32 0.000565685424949238 65536 700
381 16 8e-4 65536 700
719 1 1e-4 65536 700
719 1 2e-4 65536 700
719 4 2e-4 65536 700
719 16 2e-4 65536 700
719 16 8e-4 65536 700
381 1 2e-4 524288 1200
381 16 2e-4 524288 1200
CELLS

# Single-sequence update-1 export (publishes sampler paths in adapter-000000.json and adapter-000001.json)
run forgetting_sft --seed 381 --rank 1 --lr 2e-4 --bits 65536 \
  --corpus corpora/381 --single-sequence --export --output runs/norm
```

### Evaluate and regenerate figures

In `train.py`, reasoning runs evaluate update 32 (plus update 16 for GRPO) with 4 draws per problem and write `avg@1`, `best@4`, and per-problem `grades` to `eval-000032.json` (historical ranks 4 and 16 used 1 draw, and `answer_sft` rank 32 used 2 draws). For forgetting runs, `probes.py counts` expects teacher-forced `routed_experts` and `offsets` NPZ captures exported from the backend, and `probes.py checkpoint` expects local PEFT safetensors directories downloaded from `adapter-000000.json` and `adapter-000001.json`.

```bash
uv run --no-sync python probes.py summarize runs/forget-65536/*
uv run --no-sync python probes.py summarize runs/forget-524288/*

uv run --no-sync python probes.py counts --corpus corpora/381 --routes routes/381 --bits 65536
uv run --no-sync python probes.py overlap --corpus corpora/381 --bits 65536 \
  --run runs/forget-65536/s381-r4-2e-4

uv run --no-sync python probes.py checkpoint --initial adapters/update-0 --updated adapters/update-1

# Regenerate all three Tufte PNGs (uses shared/tufte_style.py; pass --mech-json and --checkpoint-npz for archived raw inputs)
uv run --with matplotlib --with numpy python scripts/make_figures.py
```

Without `--mech-json` or `--checkpoint-npz`, `scripts/make_figures.py` draws from embedded verified summaries. Passing both flags regenerates Figures 2 and 3 from archived raw JSON and NPZ exports.

### Modal launcher

Set `TRACK1_MODAL_SECRET` (containing `TINKER_API_KEY` and `TINKER_BASE_URL` if needed) and `TRACK1_MODAL_VOLUME` (mounted at `/runs`) to launch a Modal CPU container against a remote Tinker backend.

```bash
uv sync --locked --python 3.12 --extra modal
uv run --no-sync modal run --detach modal_run.py --args \
  "grpo --model $MODEL --tokenizer $TOKENIZER --rank 1 --lr 5e-5 --output modal-r1"
```

## Package layout

| File | Role |
| --- | --- |
| `benchmark.py` | Generates deterministic reasoning families (`latin`, `trace`, `paths`, `count`), builds deduplicated splits free of reflected counting pairs, and grades completions. |
| `train.py` | Stock Tinker SDK runner for reasoning prep, base eval, `answer_sft`, `worked_sft`, `rft`, `score_centered` GRPO, forgetting corpus prep, and `forgetting_sft`. |
| `probes.py` | Computes paired forgetting ratios, pools 28 repeated layers into 75 physical sparse layers, runs weighted Jaccard overlap regressions, and checks untouched PEFT adapter norms. |
| `modal_run.py` | Optional Modal CPU launcher forwarding arguments to `train.py` against a remote Tinker backend. |
| `scripts/make_figures.py` | Tufte matplotlib script importing `../shared/tufte_style.py` to generate all three PNG figures in `figures/` from archived raw exports or embedded verified summaries. |
| `figures/` | Contains `fig1_reasoning_methods_and_matched_lr.png`, `fig2_forgetting_lr_vs_rank.png`, and `fig3_router_overlap_and_norm.png`. |
| `tests/test_smoke.py` | Eleven offline CPU unit tests covering deterministic splits, reflected counting exclusion, answer grading, repeated-layer pooling, forgetting ratios, Kaiming norm formulas, and `score_centered` provenance alignment. |
| `pyproject.toml` | Python 3.12 metadata, Tinker and Transformers dependencies, optional Modal extra, and pytest and ruff settings. |
| `uv.lock` | Locked dependency graph pinning exact versions for `uv sync --locked --python 3.12` (offline installation also requires local wheel caches). |
