# Post-training GLM-5.4 with Tinker and Spindle

Four standalone post-training studies test how recent LoRA and reinforcement learning methods scale from 7B to 32B dense models onto GLM-5.4, a 744B sparse MoE model (top-8 of 256 experts per layer), using the stock Tinker SDK and [Spindle](https://github.com/modal-projects/spindle). Each section states the prior work we build on, how we advance it on a 744B sparse model, and our audited results.

## 1. LoRA rank, learning rate, and forgetting (`lora-capacity-and-reasoning/`)

- Building on: Engram's [LoRA size and forgetting](https://engram.com/blog/lora-size) and Thinking Machines' [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/), which studied adapter rank, learning-rate scaling, and collateral forgetting mostly on smaller dense models.
- How we advance it: We cross SFT, RFT, and GRPO across ranks 1 to 32 on a 744B looped sparse MoE with shared outer `lora_B` matrices, add a two-seed matched-LR control separating rank from step size, and test forgetting against 75-layer expert routing overlap and exported single-step untouched expert weights.
- Results: Rank-1 GRPO lifts held-out reasoning accuracy from 64.5% to 89.9% (+0.19% probe NLL), while answer SFT (0.0% at rank 32) and worked-solution SFT (12.9% to 16.2%) degrade accuracy. Learning rate governs stability and forgetting more than rank (matched `5e-5` stabilizes rank 32 and cuts forgetting per pp by 2.5 to 7x), forgetting scales linearly with routing overlap (median R² = 0.95, excluding a 0.55 to 0.80 zero-overlap floor), and untouched down-projection norms match Kaiming coupling at 1.00056x.

![Rank-1 GRPO reaches 89.9% on 256 reasoning problems while SFT degrades, and rank 32 trains stably at a matched 5e-5 learning rate](lora-capacity-and-reasoning/figures/fig1_reasoning_methods_and_matched_lr.png)

Full study, forgetting curves, routing checks, and reproduction: [lora-capacity-and-reasoning/README.md](lora-capacity-and-reasoning/README.md).

## 2. Notes-backed workspace search (`notes-memory-rl/`)

- Building on: Engram's [Learning in a world of notes](https://engram.com/blog/learning-in-a-world-of-notes), which trained reader agents to answer questions over prebuilt notes while leaving note reliability, trust calibration, and workspace evolution open.
- How we advance it: Because base GLM-5.4 already opens `notes/INDEX.md` first (91%) and rejects crude edits, we build leak-free hashed-path workspaces over BrowseComp-Plus with model-proposed plausible decoys, held-out silent stale notes (no date clues), three evolving drift stages (including folder moves), and zero-shot OOD benchmarks (FRAMES and BRIGHT).
- Results: Clean-notes RL raises blind BrowseComp-Plus accuracy by +21.1 to +33.3 pp across raw, clean, and faulty workspaces (78.1% on raw files), cuts 8.6K to 10.7K tokens per session with notes, and holds +14.9 to +27.2 pp across three drift stages without retraining. Both trained models fall for more silent decoys than base GLM-5.4, mixed faulty-notes RL fails to beat clean-notes RL, and transfer to FRAMES and BRIGHT is null or negative (-8.2 pp clean BRIGHT Recall@5).

![Clean-notes RL raises BrowseComp-Plus accuracy across all four workspace conditions and cuts token use when notes exist](notes-memory-rl/figures/fig1_accuracy_and_tokens.png)

Full study, drift results, silent-decoy trace, and reproduction: [notes-memory-rl/README.md](notes-memory-rl/README.md).

## 3. Multi-turn SEC filing search (`sec-search-rl/`)

- Building on: Jasper Lu's [Training search agents with GRPO](https://jasperlu.com/blog/training-search-agents-grpo/) and [Harness-1](https://arxiv.org/abs/2606.02373), which trained lexical search agents mainly on smaller models or smaller corpus subsets.
- How we advance it: We scale multi-turn RL to a 744B MoE across all 2,115,106 SEC filing chunks, isolate score centering (`top_k = 64`, no router replay) against standard importance sampling on the identical query schedule, test filing-aware tools and shaped rewards on a locked blind split, and run exact counterfactual replay of 128K trajectories down to 32K.
- Results: Sixteen updates of score-centered GRPO gain +6.1 pp blind test F4 (43.7% to 49.8%, +11% trainer time), while standard importance sampling collapses by -28.8 pp at similar sampler-trainer KL (~0.015). Filing-aware tools (+7.0 pp dev to +1.9 pp test), shaped-reward RL, short dev-selected 256K runs (+8.8 pp dev to +1.0 pp test), and RFT (-3.6 pp) all stay null on blind test, and 128K replay shows missing recall (55% to 63% of 7-fact evidence never surfaced) outweighs the 48K context cap (-3.4 pp).

![Score centering gains 6.1 pp on blind SEC queries with flat surprisal while standard importance sampling collapses by 28.8 pp](sec-search-rl/figures/fig1_score_centered_vs_is.png)

Full study, tool ablation, context-cap replay, and reproduction: [sec-search-rl/README.md](sec-search-rl/README.md).

## 4. Triton GPU kernels on H100 and B200 (`gpu-kernel-rl/`)

- Building on: [Kevin](https://proceedings.iclr.cc/paper_files/paper/2026/file/86ba836d4c5dd859d795a172911745e2-Paper-Conference.pdf) (QwQ-32B), [Dr. Kernel](https://proceedings.mlr.press/v306/liu26fd.html) (8B to 14B), and [DRTriton](https://arxiv.org/abs/2603.21465) (7B to 32B), which trained smaller dense models from low initial kernel validity on a single GPU generation.
- How we advance it: We generate 845 verified synthetic PyTorch fusion-DAG tasks, require three-run GPU win confirmation against eager PyTorch and `torch.compile` (plus randomized normalization weights in Verifier v3.1), compare equal-budget serial refinement against parallel sampling, test roofline hardware feedback, and run matched RL directly on NVIDIA H100 and Blackwell B200 GPUs.
- Results: Single-turn H100 RL raises held-out Triton validity by +10.0 pp (38.3% to 48.2%) and confirmed wins per try by +5.5 pp (14.3% to 19.7%), while base serial refinement beats equal-budget parallel tries by +11.2 pp at 4 tries and +17.2 pp at 8 tries (48.4%). Four-turn H100 RL, roofline counters over timing feedback, and B200-vs-H100 RL stay null, all three Blackwell codegen claims were retracted, and manual code audit caught a GroupNorm indexing bug hidden by default weights.

![Single-turn H100 RL raises valid kernels by 10.0 pp and confirmed wins by 5.5 pp, while 4-turn RL and roofline ablations stay null](gpu-kernel-rl/figures/fig1_h100_single_vs_multiturn.png)

Full study, serial-vs-parallel scaling, B200 audit, and reproduction: [gpu-kernel-rl/README.md](gpu-kernel-rl/README.md).

## Quick start

Each directory is self-contained (Python 3.12, `uv`, any Tinker-compatible endpoint; score centering requires a [Spindle](https://github.com/modal-projects/spindle/blob/main/docs/sampler-replay.md) server). All 67 offline CPU unit tests pass (`11` LoRA, `20` Notes, `13` SEC, `23` GPU); reported results come from the audited live GLM-5.4 campaigns.

```bash
export TINKER_BASE_URL="https://your-tinker-or-spindle-endpoint"
export TINKER_API_KEY="your-api-key"
export MODEL="your-served-model"

# Offline tests and lint (use --group dev in lora-capacity-and-reasoning, --extra dev in the other three)
cd lora-capacity-and-reasoning
uv sync --locked --python 3.12 --group dev
uv run --no-sync pytest -q && uv run --no-sync ruff check . && uv run --no-sync ruff format --check .
```

| Directory | Contents |
| --- | --- |
| `lora-capacity-and-reasoning/` | Reasoning SFT, RFT, and GRPO across LoRA ranks 1 to 32, plus forgetting and router-overlap probes. |
| `notes-memory-rl/` | Opaque-path workspace builder, fault and drift generators, notes RL trainer, and anti-hedging evaluator. |
| `sec-search-rl/` | 2.12M-chunk SQLite FTS5 index, basic and filing-aware tools, score-centered vs IS trainer, and context replay. |
| `gpu-kernel-rl/` | Synthetic fusion-DAG generator, Verifier v3.1 (randomized norm weights), H100/B200 RL trainer, and 19 audited kernels. |
| `shared/tufte_style.py` | Shared matplotlib palette, typography, and range-frame helpers for all figure scripts. |
