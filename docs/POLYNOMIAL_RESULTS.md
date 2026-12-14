# Polynomial update: results

The polynomial update adds a squared term to the usual LoRA update: `W + M + 0.25 (M ⊙ M)`, where `M = 2BA` is the normal rank-8 LoRA product. It has the same 8.72M trainable parameters as additive r = 8. Everything below is Qwen3-1.7B-Base at the tiny scale (5 tasks, 6 questions each), shared LoRA, learning rate 5e-4 for both arms.

Both arms were run on the same machine (an RTX 4060), so the comparison is like for like.

## Final retention, vanilla (%)

| Dataset | Seed | Additive r = 8 | Polynomial | Difference, pp |
|---|---|---|---|---|
| Symbol-QA | 41 | 20.0 | 20.0 | 0.0 |
| LLM-QA | 41 | 26.7 | 20.0 | -6.7 |
| Real-QA | 41 | 56.7 | 53.3 | -3.3 |
| LLM-QA | 42 | 20.0 | 23.3 | +3.3 |
| **Mean** | | **30.8** | **29.2** | **-1.7** |

## Acquisition and forgetting, vanilla, seed 41 (%)

| Dataset | Additive: immediate / forgetting | Polynomial: immediate / forgetting |
|---|---|---|
| Symbol-QA | 60.0 / 50.0 | 66.7 / 58.3 |
| LLM-QA | 93.3 / 83.3 | 90.0 / 87.5 |
| Real-QA | 100.0 / 54.2 | 100.0 / 58.3 |

## What this means

The polynomial update performs about the same as plain LoRA, maybe slightly worse. It learns each new task just as well, but it forgets a little more afterwards. The differences are one or two questions out of 30, which is about the size of the run-to-run noise at this scale.

That is roughly what the math predicts. LoRA starts with B at zero, so M starts at zero, and the squared term is tiny compared with M for the whole run. In practice the model is just doing ordinary LoRA with a small extra push, and that push seems to add a bit of interference rather than extra memory. We kept the learning rate at the additive base's 5e-4 on purpose. A version of the polynomial update that worked better would mostly be one where the squared term disappears, and then it would just be LoRA again.

Remaining runs (seed 42 on the other datasets and the anchored `si_sd_replay` setting) were still running when this was written.
