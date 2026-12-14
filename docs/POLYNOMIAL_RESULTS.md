# Polynomial update: results

The polynomial update adds a squared term to the usual LoRA update: `W + M + 0.25 (M ⊙ M)`, where `M = 2BA` is the normal rank-8 LoRA product. It trains the same 8.72M parameters as additive r = 8. All runs use Qwen3-1.7B-Base at the tiny scale (5 tasks, 6 questions each), shared LoRA, vanilla training, and a learning rate of 5e-4 for both arms, over seeds 41 and 42.

Both arms were run on the same machine (an RTX 4060), so the comparison is like for like.

## Final retention, vanilla (%)

| Dataset | Seed | Additive r = 8 | Polynomial | Difference, pp | Anchored (`si_sd_replay`) |
|---|---|---|---|---|---|
| Symbol-QA | 41 | 20.0 | 20.0 | 0.0 | N/A |
| Symbol-QA | 42 | 20.0 | 20.0 | 0.0 | N/A |
| LLM-QA | 41 | 26.7 | 20.0 | -6.7 | N/A |
| LLM-QA | 42 | 20.0 | 23.3 | +3.3 | N/A |
| Real-QA | 41 | 56.7 | 53.3 | -3.3 | N/A |
| Real-QA | 42 | 66.7 | 70.0 | +3.3 | N/A |
| **Mean** | | **35.0** | **34.4** | **-0.6** | N/A |

## Averages over both seeds (%)

| Arm | Symbol-QA | LLM-QA | Real-QA | Immediate acquisition | Forgetting |
|---|---|---|---|---|---|
| Additive r = 8 | 20.0 | 23.3 | 61.7 | 87.8 | 66.0 |
| Polynomial | 20.0 | 21.7 | 61.7 | 87.8 | 66.7 |

## What this means

The polynomial update does about as well as plain LoRA, no better and no worse. It learns each new task just as well (87.8% for both), forgets about the same amount, and ends up within a point of additive on average. Polynomial wins two of the six pairs, loses two and ties two, and each gap is a single question or two out of 30. That is noise at this scale.

That's what the math predicts. LoRA starts with B at zero, so M starts at zero, and the squared term stays tiny next to M for the whole run. The model ends up doing ordinary LoRA with a very small extra term that doesn't change much. We kept the learning rate at the additive base's 5e-4 on purpose rather than tuning it to make polynomial look better. A version of this update that behaved very differently would need the squared term to matter, and if training pushes that term towards zero, it simply turns back into LoRA.

The anchored setting (`si_sd_replay`) is N/A: replay generation on the 4060 took over an hour per run, so those runs were not finished.
