# Research plan: changing the update operator in ComposeCL

**Paper to reproduce:** Zhang et al., *Continual Learning Mechanisms Compose for Long-Horizon Memorization* (arXiv:2609.06986).

## RQ1: Operator vs. interference
With backbone, rank, task order, and anchors held fixed, does changing the operator improve retention after sequential SFT? Compare additive, Hadamard, polynomial, orthogonal, and moment-informed adaptation. Do not interpret any improvement as a data- or anchor-effect.

## RQ2: Allocation / sparse decomposition
At equal *stored* rank, can four rank-2 groups with one active group per token preserve retention compared with a dense rank-8 adapter? Sparse here is input-activation top-k, not the paper's merged low-rank allocation. Separate shared- vs merged-LoRA studies.

## RQ3: Anchor interaction
Do improvements persist when moving from vanilla to SI + self-distillation + replay? Report separate shared/merged controls; do not compare sparse/shared to additive/merged as an operator-only comparison.

## RQ4: Rank and layer placement
Do operator effects change over rank in [1,2,4,8] (ranks are capped at 8; nothing runs at 16 or 32) and across attention-only, MLP-only, and all-linear? Match parameters or FLOPs as well as equal rank.

## Metrics
Use ComposeCL `accuracy_matrix` and published definitions for final retention, immediate acquisition, forgetting, recent-task retention and memory half-life. For time horizons 5, 10, 20, and 100, compare at exactly the same horizon. Track training tokens, wall time, GPU memory, and failure/restart counts. Retention is evaluated on associations seen during training; it is not held-out generalization.

## Minimal baseline matrix

| Allocation | Operators | Notes |
|---|---|---|
| Shared / no anchors (`vanilla`) | additive, hadamard, polynomial, sparse | Operator-only baseline, sparse executable |
| Merged / no anchors (`merge`) | additive, hadamard, polynomial, orthogonal, moment | Probe update rule under merge/restart |
| Shared + all anchors (`si_sd_replay`) | additive, sparse, hadamard, polynomial | Same-anchor comparison |
| Merged + all anchors (`si_sd_replay_merge`) | additive, hadamard, polynomial, orthogonal, moment | Direct comparison with the paper's strongest cross-dataset reference |

**Important:** In this research overlay, `orthogonal` and `moment` must use merged LoRA because custom operator state is not currently serialized in the standard PEFT adapter checkpoint. Input-dependent `sparse` cannot use merged LoRA without destroying routing. The experimental bridge is an unverified extension and must pass an end-to-end GPU smoke test before research runs.

## Sparse arm: controls and compute budget

Rank sweep: the stored rank is 8, split into groups of g = 1, 2, 4 (8, 4, 2 groups) with top-1, so the active rank per token is g (`--tier ranks`). One group (g = 8) is just dense rank 8. Beating dense rank 8 is therefore not the test. Report each sparse arm against **both** dense rank g (same *active* rank) and dense rank 8 (same *stored* parameters), and check that sparse with every group active reproduces dense rank 8 (`--tier parity`). Log per-group selection rates (`scripts/route_report.py`): the hard top-k mask has no load balancing.

Team budget: 3 x 4 + 2 x 24 = 60 A100-hours in total. At a 5-task horizon (`short_horizons` in `configs/experiments.yaml`) the unmeasured estimate is about 0.2 h per plain run and 0.4 h per anchored run; scoring every checkpoint grows with the square of the task count, so 10-task runs cost roughly 2.3x as much as 5-task runs. Share one set of additive baselines across the team instead of each operator re-running them.
