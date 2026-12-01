# Research plan: changing the update operator in ComposeCL

**Paper to reproduce:** Zhang et al., *Continual Learning Mechanisms Compose for Long-Horizon Memorization* (arXiv:2609.06986).

## RQ1: Operator vs. interference
With backbone, rank, task order, and anchors held fixed, does changing the operator improve retention after sequential SFT? Compare additive, Hadamard, polynomial, orthogonal, and moment-informed adaptation. Do not interpret any improvement as a data- or anchor-effect.

## RQ2: Allocation / sparse decomposition
At equal *stored* rank, can four rank-2 groups with one active group per sequence preserve retention compared with a dense rank-8 adapter? Sparse here is input-activation top-k, not the paper's merged low-rank allocation. Separate shared- vs merged-LoRA studies.

## RQ3: Anchor interaction
Do improvements persist when moving from vanilla to SI + self-distillation + replay? Report separate shared/merged controls; do not compare sparse/shared to additive/merged as an operator-only comparison.

## RQ4: Rank and layer placement
Do operator effects change over rank in [2,4,8,16,32] and across attention-only, MLP-only, and all-linear? Match parameters or FLOPs as well as equal rank.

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
