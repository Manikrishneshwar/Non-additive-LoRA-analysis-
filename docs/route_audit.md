# Routing audit of the sparse runs

104 runs, 520 task checkpoints (`python scripts/route_audit.py ~/composecl_results/clsp ~/composecl_results/arch_mid ~/composecl_results/arch_a100`). Counts include padding tokens and, under anchored training, replay batches. See the script header for the definitions.

## A. Balance of group usage (means over modules, tasks and runs)

| Arm | Runs | Final retention % | Groups | Entropy (1 = even) | Effective groups | Stored rank used (of 8) | Most-used group, token share / even share | Modules with a dead group | Modules with an always-on group |
|---|---|---|---|---|---|---|---|---|---|
| mid, vanilla, g=1 top-1, lr 5e-4 | 6 | 37.8 | 8 | 0.69 | 4.5 | 4.5 | 0.46 / 0.12 | 67% | 2% |
| mid, vanilla, g=2 top-1, lr 5e-4 | 6 | 36.7 | 4 | 0.77 | 3.0 | 6.0 | 0.54 / 0.25 | 14% | 3% |
| mid, vanilla, g=4 top-1, lr 5e-4 | 6 | 35.4 | 2 | 0.83 | 1.8 | 7.2 | 0.69 / 0.50 | 1% | 8% |
| mid, si_sd_replay, g=1 top-1, lr 5e-4 | 6 | 55.3 | 8 | 0.54 | 3.7 | 3.7 | 0.59 / 0.12 | 62% | 19% |
| mid, si_sd_replay, g=1 top-1, lr 1e-3 | 6 | 53.5 | 8 | 0.64 | 4.5 | 4.5 | 0.52 / 0.12 | 42% | 15% |
| mid, si_sd_replay, g=2 top-1, lr 5e-4 | 6 | 57.5 | 4 | 0.59 | 2.5 | 5.0 | 0.66 / 0.25 | 31% | 23% |
| mid, si_sd_replay, g=2 top-1, lr 1e-3 | 6 | 59.0 | 4 | 0.68 | 2.8 | 5.6 | 0.59 / 0.25 | 20% | 16% |
| mid, si_sd_replay, g=2 top-2, lr 1e-3 | 6 | 64.8 | 4 | 0.91 | 3.6 | 7.1 | 0.78 / 0.50 | 3% | 30% |
| mid, si_sd_replay, g=4 top-1, lr 5e-4 | 6 | 58.9 | 2 | 0.64 | 1.6 | 6.4 | 0.77 / 0.50 | 14% | 33% |
| mid, si_sd_replay, g=4 top-1, lr 1e-3 | 6 | 61.6 | 2 | 0.74 | 1.7 | 6.8 | 0.72 / 0.50 | 6% | 22% |
| tiny, vanilla, g=1 top-1, lr 5e-4 | 6 | 30.0 | 8 | 0.76 | 5.0 | 5.0 | 0.40 / 0.12 | 59% | 0% |
| tiny, vanilla, g=2 top-1, lr 5e-4 | 6 | 35.0 | 4 | 0.79 | 3.0 | 6.1 | 0.52 / 0.25 | 13% | 1% |
| tiny, vanilla, g=4 top-1, lr 5e-4 | 5 | 30.0 | 2 | 0.81 | 1.8 | 7.1 | 0.70 / 0.50 | 1% | 10% |
| tiny, si_sd_replay, g=1 top-1, lr 5e-4 | 6 | 30.6 | 8 | 0.56 | 3.5 | 3.5 | 0.56 / 0.12 | 80% | 7% |
| tiny, si_sd_replay, g=1 top-1, lr 1e-3 | 5 | 35.3 | 8 | 0.58 | 3.8 | 3.8 | 0.54 / 0.12 | 75% | 8% |
| tiny, si_sd_replay, g=2 top-1, lr 5e-4 | 4 | 15.8 | 4 | 0.57 | 2.3 | 4.7 | 0.67 / 0.25 | 43% | 16% |
| tiny, si_sd_replay, g=2 top-1, lr 1e-3 | 4 | 29.2 | 4 | 0.63 | 2.5 | 5.1 | 0.63 / 0.25 | 34% | 12% |
| tiny, si_sd_replay, g=4 top-1, lr 5e-4 | 4 | 18.3 | 2 | 0.60 | 1.6 | 6.2 | 0.80 / 0.50 | 11% | 35% |
| tiny, si_sd_replay, g=4 top-1, lr 1e-3 | 4 | 30.8 | 2 | 0.65 | 1.6 | 6.4 | 0.78 / 0.50 | 9% | 29% |

## B. Do tasks use different groups?

Cosine similarity of group-usage vectors between consecutive tasks (1 = same usage), how often the most-used group is the same in consecutive tasks, and the same cosine between task 0 and task 4.

| Arm | Cosine, consecutive | Same top group | Cosine, first vs last |
|---|---|---|---|
| mid, vanilla, g=1 top-1, lr 5e-4 | 0.87 | 61% | 0.70 |
| mid, vanilla, g=2 top-1, lr 5e-4 | 0.91 | 66% | 0.81 |
| mid, vanilla, g=4 top-1, lr 5e-4 | 0.96 | 77% | 0.92 |
| mid, si_sd_replay, g=1 top-1, lr 5e-4 | 0.95 | 81% | 0.86 |
| mid, si_sd_replay, g=1 top-1, lr 1e-3 | 0.93 | 74% | 0.84 |
| mid, si_sd_replay, g=2 top-1, lr 5e-4 | 0.96 | 84% | 0.90 |
| mid, si_sd_replay, g=2 top-1, lr 1e-3 | 0.95 | 76% | 0.88 |
| mid, si_sd_replay, g=2 top-2, lr 1e-3 | 0.98 | 72% | 0.94 |
| mid, si_sd_replay, g=4 top-1, lr 5e-4 | 0.99 | 88% | 0.96 |
| mid, si_sd_replay, g=4 top-1, lr 1e-3 | 0.98 | 85% | 0.95 |
| tiny, vanilla, g=1 top-1, lr 5e-4 | 0.91 | 64% | 0.71 |
| tiny, vanilla, g=2 top-1, lr 5e-4 | 0.94 | 72% | 0.80 |
| tiny, vanilla, g=4 top-1, lr 5e-4 | 0.97 | 83% | 0.90 |
| tiny, si_sd_replay, g=1 top-1, lr 5e-4 | 0.85 | 64% | 0.64 |
| tiny, si_sd_replay, g=1 top-1, lr 1e-3 | 0.81 | 56% | 0.60 |
| tiny, si_sd_replay, g=2 top-1, lr 5e-4 | 0.89 | 71% | 0.74 |
| tiny, si_sd_replay, g=2 top-1, lr 1e-3 | 0.87 | 64% | 0.72 |
| tiny, si_sd_replay, g=4 top-1, lr 5e-4 | 0.94 | 83% | 0.90 |
| tiny, si_sd_replay, g=4 top-1, lr 1e-3 | 0.92 | 76% | 0.87 |

## C. Entropy by module type

| Arm | q | k | v | o | gate | up | down |
|---|---|---|---|---|---|---|---|
| mid, vanilla, g=1 top-1, lr 5e-4 | 0.72 | 0.69 | 0.72 | 0.72 | 0.51 | 0.67 | 0.81 |
| mid, vanilla, g=2 top-1, lr 5e-4 | 0.80 | 0.77 | 0.80 | 0.82 | 0.53 | 0.75 | 0.89 |
| mid, vanilla, g=4 top-1, lr 5e-4 | 0.86 | 0.86 | 0.85 | 0.90 | 0.62 | 0.81 | 0.94 |
| mid, si_sd_replay, g=1 top-1, lr 5e-4 | 0.30 | 0.60 | 0.70 | 0.73 | 0.27 | 0.45 | 0.75 |
| mid, si_sd_replay, g=1 top-1, lr 1e-3 | 0.41 | 0.72 | 0.79 | 0.86 | 0.32 | 0.53 | 0.84 |
| mid, si_sd_replay, g=2 top-1, lr 5e-4 | 0.37 | 0.64 | 0.80 | 0.80 | 0.27 | 0.46 | 0.79 |
| mid, si_sd_replay, g=2 top-1, lr 1e-3 | 0.52 | 0.74 | 0.84 | 0.89 | 0.40 | 0.56 | 0.84 |
| mid, si_sd_replay, g=2 top-2, lr 1e-3 | 0.86 | 0.92 | 0.96 | 0.97 | 0.83 | 0.85 | 0.97 |
| mid, si_sd_replay, g=4 top-1, lr 5e-4 | 0.42 | 0.69 | 0.85 | 0.88 | 0.29 | 0.45 | 0.89 |
| mid, si_sd_replay, g=4 top-1, lr 1e-3 | 0.60 | 0.80 | 0.88 | 0.93 | 0.46 | 0.59 | 0.90 |
| tiny, vanilla, g=1 top-1, lr 5e-4 | 0.73 | 0.75 | 0.76 | 0.69 | 0.76 | 0.78 | 0.83 |
| tiny, vanilla, g=2 top-1, lr 5e-4 | 0.80 | 0.78 | 0.77 | 0.73 | 0.77 | 0.81 | 0.84 |
| tiny, vanilla, g=4 top-1, lr 5e-4 | 0.83 | 0.83 | 0.80 | 0.75 | 0.75 | 0.82 | 0.89 |
| tiny, si_sd_replay, g=1 top-1, lr 5e-4 | 0.46 | 0.52 | 0.58 | 0.55 | 0.54 | 0.57 | 0.70 |
| tiny, si_sd_replay, g=1 top-1, lr 1e-3 | 0.47 | 0.53 | 0.59 | 0.62 | 0.55 | 0.60 | 0.72 |
| tiny, si_sd_replay, g=2 top-1, lr 5e-4 | 0.43 | 0.55 | 0.60 | 0.57 | 0.55 | 0.57 | 0.72 |
| tiny, si_sd_replay, g=2 top-1, lr 1e-3 | 0.51 | 0.61 | 0.65 | 0.70 | 0.57 | 0.62 | 0.76 |
| tiny, si_sd_replay, g=4 top-1, lr 5e-4 | 0.47 | 0.64 | 0.63 | 0.62 | 0.53 | 0.57 | 0.74 |
| tiny, si_sd_replay, g=4 top-1, lr 1e-3 | 0.45 | 0.69 | 0.70 | 0.74 | 0.54 | 0.61 | 0.79 |

## D. Entropy by depth (layer thirds)

| Arm | early | middle | late |
|---|---|---|---|
| mid, vanilla, g=1 top-1, lr 5e-4 | 0.72 | 0.72 | 0.63 |
| mid, vanilla, g=2 top-1, lr 5e-4 | 0.79 | 0.80 | 0.71 |
| mid, vanilla, g=4 top-1, lr 5e-4 | 0.85 | 0.87 | 0.78 |
| mid, si_sd_replay, g=1 top-1, lr 5e-4 | 0.65 | 0.55 | 0.42 |
| mid, si_sd_replay, g=1 top-1, lr 1e-3 | 0.72 | 0.66 | 0.54 |
| mid, si_sd_replay, g=2 top-1, lr 5e-4 | 0.67 | 0.62 | 0.47 |
| mid, si_sd_replay, g=2 top-1, lr 1e-3 | 0.74 | 0.73 | 0.58 |
| mid, si_sd_replay, g=2 top-2, lr 1e-3 | 0.93 | 0.93 | 0.86 |
| mid, si_sd_replay, g=4 top-1, lr 5e-4 | 0.71 | 0.66 | 0.54 |
| mid, si_sd_replay, g=4 top-1, lr 1e-3 | 0.79 | 0.77 | 0.64 |
| tiny, vanilla, g=1 top-1, lr 5e-4 | 0.78 | 0.74 | 0.75 |
| tiny, vanilla, g=2 top-1, lr 5e-4 | 0.81 | 0.79 | 0.76 |
| tiny, vanilla, g=4 top-1, lr 5e-4 | 0.85 | 0.82 | 0.76 |
| tiny, si_sd_replay, g=1 top-1, lr 5e-4 | 0.65 | 0.54 | 0.48 |
| tiny, si_sd_replay, g=1 top-1, lr 1e-3 | 0.67 | 0.54 | 0.53 |
| tiny, si_sd_replay, g=2 top-1, lr 5e-4 | 0.67 | 0.54 | 0.49 |
| tiny, si_sd_replay, g=2 top-1, lr 1e-3 | 0.71 | 0.62 | 0.56 |
| tiny, si_sd_replay, g=4 top-1, lr 5e-4 | 0.73 | 0.59 | 0.46 |
| tiny, si_sd_replay, g=4 top-1, lr 1e-3 | 0.73 | 0.66 | 0.54 |

## E. Entropy by task (does balance drift?)

| Arm | task 0 | task 1 | task 2 | task 3 | task 4 |
|---|---|---|---|---|---|
| mid, vanilla, g=1 top-1, lr 5e-4 | 0.74 | 0.67 | 0.67 | 0.68 | 0.69 |
| mid, vanilla, g=2 top-1, lr 5e-4 | 0.78 | 0.74 | 0.75 | 0.78 | 0.78 |
| mid, vanilla, g=4 top-1, lr 5e-4 | 0.82 | 0.81 | 0.83 | 0.85 | 0.86 |
| mid, si_sd_replay, g=1 top-1, lr 5e-4 | 0.59 | 0.47 | 0.51 | 0.56 | 0.58 |
| mid, si_sd_replay, g=1 top-1, lr 1e-3 | 0.64 | 0.58 | 0.63 | 0.66 | 0.68 |
| mid, si_sd_replay, g=2 top-1, lr 5e-4 | 0.63 | 0.52 | 0.57 | 0.60 | 0.63 |
| mid, si_sd_replay, g=2 top-1, lr 1e-3 | 0.69 | 0.63 | 0.68 | 0.70 | 0.72 |
| mid, si_sd_replay, g=2 top-2, lr 1e-3 | 0.90 | 0.89 | 0.91 | 0.92 | 0.93 |
| mid, si_sd_replay, g=4 top-1, lr 5e-4 | 0.67 | 0.58 | 0.62 | 0.65 | 0.67 |
| mid, si_sd_replay, g=4 top-1, lr 1e-3 | 0.74 | 0.70 | 0.73 | 0.75 | 0.76 |
| tiny, vanilla, g=1 top-1, lr 5e-4 | 0.87 | 0.80 | 0.74 | 0.72 | 0.66 |
| tiny, vanilla, g=2 top-1, lr 5e-4 | 0.89 | 0.83 | 0.76 | 0.75 | 0.71 |
| tiny, vanilla, g=4 top-1, lr 5e-4 | 0.91 | 0.84 | 0.78 | 0.77 | 0.76 |
| tiny, si_sd_replay, g=1 top-1, lr 5e-4 | 0.75 | 0.56 | 0.51 | 0.49 | 0.48 |
| tiny, si_sd_replay, g=1 top-1, lr 1e-3 | 0.76 | 0.58 | 0.51 | 0.53 | 0.53 |
| tiny, si_sd_replay, g=2 top-1, lr 5e-4 | 0.77 | 0.56 | 0.50 | 0.49 | 0.53 |
| tiny, si_sd_replay, g=2 top-1, lr 1e-3 | 0.76 | 0.62 | 0.59 | 0.59 | 0.60 |
| tiny, si_sd_replay, g=4 top-1, lr 5e-4 | 0.80 | 0.52 | 0.55 | 0.55 | 0.58 |
| tiny, si_sd_replay, g=4 top-1, lr 1e-3 | 0.80 | 0.61 | 0.59 | 0.60 | 0.62 |
