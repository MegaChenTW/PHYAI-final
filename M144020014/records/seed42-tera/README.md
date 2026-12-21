# Cross-team supplementary experiment

On seed 42, V5-150 (step 168,510) succeeded in 39/50 scenes (78%). tera0406’s widepos succeeded in 47/50 (94%) and widepos-aug in 49/50 (98%). For each comparison, all 50 episode IDs matched exactly on both cups’ initial coordinates, lighting intensity and colour temperature, and instruction. The logs also agreed on evaluator hash, robot base, fixed objects, seed, environment count and 20 s limit.

| Opponent | Both succeeded | V5-150 only | Opponent only | Both failed | V5-150 minus opponent | Exact McNemar p | Bonferroni p (2 tests) |
|---|---:|---:|---:|---:|---:|---:|---:|
| widepos | 38 | 1 | 9 | 2 | −16 pp | 0.0215 | 0.0430 |
| widepos-aug | 38 | 1 | 11 | 0 | −20 pp | 0.0063 | 0.0127 |

Both opponents outperformed V5-150 on these matched starts after correction. The comparisons are exploratory and use one evaluation seed. V5-150 ran on a local RTX 5070 Ti and tera0406 supplied existing Glows.ai runs. Differences in training and execution limit attribution to any individual change, including augmentation. The prespecified P6 test on seed 20261230 selected V5-150 over V5 (45/50 vs 25/50, +40 pp, p = 0.000036).

[Episode records](episodes.csv) · [Statistics](summary.json) · [Official logs](https://github.com/z631200/physical-ai26-course-project/tree/cup-stacking-v7-results/local_workspace/experiment_records/p6/seed42-tera/official)
