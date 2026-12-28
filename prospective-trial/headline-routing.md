# Local Qwen routing replay

Accuracy on saved paired Qwen2.5-Instruct 1.5B and 0.5B responses.

| Cohort | Alternate calls | Task-only | Matched random (expected) | Signed ridge | Gross ridge ordering | RouteLLM SW ranking adaptation | Quota oracle (hindsight) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BBEH | 80/160 (50%) | 9.3750% | 9.2969% | 8.7500% | 8.7500% | 9.3750% | 9.3750% |
| ARC-Challenge | 20/200 (10%) | 65.9500% | 65.9500% | 64.5000% | 65.0000% | 64.5000% | 74.5000% |
| ARC-Challenge | 50/200 (25%) | 59.8750% | 59.8750% | 59.5000% | 56.5000% | 58.0000% | 74.5000% |
| ARC-Challenge | 100/200 (50%) | 49.7500% | 49.7500% | 50.5000% | 50.5000% | 48.0000% | 74.5000% |
| ARC-Challenge | 150/200 (75%) | 39.6250% | 39.6250% | 39.0000% | 39.5000% | 37.5000% | 54.5000% |
| ARC-Challenge | 180/200 (90%) | 33.5500% | 33.5500% | 32.0000% | 33.5000% | 32.0000% | 39.5000% |

Task-only allocates the same total calls using development-only task rates.
Matched random is the exact within-task expectation. It shares signed ridge’s
frozen task counts with gross ridge ordering, RouteLLM SW, and the quota oracle.
The [RouteLLM SW](https://arxiv.org/abs/2406.18665) ranking adaptation fits binary
local model preferences using character TF-IDF prompt features. The oracle uses
evaluation outcomes and is a hindsight ceiling.
These are retrospective comparisons on the stated cohorts.

[Accuracy figure](headline-routing.svg) · [BBEH report](bbeh-replay-results.json) · [ARC-Challenge report](arc-sweep-results.json)
