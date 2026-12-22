# Claim changes to apply to the v4 manuscript

The v4 files are unavailable in this cloud instance. The following wording can be merged into a recovered manuscript. The complete supplement is in defense.tex.

## Abstract and contribution

We evaluate task-aware LLM routing under identical integer call budgets and separate changes in task allocation from changes in prompt ranking. On a new split of the RouteLLM archive, gross-target ranking improved accuracy by 0.315 percentage points over signed-target ranking at 3,810 alternate calls, and by 0.079 points over signed task quotas. RouterBench comparisons also controlled the decision-time price plan. Replayed historical prices still differed. A finite-population audit shows that small observed gains can require inspecting most changed assignments before the data support a switch.

## Results and terminology

- Preserve the previous frozen-checkpoint result as a historical comparison with its original split and calibration data. The new experiment uses two local ridge policies. Keep their names and numbers distinct.
- The RouterBench price-controlled experiment guarantees equal rounded predicted spend under the stated estimator. At 50% calls, archived prices were about $0.10 higher per 26,656-prompt gross-policy batch. The claim is small additional cost at that operating point alongside the measured accuracy change.
- Pair every pooled accuracy comparison with task-level results. For RouterBench at 50%, pooled accuracy rose while ARC-Challenge accuracy fell more than 0.8 points in both model-pair comparisons.
- Treat the 25%, 50%, and 75% effects separately. In RouteLLM's original workload, the positive-loss target reduced negative flips at all three budgets and lowered net accuracy at two.
- State that the switch bounds condition on a fixed finite batch, frozen assignments, and simple random audits of disagreements. Avoid treating the fraction of favorable seed replays as an independent estimate of deployment performance.
- Lead the novelty discussion with the crossed swap, paired outcome accounting and exact budget controls. Cite prior work on task composition, matched model calls, quota interventions and share-preserving permutations.
