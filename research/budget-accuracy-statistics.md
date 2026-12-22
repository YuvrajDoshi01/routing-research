# Budget and accuracy defense

## Evidence and study contract

- Freeze the endpoint pair, workload groups, calibration set, decision scores, comparison policies, budgets, and acceptable task loss before reading evaluation outcomes.
- Use original frozen RouteLLM scores if available. Require prompt identity checks when joining archived outcomes and embeddings. Labeled local calibration is an explicit resource and needs a simple signed task-mean baseline with the same access.
- If the historical RouteLLM checkpoint or scored archive is recovered, do not use a different checkpoint under its name. A replacement fit on pinned public outcomes should be named and compared as a separate baseline.
- Mark overlap with already examined archives and benchmark variants. A new random split of an already studied archive is a held-out split for this procedure. It provides weaker evidence than an untouched benchmark or prospective confirmation.

## Exact calls

Let each prespecified mixed-task batch contain n items. Both policies route exactly floor(b n) to the alternate. Use a common seed and deterministic tie keys. Define the budget per batch and verify the edge cases b=0 and b=1. Never combine test fold quotas by rounding both halves separately without checking the pooled count.

Use a 2 × 2 quota/rank comparison. Policies A and B have task counts q_A and q_B and within-task rank orders r_A and r_B. Score all four policies f(q_A,r_A), f(q_A,r_B), f(q_B,r_A), f(q_B,r_B) on the same paired records. Each cell uses the same total quota. Average the allocation effect over both rankings, and the rank effect over both quota vectors. Expose all four cells and both changes. Report an interaction or acknowledge that the decomposition depends on task definitions and score orders.

At each budget report cohort sizes, offloads, both directions of correctness changes, net accuracy and worst-task loss. A pooled gain cannot establish simultaneous task noninferiority. Compare constant per-task risk, global score ranking and quota/rank swaps before claiming a better router.

## Conditional uncertainty under exact batch quotas

On an archived batch with both recorded outcomes per prompt, the policy contrast is an exact descriptive quantity. If making inferences about repeat generations on those fixed prompts, condition on prompt features and on the frozen calibration decisions and scores. For a task with n_g prompts, write w_i = A_i − B_i for the difference of alternate assignments, and score D_i = w_i(Y_alt,i − Y_ref,i). Each prompt pair is an independent block under the stated hypothetical assumption, and the two outcomes within a prompt may depend arbitrarily.

The paired net accuracy contrast estimate is the mean of D_i. Its one-sided Hoeffding radius is sqrt(2 sum_i w_i² log(1/alpha)) / n_g because each prompt's contribution has range 2|w_i|. With k independent paired draw blocks per prompt, divide the radius by sqrt(k). This is often wide. For pooled and subgroup intervals across budgets, allocate the error budget in advance across endpoints of all reported contrasts. If the prompt blocks are not independent, these intervals do not apply. Repeated random seeds cannot increase the number of independent prompts.

For inferences about new prompts or batches, resample genuine independent workload clusters or justify prompt sampling. Rerun each exact quota selection after resampling the prompt cohort. Keep calibration fixed if conditioning on the fitted router. If repeated cohorts overlap, preserve paired outcomes and duplicate identities rather than treating split seeds as independent.

## Spending

Equal call counts are an exact fairness constraint on count budgets. If token costs or fees differ across prompts, equal counts can yield different bills. With archived statement-level charges, sum the selected recorded prices and report the realized retrospective difference. Historical one-response pairs measure observed flips. They do not identify each prompt's underlying clipped expected accuracy loss.

For a spend-constrained comparison, a legitimate policy can use input tokens, a rate card and predeclared output caps or separately calibrated cost predictions. A hard pre-call price constraint requires an upper bound that includes maximum output, reasoning charges, fees and retry policy. Validate actual costs after selection. Exact matching via randomization against archived aggregate costs is a descriptive expected-spend sensitivity calculation. Never rank or optimize decisions using test outcomes or realized completion prices.
