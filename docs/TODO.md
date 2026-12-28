# Before the next submission

See [trial provenance](TRIAL-PREPARATION.md) and [verified results](../results.md).

- [ ] Recover and merge the original v4 publication kit. Local and connected searches located the later supplement, and the original kit is currently inaccessible.
- [x] Verify the licensed BBEH source, screen recoverable historical overlap, and freeze the development, pilot, evaluation and reserve inventory.
- [x] Pin both Qwen checkpoints, the Vulkan runner, grading rules, half-offload quota, per-task loss margin, and evaluation protocol. Save a timestamped lock.
- [x] Run the disjoint pilot and register a census of evaluation assignment disagreements. The paired collection used the approved local call cap.
- [x] Collect and grade both endpoint outputs for the fixed evaluation cohort. Reconcile reservations, terminal receipts, tokens, latency and zero API charges.
- [x] Report paired accuracy, losses and rescues, per-task results, resource measurements, and scope of the accuracy bounds.
- [x] Run the local ARC-Challenge calibration probe and check the gate (12/20 versus 6/20).
- [x] Complete the held-out ARC-Challenge evaluation and verify the five-budget replay against the saved receipts.

## Pending confirmatory study

- [ ] Specify the task populations and independent development, pilot, and evaluation prompts. Fit one router on development data and freeze its score orientation and tie rule. Pin the exact grader implementation and version, task answer keys, parsing, normalization, grading settings, and terminal-failure handling before pilot or evaluation outcomes are collected. Register the sole confirmatory contrast against expected uniform within-task random routing, with identical frozen integer alternate-call quotas for both policies.
- [ ] Finalize the proposed pilot gates, per-task quotas and rounding rule before collecting pilot outcomes. On disjoint prompts, report within-task Spearman associations between the alternate-oriented score and the paired correctness margin, endpoint discordance, and the equal-task gain over the matched random comparator. Proposed gates are a positive association in at least one task with a nonzero quota below its task size and a matched gain of at least 2 percentage points.
- [ ] Use disjoint pilot records to simulate evaluation precision and approximate power at proposed sample sizes and quotas, preserving paired outcomes and reranking at fixed quotas within tasks. Use pilot-based sampling variability and check sensitivity by resampling pilot records within task. The proposed targets are a median simulated 95% interval half-width of at most 1.5 percentage points and at least 80% power for a true gain of 2 percentage points against zero. Proceed to evaluation only if the pilot, precision, and power gates pass. Lock task sample sizes, integer quotas, the frozen scorer, bootstrap settings, and smallest worthwhile gain before dispatching evaluation prompts.
- [ ] Before any live collection, calculate the maximum estimated spend with the cost ledger in integer USD microdollars and get separate confirmation of the budget cap.
- [ ] Collect and grade both endpoints on the independent evaluation prompts. Weight tasks equally and prompts equally within tasks. Build the 95% interval by resampling paired prompt records within task, reranking the frozen scores, and reapplying the same integer quotas in every replicate. Under the proposed decision rules, a lower endpoint above zero supports a positive gain and an upper endpoint below 2 percentage points rules out a worthwhile gain. Both can hold for a small positive gain. If neither holds, the result is inconclusive. Treat additional comparisons, quotas, resource results and offline replays as descriptive.
