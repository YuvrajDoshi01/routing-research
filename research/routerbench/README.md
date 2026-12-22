# RouterBench with the same planned cost and call count

This comparison fixes predicted expenditure and integer alternate-call counts before evaluation. It uses the zero-shot RouterBench public archive, with GPT-4-1106-preview as reference and GPT-3.5-Turbo-1106 or Mixtral-8x7B as alternate. Use the [pinned public file](https://huggingface.co/datasets/withmartian/routerbench/resolve/main/routerbench_0shot.pkl). The script verifies its SHA-256 digest and restricts pickle constructors.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python replay_budget.py --data ../data/routerbench_0shot.pkl
python -m unittest -v test_budget
```

## Protocol

1. Use MMLU, HellaSwag, ARC-Challenge and WinoGrande. Drop repeated IDs and repeated exact prompt strings. Retain only single-prompt rows with a recorded nonempty response, binary correctness and positive finite price for all three endpoints. The same complete-case query cohort and folds are used for both endpoint pairs.
2. On five stratified two-fold partitions, fit per-task word TF-IDF ridge models to the signed GPT-4 minus alternate correctness gap and its positive part. Task means use the same targets without text features. The random comparator uses a shared seeded random order.
3. Separately estimate each endpoint charge per task and prompt-length quartile using training rows. The only held-out inputs to this price model are the task and prompt character length. Round the predicted reference-minus-alternate cost to the nearest $0.0001. This defines a finite set of predicted-saving pools.
4. At 25%, 50%, and 75% call targets, assign every policy the same integer count in each common pool. The quota uses the largest-remainder method with pooled target floor(b × n) within each test fold. Choose lowest predicted-loss items within the pool. All policies therefore have identical total modeled spend and alternate-call counts. Within each pool, they may rank or allocate differently across tasks. Directly match planned savings ticks before accessing the selected outcome or price.
5. Replay observed correctness and historical price estimates. Quantization can create a difference between the rounded and unrounded price totals. Actual modeled spend under archived endpoint costs can differ even for identical rounded plans.

Expected cost is held fixed according to the pre-call rounded price estimate. This does not establish an ex-post bill guarantee or identical realized test prices. Calls and prices excluded from the archive, including routing overhead and retries, remain outside the accounting. The price model can misestimate completion lengths. The result applies only to the covered cohort, candidate rules, price estimator and pooled budget constraint. Reused prompts make seed means descriptive. This is a distinct auxiliary experiment on an already studied public corpus, not a new data collection.

## Outputs

- `raw.csv` records held-out budgets, spend plans, historical price estimates and counts by fold, policy and endpoint pair.
- `tasks.csv` gives task-conditional offload, correctness and flip counts.
- `splits.csv` pools disjoint fold outcomes within each seed.
- `summary.csv` averages seeds equally.
- `paired.csv` records gross-ridge minus signed-ridge accuracy/spend contrasts and signed-ridge minus gross-ridge negative flips at identical predicted spend.
- `price_error.csv` measures the held-out error of the unrounded per-query savings estimator.

## Results

The common cohort contains 26,656 prompts, including 13,890 MMLU, 10,029 HellaSwag, 1,470 ARC-Challenge and 1,267 WinoGrande. At half of calls, the two compared ridge policies offload exactly 13,328 prompts. The gross-loss fit reduces observed negative flips on all 30 seed, model-pair and quota combinations and improves signed accuracy on 27. These counts describe the same archive across partitions.

| Alternate | Average common planned USD | Signed fit archived USD | Gross fit archived USD | Gross minus signed accuracy (pp) | Reduction in negative flips (pp) |
|---|---:|---:|---:|---:|---:|
| GPT-3.5 Turbo | 23.8740 | 24.3448 | 24.4409 | 0.1883 | 0.3376 |
| Mixtral | 23.1054 | 23.4158 | 23.5200 | 0.2228 | 0.3114 |

At that budget the gross objective increases archived prices by 0.220 and 0.239 percentage points of the full reference spend. At 25% calls with Mixtral the mean historical spend falls by $0.00462. At the other five model-pair and quota settings, it rises. Despite pooled gains at half calls, ARC-Challenge accuracy falls by 0.939 points for GPT-3.5 and 0.871 for Mixtral. MMLU gains 0.400 and 0.416 points respectively. The rows test paired rankers at identical planned cost. They show why budget checks should report realized historical price differences and subgroup quality.

The task-mean variants coincide in these tested price pools and attain lower reported historical costs and worse accuracy than the gross TF-IDF ranker. A simple price estimate can be well centered on all prompts yet err after rank-based selection. The mean absolute individual savings error is $0.000200 for GPT-3.5 and $0.000209 for Mixtral. The reported price values are in the RouterBench archive's cost units, represented as USD.
