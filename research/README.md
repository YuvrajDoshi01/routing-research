# Fixed-budget accuracy defense

This is an independently rebuilt supplement to Routing Study v4. The previous cloud instance and v4 source were unavailable when this work began. The supplement leaves the historical manuscript and its published-in-chat numbers alone, and clearly labels comparisons on a different split.

## Reproduce

Use Python 3.12.

```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python evaluate.py
python -m unittest -v
```

The RouteLLM code downloads the pinned public source archive if missing and checks its SHA-256 before reading CSVs. It issues no model calls. It fits two TF-IDF/ridge rankers strictly on development records, ranks a fixed held-out batch before reading its outcomes, compares exact quotas, and replays random audits of disagreements. The protocol is in [PROTOCOL.md](PROTOCOL.md). No model weights are included or needed. Neither newly fitted ranker is a frozen RouteLLM router.

- `results/replay.csv` includes each task, policy and exact quota. Positive and negative flips divide by all rows in each reported group.
- `results/audit.csv` contains intervals for gross-ridge minus signed-ridge accuracy and the gate decision. A census of changed assignments gives exact finite-archive values.
- `results/heldout_scores.csv` records frozen score values and the exact test order using SHA-256 prompt identifiers.
- See the RouterBench subdirectory for the separate study of planned and replayed spend. That archive has different prices and outcomes.

Run `python tables.py`, then use `pdflatex defense.tex` twice to rebuild the addendum. The PDF and related-work memo are included.

## What the result supports

In the original-mix held-out batch, the gross-target router gains 24 correct answers over the signed router at exactly 3,810 Mixtral calls. It gains six correct answers over signed task-mean quotas with the signed ranker inside each task. The gross-target router has a smaller negative-flip rate at all three original-mix budgets. Its net accuracy is lower at 25% and 75%. The balanced batch is a sensitivity check drawn from the same held-out set.

The audit uses sampling without replacement from disagreements, with fixed decisions and fixed paired outcomes. It does not generalize to future requests. The stronger claim needs fresh prompts, repeated runs, pinned endpoint versions and price rules, a locked evaluation plan, and a total spend ledger including audit requests and router overhead. Budget and quality claims must preserve these distinctions.
