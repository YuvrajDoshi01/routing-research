# Task-Aware LLM Routing

This release packages the fixed-budget research supplement and prospective paired trial kit. It includes source code, tests, reported outputs, LaTeX and references. It makes no paid model calls.

## Contents

| Path | What's inside |
|---|---|
| `research/` | RouteLLM fixed-call replay, RouterBench planned-spend comparison, raw derived CSVs and tests |
| `research/defense.tex` | Complete LaTeX source for the budget and accuracy supplement |
| `research/references.bib` | BibTeX records for reuse. The delivered manuscript also embeds the references for a PDFLaTeX-only build. |
| `research/CLAIMS.md`, `research/related-work.md` | Revised claims and prior-work audit |
| `prospective-trial/` | Trial freeze and analysis tools, cost ledger, accuracy bounds, synthetic demo, schema and runbook |
| `docs/TODO.md` | Prioritized checklist for the fresh-prompt trial and submission |
| `verify.py` | From-scratch verification of the packaged results and build |

## Start here

Use Python 3.12. Install TeX Live with LaTeX and Latin Modern fonts to rebuild the supplement PDF.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py --pdf
```

The verifier stages a temporary copy, checks all release hashes, runs the research and prospective trial unit tests, regenerates the tables from included CSVs, and runs the synthetic trial. The optional PDF build also runs inside the temporary copy. To rebuild a PDF in the working copy, use the instructions in [the research README](research/README.md).

## Refit from source

The [research README](research/README.md) documents the pinned RouteLLM input. The [RouterBench README](research/routerbench/README.md) gives the large public input URL, expected integrity checks and the replay command. The public source archives are fetched separately. The ZIP contains their derived results and all code needed to regenerate them. No checkpoint or API credentials are required for these offline replays.

## Scope of the release

The original v4 paper source and code were stored on an unavailable cloud instance and are absent here. The complete LaTeX source in this release is for the follow-up budget and accuracy supplement. The prospective code has been exercised on synthetic data. A live trial still requires a licensed fresh prompt source, pinned services and an authorized budget.
