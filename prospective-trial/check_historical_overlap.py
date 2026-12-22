"""Screen pinned BBEH inputs against recoverable historical prompts offline."""

import argparse
import ast
from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

from check_bbeh_source import ARITHMETIC_SHA256, BOOLEAN_SHA256, REVISION
from trial import canonicalize, digest

RESEARCH = Path(__file__).resolve().parents[1] / "research"
sys.path.insert(0, str(RESEARCH))
from evaluate import DIGEST as ROUTELLM_SHA256, REV as ROUTELLM_REVISION
from routerbench.replay_budget import DIGEST as ROUTERBENCH_SHA256, RouterBenchUnpickler

GRAM_SIZE = 5
THRESHOLD_PERCENT = 85
TASKS = {
    "boolean_expressions": (
        BOOLEAN_SHA256, r"\([A-E]\)",
        "From the following five expressions, only one evaluates to true. Which one is it?",
    ),
    "multistep_arithmetic": (
        ARITHMETIC_SHA256, r"[+-]?[0-9]+", "Consider the following new operations:",
    ),
}


def pinned_bytes(path, expected):
    payload = path.read_bytes()
    if digest(payload) != expected:
        raise ValueError(f"{path.name} does not match its pinned SHA-256")
    return payload


class PromptCorpus:
    def __init__(self):
        self.prompts = defaultdict(list)
        self.source_rows = 0
        self.rows_with_prompts = 0
        self.prompt_count = 0
        self.rejected_prompt_fields = 0

    def add_row(self, source_id, fields):
        self.source_rows += 1
        row_has_prompt = False
        for field, value in fields:
            text = canonicalize(value) if isinstance(value, str) else ""
            if text:
                self.prompts[text].append(f"{source_id}:{field}")
                self.prompt_count += 1
                row_has_prompt = True
            else:
                self.rejected_prompt_fields += 1
        self.rows_with_prompts += row_has_prompt

    def coverage(self):
        return {
            "source_rows": self.source_rows,
            "rows_with_prompts": self.rows_with_prompts,
            "rows_without_prompts": self.source_rows - self.rows_with_prompts,
            "prompt_fields_included": self.prompt_count,
            "prompt_fields_rejected": self.rejected_prompt_fields,
            "distinct_normalized_prompts": len(self.prompts),
        }


def bbeh_corpora(paths):
    corpora = {}
    for (task, (sha256, target_pattern, _)), path in zip(TASKS.items(), paths, strict=True):
        corpus = corpora[task] = PromptCorpus()
        for number, row in enumerate(json.loads(pinned_bytes(path, sha256))["examples"], 1):
            target = row.get("target") if isinstance(row, dict) else None
            eligible = isinstance(target, str) and re.fullmatch(target_pattern, target)
            corpus.add_row(f"{task}:{number}", [("input", row.get("input") if eligible else None)])
    return corpora


def routellm_corpora(payload):
    corpora = {}
    with ZipFile(io.BytesIO(payload)) as archive:
        for name in sorted(archive.namelist()):
            _, _, member = name.partition("/routellm/evals/")
            if not member.startswith(("gsm8k/", "mmlu/")):
                continue
            if member.endswith(".csv"):
                corpus = corpora[member] = PromptCorpus()
                with io.TextIOWrapper(archive.open(name), encoding="utf-8", newline="") as stream:
                    reader = csv.DictReader(stream)
                    if not reader.fieldnames or reader.fieldnames.count("prompt") != 1:
                        raise ValueError(f"{member} must have one prompt column")
                    for number, row in enumerate(reader, 1):
                        corpus.add_row(f"routellm:{member}:{number}", [("prompt", row["prompt"])])
            elif member.endswith("/contaminated_prompts.jsonl"):
                corpora[member] = read_prompt_jsonl(archive, name, member, ("train_prompt", "eval_prompt"))
            elif member in ("gsm8k/train.jsonl", "gsm8k/test.jsonl"):
                corpora[member] = read_prompt_jsonl(archive, name, member, ("question",))
    return corpora


def read_prompt_jsonl(archive, name, member, fields):
    corpus = PromptCorpus()
    with io.TextIOWrapper(archive.open(name), encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                row = None
            entries = [(field, row.get(field) if isinstance(row, dict) else None) for field in fields]
            corpus.add_row(f"routellm:{member}:{number}", entries)
    return corpus


def routerbench_corpora(payload):
    frame = RouterBenchUnpickler(io.BytesIO(payload)).load()
    corpora = defaultdict(PromptCorpus)
    columns = frame[["eval_name", "sample_id", "prompt"]]
    for number, (task, sample_id, value) in enumerate(columns.itertuples(index=False, name=None), 1):
        try:
            prompts = ast.literal_eval(value) if isinstance(value, str) else None
        except (ValueError, SyntaxError):
            prompts = None
        entries = list(enumerate(prompts, 1)) if isinstance(prompts, list) and prompts else [(1, None)]
        corpora[task].add_row(f"routerbench:{task}:{number}:{sample_id}", entries)
    return corpora


def combine_prompts(corpora):
    combined = defaultdict(list)
    for corpus in corpora.values():
        for prompt, identifiers in corpus.prompts.items():
            combined[prompt].extend(identifiers)
    return combined


def coverage(corpora):
    by_group = {group: corpus.coverage() for group, corpus in corpora.items()}
    total = {field: sum(stats[field] for stats in by_group.values())
             for field in next(iter(by_group.values()))}
    total["distinct_normalized_prompts"] = len(combine_prompts(corpora))
    return {**total, "groups": by_group}


def character_grams(text):
    return {text[index:index + GRAM_SIZE] for index in range(len(text) - GRAM_SIZE + 1)}


def lexical_matches(bbeh, historical, *, strip_prefix):
    candidates = []
    for task, corpus in bbeh.items():
        prefix = canonicalize(TASKS[task][2]) + " "
        for text, ids in corpus.prompts.items():
            grams = character_grams(text.removeprefix(prefix) if strip_prefix else text)
            if grams:
                candidates.append((grams, ids))
    frequency = Counter(gram for grams, _ in candidates for gram in grams)
    index = defaultdict(list)
    for candidate, (grams, _) in enumerate(candidates):
        # A qualifying intersection contains at least 85% of the BBEH set,
        # so it must include at least one gram from this prefix.
        prefix_length = len(grams) * (100 - THRESHOLD_PERCENT) // 100 + 1
        prefix = sorted(grams, key=lambda gram: (frequency[gram], gram))[:prefix_length]
        for gram in prefix:
            index[gram].append(candidate)

    matches = []
    for text, historical_ids in historical.items():
        grams = character_grams(text)
        size = len(grams)
        possible = {candidate for gram in grams for candidate in index.get(gram, ())}
        for candidate in possible:
            bbeh_grams, bbeh_ids = candidates[candidate]
            bbeh_size = len(bbeh_grams)
            if min(size, bbeh_size) * 100 < max(size, bbeh_size) * THRESHOLD_PERCENT:
                continue
            intersection = len(grams & bbeh_grams)
            union = size + bbeh_size - intersection
            if intersection * 100 >= union * THRESHOLD_PERCENT:
                matches.extend(
                    {"bbeh_id": bbeh_id, "historical_id": historical_id, "jaccard": intersection / union}
                    for bbeh_id in bbeh_ids for historical_id in historical_ids
                )
    return sorted(matches, key=lambda match: (match["bbeh_id"], match["historical_id"]))


def check_sources(boolean, arithmetic, routellm, routerbench):
    archive = pinned_bytes(routellm, ROUTELLM_SHA256)
    pickle_payload = pinned_bytes(routerbench, ROUTERBENCH_SHA256)
    bbeh = bbeh_corpora((boolean, arithmetic))
    route = routellm_corpora(archive)
    router = routerbench_corpora(pickle_payload)
    historical = combine_prompts({**route, **router})
    exact = sorted(
        ({"bbeh_id": bbeh_id, "historical_id": historical_id}
         for text, bbeh_ids in combine_prompts(bbeh).items()
         for bbeh_id in bbeh_ids for historical_id in historical.get(text, [])),
        key=lambda match: (match["bbeh_id"], match["historical_id"]),
    )
    full = lexical_matches(bbeh, historical, strip_prefix=False)
    stripped = lexical_matches(bbeh, historical, strip_prefix=True)
    report = {
        "source_pins": {
            "bbeh_revision": REVISION,
            "bbeh_sha256_by_task": {task: fields[0] for task, fields in TASKS.items()},
            "routellm_revision": ROUTELLM_REVISION,
            "routellm_sha256": ROUTELLM_SHA256,
            "routerbench_sha256": ROUTERBENCH_SHA256,
        },
        "coverage": {"bbeh": coverage(bbeh), "routellm": coverage(route), "routerbench": coverage(router)},
        "historical_distinct_normalized_prompts": len(historical),
        "character_ngram_size": GRAM_SIZE,
        "jaccard_threshold": THRESHOLD_PERCENT / 100,
        "scope": (
            "Eligible BBEH rows against RouteLLM GSM8K/MMLU evaluation CSV prompts, both contaminated "
            "prompt fields, GSM8K train/test questions, and all parseable RouterBench prompt list items. "
            "Row and item ordinals are one-based. Exact pairs compare full canonical prompts. "
            "Lexical views compare full prompts and omit the common BBEH leading line in a second pass. "
            "The lexical screen leaves semantic and template-family overlap unresolved."
        ),
        "matches": {
            "exact_normalized": {"pair_count": len(exact), "pairs": exact},
            "lexical_full": {"pair_count": len(full), "pairs": full},
            "lexical_bbeh_prefix_removed": {"pair_count": len(stripped), "pairs": stripped},
        },
    }
    return report, sorted(digest(text.encode("utf-8")) for text in historical)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boolean", type=Path, required=True)
    parser.add_argument("--arithmetic", type=Path, required=True)
    parser.add_argument("--routellm", type=Path, default=RESEARCH / "data/source.zip")
    parser.add_argument("--routerbench", type=Path, default=RESEARCH / "data/routerbench_0shot.pkl")
    parser.add_argument("--history-out", type=Path, help="Create a hash inventory for trial.py freeze --history")
    args = parser.parse_args()
    try:
        report, hashes = check_sources(args.boolean, args.arithmetic, args.routellm, args.routerbench)
        if args.history_out is not None:
            with args.history_out.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write("\n".join(hashes) + "\n")
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
