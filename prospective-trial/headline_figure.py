"""Render the local paired replay comparison from the bundled aggregate reports."""
import argparse
from collections import defaultdict
from html import escape
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGURE = "headline-routing.svg"
TABLE = "headline-routing.md"
COHORTS = (
    ("BBEH", 160, "bbeh-replay-results.json"),
    ("ARC-Challenge", 200, "arc-sweep-results.json"),
)
# Stable keys from the replay reports, with display labels and SVG styles.
POLICIES = {
    "task_only": ("Task-only", "#374151", "2 6", 13),
    "matched_random": ("Matched random (expected)", "#126294", "10 4", 11),
    "signed": ("Signed ridge", "#994113", "", 9),
    "gross": ("Gross ridge ordering", "#6843a3", "6 4", 7),
    "routellm": ("RouteLLM SW ranking adaptation", "#006652", "10 3 2 3", 5),
    "quota_oracle": ("Quota oracle (hindsight)", "#982f59", "3 3", 3),
}


def load_points(path, size):
    report = json.loads(path.read_text(encoding="utf-8"))
    points = defaultdict(dict)
    for point in report["ranking_comparison"]["points"]:
        quota, share, policy, accuracy = (
            point["quota"], point["quota_share"], point["policy"], point["accuracy"]
        )
        if type(quota) is not int or not 0 <= quota <= size:
            raise ValueError(f"{path.name}: invalid quota {quota}")
        if type(share) not in (int, float) or not math.isclose(share, quota / size):
            raise ValueError(f"{path.name}: share does not match quota {quota}")
        if policy not in POLICIES or policy in points[quota]:
            raise ValueError(f"{path.name}: unknown or duplicate policy {policy} at quota {quota}")
        if type(accuracy) not in (int, float) or not 0 <= accuracy <= 1:
            raise ValueError(f"{path.name}: invalid accuracy for {policy} at quota {quota}")
        points[quota][policy] = accuracy
    if not points or any(values.keys() != POLICIES.keys() for values in points.values()):
        raise ValueError(f"{path.name}: every quota needs an accuracy for each policy")
    return sorted(points.items())


def markdown(cohorts):
    labels = [style[0] for style in POLICIES.values()]
    lines = [
        "# Local Qwen routing replay",
        "",
        "Accuracy on saved paired Qwen2.5-Instruct 1.5B and 0.5B responses.",
        "",
        "| Cohort | Alternate calls | " + " | ".join(labels) + " |",
        "| --- | ---: | " + " | ".join(["---:"] * len(labels)) + " |",
    ]
    for name, size, points in cohorts:
        for quota, accuracies in points:
            cells = [name, f"{quota}/{size} ({quota / size:.0%})"]
            cells += [f"{accuracies[policy]:.4%}" for policy in POLICIES]
            lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "Task-only allocates the same total calls using development-only task rates.",
        "Matched random is the exact within-task expectation. It shares signed ridge’s",
        "frozen task counts with gross ridge ordering, RouteLLM SW, and the quota oracle.",
        "The [RouteLLM SW](https://arxiv.org/abs/2406.18665) ranking adaptation fits binary",
        "local model preferences using character TF-IDF prompt features. The oracle uses",
        "evaluation outcomes and is a hindsight ceiling.",
        "These are retrospective comparisons on the stated cohorts.",
        "",
        "[Accuracy figure](headline-routing.svg) · [BBEH report](bbeh-replay-results.json) ·"
        " [ARC-Challenge report](arc-sweep-results.json)",
        "",
    ]
    return "\n".join(lines)


def svg_text(x, y, label, css="", anchor="start"):
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" class="{css}" text-anchor="{anchor}">'
        f'{escape(label)}</text>'
    )


def accuracy_ticks(points):
    accuracies = [accuracy * 100 for _, values in points for accuracy in values.values()]
    low, high = min(accuracies), max(accuracies)
    step = next(
        step for step in (0.25, 0.5, 1, 2, 5, 10, 20, 25)
        if step >= (high - low) / 4
    )
    bottom = max(0, math.floor(low / step) - 1)
    top = min(math.floor(100 / step), math.ceil(high / step) + 1)
    return [tick * step for tick in range(bottom, top + 1)]


def marker(x, y, color, radius, label):
    return (
        f'<g><title>{escape(label)}</title><circle cx="{x:.2f}" cy="{y:.2f}" '
        f'r="{radius}" fill="none" stroke="{color}" stroke-width="1.8"/></g>'
    )


def panel(x, name, size, points):
    top, bottom, width = 112, 328, 344
    ticks = accuracy_ticks(points)
    low, high = ticks[0], ticks[-1]

    def position(quota, accuracy):
        return x + width * quota / size, bottom - (bottom - top) * (100 * accuracy - low) / (high - low)

    rows = [svg_text(x, 82, f"{name} · {size} prompts", "panel")]
    rows += [svg_text(x, 103, "Accuracy", "axis-label")]
    for tick in ticks:
        _, y = position(0, tick / 100)
        rows.append(f'<path d="M{x} {y:.2f}h{width}" class="grid"/>')
        rows.append(svg_text(x - 9, y + 4, f"{tick:g}%", "ticks", "end"))
    rows.append(f'<path d="M{x} {top}V{bottom}h{width}" class="axis"/>')
    for quota in sorted({0, size, *(quota for quota, _ in points)}):
        tick_x, _ = position(quota, 0)
        rows.append(f'<path d="M{tick_x:.2f} {bottom}v5" class="axis"/>')
        rows.append(svg_text(tick_x, bottom + 22, f"{quota / size:.0%}", "ticks", "middle"))
    rows.append(svg_text(x + width / 2, bottom + 43, "Alternate-call share", "axis-label", "middle"))
    markers = []
    for policy, (label, color, dash, radius) in POLICIES.items():
        coords = [position(quota, values[policy]) for quota, values in points]
        if len(coords) > 1:
            segments = " ".join(f"{cx:.2f},{cy:.2f}" for cx, cy in coords)
            rows.append(
                f'<polyline points="{segments}" fill="none" stroke="{color}" '
                f'stroke-width="1.6" stroke-dasharray="{dash or "none"}"/>'
            )
        for (quota, values), (cx, cy) in zip(points, coords, strict=True):
            tooltip = f"{name}, {quota}/{size} alternate calls, {label}, {values[policy]:.4%}"
            markers.append(marker(cx, cy, color, radius, tooltip))
    return rows + markers


def svg(cohorts):
    rows = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="910" height="488" viewBox="0 0 910 488" '
        'role="img" aria-labelledby="title description">',
        '<title id="title">Local Qwen routing replay</title>',
        '<desc id="description">Accuracy by alternate-call share for six policies on BBEH and '
        'ARC-Challenge. The panels use separate accuracy scales. An accompanying Markdown table '
        'lists all accuracy values.</desc>',
        '<style>text{fill:#172239;font:13px sans-serif}.title{font-size:24px;font-weight:bold}'
        '.panel{font-size:16px;font-weight:bold}.axis-label{font-weight:bold}'
        '.ticks,.note{fill:#425168;font-size:12px}.grid{stroke:#dce2ea}.axis{stroke:#5d6b80;fill:none}</style>',
        '<rect width="910" height="488" fill="#fff"/>',
        svg_text(36, 41, "Local Qwen routing replay", "title"),
        svg_text(874, 40, "Saved paired responses", "note", "end"),
    ]
    for x, (name, size, points) in zip((66, 522), cohorts, strict=True):
        rows.extend(panel(x, name, size, points))
    for index, (label, color, dash, radius) in enumerate(POLICIES.values()):
        x, y = 56 + index % 3 * 292, 405 + index // 3 * 34
        rows.append(f'<path d="M{x - 17} {y}h34" stroke="{color}" stroke-dasharray="{dash or "none"}"/>')
        rows.append(marker(x, y, color, radius, label))
        rows.append(svg_text(x + 25, y + 4, label))
    rows.append(svg_text(36, 473, "Accuracy scales differ by cohort. Concentric markers show coincident values.", "note"))
    return "\n".join([*rows, "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE, help="directory for the SVG and table")
    args = parser.parse_args()
    cohorts = [(name, size, load_points(HERE / report, size)) for name, size, report in COHORTS]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / FIGURE).write_bytes(svg(cohorts).encode("utf-8"))
    (args.output_dir / TABLE).write_bytes(markdown(cohorts).encode("utf-8"))


if __name__ == "__main__":
    main()
