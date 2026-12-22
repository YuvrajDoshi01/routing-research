"""Render the manuscript tables from the saved replay outputs."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def write_table(stem, rows):
    (OUT / (stem + ".tex")).write_text(
        "".join(" & ".join(row) + r" \\" + "\n" for row in rows)
    )


def main():
    paired = pd.read_csv(ROOT / "routerbench/paired.csv")
    s = paired.groupby(["alternate", "budget_pct"]).mean(numeric_only=True)
    write_table("routerbench_table", [
        ["GPT-3.5 Turbo" if "turbo" in model else "Mixtral", str(b),
         f"{r.flip_reduction_pp:+.3f}", f"{r.accuracy_gain_pp:+.3f}",
         f"{r.added_actual_usd:+.4f}", f"{r.added_share_reference_bill_pp:+.3f}"]
        for (model, b), r in s.iterrows()
    ])
    labels = {"net": "Signed ridge", "gross": "Gross ridge", "flat_signed": "Signed task means"}
    out = pd.read_csv(OUT / "replay.csv").query("budget_fraction == 0.5 and task == 'pooled'")
    rows = []
    for name, title in [("original_mix","Original"), ("balanced","Balanced")]:
        table = out[out.workload == name].set_index("policy")
        for method, label in labels.items():
            d = table.loc[method]
            rows.append([title, label, f"{int(d.alternate):,}", f"{d.accuracy_pct:.3f}",
                         f"{d.negative_flip_pct:.3f}", f"{d.favorable_flip_pct:.3f}"])
    write_table("route_table", rows)


if __name__ == "__main__":
    main()
