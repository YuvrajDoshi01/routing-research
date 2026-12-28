"""Verify the release without modifying the supplied artifacts."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def verify_hashes():
    for row in (ROOT / "SHA256SUMS.txt").read_text().splitlines():
        expected, relative = row.split("  ", 1)
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Release checksum mismatch: {relative}")


def verify(build_pdf=False):
    verify_hashes()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with TemporaryDirectory() as directory:
        work = Path(directory)
        research_source = ROOT / "research"
        research = shutil.copytree(
            research_source, work / "research",
            ignore=lambda directory, _: {"data"} if Path(directory) == research_source else set(),
        )
        trial = shutil.copytree(ROOT / "prospective-trial", work / "trial")

        def run(cwd, *argv):
            subprocess.run(argv, cwd=cwd, env=env, check=True)

        for folder in (research, research / "routerbench", trial):
            run(folder, sys.executable, "-B", "-m", "unittest", "-v")
        tables = [Path("results") / name for name in ("route_table.tex", "routerbench_table.tex")]
        for table in tables:
            (research / table).unlink(missing_ok=True)
        run(research, sys.executable, "-B", "tables.py")
        for table in tables:
            generated = research / table
            if not generated.is_file():
                raise ValueError(f"Table was not generated: {table.name}")
            if generated.read_bytes() != (ROOT / "research" / table).read_bytes():
                raise ValueError(f"Table did not reproduce: {table.name}")
        headline = work / "headline"
        run(trial, sys.executable, "-B", "headline_figure.py", "--output-dir", str(headline))
        for name in ("headline-routing.md", "headline-routing.svg"):
            generated = headline / name
            if not generated.is_file():
                raise ValueError(f"Headline artifact was not generated: {name}")
            if generated.read_bytes() != (ROOT / "prospective-trial" / name).read_bytes():
                raise ValueError(f"Headline artifact did not reproduce: {name}")
        run(trial, sys.executable, "-B", "demo.py", str(work / "demo"))
        if build_pdf:
            pdf = research / "defense.pdf"
            pdf.unlink(missing_ok=True)
            for _ in range(2):
                run(research, "pdflatex", "-interaction=batchmode", "-halt-on-error", "defense.tex")
            if not pdf.is_file() or pdf.stat().st_size == 0:
                raise ValueError("PDF was not generated: defense.pdf")
    print("Release verification passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", action="store_true", help="also build the LaTeX source")
    verify(parser.parse_args().pdf)
