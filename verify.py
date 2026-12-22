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
        research = shutil.copytree(ROOT / "research", work / "research")
        trial = shutil.copytree(ROOT / "prospective-trial", work / "trial")

        def run(cwd, *argv):
            subprocess.run(argv, cwd=cwd, env=env, check=True)

        for folder in (research, research / "routerbench", trial):
            run(folder, sys.executable, "-B", "-m", "unittest", "-v")
        run(research, sys.executable, "-B", "tables.py")
        for table in (research / "results").glob("*.tex"):
            if table.read_bytes() != (ROOT / "research/results" / table.name).read_bytes():
                raise ValueError(f"Table did not reproduce: {table.name}")
        run(trial, sys.executable, "-B", "demo.py", str(work / "demo"))
        if build_pdf:
            for _ in range(2):
                run(research, "pdflatex", "-interaction=batchmode", "-halt-on-error", "defense.tex")
            assert (research / "defense.pdf").stat().st_size > 0
    print("Release verification passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", action="store_true", help="also build the LaTeX source")
    verify(parser.parse_args().pdf)
