# Manuscript draft

`main.tex` is a preliminary LaTeX draft based on the fixed-cohort local trial documented in `../results.md`. Claims are deliberately scoped to that cohort; it is not yet a publication-ready manuscript.

The source cites `../research/references.bib`. With a LaTeX distribution installed, build from this directory with:

```sh
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

No PDF is included because `pdflatex` is not installed in the current environment.
