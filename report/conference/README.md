# Cup stacking with ACT

This English course manuscript uses the IEEEtran conference layout on US Letter paper.
The source bundle includes all eight figures and the typeset table data. It compiles
without the simulator, training datasets or Python.

## Edit and compile

Open `main.tex` as the root document. Edit `project.tex` to add the group ID, authors,
roles, percentages totaling 100%, verified public repository, six dataset links and
the best checkpoint link. Update the PDF author field in `main.tex` when the names are ready.
Recheck the last page after changing the length of those entries.

Use a recent TeX Live or MiKTeX installation with IEEEtran (class and bibliography
style), amsmath, amssymb, booktabs, graphicx, cite, microtype and hyperref.
From the extracted folder, run

```sh
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The output is `main.pdf`. A LaTeX editor configured to use pdfLaTeX and BibTeX
can build the same file. The bundle is for editing the paper. A course submission
also requires the team's code, public resources and the course packaging steps.

## In the full project repository

With TeX available, run `python3 report/conference/build.py` from the project root.
It compiles the standalone bundle in a temporary folder, writes
`report_conference.pdf` and saves `outputs/conference/report_conference_source.zip`.
The original `report.pdf` is untouched.

For data revisions, `report/conference/make_tables.py` regenerates `numbers.tex`
from `report/facts.json`. The optional figure script in
`report/conference/figures/gen_fig_conference.py` uses the original study's
environment and archived recordings. Neither script is required for typesetting.
