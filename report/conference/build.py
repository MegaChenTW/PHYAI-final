"""Compile the conference paper from the exact files in the portable source ZIP."""

import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = ROOT / "outputs" / "conference"
PDF = ROOT / "report_conference.pdf"
ZIP = OUTPUT / "report_conference_source.zip"


def bundle(archive):
    files = ["main.tex", "project.tex", "numbers.tex", "references.bib", "README.md"]
    names = re.findall(
        r"\\includegraphics(?:\[.*?\])?\{([^}]+)\}", (HERE / "main.tex").read_text()
    )
    files.extend(f"figures/{name}.pdf" for name in sorted(set(names)))
    with ZipFile(archive, "w") as package:
        for name in files:
            item = ZipInfo(name)
            item.external_attr = 0o100644 << 16
            package.writestr(
                item, (HERE / name).read_bytes(), compress_type=ZIP_DEFLATED
            )


def compile_pdf(work):
    bibtex = shutil.which("bibtex") or shutil.which("bibtex.original")
    if not (shutil.which("pdflatex") and bibtex):
        raise SystemExit(
            "Install pdfLaTeX, BibTeX and IEEEtran or activate the local TeX environment."
        )
    latex = [
        "pdflatex",
        "-no-shell-escape",
        "-interaction=nonstopmode",
        "-file-line-error",
        "-halt-on-error",
        "main.tex",
    ]
    for cmd in [latex, [bibtex, "main"], latex, latex]:
        run = subprocess.run(
            cmd,
            cwd=work,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        if run.returncode:
            raise SystemExit(run.stdout[-3000:])
    log = (work / "main.log").read_text(errors="replace")
    problems = re.findall(
        r"^(?:Overfull|LaTeX Warning:|Package \S+ Warning:|pdfTeX warning).*", log, re.M
    )
    if problems:
        raise SystemExit("\n".join(problems))
    print(re.search(r"Output written on main\.pdf [^\n]+", log).group())


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as temp:
        work = Path(temp)
        archive = work / ZIP.name
        bundle(archive)
        with ZipFile(archive) as package:
            if bad := package.testzip():
                raise SystemExit(f"Failed ZIP integrity check on {bad}")
            package.extractall(work)
        compile_pdf(work)
        (work / "main.pdf").replace(PDF)
        archive.replace(ZIP)
        print(PDF, ZIP, sep="\n")


if __name__ == "__main__":
    main()
