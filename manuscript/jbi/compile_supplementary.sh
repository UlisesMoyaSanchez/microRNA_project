#!/bin/bash
# Compile manuscript/jbi/supplementary.tex to PDF. See COMPILE.md for the full explanation
# Table S3 cites the reran papers, so the supplement needs its own bibtex pass.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

for tool in pdflatex bibtex; do
    command -v "$tool" >/dev/null 2>&1 || { echo "error: $tool not found on PATH" >&2; exit 1; }
done

pdflatex -interaction=nonstopmode -halt-on-error supplementary.tex
bibtex supplementary
pdflatex -interaction=nonstopmode -halt-on-error supplementary.tex
pdflatex -interaction=nonstopmode -halt-on-error supplementary.tex

echo "Built manuscript/jbi/supplementary.pdf"
