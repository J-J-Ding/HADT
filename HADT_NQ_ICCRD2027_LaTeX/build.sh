#!/usr/bin/env bash
# Build both documents without leaving auxiliary files in the source directory.
set -euo pipefail
PAPER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/hda-paper.XXXXXXXX")"
trap 'rm -rf -- "$BUILD_DIR"' EXIT
cd "$PAPER_DIR"
ENGINE="${TECTONIC_BIN:-$PAPER_DIR/../.tools/tectonic/tectonic}"
if [[ ! -x "$ENGINE" ]] && command -v tectonic >/dev/null 2>&1; then
  ENGINE="$(command -v tectonic)"
fi
for DOC in main supplement; do
  if [[ -x "$ENGINE" ]]; then
    OPTIONS=(--bundle https://relay.fullyjustified.net/default_bundle_v33.tar --outdir "$BUILD_DIR")
    if [[ "${TECTONIC_OFFLINE:-0}" == 1 ]]; then OPTIONS+=(--only-cached); fi
    "$ENGINE" "${OPTIONS[@]}" "$DOC.tex"
  else
    pdflatex -interaction=nonstopmode -halt-on-error -output-directory "$BUILD_DIR" "$DOC.tex"
    if [[ "$DOC" == main ]]; then
      (cd "$BUILD_DIR" && BIBINPUTS="$PAPER_DIR:" BSTINPUTS="$PAPER_DIR:" bibtex "$DOC")
    fi
    pdflatex -interaction=nonstopmode -halt-on-error -output-directory "$BUILD_DIR" "$DOC.tex"
    pdflatex -interaction=nonstopmode -halt-on-error -output-directory "$BUILD_DIR" "$DOC.tex"
  fi
  cp -- "$BUILD_DIR/$DOC.pdf" "$PAPER_DIR/$DOC.pdf"
done
