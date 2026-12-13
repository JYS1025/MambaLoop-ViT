#!/usr/bin/env bash
# Recreate the original figures in an unused directory. Existing edits stay intact.
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: bash rebuild.sh PAPER_FIGURE_REPO NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$1" && pwd)
out=$2
export FIGURE_PYTHON=${FIGURE_PYTHON:-python3}
engine="$repo/ports/claude/paper-figure/scripts"

node "$src/build.mjs" "$repo" "$out"
"$FIGURE_PYTHON" "$src/finish.py" "$out"
for name in bimamba gru architecture; do
    "$FIGURE_PYTHON" "$engine/render.py" "$out/$name.pptx" "$out/$name"
    cp "$out/$name/$name.pdf" "$out/$name.pdf"
    pdftoppm -png -singlefile -r 300 "$out/$name.pdf" "$out/$name"
    pdftocairo -png -gray -singlefile -r 96 "$out/$name.pdf" "$out/$name/gray"
done
"$FIGURE_PYTHON" "$src/verify.py" "$repo" "$out"
