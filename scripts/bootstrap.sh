#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ ! -d third_party/transformers/.git ]]; then
    git clone --depth 1 --branch v5.22.1 \
        https://github.com/huggingface/transformers.git third_party/transformers
fi
baseline_commit=$(git -C third_party/transformers rev-parse HEAD)
if [[ "$baseline_commit" != 446a570e62b04a89ea001604ada7366baac2ea67 ]]; then
    echo "Unexpected Transformers commit: $baseline_commit. See upstream.lock.json." >&2
    exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.6.0 torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cu124
if [[ -f requirements.lock.txt ]]; then
    .venv/bin/python -m pip install -r requirements.lock.txt
fi
.venv/bin/python -m pip install -e third_party/transformers -e '.[dev]'
.venv/bin/python -m pip check
.venv/bin/python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
