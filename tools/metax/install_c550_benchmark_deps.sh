#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# Prepare the generic 0.32 benchmark image after exposing the MACA SDK.
set -euo pipefail

if [[ $# != 1 ]]; then
    echo "Usage: bash $0 <FlagGems checkout>" >&2
    exit 2
fi
gems=$(cd "$1" && pwd)
repo=$(cd "$(dirname "$0")/../.." && pwd)
python=$(command -v python)

source "$repo/tools/metax/c550_env.sh"
check_vllm() {
    "$python" - <<'PYTHON'
from importlib.metadata import version

installed = version("vllm")
if installed != "0.32.0+flagos":
    raise SystemExit(f"Expected the generic image's vllm==0.32.0+flagos, found {installed}")
PYTHON
}
check_vllm

# FlagGems selects MetaX Torch along with its dependencies.
(cd "$gems" && uv pip install --python "$python" -e '.[test,metax]')

# The benchmark extras preserve the active image runtime. Replace the CUDA
# media wheels and supply the compiler explicitly for this image only.
uv pip install --python "$python" --no-config --no-deps \
    --index-url https://repos.metax-tech.com/r/maca-pypi/simple \
    'triton==3.6.0+metax3.9.0.8' \
    'torchvision==0.25.0+metax3.9.0.8torch2.10' \
    'torchaudio==2.4.1+metax3.9.0.8torch2.10'

# The image and plugin pin different TileLang builds. Use the image build
# for these operator comparisons; scope the override to this invocation.
(cd "$repo" && uv pip install --python "$python" \
    --overrides "$repo/tools/metax/c550-overrides.txt" -e '.[test,metax]')
check_vllm
