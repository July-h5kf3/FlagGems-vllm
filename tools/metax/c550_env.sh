#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# Source in the benchmark shell as well as during installation.
export MACA_PATH="${MACA_PATH:-/opt/maca}"
export MACA_CLANG_PATH="$MACA_PATH/mxgpu_llvm/bin"
export PATH="$MACA_PATH/bin:$MACA_CLANG_PATH:$MACA_PATH/tools/cu-bridge/tools:$MACA_PATH/tools/cu-bridge/bin:/opt/mxdriver/bin:$PATH"
export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/mxgpu_llvm/lib:$MACA_PATH/ompi/lib:$MACA_PATH/ucx/lib:/opt/mxdriver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export CUCC_CMAKE_ENTRY=2

# The generic image can put its NVIDIA/AMD compilers ahead of site-packages.
# Keep any project-specific paths the benchmark caller supplied.
_c550_filter_pythonpath() {
    local entry
    local -a entries kept=()
    local IFS=:
    read -ra entries <<< "${PYTHONPATH:-}"
    for entry in "${entries[@]}"; do
        case "${entry%/}" in
            /opt/flagtree|/opt/triton) ;;
            *) kept+=("$entry") ;;
        esac
    done
    if [[ ${#kept[@]} -gt 0 ]]; then
        export PYTHONPATH="${kept[*]}"
    else
        unset PYTHONPATH
    fi
}
_c550_filter_pythonpath
unset -f _c550_filter_pythonpath
