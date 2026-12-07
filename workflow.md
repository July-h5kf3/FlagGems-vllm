<!--
 Copyright 2026 FlagOS Contributors
 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
-->

# workflow.md — Operator Execution Protocol

Protocol for adding or optimizing fused vLLM inference operators in `FlagGems-vllm`. Static rules (no-torch-fallback, exports, `operators.yaml`, markers, `tune_configs.yaml` refs, `@libtuner`) are enforced by `tools/ci_checks/` (see `AGENTS.md`).

## Hard Gates (G0–G7)

| Gate | Requirement |
|---|---|
| G0 Input | Identify target vLLM API / reference; fill remaining facts from source instead of stalling for template fields. |
| G1 Baseline | Freeze build, test, benchmark commands, active shape set, and baseline version before comparing perf. |
| G2 Spec | Define dtype matrix, shape/stride/layout rules (prefer zero-copy strided kernels over `.contiguous()`), `out=` storage-overlap/self-overlap checks, empty/NaN/Inf edges, and unsupported scope. |
| G3 Design | Split distinct regimes into fast/special/general/unsupported paths; design host dispatch (with `torch_device_fn.device(...)` guard) before Triton kernels. |
| G4 Integrate | `src/flaggems_vllm/ops/<op>.py`, `src/flaggems_vllm/ops/__init__.py`, `conf/operators.yaml`, `src/flaggems_vllm/runtime/backend/_nvidia/tune_configs.yaml`, `tests/test_<op>.py`, `benchmark/test_<op>.py`. |
| G5 Accuracy | Pass unit tests covering dtypes, empty/odd/non-contiguous (`stride(-1) != 1`) shapes, `out=`/overlap, NaN/Inf, and unsupported errors. |
| G6 Perf | Upstream baseline gate `SpeedUp >= 0.9` (`latency_base / latency`); workspace deliveries require count-weighted `>= 1.3x` (see parent workspace policy if present). |
| G7 Delivery | Report status, spec, paths, static check results, autotune keys/exemptions, test/bench commands (explicitly note unrun GPU checks), and residual risks. |

## Tuning & Keep/Revert Rules

- Change **one major variable per trial**; never blind-tune block sizes without profiling evidence (`nsys`/`ncu`, or launch count / dispatch breakdown if unavailable).
- **Revert** immediately on build failure, accuracy failure, runtime error, no stable gain, or regression on key active shapes. Rebuild baseline whenever benchmark settings change.
- **Keep** only when semantics are verified, active shapes show no material regression, and target shapes improve.
