<!--
 Copyright 2026 FlagOS Contributors
 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
-->

# AGENTS.md — FlagGems-vllm

Specialized, fused Triton (FlagTree) inference operators for vLLM (`src/flaggems_vllm/`). General PyTorch ATen ops belong in FlagGems; align directly with vLLM APIs and forward inference semantics.

## Non-Negotiable Rules

1. **No torch compute fallback**: Production paths (`src/flaggems_vllm/ops/`, vendor ops) allow only PyTorch memory allocation/copy/view/metadata ops and `flag_gems` calls. Reject unsupported dtypes/layouts with `NotImplementedError` (or `ValueError`). Enforced by `tools/ci_checks/check_no_torch_fallback.py`.
2. **Autotune integration**: Kernels with tunable launch/block parameters must use `@libentry()` + `@libtuner(configs=runtime.get_tuned_config("<name>"), ...)` (not `@triton.autotune`) with non-empty entries in `src/flaggems_vllm/runtime/backend/_nvidia/tune_configs.yaml` (state exemptions explicitly). Enforced by `tools/ci_checks/check_tune_config_refs.py --diff-base upstream/main`.
3. **Complete op registration**: Export public ops in `src/flaggems_vllm/ops/__init__.py` (sorted via `tools/ci_checks/sort_exports.py`; top-level `src/flaggems_vllm/__init__.py` re-exports via `from flaggems_vllm.ops import *`, do not duplicate there unnecessarily). Register in `conf/operators.yaml`, align `tests/test_<op>.py` & `benchmark/test_<op>.py` stems for `tools/select_tests.py`, and mark tests with `@pytest.mark.<op>`.
4. **Tests & benchmarks**: Compare via `tests/accuracy_utils.py` (`gems_assert_close` / `gems_assert_equal`), honor `cfg.QUICK_MODE`, fix random seeds, reuse existing FP8/helper utilities, and never import `tests/` from `src/`. Optional TLE paths gate on `has_triton_tle(...)`.
5. **CI shared runners**: Append PR checks to `rule-check-required` in `.github/workflows/rule-check.yaml` rather than adding new `ubuntu-latest` workflows; keep `timeout-minutes` on every `ubuntu-latest` job (`tools/ci_checks/check_workflow_policy.py`).

## Verification Commands

- Static CI (from repo root):
  - `python tools/ci_checks/check_no_torch_fallback.py <changed.py>`
  - `python tools/ci_checks/check_init_exports.py`
  - `python tools/ci_checks/check_exported_ops_registered.py`
  - `python tools/ci_checks/check_operators_yaml.py --operators '["<op>"]'`
  - `python tools/ci_checks/check_operator_markers.py --operators '["<op>"]'`
  - `python tools/ci_checks/check_tune_config_refs.py --diff-base upstream/main`
  - `python tools/ci_checks/check_workflow_policy.py`
  - `python -m unittest discover -s tools -p 'test_ci_*.py'`
  - Also run workspace `run_local_ci.py` when present (`ops_lint.py --diff-lines`, `check_git_policy.py`, `check_tune_configs_diff.py`).
- Formatting: `pre-commit run --all-files` (`.pre-commit-config.yaml`, `pyproject.toml`, `.flake8`).
- GPU tests/bench: `pytest -q tests/test_<op>.py --quick` and `pytest -q benchmark/test_<op>.py --level core --iter 1 --warmup 1`.

See `workflow.md` for the concise operator execution protocol.
