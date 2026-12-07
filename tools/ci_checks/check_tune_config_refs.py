#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Verify literal get_tuned_config('<name>') calls resolve to non-empty tune_configs.yaml entries.

Mechanically enforces the autotune config-existence rule from workflow.md Step 5.
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path

import yaml

DEFAULT_CONFIG_REL = Path("src/flaggems_vllm/runtime/backend/_nvidia/tune_configs.yaml")
OPS_DIR_REL = Path("src/flaggems_vllm/ops")


def extract_config_refs(source: str, filename: str) -> list[tuple[int, str]]:
    tree = ast.parse(source, filename=filename)
    refs: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_match = (isinstance(func, ast.Name) and func.id == "get_tuned_config") or (
            isinstance(func, ast.Attribute) and func.attr == "get_tuned_config"
        )
        if not is_match:
            continue
        name_node: ast.expr | None = None
        if node.args:
            name_node = node.args[0]
        else:
            for kw in node.keywords:
                if kw.arg == "op_name":
                    name_node = kw.value
                    break
        if isinstance(name_node, ast.Constant) and isinstance(name_node.value, str):
            refs.append((node.lineno, name_node.value))
    return refs


def find_triton_autotune_decorators(source: str, filename: str) -> list[int]:
    tree = ast.parse(source, filename=filename)
    lines = source.splitlines()
    hits: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for dec in node.decorator_list:
            target = dec.func if isinstance(dec, ast.Call) else dec
            if (
                isinstance(target, ast.Attribute)
                and target.attr == "autotune"
                and isinstance(target.value, ast.Name)
                and target.value.id == "triton"
            ):
                line_text = lines[dec.lineno - 1] if 1 <= dec.lineno <= len(lines) else ""
                if "allow-triton-autotune" not in line_text:
                    hits.append(dec.lineno)
    return hits


def check_files(
    py_files: list[Path],
    config_path: Path,
    repo_root: Path,
    require_libtuner: bool = False,
) -> list[str]:
    cfg_data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg_data, dict):
        return [f"{config_path}: top-level YAML must be a mapping."]

    errors: list[str] = []
    for path in py_files:
        if not path.is_file() or path.suffix != ".py":
            continue
        rel = path.resolve().relative_to(repo_root.resolve()).as_posix()
        src = path.read_text(encoding="utf-8")
        refs = extract_config_refs(src, rel)
        for line_no, cfg_name in refs:
            if cfg_name not in cfg_data:
                errors.append(
                    f"{rel}:{line_no}: get_tuned_config('{cfg_name}') missing from {config_path.name}."
                )
            elif not cfg_data[cfg_name]:
                errors.append(
                    f"{rel}:{line_no}: get_tuned_config('{cfg_name}') has an empty candidate list."
                )
        if require_libtuner:
            for line_no in find_triton_autotune_decorators(src, rel):
                errors.append(
                    f"{rel}:{line_no}: use @libtuner(...) instead of @triton.autotune(...) "
                    "(or opt out with '# allow-triton-autotune')."
                )
    return errors


def list_changed_ops(repo_root: Path, diff_base: str) -> list[Path]:
    out = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo_root),
            "diff",
            "--name-only",
            "--diff-filter=ACMR",
            f"{diff_base}...HEAD",
            "--",
            str(OPS_DIR_REL),
        ],
        text=True,
    )
    return [repo_root / line for line in out.splitlines() if line.strip().endswith(".py")]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check get_tuned_config() references against tune_configs.yaml.")
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--diff-base", default=None)
    parser.add_argument(
        "--require-libtuner",
        action="store_true",
        help="Reject @triton.autotune(...) in favor of @libtuner(...). Enabled automatically with --diff-base.",
    )
    args = parser.parse_args(argv)

    root = args.repo_root.resolve()
    cfg_path = args.config if args.config is not None else root / DEFAULT_CONFIG_REL

    if args.files:
        targets = []
        for p in args.files:
            resolved = p if p.is_absolute() or p.exists() else root / p
            if not resolved.is_file():
                print(f"File not found: {p}", file=sys.stderr)
                return 2
            targets.append(resolved)
    elif args.diff_base is not None:
        targets = list_changed_ops(root, args.diff_base)
    else:
        targets = sorted((root / OPS_DIR_REL).rglob("*.py"))

    enforce_libtuner = args.require_libtuner or (args.diff_base is not None)
    errors = check_files(targets, cfg_path, root, require_libtuner=enforce_libtuner)
    for err in errors:
        print(err, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
