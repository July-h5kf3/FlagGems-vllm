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

"""Unit tests for check_tune_config_refs.py."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_tune_config_refs


class CheckTuneConfigRefsTests(unittest.TestCase):
    def test_valid_missing_and_empty_configs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "tune_configs.yaml"
            cfg.write_text(
                "good_op:\n  - META: {BLOCK_M: 64}\nempty_op: []\n",
                encoding="utf-8",
            )
            op_file = root / "src" / "flaggems_vllm" / "ops" / "sample.py"
            op_file.parent.mkdir(parents=True)
            op_file.write_text(
                "a = runtime.get_tuned_config('good_op')\n"
                "b = get_tuned_config(op_name='empty_op')\n"
                "c = runtime.get_tuned_config('missing_op')\n",
                encoding="utf-8",
            )
            errs = check_tune_config_refs.check_files([op_file], cfg, root)
            self.assertEqual(len(errs), 2)
            self.assertIn("empty_op", errs[0])
            self.assertIn("missing_op", errs[1])

    def test_flags_triton_autotune_when_require_libtuner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "tune_configs.yaml"
            cfg.write_text("good_op:\n  - META: {BLOCK: 64}\n", encoding="utf-8")
            op_file = root / "src" / "flaggems_vllm" / "ops" / "k.py"
            op_file.parent.mkdir(parents=True)
            op_file.write_text(
                "import triton\n"
                "@triton.autotune(configs=get_tuned_config('good_op'), key=['n'])\n"
                "def kern():\n    pass\n"
                "@triton.autotune(configs=get_tuned_config('good_op'), key=['n'])  # allow-triton-autotune\n"
                "def kern_ok():\n    pass\n",
                encoding="utf-8",
            )
            errs = check_tune_config_refs.check_files([op_file], cfg, root, require_libtuner=True)
            self.assertEqual(len(errs), 1)
            self.assertIn("@libtuner", errs[0])


if __name__ == "__main__":
    unittest.main()
