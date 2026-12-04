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

import math
import random

import pytest
import torch

import flaggems_vllm
from tests.test_flash_mla_sparse_fwd_w8a8 import (
    ASCEND_INT8_SPARSE,
    HAS_FP8_MLA,
    assert_sparse_fixture_close,
    flashmla_reference,
    make_sparse_inputs,
    quantize_sparse_fp8_fixture,
)
from tests.test_flash_mla_with_kvcache_w8a8 import quantize_dense_int8

from . import base
from .test_blas_perf_parallel import ParallelBenchmarkMixin


class FlashmlaSparseBenchmark(ParallelBenchmarkMixin, base.Benchmark):
    RECORD_PARALLEL_RESULTS = True

    def __init__(self):
        super().__init__(
            "flash_mla_sparse_fwd_w8a8",
            flashmla_reference().flash_mla_sparse_fwd,
            [torch.bfloat16],
        )
        self.set_gems(flaggems_vllm.flash_mla_sparse_fwd_w8a8)

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            if len(shape) not in (7, 10):
                raise ValueError(
                    "Sparse MLA shapes need SQ,HQ,DQK,SKV,HKV,TOPK,DV, "
                    "optionally followed by sink,topk_length,seed"
                )
            inputs = make_sparse_inputs(shape, dtype=dtype)
            packed = quantize_sparse_fp8_fixture(*inputs)
            reference, _, reference_lse = self.torch_op(*inputs)
            output, lse = self.gems_op(*packed)
            assert_sparse_fixture_close(
                output[:, 0], lse[:, :, 0], reference, reference_lse
            )
            yield inputs, packed, shape

    def unpack_to_args_kwargs(self, input_tuple):
        return [input_tuple], {}

    def record_shapes(self, input_tuple):
        return input_tuple[2]

    def get_latency(self, op, *args, **kwargs):
        original, packed, _ = args[0]
        selected = packed if op is self.gems_op else original
        return super().get_latency(op, *selected)


def _make_coprime_indices(
    s_q: int, s_kv: int, topk: int, seed: int, device: torch.device
) -> torch.Tensor:
    rng = random.Random(seed)
    offsets = [rng.randrange(s_kv) for _ in range(s_q)]
    steps = []
    for _ in range(s_q):
        step = rng.randrange(1, s_kv) if s_kv > 1 else 1
        while math.gcd(step, s_kv) != 1:
            step = step + 1 if step + 1 < s_kv else 1
        steps.append(step)

    valid_k = min(s_kv, topk)
    indices = torch.full((s_q, 1, topk), -1, dtype=torch.int32, device=device)
    positions = torch.arange(valid_k, dtype=torch.int64, device=device)
    off_t = torch.tensor(offsets, dtype=torch.int64, device=device)
    step_t = torch.tensor(steps, dtype=torch.int64, device=device)
    # Chunk along s_q to avoid materializing large int64 temporaries.
    for start in range(0, s_q, 1024):
        end = min(start + 1024, s_q)
        vals = (
            off_t[start:end, None] + step_t[start:end, None] * positions[None, :]
        ) % s_kv
        indices[start:end, 0, :valid_k] = vals.to(torch.int32)
    return indices


def _ascend_sparse_inputs(shape, dtype):
    s_q, h_q, d_qk, s_kv, h_kv, topk, d_v = shape[:7]
    sink, length, seed = shape[7:] if len(shape) == 10 else (False, False, 0)
    if h_kv != 1 or d_v != 512 or d_qk not in (512, 576):
        raise ValueError(f"Unsupported Ascend sparse MLA shape: {shape}")
    rope_dim = d_qk - 512
    device = flaggems_vllm.device
    torch.manual_seed(seed)
    pages = math.ceil(s_kv / 64)
    scale = 0.5

    q_raw = (torch.randn((s_q, 1, h_q, d_qk), dtype=dtype, device=device) / 10).clamp_(
        -10, 10
    )
    q_nope, q_rope, q_scale = quantize_dense_int8(q_raw)

    k_nope = torch.empty((pages, 64, 512), dtype=torch.int8, device=device)
    k_rope = torch.empty((pages, 64, rope_dim), dtype=dtype, device=device)
    k_scale = torch.empty((pages, 64, 1), dtype=torch.float32, device=device)
    native_k = torch.empty((pages, 64, 1, 512), dtype=dtype, device=device)
    # CANN npu_sparse_flash_attention (attention_mode=2) requires non-null dim-64 RoPE.
    native_kr = torch.zeros((pages, 64, 1, 64), dtype=dtype, device=device)
    for start in range(0, pages, 256):
        end = min(start + 256, pages)
        chunk = (
            torch.randn((end - start, 64, d_qk), dtype=dtype, device=device) / 10
        ).clamp_(-10, 10)
        kc, rc, sc = quantize_dense_int8(chunk)
        k_nope[start:end] = kc
        k_scale[start:end] = sc
        native_k[start:end, :, 0] = (kc.float() * sc).to(dtype)
        if rope_dim:
            k_rope[start:end] = rc
            native_kr[start:end, :, 0] = (rc.float() * sc).to(dtype)

    indices = _make_coprime_indices(s_q, s_kv, topk, seed, device)
    attn_sink = None
    if sink:
        attn_sink = torch.randn((h_q,), dtype=torch.float32, device=device)
    topk_length = (
        torch.randint(
            0, max(topk + 1, 64), (s_q,), dtype=torch.int32, device=device
        ).clamp_max(topk)
        if length
        else None
    )

    q_bf = (q_nope[:, 0].float() * q_scale[:, 0]).to(dtype).contiguous()
    if rope_dim:
        qr_bf = (q_rope[:, 0].float() * q_scale[:, 0]).to(dtype).contiguous()
    else:
        qr_bf = torch.zeros((s_q, h_q, 64), dtype=dtype, device=device)
    block_table = torch.arange(pages, dtype=torch.int32, device=device).view(1, pages)
    seq_q = torch.tensor([s_q], dtype=torch.int32, device=device)
    seq_kv = torch.tensor([s_kv], dtype=torch.int32, device=device)

    gems_args = (
        q_nope,
        q_rope,
        k_nope,
        k_rope,
        q_scale,
        k_scale,
        indices,
        scale,
        attn_sink,
        topk_length,
    )
    native_args = (q_bf, native_k, native_k, indices, scale)
    native_kwargs = dict(
        block_table=block_table,
        actual_seq_lengths_query=seq_q,
        actual_seq_lengths_kv=seq_kv,
        query_rope=qr_bf,
        key_rope=native_kr,
        sparse_block_size=1,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=0,
        attention_mode=2,
        return_softmax_lse=False,
    )
    return gems_args, native_args, native_kwargs


class AscendSparseMLABenchmark(base.Benchmark):
    def __init__(self):
        import torch_npu

        super().__init__(
            "flash_mla_sparse_fwd_w8a8",
            torch_npu.npu_sparse_flash_attention,
            [torch.bfloat16],
        )
        self.set_gems(flaggems_vllm.flash_mla_sparse_fwd_w8a8)
        self.native_args: tuple[torch.Tensor | float, ...] = ()
        self.native_kwargs: dict[str, torch.Tensor | int | str | bool] = {}

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            self.native_args = ()
            self.native_kwargs = {}
            gems_args, self.native_args, self.native_kwargs = _ascend_sparse_inputs(
                shape, dtype
            )
            yield gems_args, shape

    def unpack_to_args_kwargs(self, input_tuple):
        return [input_tuple], {}

    def record_shapes(self, input_tuple):
        return input_tuple[1]

    def get_latency(self, op, *args, **kwargs):
        gems_args, _ = args[0]
        if op is self.torch_op:
            return super().get_latency(op, *self.native_args, **self.native_kwargs)
        return super().get_latency(op, *gems_args)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(
    not HAS_FP8_MLA and not ASCEND_INT8_SPARSE,
    reason="Requires Hopper FP8 or Ascend910B INT8 sparse MLA",
)
def test_flash_mla_sparse_fwd_w8a8():
    if ASCEND_INT8_SPARSE:
        AscendSparseMLABenchmark().run()
    else:
        FlashmlaSparseBenchmark().run()
