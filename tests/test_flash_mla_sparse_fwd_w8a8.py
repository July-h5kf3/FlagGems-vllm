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

import importlib
import importlib.util
import math
import os
import random
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import pytest
import torch

import flaggems_vllm
from tests.test_flash_mla_with_kvcache_w8a8 import SUPPORTED as HAS_FP8_MLA
from tests.test_flash_mla_with_kvcache_w8a8 import (
    quantize_dense_fp8,
    quantize_dense_int8,
)

from .accuracy_utils import gems_assert_close, gems_assert_equal, to_cpu, to_reference

IS_ASCEND_SPARSE_MODULE = flaggems_vllm.flash_mla_sparse_fwd_w8a8.__module__ == (
    "flaggems_vllm.runtime.backend._ascend.ops.flash_mla_sparse_fwd_w8a8"
)
if IS_ASCEND_SPARSE_MODULE:
    from flaggems_vllm.runtime.backend._ascend.ops.flash_mla_with_kvcache_w8a8 import (
        ascend_mla_available,
    )

    ASCEND_INT8_SPARSE = ascend_mla_available()
else:
    ASCEND_INT8_SPARSE = False

ASCEND_OUTPUT_ATOL = 1e-2
ASCEND_OUTPUT_RTOL = 1.6e-2
ASCEND_LSE_ATOL = 2e-4


@lru_cache(maxsize=1)
def flashmla_reference() -> ModuleType:
    """Load the explicitly selected, unmodified vLLM CUDA reference for tests only."""
    reference_path = os.environ.get("FLAGGEMS_FLASHMLA_REFERENCE_PATH")
    if reference_path:
        # Initialize Torch shared libraries before loading the CUDA extension.
        importlib.import_module("torch")
        source = Path(reference_path).resolve()
        package_root = source.parents[2]
        parent = sys.modules.get("vllm")
        if parent is None:
            # The approved CUDA source only imports its extension; do not initialize serving.
            parent = ModuleType("vllm")
            parent.__path__ = [str(package_root)]
            sys.modules["vllm"] = parent
            created_parent = True
        else:
            created_parent = False

        for module_name in ("_flashmla_C", "_flashmla_extension_C"):
            qualified = f"vllm.{module_name}"
            if qualified in sys.modules:
                continue
            candidates = sorted(package_root.glob(f"{module_name}*.so"))
            if not candidates:
                raise RuntimeError(
                    f"missing CUDA reference extension: {package_root}/{module_name}"
                )
            spec = importlib.util.spec_from_file_location(qualified, candidates[0])
            module = importlib.util.module_from_spec(spec)
            sys.modules[qualified] = module
            spec.loader.exec_module(module)
        name = "flaggems_vllm_test_flashmla_reference"
        spec = importlib.util.spec_from_file_location(name, source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        if created_parent:
            del sys.modules["vllm"]
        return module
    try:
        module = importlib.import_module("vllm.v1.attention.ops.flashmla")
    except ImportError as error:
        raise RuntimeError(
            "vLLM CUDA SparseMLA reference is unavailable; set "
            "FLAGGEMS_FLASHMLA_REFERENCE_PATH to its unmodified CUDA interface"
        ) from error
    supported, reason = module.is_flashmla_sparse_supported()
    if not supported:
        raise RuntimeError(
            f"vLLM SparseMLA reference unavailable: {reason}. "
            "Set FLAGGEMS_FLASHMLA_REFERENCE_PATH to the approved CUDA reference "
            "interface; required benchmarks must not be skipped."
        )
    return module


def make_sparse_inputs(shape, dtype=torch.bfloat16):
    s_q, h_q, d_qk, s_kv, h_kv, topk, d_v = shape[:7]
    sink, length, seed = shape[7:] if len(shape) == 10 else (False, False, 0)
    random.seed(seed)
    torch.manual_seed(seed)
    device = flaggems_vllm.device
    q = torch.randn((s_q, h_q, d_qk), dtype=dtype, device=device) / 10
    q = (q + (random.random() - 0.5) / 10).clamp_(-10, 10)
    kv = torch.randn((s_kv, h_kv, d_qk), dtype=dtype, device=device) / 10
    kv = (kv + (random.random() - 0.5) / 10).clamp_(-10, 10)

    # Coprime strides select unique tokens without allocating an SQ-by-SKV matrix.
    positions = torch.arange(min(s_kv, topk), dtype=torch.int64)
    indices = torch.full((s_q, topk), -1, dtype=torch.int32)
    for row in range(s_q):
        offset = random.randrange(s_kv)
        step = random.randrange(1, s_kv) if s_kv > 1 else 1
        while math.gcd(step, s_kv) != 1:
            step = step + 1 if step + 1 < s_kv else 1
        indices[row, : positions.numel()] = (offset + step * positions) % s_kv
    indices = indices[:, None].to(device)

    attn_sink = None
    if sink:
        attn_sink = torch.randn((h_q,), dtype=torch.float32, device=device)
        mask = torch.randn((h_q,), dtype=torch.float32, device=device)
        attn_sink[mask < -0.5] = -torch.inf
        attn_sink[mask > 0.5] = torch.inf
    else:
        pass
    topk_length = (
        torch.randint(
            0, max(topk + 1, 64), (s_q,), dtype=torch.int32, device=device
        ).clamp_max(topk)
        if length
        else None
    )
    return q, kv, indices, 0.5, d_v, attn_sink, topk_length


def quantize_sparse_fp8_fixture(
    q, kv, indices, sm_scale, value_dim, attn_sink=None, topk_length=None
):
    if value_dim != 512:
        raise ValueError("FP8 sparse MLA requires value_dim=512")
    q_nope, q_rope, q_scale, _ = quantize_dense_fp8(q, dequantize=False)
    pages = math.ceil(kv.shape[0] / 64)
    cache = torch.zeros((pages * 64, kv.shape[-1]), dtype=kv.dtype, device=kv.device)
    cache[: kv.shape[0]].copy_(kv[:, 0])
    k_nope, k_rope, k_scale, _ = quantize_dense_fp8(cache, dequantize=False)
    return (
        q_nope[:, None],
        q_rope[:, None],
        k_nope.view(pages, 64, 512),
        k_rope.view(pages, 64, q_rope.shape[-1]),
        q_scale[:, None],
        k_scale.view(pages, 64, 1),
        torch.where((indices >= 0) & (indices < kv.shape[0]), indices, -1),
        sm_scale,
        attn_sink,
        topk_length,
    )


def assert_sparse_fixture_close(output, lse, reference, reference_lse):
    reference = to_reference(reference)
    reference_lse = to_reference(reference_lse)
    output = to_cpu(output, reference)
    lse = to_cpu(lse, reference_lse)
    relative = torch.linalg.vector_norm(
        output.float() - reference.float()
    ) / torch.linalg.vector_norm(reference.float()).clamp_min(1e-12)
    gems_assert_close(relative, torch.zeros_like(relative), torch.float32, atol=0.05)
    gems_assert_equal(torch.isposinf(lse), torch.isposinf(reference_lse))
    gems_assert_equal(torch.isneginf(lse), torch.isneginf(reference_lse))
    finite = torch.isfinite(reference_lse)
    scaled_error = (lse[finite].float() - reference_lse[finite].float()) / (
        0.025 + 0.002 * reference_lse[finite].float().abs()
    )
    gems_assert_close(
        scaled_error, torch.zeros_like(scaled_error), torch.float32, atol=1.0
    )


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not HAS_FP8_MLA, reason="FP8 MLA requires NVIDIA Hopper and TLE")
@pytest.mark.parametrize(
    "shape",
    [
        (4, 64, 512, 95, 1, 128, 512, False, False, 0),
        (4, 128, 512, 592, 1, 256, 512, True, True, 1),
        (4, 64, 576, 95, 1, 128, 512, False, False, 2),
        (4, 128, 576, 1592, 1, 512, 512, True, True, 3),
        (62, 64, 512, 1521, 1, 512, 512, True, False, 4),
        (62, 128, 576, 98816, 1, 256, 512, False, True, 5),
        (547, 64, 512, 98816, 1, 8320, 512, False, False, 195),
    ],
)
def test_flash_mla_sparse_flashmla(shape):
    inputs = make_sparse_inputs(shape)
    inputs[2][0].fill_(-1)
    reference, _, reference_lse = flashmla_reference().flash_mla_sparse_fwd(*inputs)
    output, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
        *quantize_sparse_fp8_fixture(*inputs)
    )
    assert_sparse_fixture_close(output[:, 0], lse[:, :, 0], reference, reference_lse)


def quantize_sparse_int8_fixture(
    q, kv, indices, sm_scale, value_dim, attn_sink=None, topk_length=None
):
    if value_dim != 512:
        raise ValueError("INT8 sparse MLA requires value_dim=512")
    q_nope, q_rope, q_scale = quantize_dense_int8(q)
    pages = math.ceil(kv.shape[0] / 64)
    cache = torch.zeros((pages * 64, kv.shape[-1]), dtype=kv.dtype, device=kv.device)
    cache[: kv.shape[0]].copy_(kv[:, 0])
    k_nope, k_rope, k_scale = quantize_dense_int8(cache)
    return (
        q_nope[:, None].contiguous(),
        q_rope[:, None].contiguous(),
        k_nope.view(pages, 64, 512).contiguous(),
        k_rope.view(pages, 64, q_rope.shape[-1]).contiguous(),
        q_scale[:, None].contiguous(),
        k_scale.view(pages, 64, 1).contiguous(),
        torch.where((indices >= 0) & (indices < kv.shape[0]), indices, -1).contiguous(),
        sm_scale,
        attn_sink,
        topk_length,
    )


def torch_sparse_int8_reference(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: float | None = None,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked FP32 reference directly over the dequantized INT8/BF16 tensors."""
    batch, q_len, heads, dim = q_nope.shape
    rope_dim = q_rope.shape[-1]
    scale = (dim + rope_dim) ** -0.5 if softmax_scale is None else float(softmax_scale)
    device = q_nope.device
    out = torch.zeros((batch, q_len, heads, dim), dtype=torch.bfloat16, device=device)
    lse = torch.full(
        (batch, heads, q_len), float("inf"), dtype=torch.float32, device=device
    )
    rows = batch * q_len
    total_tokens = k_cache_lora.shape[0] * 64
    topk = indices.shape[-1]
    if rows == 0 or total_tokens == 0 or topk == 0:
        return out, lse

    k_flat = k_cache_lora.reshape(total_tokens, dim)
    kr_flat = k_cache_rope.reshape(total_tokens, rope_dim)
    ks_flat = k_scale.reshape(total_tokens)
    q_flat = q_nope.reshape(rows, heads, dim)
    qr_flat = q_rope.reshape(rows, heads, rope_dim)
    qs_flat = q_scale.reshape(rows, heads, 1)
    idx_flat = indices.reshape(rows, topk)
    tl_flat = (
        topk_length.reshape(rows).clamp(0, topk) if topk_length is not None else None
    )

    out_flat = torch.zeros((rows, heads, dim), dtype=torch.bfloat16, device=device)
    lse_flat = torch.full(
        (rows, heads), float("inf"), dtype=torch.float32, device=device
    )
    k_chunk = 512
    for r in range(rows):
        req_len = int(tl_flat[r].item()) if tl_flat is not None else topk
        if req_len == 0:
            continue
        qf = q_flat[r].float()
        qrf = qr_flat[r].float() if rope_dim else None
        qsf = qs_flat[r].float() * scale
        m_acc = torch.full(
            (heads, 1), -float("inf"), dtype=torch.float32, device=device
        )
        l_acc = torch.zeros((heads, 1), dtype=torch.float32, device=device)
        o_acc = torch.zeros((heads, dim), dtype=torch.float32, device=device)
        row_idx = idx_flat[r, :req_len]
        for start in range(0, req_len, k_chunk):
            raw = row_idx[start : start + k_chunk]
            valid = (raw >= 0) & (raw < total_tokens)
            if not bool(valid.any().item()):
                continue
            safe = torch.where(valid, raw, 0).long()
            kf = k_flat[safe].float()
            ksf = torch.where(valid, ks_flat[safe].float(), 0.0)
            dots = torch.matmul(qf, kf.t())
            if rope_dim:
                krf = torch.where(valid[:, None], kr_flat[safe].float(), 0.0)
                dots = dots + torch.matmul(qrf, krf.t())
            scores = dots * qsf * ksf[None, :]
            scores = scores.masked_fill(~valid[None, :], -float("inf"))
            m_loc = scores.amax(dim=-1, keepdim=True)
            m_new = torch.maximum(m_acc, m_loc)
            safe_m = torch.where(m_new > -float("inf"), m_new, 0.0)
            alpha = torch.exp(m_acc - safe_m)
            w = torch.exp(scores - safe_m)
            l_acc = l_acc * alpha + w.sum(dim=-1, keepdim=True)
            o_acc = o_acc * alpha + torch.matmul(w * ksf[None, :], kf)
            m_acc = m_new
        has_mass = l_acc[:, 0] > 0.0
        row_lse = torch.where(
            has_mass,
            m_acc[:, 0] + torch.log(l_acc[:, 0].clamp_min(1e-30)),
            float("inf"),
        )
        inv_l = torch.where(has_mass, 1.0 / l_acc[:, 0].clamp_min(1e-30), 0.0)
        if attn_sink is not None:
            safe_lse = torch.where(has_mass, row_lse, 0.0)
            diff = attn_sink.float() - safe_lse
            pos = diff > 0.0
            e_pos = torch.exp(torch.where(pos, -diff, 0.0))
            e_neg = torch.exp(torch.where(pos, 0.0, diff))
            sig = torch.where(pos, e_pos / (1.0 + e_pos), 1.0 / (1.0 + e_neg))
            sig = torch.where(attn_sink == float("inf"), 0.0, sig)
            sig = torch.where(attn_sink == -float("inf"), 1.0, sig)
            inv_l = inv_l * sig
        out_flat[r] = (o_acc * inv_l[:, None]).to(torch.bfloat16)
        lse_flat[r] = row_lse

    return (
        out_flat.view(batch, q_len, heads, dim),
        lse_flat.view(batch, q_len, heads).transpose(1, 2).contiguous(),
    )


def assert_ascend_sparse_close(actual_out, actual_lse, ref_out, ref_lse):
    gems_assert_equal(actual_out.shape == ref_out.shape, True)
    gems_assert_equal(actual_lse.shape == ref_lse.shape, True)
    gems_assert_close(
        actual_out,
        ref_out,
        torch.bfloat16,
        atol=ASCEND_OUTPUT_ATOL,
        rtol=ASCEND_OUTPUT_RTOL,
    )
    gems_assert_equal(torch.isposinf(actual_lse), torch.isposinf(ref_lse))
    gems_assert_equal(torch.isneginf(actual_lse), torch.isneginf(ref_lse))
    finite = torch.isfinite(ref_lse)
    if bool(finite.any().item()):
        gems_assert_close(
            actual_lse[finite],
            ref_lse[finite],
            torch.float32,
            atol=ASCEND_LSE_ATOL,
            rtol=0.0,
        )


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(
    not ASCEND_INT8_SPARSE, reason="Requires Ascend910B INT8 sparse MLA"
)
@pytest.mark.parametrize(
    "shape",
    [
        (4, 64, 512, 95, 1, 128, 512, False, False, 0),
        (4, 128, 512, 592, 1, 256, 512, True, True, 1),
        (4, 64, 576, 95, 1, 128, 512, False, False, 2),
        (4, 128, 576, 1592, 1, 512, 512, True, True, 3),
        (4, 64, 512, 2048, 1, 640, 512, False, False, 4),
        (16, 64, 512, 2048, 1, 640, 512, True, True, 5),
        (24, 64, 512, 2048, 1, 640, 512, False, False, 6),
        (24, 64, 576, 4096, 1, 1024, 512, True, False, 7),
        (4, 64, 512, 1024, 1, 1, 512, False, False, 8),
        (4, 64, 576, 1024, 1, 63, 512, True, False, 9),
        (4, 64, 512, 1024, 1, 130, 512, False, True, 10),
        (12, 64, 512, 4096, 1, 300, 512, True, True, 11),
        (4, 16, 512, 1024, 1, 320, 512, True, False, 12),
        (4, 32, 576, 1024, 1, 320, 512, False, True, 13),
        (4, 64, 512, 10240, 1, 8320, 512, False, False, 14),
        (12, 64, 576, 4096, 1, 2048, 512, True, True, 15),
        (44, 64, 512, 1024, 1, 128, 512, False, False, 16),
    ],
)
def test_flash_mla_sparse_ascend_int8_matrix(shape):
    inputs = make_sparse_inputs(shape)
    inputs[2][0].fill_(-1)
    packed = quantize_sparse_int8_fixture(*inputs)
    ref_out, ref_lse = torch_sparse_int8_reference(*packed)
    out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed)
    assert_ascend_sparse_close(out, lse, ref_out, ref_lse)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(
    not ASCEND_INT8_SPARSE, reason="Requires Ascend910B INT8 sparse MLA"
)
@pytest.mark.parametrize("rope_dim", [0, 64])
def test_flash_mla_sparse_ascend_int8_edge_cases(rope_dim):
    device = flaggems_vllm.device
    torch.manual_seed(42 + rope_dim)
    batch, q_len, heads, pages, topk = 6, 2, 64, 16, 640
    total_tokens = pages * 64
    q = torch.randn(
        (batch, q_len, heads, 512 + rope_dim), dtype=torch.bfloat16, device=device
    )
    kv = torch.randn(
        (pages, 64, 1, 512 + rope_dim), dtype=torch.bfloat16, device=device
    )
    q_nope, q_rope, q_scale = quantize_dense_int8(q)
    k_nope, k_rope, k_scale = quantize_dense_int8(kv)

    # Inject NaN/Inf in unselected tokens 0 and 1 to verify no sentinel leakage.
    k_scale[0, 0] = float("nan")
    k_scale[0, 1] = float("inf")
    if rope_dim:
        k_rope[0, 0] = float("nan")
        k_rope[0, 1] = float("inf")

    indices = torch.randint(
        2, total_tokens, (batch, q_len, topk), dtype=torch.int32, device=device
    )
    # Mix duplicates, negative, OOB, and fully empty rows.
    indices[:, :, :12] = 7
    indices[:, :, 12:24] = -5
    indices[:, :, 24:36] = total_tokens + 9
    indices[0, 0].fill_(-1)
    indices[2, 1, :256].fill_(-1)  # First full window invalid, later windows valid.
    indices[3, 0, 256:].fill_(-1)  # First window valid, later windows all invalid.

    sink = torch.randn((heads,), dtype=torch.float32, device=device)
    sink[0] = -float("inf")
    sink[1] = float("inf")
    sink[2] = 200.0
    topk_len = torch.tensor(
        [[topk, 0], [1, 64], [300, topk + 50], [512, 129], [640, 255], [128, 639]],
        dtype=torch.int32,
        device=device,
    )
    ref_out, ref_lse = torch_sparse_int8_reference(
        q_nope, q_rope, k_nope, k_rope, q_scale, k_scale, indices, None, sink, topk_len
    )
    out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
        q_nope, q_rope, k_nope, k_rope, q_scale, k_scale, indices, None, sink, topk_len
    )
    assert_ascend_sparse_close(out, lse, ref_out, ref_lse)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(
    not ASCEND_INT8_SPARSE, reason="Requires Ascend910B INT8 sparse MLA"
)
def test_flash_mla_sparse_ascend_int8_spiky_and_empty():
    device = flaggems_vllm.device
    torch.manual_seed(123)
    # Spiky distribution + scale outliers to force automatic 2-digit p_lo fallback.
    batch, heads, pages, topk = 24, 64, 16, 640
    q = torch.randn((batch, 1, heads, 512), dtype=torch.bfloat16, device=device)
    kv = torch.randn((pages, 64, 512), dtype=torch.bfloat16, device=device)
    kv[5, 3] *= 12.0
    q_nope, q_rope, q_scale = quantize_dense_int8(q)
    k_nope, k_rope, k_scale = quantize_dense_int8(kv)
    indices = torch.randint(
        0, pages * 64, (batch, 1, topk), dtype=torch.int32, device=device
    )
    indices[:, 0, 520] = 5 * 64 + 3  # Put outlier spike in the last window.
    ref_out, ref_lse = torch_sparse_int8_reference(
        q_nope, q_rope, k_nope, k_rope, q_scale, k_scale, indices, softmax_scale=0.15
    )
    out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
        q_nope, q_rope, k_nope, k_rope, q_scale, k_scale, indices, softmax_scale=0.15
    )
    assert_ascend_sparse_close(out, lse, ref_out, ref_lse)

    # Empty batch, empty cache, and empty topk fast paths.
    for b, p, k in ((0, 4, 128), (4, 0, 128), (4, 4, 0)):
        ez_q = torch.zeros((b, 1, heads, 512), dtype=torch.int8, device=device)
        ez_qr = torch.zeros((b, 1, heads, 0), dtype=torch.bfloat16, device=device)
        ez_k = torch.zeros((p, 64, 512), dtype=torch.int8, device=device)
        ez_kr = torch.zeros((p, 64, 0), dtype=torch.bfloat16, device=device)
        ez_qs = torch.ones((b, 1, heads, 1), dtype=torch.float32, device=device)
        ez_ks = torch.ones((p, 64, 1), dtype=torch.float32, device=device)
        ez_idx = torch.zeros((b, 1, k), dtype=torch.int32, device=device)
        eo, el = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
            ez_q, ez_qr, ez_k, ez_kr, ez_qs, ez_ks, ez_idx
        )
        gems_assert_equal(eo.shape == (b, 1, heads, 512), True)
        gems_assert_equal(el.shape == (b, heads, 1), True)
        if b > 0:
            gems_assert_equal(eo, torch.zeros_like(eo))
            gems_assert_equal(torch.isposinf(el), torch.ones_like(el, dtype=torch.bool))
