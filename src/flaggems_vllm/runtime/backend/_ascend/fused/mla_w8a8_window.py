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

import importlib.util
import struct

import triton
import triton.experimental.tle as tle
import triton.experimental.tle.language.raw as tle_raw
import triton.language as tl
import triton.language.extra.cann.extension as al

from flaggems_vllm.runtime.backend._ascend.fused.attention import PIPE, stage_sync

REQUIRED_WINDOW_CUSTOM_OPS = (
    "data_copy_gm2l1_nd2nz",
    "load_data_l12l0a",
    "load_data_l12l0b",
    "load_data_l12l0b_transpose",
    "mmad_s8",
    "mmad_bf16",
    "fixpipe_l0c2gm",
    "set_flag",
    "wait_flag",
    "pipe_barrier",
)

CUSTOM_OPS_SPEC = importlib.util.find_spec(
    "triton.experimental.tle.language.dsa.ascend.custom_ops"
)
if CUSTOM_OPS_SPEC is not None:
    from triton.experimental.tle.language.dsa.ascend import (
        custom_ops as ascend_custom_ops,
    )

    HAS_PAGED_INT8_OPS = "rint" in tle.dsa.ascend.__all__ and all(
        op_name in ascend_custom_ops.__all__ for op_name in REQUIRED_WINDOW_CUSTOM_OPS
    )
    if HAS_PAGED_INT8_OPS:
        from triton.experimental.tle.language.dsa.ascend.custom_ops import (
            HARD_EVENT_M_MTE1,
            HARD_EVENT_MTE1_M,
            HARD_EVENT_MTE1_MTE2,
            HARD_EVENT_MTE2_MTE1,
            QUANT_MODE_DEQF16,
            QUANT_MODE_NO_QUANT,
        )
else:
    HAS_PAGED_INT8_OPS = False

# Fixed FP32 dequantization scale (2^-14) for Fixpipe DEQF16 PV outputs on
# M >= 64 so INT32 PV accumulations stay within FP16 range.
DEQ_SCALE_FP16 = 1.0 / 16384.0
DEQ_BITS_FP16 = tl.constexpr(
    struct.unpack("I", struct.pack("f", DEQ_SCALE_FP16))[0] & 0xFFFFE000
)
DEQ_INV_SCALE_FP16 = tl.constexpr(16384.0)


@triton.jit
def _cube_load_q_to_l1(
    Q,
    QR,
    q_l1,
    qr_l1,
    b,
    head,
    H: tl.constexpr,
    S: tl.constexpr,
    M: tl.constexpr,
    BAND: tl.constexpr,
):
    if S == 2 and BAND < H:
        q_row0 = b.to(tl.int64) * 2 * H + head
        q_row1 = q_row0 + H
        q_sub0 = tle.dsa.subview(q_l1, [0, 0, 0], [16, BAND, 32], [1, 1, 1])
        q_sub1 = tle.dsa.subview(q_l1, [0, BAND, 0], [16, BAND, 32], [1, 1, 1])
        qt0 = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            (Q + q_row0 * 512).to(tl.uint64),
            1,
            BAND,
            512,
            0,
            512,
            M,
            1,
            0,
            out=tle.dsa.to_tensor(q_sub0, writable=True),
        )
        tle.dsa.to_buffer(qt0, bind_buffer=q_sub0)
        qt1 = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            (Q + q_row1 * 512).to(tl.uint64),
            1,
            BAND,
            512,
            0,
            512,
            M,
            1,
            0,
            out=tle.dsa.to_tensor(q_sub1, writable=True),
        )
        tle.dsa.to_buffer(qt1, bind_buffer=q_sub1)

        qr_sub0 = tle.dsa.subview(qr_l1, [0, 0, 0], [4, BAND, 16], [1, 1, 1])
        qr_sub1 = tle.dsa.subview(qr_l1, [0, BAND, 0], [4, BAND, 16], [1, 1, 1])
        qrt0 = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            (QR + q_row0 * 64).to(tl.uint64),
            1,
            BAND,
            64,
            0,
            64,
            M,
            1,
            0,
            out=tle.dsa.to_tensor(qr_sub0, writable=True),
        )
        tle.dsa.to_buffer(qrt0, bind_buffer=qr_sub0)
        qrt1 = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            (QR + q_row1 * 64).to(tl.uint64),
            1,
            BAND,
            64,
            0,
            64,
            M,
            1,
            0,
            out=tle.dsa.to_tensor(qr_sub1, writable=True),
        )
        tle.dsa.to_buffer(qrt1, bind_buffer=qr_sub1)
    else:
        q_row = b.to(tl.int64) * S * H + head
        qt = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            (Q + q_row * 512).to(tl.uint64),
            1,
            M,
            512,
            0,
            512,
            M,
            1,
            0,
            out=tle.dsa.to_tensor(q_l1, writable=True),
        )
        tle.dsa.to_buffer(qt, bind_buffer=q_l1)
        qrt = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            (QR + q_row * 64).to(tl.uint64),
            1,
            M,
            64,
            0,
            64,
            M,
            1,
            0,
            out=tle.dsa.to_tensor(qr_l1, writable=True),
        )
        tle.dsa.to_buffer(qrt, bind_buffer=qr_l1)


@triton.jit
def _cube_copy_kv_chunk(
    K,
    KR,
    Table,
    k_l1,
    kr_l1,
    tab_base,
    group,
    pages,
    ch: tl.constexpr,
):
    for p_local in tl.static_range(0, 2):
        p = ch * 2 + p_local
        p_idx = tl.minimum(group * 6 + p, pages - 1)
        pg = tl.load(Table + tab_base + p_idx).to(tl.int64)
        k_sub = tle.dsa.subview(k_l1, [0, p * 64, 0], [16, 64, 32], [1, 1, 1])
        kt = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            (K + pg * (64 * 512)).to(tl.uint64),
            1,
            64,
            512,
            0,
            512,
            384,
            1,
            0,
            out=tle.dsa.to_tensor(k_sub, writable=True),
        )
        tle.dsa.to_buffer(kt, bind_buffer=k_sub)

        kr_sub = tle.dsa.subview(kr_l1, [0, p * 64, 0], [4, 64, 16], [1, 1, 1])
        krt = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            (KR + pg * (64 * 64)).to(tl.uint64),
            1,
            64,
            64,
            0,
            64,
            384,
            1,
            0,
            out=tle.dsa.to_tensor(kr_sub, writable=True),
        )
        tle.dsa.to_buffer(krt, bind_buffer=kr_sub)


@triton.jit
def _cube_qk_rope_window(
    q_l1,
    qr_l1,
    k_l1,
    K,
    KR,
    Table,
    C,
    R,
    tab_base,
    c_base,
    group,
    pages,
    M: tl.constexpr,
):
    M_FRACTS: tl.constexpr = M // 16
    kr_l1 = tle.dsa.alloc([4, 384, 16], tl.bfloat16, tle.dsa.ascend.L1)
    c_l0 = tle.dsa.alloc([M, 128], tl.int32, tle.dsa.ascend.L0C)
    r_l0 = tle.dsa.alloc([M, 128], tl.float32, tle.dsa.ascend.L0C)

    # Prefetch chunk 0 (pages 0..1) into L1; also completes any preceding Q/QR DMA.
    _cube_copy_kv_chunk(K, KR, Table, k_l1, kr_l1, tab_base, group, pages, 0)
    tle_raw.call("ascend_set_flag", HARD_EVENT_MTE2_MTE1, 0)

    q_l1_r = tle.dsa.to_tensor(q_l1, writable=False)
    qr_l1_r = tle.dsa.to_tensor(qr_l1, writable=False)

    for ch in tl.static_range(0, 3):
        if ch + 1 < 3:
            _cube_copy_kv_chunk(
                K, KR, Table, k_l1, kr_l1, tab_base, group, pages, ch + 1
            )
            tle_raw.call("ascend_set_flag", HARD_EVENT_MTE2_MTE1, (ch + 1) & 1)

        tle_raw.call("ascend_wait_flag", HARD_EVENT_MTE2_MTE1, ch & 1)
        k_l1_r = tle.dsa.to_tensor(k_l1, writable=False)
        kr_l1_r = tle.dsa.to_tensor(kr_l1, writable=False)

        # INT8 QK: [M, 512] @ [128, 512]^T -> [M, 128] int32 (4 K-chunks of 128).
        for ks in tl.static_range(0, 4):
            l0_bank = ks & 1
            l0_off = l0_bank * 32768
            if ks >= 2:
                tle_raw.call("ascend_wait_flag", HARD_EVENT_M_MTE1, l0_bank)

            for m_blk in tl.static_range(0, M_FRACTS):
                tle_raw.call(
                    "ascend_load_data_l12l0a",
                    l0_off + m_blk * 4 * 512,
                    q_l1_r,
                    (ks * 4) * M_FRACTS + m_blk,
                    0,
                    M_FRACTS,
                    False,
                    4,
                    0,
                    0,
                )
            for kb in tl.static_range(0, 4):
                tle_raw.call(
                    "ascend_load_data_l12l0b",
                    l0_off + kb * 8 * 512,
                    k_l1_r,
                    (ks * 4 + kb) * 24 + ch * 8,
                    0,
                    1,
                    False,
                    8,
                    0,
                    0,
                )

            tle_raw.call("ascend_set_flag", HARD_EVENT_MTE1_M, l0_bank)
            tle_raw.call("ascend_wait_flag", HARD_EVENT_MTE1_M, l0_bank)

            c_t = tle.dsa.to_tensor(c_l0, writable=True)
            c_t = tle_raw.call(
                "ascend_mmad_s8",
                l0_off,
                l0_off,
                M,
                128,
                128,
                False,
                0,
                False,
                False,
                False,
                0,
                False,
                False,
                ks == 0,
                out=c_t,
            )
            tle.dsa.to_buffer(c_t, bind_buffer=c_l0)
            tle_raw.call("ascend_set_flag", HARD_EVENT_M_MTE1, l0_bank)

        tle_raw.call("ascend_wait_flag", HARD_EVENT_M_MTE1, 0)
        tle_raw.call("ascend_wait_flag", HARD_EVENT_M_MTE1, 1)

        tle_raw.call(
            "ascend_fixpipe_l0c2gm",
            (C + c_base + ch * 128).to(tl.uint64),
            tle.dsa.to_tensor(c_l0, writable=False),
            128,
            M,
            M,
            384,
            QUANT_MODE_NO_QUANT,
            0,
            1,
            0,
            0,
            False,
            0,
            False,
        )

        # BF16 RoPE: [M, 64] @ [128, 64]^T -> [M, 128] fp32 (single K=64 step).
        for m_blk in tl.static_range(0, M_FRACTS):
            tle_raw.call(
                "ascend_load_data_l12l0a",
                m_blk * 4 * 512,
                qr_l1_r,
                m_blk,
                0,
                M_FRACTS,
                False,
                4,
                0,
                0,
            )
        for kb in tl.static_range(0, 4):
            tle_raw.call(
                "ascend_load_data_l12l0b",
                kb * 8 * 512,
                kr_l1_r,
                kb * 24 + ch * 8,
                0,
                1,
                False,
                8,
                0,
                0,
            )
        tle_raw.call("ascend_set_flag", HARD_EVENT_MTE1_M, 0)
        tle_raw.call("ascend_wait_flag", HARD_EVENT_MTE1_M, 0)
        r_t = tle.dsa.to_tensor(r_l0, writable=True)
        r_t = tle_raw.call(
            "ascend_mmad_bf16",
            0,
            0,
            M,
            128,
            64,
            False,
            0,
            False,
            False,
            False,
            0,
            False,
            False,
            True,
            out=r_t,
        )
        tle.dsa.to_buffer(r_t, bind_buffer=r_l0)
        tle_raw.call("ascend_set_flag", HARD_EVENT_M_MTE1, 0)
        tle_raw.call("ascend_wait_flag", HARD_EVENT_M_MTE1, 0)
        tle_raw.call(
            "ascend_fixpipe_l0c2gm",
            (R + c_base + ch * 128).to(tl.uint64),
            tle.dsa.to_tensor(r_l0, writable=False),
            128,
            M,
            M,
            384,
            QUANT_MODE_NO_QUANT,
            0,
            1,
            0,
            0,
            False,
            0,
            False,
        )
    # Ensure all MTE1 reads of q_l1/qr_l1/k_l1/kr_l1 complete before any
    # subsequent MTE2 DMA overwrites kr_l1 or q_l1/qr_l1.
    tle_raw.call("ascend_set_flag", HARD_EVENT_MTE1_MTE2, 0)
    tle_raw.call("ascend_wait_flag", HARD_EVENT_MTE1_MTE2, 0)


@triton.jit
def _cube_pv_single(
    p_gm_ptr,
    pv_gm_ptr,
    v_l1,
    M: tl.constexpr,
    USE_FP16_PV: tl.constexpr,
):
    M_FRACTS: tl.constexpr = M // 16
    QUANT_MODE: tl.constexpr = QUANT_MODE_DEQF16 if USE_FP16_PV else QUANT_MODE_NO_QUANT
    DEQ_BITS: tl.constexpr = DEQ_BITS_FP16 if USE_FP16_PV else 0
    p_l1 = tle.dsa.alloc([12, M, 32], tl.int8, tle.dsa.ascend.L1)
    c_l0_0 = tle.dsa.alloc([M, 128], tl.int32, tle.dsa.ascend.L0C)
    c_l0_1 = tle.dsa.alloc([M, 128], tl.int32, tle.dsa.ascend.L0C)

    p_t = tle_raw.call(
        "ascend_data_copy_gm2l1_nd2nz",
        p_gm_ptr.to(tl.uint64),
        1,
        M,
        384,
        0,
        384,
        M,
        1,
        0,
        out=tle.dsa.to_tensor(p_l1, writable=True),
    )
    tle.dsa.to_buffer(p_t, bind_buffer=p_l1)
    tle_raw.call("ascend_set_flag", HARD_EVENT_MTE2_MTE1, 0)
    tle_raw.call("ascend_wait_flag", HARD_EVENT_MTE2_MTE1, 0)

    p_l1_r = tle.dsa.to_tensor(p_l1, writable=False)
    v_l1_r = tle.dsa.to_tensor(v_l1, writable=False)

    for nt in tl.static_range(0, 4):
        c_bank = nt & 1

        for kt in tl.static_range(0, 3):
            step_idx = nt * 3 + kt
            l0_bank = step_idx & 1
            l0_off = l0_bank * 32768
            if step_idx >= 2:
                tle_raw.call("ascend_wait_flag", HARD_EVENT_M_MTE1, l0_bank)

            for m_blk in tl.static_range(0, M_FRACTS):
                tle_raw.call(
                    "ascend_load_data_l12l0a",
                    l0_off + m_blk * 4 * 512,
                    p_l1_r,
                    (kt * 4) * M_FRACTS + m_blk,
                    0,
                    M_FRACTS,
                    False,
                    4,
                    0,
                    0,
                )
            for kb in tl.static_range(0, 4):
                tle_raw.call(
                    "ascend_load_data_l12l0b_transpose",
                    l0_off + kb * 8 * 512,
                    v_l1_r,
                    (nt * 4) * 12 + (kt * 4 + kb),
                    4,
                    12,
                    1,
                    0,
                    0,
                )

            tle_raw.call("ascend_set_flag", HARD_EVENT_MTE1_M, l0_bank)
            tle_raw.call("ascend_wait_flag", HARD_EVENT_MTE1_M, l0_bank)

            if c_bank == 0:
                c_t = tle.dsa.to_tensor(c_l0_0, writable=True)
            else:
                c_t = tle.dsa.to_tensor(c_l0_1, writable=True)
            c_t = tle_raw.call(
                "ascend_mmad_s8",
                l0_off,
                l0_off,
                M,
                128,
                128,
                False,
                0,
                False,
                False,
                False,
                0,
                False,
                False,
                kt == 0,
                out=c_t,
            )
            if c_bank == 0:
                tle.dsa.to_buffer(c_t, bind_buffer=c_l0_0)
            else:
                tle.dsa.to_buffer(c_t, bind_buffer=c_l0_1)
            tle_raw.call("ascend_set_flag", HARD_EVENT_M_MTE1, l0_bank)

        if c_bank == 0:
            c_fix_t = tle.dsa.to_tensor(c_l0_0, writable=False)
        else:
            c_fix_t = tle.dsa.to_tensor(c_l0_1, writable=False)
        tle_raw.call(
            "ascend_fixpipe_l0c2gm",
            (pv_gm_ptr + nt * 128).to(tl.uint64),
            c_fix_t,
            128,
            M,
            M,
            512,
            QUANT_MODE,
            DEQ_BITS,
            1,
            0,
            0,
            False,
            0,
            False,
        )

    tle_raw.call("ascend_wait_flag", HARD_EVENT_M_MTE1, 0)
    tle_raw.call("ascend_wait_flag", HARD_EVENT_M_MTE1, 1)
    # Ensure all MTE1 reads of p_l1 and v_l1 complete before P_lo or a later
    # window's MTE2 DMA reuses p_l1 or k0_l1/k1_l1.
    tle_raw.call("ascend_set_flag", HARD_EVENT_MTE1_MTE2, 0)
    tle_raw.call("ascend_wait_flag", HARD_EVENT_MTE1_MTE2, 0)


@triton.jit
def _quantize_s8_rint_f16(x_f16):
    # Lowered by FlagTree PR #1805 directly to vconv_f162s8r (no cast custom op).
    return tle.dsa.ascend.rint(x_f16).to(tl.int8, overflow_mode="saturate")


@triton.jit
def _quantize_s8_rint(x_f32):
    return _quantize_s8_rint_f16(x_f32.to(tl.float16))


@triton.jit(do_not_specialize=["TASKS", "WIDTH", "BATCH"])
def window_pipeline(
    Q,
    QR,
    K,
    KR,
    QS,
    KS,
    Table,
    Lens,
    C,
    R,
    P,
    PV,
    PV_h,
    Out,
    Lse,
    TASKS,
    WIDTH,
    CORES: tl.constexpr,
    SCALE: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    CAUSAL: tl.constexpr,
    M: tl.constexpr,
    BATCH,
    STRIDE: tl.constexpr,
):
    USE_FP16_PV: tl.constexpr = M >= 64
    G_TOKENS: tl.constexpr = 384
    core = tl.program_id(0)

    # Per-core scratch layout after PV ping-pong buffers (4 * M * 512 int32s/core):
    # - Flags: CORES * 32 int32s (16 int32s per (core, slot))
    # - Plan:  CORES * STRIDE int32s (LPT snake task schedule)
    Flags = PV + CORES * (4 * M * 512)
    Plan = Flags + CORES * 32

    GROUPS_PER_REQ: tl.constexpr = (H * S) // M
    SUB_M: tl.constexpr = M // 2
    band: tl.constexpr = M // S
    ROW_TILE: tl.constexpr = 16 if (USE_FP16_PV and SUB_M >= 16) else 8
    NUM_TILES: tl.constexpr = SUB_M // ROW_TILE
    USE_FP16_ACC: tl.constexpr = USE_FP16_PV
    COL_TILE: tl.constexpr = 512 if USE_FP16_ACC else 256
    NUM_COLS: tl.constexpr = 512 // COL_TILE

    with al.scope(core_mode="cube"):
        al.sync_block_wait("vector", "cube", 7, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        al.sync_block_set("cube", "vector", 7, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)

        k0_l1 = tle.dsa.alloc([16, G_TOKENS, 32], tl.int8, tle.dsa.ascend.L1)
        k1_l1 = tle.dsa.alloc([16, G_TOKENS, 32], tl.int8, tle.dsa.ascend.L1)
        q_l1 = tle.dsa.alloc([16, M, 32], tl.int8, tle.dsa.ascend.L1)
        qr_l1 = tle.dsa.alloc([4, M, 16], tl.bfloat16, tle.dsa.ascend.L1)

        for index in tl.range(core, TASKS, CORES, disable_licm=True):
            task = index
            if STRIDE:
                task = tl.load(Plan + core * STRIDE + index // CORES)
            b = task // (H // band)
            head = task % (H // band) * band
            n = tl.load(Lens + b)
            pages = tl.cdiv(n, 64)
            groups = tl.cdiv(n, G_TOKENS)
            if groups > 0:
                _cube_load_q_to_l1(Q, QR, q_l1, qr_l1, b, head, H, S, M, band)

                tab_base = b.to(tl.int64) * WIDTH
                c_base0 = (core * 2).to(tl.int64) * M * G_TOKENS
                _cube_qk_rope_window(
                    q_l1,
                    qr_l1,
                    k0_l1,
                    K,
                    KR,
                    Table,
                    C,
                    R,
                    tab_base,
                    c_base0,
                    0,
                    pages,
                    M,
                )
                stage_sync(0, 0, False)

                for group in tl.range(0, groups, disable_licm=True):
                    slot = group % 2
                    if group + 1 < groups:
                        next_slot = 1 - slot
                        c_base_n = (core * 2 + next_slot).to(tl.int64) * M * G_TOKENS
                        if slot == 0:
                            _cube_qk_rope_window(
                                q_l1,
                                qr_l1,
                                k1_l1,
                                K,
                                KR,
                                Table,
                                C,
                                R,
                                tab_base,
                                c_base_n,
                                group + 1,
                                pages,
                                M,
                            )
                        else:
                            _cube_qk_rope_window(
                                q_l1,
                                qr_l1,
                                k0_l1,
                                K,
                                KR,
                                Table,
                                C,
                                R,
                                tab_base,
                                c_base_n,
                                group + 1,
                                pages,
                                M,
                            )
                        stage_sync(next_slot, 0, False)

                    stage_sync(slot, 1, True)
                    slot_idx_c = (core * 2 + slot).to(tl.int64)
                    p_hi_base_c = slot_idx_c * (2 * M * G_TOKENS)
                    p_lo_base_c = p_hi_base_c + M * G_TOKENS
                    pv_hi_base_c = slot_idx_c * (2 * M * 512)
                    pv_lo_base_c = pv_hi_base_c + M * 512

                    need_lo = 1
                    if M >= 64:
                        use_fast_1d = (n > 1024) & ((n - group * G_TOKENS) > 64)
                        if use_fast_1d:
                            f0 = tl.load(Flags + slot_idx_c * 16)
                            f1 = tl.load(Flags + slot_idx_c * 16 + 8)
                            need_lo = tl.where((f0 | f1) != 0, 1, 0)

                    if USE_FP16_PV:
                        pv_hi_ptr = PV_h + pv_hi_base_c
                        pv_lo_ptr = PV_h + pv_lo_base_c
                    else:
                        pv_hi_ptr = PV + pv_hi_base_c
                        pv_lo_ptr = PV + pv_lo_base_c

                    if slot == 0:
                        _cube_pv_single(
                            P + p_hi_base_c,
                            pv_hi_ptr,
                            k0_l1,
                            M,
                            USE_FP16_PV,
                        )
                        if need_lo != 0:
                            _cube_pv_single(
                                P + p_lo_base_c,
                                pv_lo_ptr,
                                k0_l1,
                                M,
                                USE_FP16_PV,
                            )
                    else:
                        _cube_pv_single(
                            P + p_hi_base_c,
                            pv_hi_ptr,
                            k1_l1,
                            M,
                            USE_FP16_PV,
                        )
                        if need_lo != 0:
                            _cube_pv_single(
                                P + p_lo_base_c,
                                pv_lo_ptr,
                                k1_l1,
                                M,
                                USE_FP16_PV,
                            )

                    stage_sync(slot, 2, False)
            al.sync_block_wait("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

    with al.scope(core_mode="vector"):
        sub_id = al.sub_vec_id()
        if sub_id == 0:
            if STRIDE:
                requests = tl.arange(0, 128)
                lengths = tl.load(Lens + requests, mask=requests < BATCH, other=0)
                wave = tl.arange(0, STRIDE)
                start = wave * CORES
                tasks = start + core
                if tl.min(tl.where(requests < BATCH, lengths, 2147483647), 0) != tl.max(
                    lengths, 0
                ):
                    cost = lengths // G_TOKENS + (lengths % G_TOKENS != 0).to(tl.int32)
                    keys = tl.where(
                        requests < BATCH,
                        tl.minimum(cost, 131071) * 128 + 127 - requests,
                        -1,
                    )
                    ranked = 127 - (
                        al.sort(keys.to(tl.float32), descending=True).to(tl.int32) & 127
                    )
                    width = tl.minimum(CORES, TASKS - start)
                    slot_s = tl.where((wave & 1) == 0, tasks, start + width - 1 - core)
                    safe_slot = tl.minimum(tl.maximum(slot_s, 0), TASKS - 1)
                    req_rank = safe_slot // GROUPS_PER_REQ
                    b_r = tl.gather(ranked.to(tl.float32), req_rank, 0).to(tl.int32)
                    tasks = b_r * GROUPS_PER_REQ + (safe_slot % GROUPS_PER_REQ)
                tl.store(Plan + core * STRIDE + wave, tasks)
        al.sync_block_set("vector", "cube", 7, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        al.sync_block_wait("cube", "vector", 7, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)

        sub = sub_id * SUB_M
        offs_8 = tl.arange(0, 8)
        offs_r = tl.arange(0, ROW_TILE)
        offs_64 = tl.arange(0, 64)
        offs_128 = tl.arange(0, 128)
        offs_col = tl.arange(0, COL_TILE)
        offs_sub = tl.arange(0, SUB_M)

        ks_buf = tle.dsa.alloc([3, 128], tl.float32, tle.dsa.ascend.UB)
        # Store acc_buf as contiguous 2D [NUM_TILES * NUM_COLS * ROW_TILE, COL_TILE]
        # so each (t, col) subview [ROW_TILE, COL_TILE] is 100% contiguous without 3D reshape.
        if USE_FP16_ACC:
            acc_buf = tle.dsa.alloc(
                [SUB_M * NUM_COLS, COL_TILE],
                tl.float16,
                tle.dsa.ascend.UB,
            )
        else:
            acc_buf = tle.dsa.alloc(
                [SUB_M * NUM_COLS, COL_TILE],
                tl.float32,
                tle.dsa.ascend.UB,
            )
        # Keep row-stat buffers as [2 * SUB_M, 1] with keep_dims=True so
        # broadcast operands stay contiguous strided<[1, 1]> for vsub/vmul_2d.
        qs_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        m_buf = tle.dsa.alloc([2 * SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        l_buf = tle.dsa.alloc([2 * SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        alpha_buf = tle.dsa.alloc([2 * SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        step_buf = tle.dsa.alloc([2 * SUB_M, 1], tl.float32, tle.dsa.ascend.UB)

        for index in tl.range(core, TASKS, CORES, disable_licm=True):
            task = index
            if STRIDE:
                task = tl.load(Plan + core * STRIDE + index // CORES)
            b = task // (H // band)
            head = task % (H // band) * band
            if S == 2:
                q_sub = sub_id
                h_sub = head
                row_base = (b.to(tl.int64) * 2 + q_sub) * H + h_sub
            else:
                q_sub = 0
                h_sub = head + sub
                row_base = b.to(tl.int64) * H + h_sub

            n = tl.load(Lens + b)
            pages = tl.cdiv(n, 64)
            groups = tl.cdiv(n, G_TOKENS)
            tab_base = b.to(tl.int64) * WIDTH

            if groups == 0:
                if S == 2:
                    for r in range(SUB_M):
                        tl.store(
                            Lse + (b.to(tl.int64) * H + h_sub + r) * 2 + q_sub,
                            float("inf"),
                        )
                else:
                    empty_lse_off = b.to(tl.int64) * H + h_sub + offs_sub
                    tl.store(
                        Lse + empty_lse_off,
                        tl.full((SUB_M,), float("inf"), tl.float32),
                    )
                for t in tl.static_range(NUM_TILES):
                    r_idx = row_base + t * ROW_TILE + offs_r
                    for col in tl.static_range(NUM_COLS):
                        tl.store(
                            Out
                            + r_idx[:, None] * 512
                            + (col * COL_TILE + offs_col)[None, :],
                            tl.zeros((ROW_TILE, COL_TILE), dtype=tl.bfloat16),
                        )
            else:
                causal_drop = 1 if (S == 2 and CAUSAL) else 0
                causal_sub = tl.where(sub_id == 0, causal_drop, 0)
                qs_all = tl.load(QS + row_base + offs_sub) * SCALE
                tle.dsa.to_buffer(
                    qs_all.reshape(SUB_M, 1),
                    bind_buffer=qs_buf,
                )
                tle.dsa.to_buffer(
                    tl.full((SUB_M, 1), -float("inf"), tl.float32),
                    bind_buffer=tle.dsa.subview(m_buf, [SUB_M, 0], [SUB_M, 1], [1, 1]),
                )
                tle.dsa.to_buffer(
                    tl.zeros((SUB_M, 1), tl.float32),
                    bind_buffer=tle.dsa.subview(l_buf, [SUB_M, 0], [SUB_M, 1], [1, 1]),
                )
                prev_lo_mask = tl.full((), 0, dtype=tl.int32)

                for group in tl.range(0, groups, disable_licm=True):
                    slot = group % 2
                    prev_slot = 1 - slot
                    slot_idx = (core * 2 + slot).to(tl.int64)
                    visible = n - group * G_TOKENS
                    valid = tl.maximum(visible - causal_sub, 0)

                    stage_sync(slot, 0, True)

                    # Load 6 KS pages into [3, 128] and detect outlier scale.
                    ks_max_v = tl.zeros((1, 64), dtype=tl.float32)
                    ks_sum_v = tl.zeros((1, 64), dtype=tl.float32)
                    if visible >= G_TOKENS:
                        for p in tl.static_range(6):
                            pg = tl.load(Table + tab_base + group * 6 + p).to(tl.int64)
                            ks_p = tl.load(KS + pg * 64 + offs_64)[None, :]
                            tle.dsa.to_buffer(
                                ks_p,
                                bind_buffer=tle.dsa.subview(
                                    ks_buf, [p // 2, (p % 2) * 64], [1, 64], [1, 1]
                                ),
                            )
                            if M >= 64:
                                ks_max_v = tl.maximum(
                                    ks_max_v, ks_p, propagate_nan=tl.PropagateNan.ALL
                                )
                                ks_sum_v += ks_p
                    else:
                        for p in tl.static_range(6):
                            p_idx = tl.minimum(group * 6 + p, pages - 1)
                            pg = tl.load(Table + tab_base + p_idx).to(tl.int64)
                            tok_mask = (p * 64 + offs_64) < visible
                            ks_p = tl.load(
                                KS + pg * 64 + offs_64, mask=tok_mask, other=0.0
                            )[None, :]
                            tle.dsa.to_buffer(
                                ks_p,
                                bind_buffer=tle.dsa.subview(
                                    ks_buf, [p // 2, (p % 2) * 64], [1, 64], [1, 1]
                                ),
                            )
                            if M >= 64:
                                ks_max_v = tl.maximum(
                                    ks_max_v, ks_p, propagate_nan=tl.PropagateNan.ALL
                                )
                                ks_sum_v += ks_p

                    ks0 = tle.dsa.to_tensor(
                        tle.dsa.subview(ks_buf, [0, 0], [1, 128], [1, 1]),
                        writable=False,
                    )
                    ks1 = tle.dsa.to_tensor(
                        tle.dsa.subview(ks_buf, [1, 0], [1, 128], [1, 1]),
                        writable=False,
                    )
                    ks2 = tle.dsa.to_tensor(
                        tle.dsa.subview(ks_buf, [2, 0], [1, 128], [1, 1]),
                        writable=False,
                    )

                    if M >= 64:
                        use_fast_1d = (n > 1024) & (visible > 64)
                        ks_max_s = tl.max(ks_max_v)
                        ks_sum_s = tl.sum(ks_sum_v)
                        eff_vis = tl.minimum(visible, G_TOKENS).to(tl.float32)
                        ks_outlier = (ks_max_s * eff_vis) > (4.0 * ks_sum_s)
                        use_grp_fast = use_fast_1d & (n >= 3072) & (not ks_outlier)
                        ks_inv_max = 127.0 / tl.maximum(
                            ks_max_s, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                        )
                        ks_s0 = (ks0 * ks_inv_max).to(tl.float16)
                        ks_s1 = (ks1 * ks_inv_max).to(tl.float16)
                        ks_s2 = (ks2 * ks_inv_max).to(tl.float16)

                    c_sub_base = (slot_idx * M + sub) * G_TOKENS
                    p_hi_base = slot_idx * (2 * M * G_TOKENS) + sub * G_TOKENS
                    p_lo_base = p_hi_base + M * G_TOKENS
                    sub_lo_mask = tl.full((), 0, dtype=tl.int32)

                    for t in range(NUM_TILES):
                        t_off = t * ROW_TILE
                        qs_t = tle.dsa.to_tensor(
                            tle.dsa.subview(qs_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
                            writable=False,
                        )
                        m_prev_t = tle.dsa.to_tensor(
                            tle.dsa.subview(
                                m_buf,
                                [prev_slot * SUB_M + t_off, 0],
                                [ROW_TILE, 1],
                                [1, 1],
                            ),
                            writable=False,
                        )
                        l_prev_t = tle.dsa.to_tensor(
                            tle.dsa.subview(
                                l_buf,
                                [prev_slot * SUB_M + t_off, 0],
                                [ROW_TILE, 1],
                                [1, 1],
                            ),
                            writable=False,
                        )

                        row_c_off = c_sub_base + (t_off + offs_r)[:, None] * G_TOKENS
                        c0 = tl.load(C + row_c_off + offs_128[None, :])
                        r0 = tl.load(R + row_c_off + offs_128[None, :])
                        s0 = (c0.to(tl.float32) + r0) * qs_t * ks0
                        if valid < 128:
                            s0 = tl.where(offs_128[None, :] < valid, s0, -float("inf"))

                        c1 = tl.load(C + row_c_off + (128 + offs_128)[None, :])
                        r1 = tl.load(R + row_c_off + (128 + offs_128)[None, :])
                        s1 = (c1.to(tl.float32) + r1) * qs_t * ks1
                        if valid < 256:
                            s1 = tl.where(
                                (128 + offs_128)[None, :] < valid, s1, -float("inf")
                            )

                        c2 = tl.load(C + row_c_off + (256 + offs_128)[None, :])
                        r2 = tl.load(R + row_c_off + (256 + offs_128)[None, :])
                        s2 = (c2.to(tl.float32) + r2) * qs_t * ks2
                        if valid < G_TOKENS:
                            s2 = tl.where(
                                (256 + offs_128)[None, :] < valid, s2, -float("inf")
                            )

                        t_max = tl.maximum(
                            tl.maximum(s0, s1, propagate_nan=tl.PropagateNan.ALL),
                            s2,
                            propagate_nan=tl.PropagateNan.ALL,
                        )
                        m_local = tl.max(t_max, axis=1, keep_dims=True)
                        safe_local = tl.maximum(
                            m_local, -1.0e30, propagate_nan=tl.PropagateNan.ALL
                        )
                        if group == 0:
                            m_now = m_local
                            alpha_t = tl.zeros((ROW_TILE, 1), dtype=tl.float32)
                            beta_t = tl.full((ROW_TILE, 1), 1.0, dtype=tl.float32)
                        else:
                            m_now = tl.maximum(
                                m_prev_t, m_local, propagate_nan=tl.PropagateNan.ALL
                            )
                            safe_now = tl.maximum(
                                m_now, -1.0e30, propagate_nan=tl.PropagateNan.ALL
                            )
                            alpha_t = tl.exp(m_prev_t - safe_now)
                            beta_t = tl.exp(m_local - safe_now)

                        row_p_off = (t_off + offs_r)[:, None] * G_TOKENS
                        # Invalid columns (< valid) were already masked to -inf in s0/s1/s2,
                        # and safe_local >= -1e30, so exp(s - safe_local) is exact 0.0 there.
                        if M >= 64:
                            if group == 0:
                                l_prev_scaled = tl.zeros(
                                    (ROW_TILE, 1), dtype=tl.float32
                                )
                                use_fast_no_lo = tl.full((), False, dtype=tl.int1)
                            else:
                                l_prev_scaled = l_prev_t * alpha_t
                                # Since local_sum >= 0 and beta_t >= 0, l_prev_scaled >= 2.0
                                # guarantees l_now >= 2.0 (tile_need_lo == False) up front,
                                # avoiding keeping q_f0/1/2 and q_hi0/1/2 live in UB.
                                use_fast_no_lo = use_grp_fast & (
                                    tl.min(l_prev_scaled) >= 2.0
                                )

                            if use_fast_no_lo:
                                wh0 = tl.exp((s0 - safe_local).to(tl.float16))
                                t_sum_h = wh0
                                tl.store(
                                    P + p_hi_base + row_p_off + offs_128[None, :],
                                    _quantize_s8_rint_f16(wh0 * ks_s0),
                                )

                                wh1 = tl.exp((s1 - safe_local).to(tl.float16))
                                t_sum_h = t_sum_h + wh1
                                tl.store(
                                    P
                                    + p_hi_base
                                    + row_p_off
                                    + (128 + offs_128)[None, :],
                                    _quantize_s8_rint_f16(wh1 * ks_s1),
                                )

                                wh2 = tl.exp((s2 - safe_local).to(tl.float16))
                                t_sum_h = t_sum_h + wh2
                                tl.store(
                                    P
                                    + p_hi_base
                                    + row_p_off
                                    + (256 + offs_128)[None, :],
                                    _quantize_s8_rint_f16(wh2 * ks_s2),
                                )

                                local_sum = tl.sum(
                                    t_sum_h.to(tl.float32), axis=1, keep_dims=True
                                )
                                l_now = l_prev_scaled + local_sum * beta_t
                                inv_l_now = 1.0 / tl.maximum(
                                    l_now, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                                )
                                acc_scale_t = l_prev_scaled * inv_l_now
                                step_t = (
                                    (ks_max_s * (DEQ_INV_SCALE_FP16 / 127.0))
                                    * beta_t
                                    * inv_l_now
                                )
                            else:
                                w0 = tl.exp(s0 - safe_local)
                                t_sum = w0
                                rk0 = w0 * ks0

                                w1 = tl.exp(s1 - safe_local)
                                t_sum = t_sum + w1
                                rk1 = w1 * ks1

                                w2 = tl.exp(s2 - safe_local)
                                t_sum = t_sum + w2
                                rk2 = w2 * ks2

                                local_sum = tl.sum(t_sum, axis=1, keep_dims=True)
                                if group == 0:
                                    l_now = local_sum
                                else:
                                    l_now = l_prev_scaled + local_sum * beta_t

                                tile_need_lo = (
                                    (not use_fast_1d)
                                    | ks_outlier
                                    | ((valid > 4) & (tl.min(l_now) < 2.0))
                                )
                                tile_lo_i32 = tl.where(tile_need_lo, 1, 0).to(tl.int32)
                                sub_lo_mask = sub_lo_mask | (tile_lo_i32 << t)

                                high_t = tl.max(
                                    tl.maximum(
                                        tl.maximum(
                                            rk0, rk1, propagate_nan=tl.PropagateNan.ALL
                                        ),
                                        rk2,
                                        propagate_nan=tl.PropagateNan.ALL,
                                    ),
                                    axis=1,
                                    keep_dims=True,
                                )
                                inv_step = 127.0 / tl.maximum(
                                    high_t, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                                )
                                inv_l_now = 1.0 / tl.maximum(
                                    l_now, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                                )
                                acc_scale_t = l_prev_scaled * inv_l_now
                                step_t = (
                                    (high_t * (DEQ_INV_SCALE_FP16 / 127.0))
                                    * beta_t
                                    * inv_l_now
                                )

                                q_f0 = rk0 * inv_step
                                q_hi0 = _quantize_s8_rint(q_f0)
                                tl.store(
                                    P + p_hi_base + row_p_off + offs_128[None, :], q_hi0
                                )
                                if tile_need_lo:
                                    tl.store(
                                        P + p_lo_base + row_p_off + offs_128[None, :],
                                        _quantize_s8_rint(
                                            (q_f0 - q_hi0.to(tl.float32)) * 127.0
                                        ),
                                    )

                                q_f1 = rk1 * inv_step
                                q_hi1 = _quantize_s8_rint(q_f1)
                                tl.store(
                                    P
                                    + p_hi_base
                                    + row_p_off
                                    + (128 + offs_128)[None, :],
                                    q_hi1,
                                )
                                if tile_need_lo:
                                    tl.store(
                                        P
                                        + p_lo_base
                                        + row_p_off
                                        + (128 + offs_128)[None, :],
                                        _quantize_s8_rint(
                                            (q_f1 - q_hi1.to(tl.float32)) * 127.0
                                        ),
                                    )

                                q_f2 = rk2 * inv_step
                                q_hi2 = _quantize_s8_rint(q_f2)
                                tl.store(
                                    P
                                    + p_hi_base
                                    + row_p_off
                                    + (256 + offs_128)[None, :],
                                    q_hi2,
                                )
                                if tile_need_lo:
                                    tl.store(
                                        P
                                        + p_lo_base
                                        + row_p_off
                                        + (256 + offs_128)[None, :],
                                        _quantize_s8_rint(
                                            (q_f2 - q_hi2.to(tl.float32)) * 127.0
                                        ),
                                    )
                        else:
                            w0 = tl.exp(s0 - safe_local)
                            t_sum = w0
                            rk0 = w0 * ks0

                            w1 = tl.exp(s1 - safe_local)
                            t_sum = t_sum + w1
                            rk1 = w1 * ks1

                            w2 = tl.exp(s2 - safe_local)
                            t_sum = t_sum + w2
                            rk2 = w2 * ks2

                            local_sum = tl.sum(t_sum, axis=1, keep_dims=True)
                            if group == 0:
                                l_now = local_sum
                            else:
                                l_now = l_prev_t * alpha_t + local_sum * beta_t

                            high_t = tl.max(
                                tl.maximum(
                                    tl.maximum(
                                        rk0, rk1, propagate_nan=tl.PropagateNan.ALL
                                    ),
                                    rk2,
                                    propagate_nan=tl.PropagateNan.ALL,
                                ),
                                axis=1,
                                keep_dims=True,
                            )
                            inv_step = 127.0 / tl.maximum(
                                high_t, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                            )
                            acc_scale_t = alpha_t
                            step_t = (high_t * (1.0 / 127.0)) * beta_t

                            q_f0 = rk0 * inv_step
                            q_hi0 = _quantize_s8_rint(q_f0)
                            tl.store(
                                P + p_hi_base + row_p_off + offs_128[None, :], q_hi0
                            )
                            tl.store(
                                P + p_lo_base + row_p_off + offs_128[None, :],
                                _quantize_s8_rint(
                                    (q_f0 - q_hi0.to(tl.float32)) * 127.0
                                ),
                            )

                            q_f1 = rk1 * inv_step
                            q_hi1 = _quantize_s8_rint(q_f1)
                            tl.store(
                                P + p_hi_base + row_p_off + (128 + offs_128)[None, :],
                                q_hi1,
                            )
                            tl.store(
                                P + p_lo_base + row_p_off + (128 + offs_128)[None, :],
                                _quantize_s8_rint(
                                    (q_f1 - q_hi1.to(tl.float32)) * 127.0
                                ),
                            )

                            q_f2 = rk2 * inv_step
                            q_hi2 = _quantize_s8_rint(q_f2)
                            tl.store(
                                P + p_hi_base + row_p_off + (256 + offs_128)[None, :],
                                q_hi2,
                            )
                            tl.store(
                                P + p_lo_base + row_p_off + (256 + offs_128)[None, :],
                                _quantize_s8_rint(
                                    (q_f2 - q_hi2.to(tl.float32)) * 127.0
                                ),
                            )

                        tle.dsa.to_buffer(
                            m_now,
                            bind_buffer=tle.dsa.subview(
                                m_buf, [slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                            ),
                        )
                        tle.dsa.to_buffer(
                            l_now,
                            bind_buffer=tle.dsa.subview(
                                l_buf, [slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                            ),
                        )
                        tle.dsa.to_buffer(
                            acc_scale_t,
                            bind_buffer=tle.dsa.subview(
                                alpha_buf,
                                [slot * SUB_M + t_off, 0],
                                [ROW_TILE, 1],
                                [1, 1],
                            ),
                        )
                        tle.dsa.to_buffer(
                            step_t,
                            bind_buffer=tle.dsa.subview(
                                step_buf,
                                [slot * SUB_M + t_off, 0],
                                [ROW_TILE, 1],
                                [1, 1],
                            ),
                        )

                    if M >= 64:
                        if use_fast_1d:
                            sub_need_lo = tl.where(sub_lo_mask != 0, 1, 0).to(tl.int32)
                            tl.store(
                                Flags + slot_idx * 16 + sub_id * 8 + offs_8,
                                tl.zeros((8,), dtype=tl.int32) + sub_need_lo,
                            )

                    stage_sync(slot, 1, False)

                    # Accumulate prior window (group - 1, on prev_slot) while Cube computes PV(group).
                    if group > 0:
                        stage_sync(prev_slot, 2, True)
                        prior_idx = (core * 2 + prev_slot).to(tl.int64)
                        pv_hi_base = prior_idx * (2 * M * 512) + sub * 512
                        pv_lo_base = pv_hi_base + M * 512
                        for t in range(NUM_TILES):
                            t_off = t * ROW_TILE
                            prior_lo = (prev_lo_mask >> t) & 1
                            step_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    step_buf,
                                    [prev_slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                                writable=False,
                            )
                            acc_scale_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    alpha_buf,
                                    [prev_slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                                writable=False,
                            )
                            for col in range(NUM_COLS):
                                acc_sv = tle.dsa.subview(
                                    acc_buf,
                                    [(t * NUM_COLS + col) * ROW_TILE, 0],
                                    [ROW_TILE, COL_TILE],
                                    [1, 1],
                                )
                                pv_off = (t_off + offs_r)[:, None] * 512 + (
                                    col * COL_TILE + offs_col
                                )[None, :]
                                if USE_FP16_ACC:
                                    step_h = step_t.to(tl.float16)
                                    acc_scale_h = acc_scale_t.to(tl.float16)
                                    if prior_lo != 0:
                                        upd_h = tl.load(
                                            PV_h + pv_hi_base + pv_off
                                        ) + tl.load(
                                            PV_h + pv_lo_base + pv_off
                                        ) * tl.full(
                                            (), 1.0 / 127.0, dtype=tl.float16
                                        )
                                    else:
                                        upd_h = tl.load(PV_h + pv_hi_base + pv_off)
                                    if group == 1:
                                        acc_new_h = upd_h * step_h
                                    else:
                                        acc_prev_h = tle.dsa.to_tensor(
                                            acc_sv, writable=False
                                        )
                                        acc_new_h = (
                                            acc_prev_h * acc_scale_h + upd_h * step_h
                                        )
                                    tle.dsa.to_buffer(acc_new_h, bind_buffer=acc_sv)
                                else:
                                    if USE_FP16_PV:
                                        if prior_lo != 0:
                                            upd = tl.load(
                                                PV_h + pv_hi_base + pv_off
                                            ).to(tl.float32) + tl.load(
                                                PV_h + pv_lo_base + pv_off
                                            ).to(
                                                tl.float32
                                            ) * (
                                                1.0 / 127.0
                                            )
                                        else:
                                            upd = tl.load(
                                                PV_h + pv_hi_base + pv_off
                                            ).to(tl.float32)
                                    else:
                                        upd = tl.load(PV + pv_hi_base + pv_off).to(
                                            tl.float32
                                        ) + tl.load(PV + pv_lo_base + pv_off).to(
                                            tl.float32
                                        ) * (
                                            1.0 / 127.0
                                        )
                                    if group == 1:
                                        acc_new = upd * step_t
                                    else:
                                        acc_prev = tle.dsa.to_tensor(
                                            acc_sv, writable=False
                                        )
                                        acc_new = acc_prev * acc_scale_t + upd * step_t
                                    tle.dsa.to_buffer(
                                        acc_new,
                                        bind_buffer=acc_sv,
                                    )

                    prev_lo_mask = sub_lo_mask

                # Final window accumulation & writeback.
                last = (groups - 1) % 2
                last_idx = (core * 2 + last).to(tl.int64)
                stage_sync(last, 2, True)
                pv_hi_base = last_idx * (2 * M * 512) + sub * 512
                pv_lo_base = pv_hi_base + M * 512
                first_empty = (n == 1) & (S == 2) & CAUSAL & (sub_id == 0)

                for t in range(NUM_TILES):
                    t_off = t * ROW_TILE
                    last_lo = (prev_lo_mask >> t) & 1
                    m_t = tle.dsa.to_tensor(
                        tle.dsa.subview(
                            m_buf, [last * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                        ),
                        writable=False,
                    )
                    l_t = tle.dsa.to_tensor(
                        tle.dsa.subview(
                            l_buf, [last * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                        ),
                        writable=False,
                    )
                    acc_scale_t = tle.dsa.to_tensor(
                        tle.dsa.subview(
                            alpha_buf, [last * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                        ),
                        writable=False,
                    )
                    step_t = tle.dsa.to_tensor(
                        tle.dsa.subview(
                            step_buf, [last * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                        ),
                        writable=False,
                    )
                    inv_l = 1.0 / tl.maximum(
                        l_t, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                    )
                    if first_empty:
                        lse_t = tl.full((ROW_TILE, 1), float("inf"), dtype=tl.float32)
                    else:
                        lse_t = m_t + tl.log(
                            tl.maximum(l_t, 1.0e-30, propagate_nan=tl.PropagateNan.ALL)
                        )
                    if S == 2:
                        # Scalar store avoids stride-2 storage_align propagation
                        # back into m_buf / l_buf across the window loop.
                        lse_1d = lse_t.reshape(ROW_TILE)
                        lse_row_base = (b.to(tl.int64) * H + h_sub + t_off) * 2 + q_sub
                        for r in range(ROW_TILE):
                            lse_val = tl.sum(tl.where(offs_r == r, lse_1d, 0.0))
                            tl.store(Lse + lse_row_base + r * 2, lse_val)
                    else:
                        lse_off = b.to(tl.int64) * H + h_sub + t_off + offs_r
                        tl.store(Lse + lse_off, lse_t.reshape(ROW_TILE))

                    for col in range(NUM_COLS):
                        acc_sv = tle.dsa.subview(
                            acc_buf,
                            [(t * NUM_COLS + col) * ROW_TILE, 0],
                            [ROW_TILE, COL_TILE],
                            [1, 1],
                        )
                        pv_off = (t_off + offs_r)[:, None] * 512 + (
                            col * COL_TILE + offs_col
                        )[None, :]
                        if USE_FP16_ACC:
                            step_h = step_t.to(tl.float16)
                            acc_scale_h = acc_scale_t.to(tl.float16)
                            if last_lo != 0:
                                upd_h = tl.load(PV_h + pv_hi_base + pv_off) + tl.load(
                                    PV_h + pv_lo_base + pv_off
                                ) * tl.full((), 1.0 / 127.0, dtype=tl.float16)
                            else:
                                upd_h = tl.load(PV_h + pv_hi_base + pv_off)
                            if groups == 1:
                                acc_fin_h = upd_h * step_h
                            else:
                                acc_prev_h = tle.dsa.to_tensor(acc_sv, writable=False)
                                acc_fin_h = acc_prev_h * acc_scale_h + upd_h * step_h
                            if first_empty:
                                out_val = tl.zeros(
                                    (ROW_TILE, COL_TILE), dtype=tl.bfloat16
                                )
                            else:
                                out_val = acc_fin_h.to(tl.float32).to(tl.bfloat16)
                        else:
                            if USE_FP16_PV:
                                if last_lo != 0:
                                    upd = tl.load(PV_h + pv_hi_base + pv_off).to(
                                        tl.float32
                                    ) + tl.load(PV_h + pv_lo_base + pv_off).to(
                                        tl.float32
                                    ) * (
                                        1.0 / 127.0
                                    )
                                else:
                                    upd = tl.load(PV_h + pv_hi_base + pv_off).to(
                                        tl.float32
                                    )
                            else:
                                upd = tl.load(PV + pv_hi_base + pv_off).to(
                                    tl.float32
                                ) + tl.load(PV + pv_lo_base + pv_off).to(tl.float32) * (
                                    1.0 / 127.0
                                )
                            if groups == 1:
                                acc_new = upd * step_t
                            else:
                                acc_prev = tle.dsa.to_tensor(acc_sv, writable=False)
                                acc_new = acc_prev * acc_scale_t + upd * step_t
                            if first_empty:
                                out_val = tl.zeros(
                                    (ROW_TILE, COL_TILE), dtype=tl.bfloat16
                                )
                            elif USE_FP16_PV:
                                out_val = acc_new.to(tl.bfloat16)
                            else:
                                out_val = (acc_new * inv_l).to(tl.bfloat16)
                        r_idx = row_base + t_off + offs_r
                        tl.store(
                            Out
                            + r_idx[:, None] * 512
                            + (col * COL_TILE + offs_col)[None, :],
                            out_val,
                        )
            al.sync_block_set("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
