# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""TLE capability checks, launch options, and bounded LRU weight cache for Ascend Marlin MoE."""

import ctypes
import weakref
from collections import OrderedDict, defaultdict
from dataclasses import fields
from functools import lru_cache
from operator import attrgetter
from threading import RLock
from typing import NamedTuple

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle as tle_api
except (AttributeError, ImportError):
    tle_api = None

try:
    import triton.experimental.tle.language.raw as tle_raw
except (AttributeError, ImportError):
    tle_raw = None

try:
    from triton.experimental.tle import is_tle_supported
except (ImportError, AttributeError, RuntimeError):
    is_tle_supported = None

tle = tle_api

GROUP_SIZE = 128
# Per-device LRU cap for repacked integer weights + grouped scales (holds the
# largest single MoE layer, e.g. DeepSeek-V3 INT8 ~10.5 GiB, without thrashing
# while preventing unbounded multi-layer HBM growth).
WEIGHT_CACHE_BYTES = 12 << 30
WEIGHT_CACHE_ENTRIES = 8

TLE_COMMON_FEATURES = (
    "scope",
    "dsa.ascend.sync_block_wait",
    "dsa.ascend.sync_block_set",
    "dsa.ascend.sync_block_all",
    "dsa.ascend.sub_vec_id",
    "dsa.alloc",
    "dsa.copy",
    "dsa.extract_slice",
    "dsa.hint",
    "dsa.subview",
    "dsa.to_tensor",
)


def marlin_scale_shapes(experts, hidden, intermediate, group_size):
    """Output-major gate/up and down scale banks; -1 means one scale per channel."""
    return (
        (experts, 2 * intermediate, 1 if group_size == -1 else hidden // group_size),
        (experts, hidden, 1 if group_size == -1 else intermediate // group_size),
    )


@lru_cache(maxsize=1)
def no_auto_blockify_kwargs() -> dict:
    """Disable AutoBlockify per launch without mutating process-global os.environ."""
    try:
        from triton.backends.ascend.compiler import NPUOptions

        if any(field.name == "enable_auto_blockify" for field in fields(NPUOptions)):
            return {"enable_auto_blockify": False}
    except (ImportError, TypeError):
        pass
    return {}


def resolve_device_index(device: torch.device) -> int:
    return torch.npu.current_device() if device.index is None else device.index


@lru_cache(maxsize=2)
def check_tle_support(bits: int) -> None:
    if tle_api is None:
        raise NotImplementedError("Ascend fused_marlin_moe requires Triton TLE support")
    features = TLE_COMMON_FEATURES
    if bits == 4:
        features += ("raw.call",)
    if is_tle_supported is not None and not is_tle_supported(features):
        raise NotImplementedError(
            f"Ascend Marlin MoE requires TLE primitives {features}"
        )
    for name in (
        *features,
        "dsa.ascend.L1",
        "dsa.ascend.UB",
        "dsa.ascend.PIPE.PIPE_MTE2",
        "dsa.ascend.PIPE.PIPE_MTE3",
        "dsa.ascend.PIPE.PIPE_FIX",
    ):
        namespace = tle_raw if name == "raw.call" else tle_api
        try:
            attrgetter("call" if name == "raw.call" else name)(namespace)
        except AttributeError as error:
            raise NotImplementedError(f"Missing TLE primitive {name}") from error
    if bits == 4:
        try:
            from triton.experimental.tle.language.dsa.ascend.custom_ops import (
                cast_int4_to_fp16,
            )
        except ImportError as error:
            raise NotImplementedError(
                "Ascend INT4 Marlin MoE requires registered ascend_cast_int4_to_fp16"
            ) from error
        if cast_int4_to_fp16 is None:
            raise NotImplementedError(
                "Ascend INT4 Marlin MoE requires registered ascend_cast_int4_to_fp16"
            )


@lru_cache(maxsize=32)
def weight_cache_offset(device_index: int) -> int:
    """Return the device's non-allocating GM alias for streaming packed weights."""
    if device_index is None:
        device_index = torch.npu.current_device()
    try:
        query = ctypes.CDLL("libruntime.so").rtGetL2CacheOffset
    except (OSError, AttributeError):
        return 0
    query.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64)]
    query.restype = ctypes.c_int
    offset = ctypes.c_uint64()
    # CANN maps the user-visible index to the driver device internally.
    with torch.npu.device(device_index):
        status = query(device_index, ctypes.byref(offset))
    return offset.value if status == 0 else 0


@triton.jit(do_not_specialize=["N", "K", "TASKS"])
def prepare_packed_kernel(
    W,
    S,
    Q,
    T,
    N,
    K,
    BN: tl.constexpr,
    TASKS,
    BITS: tl.constexpr,
    K_MAJOR: tl.constexpr,
):
    PACK: tl.constexpr = 8 // BITS
    BYTES: tl.constexpr = 128 // PACK
    groups = K // 128
    tiles_n = tl.cdiv(N, BN)
    n64 = tl.full((), 0, tl.int64) + N
    k_pack64 = tl.full((), 0, tl.int64) + (K // PACK)
    groups64 = tl.full((), 0, tl.int64) + groups
    for pid in range(tl.program_id(0), TASKS, tl.num_programs(0)):
        pn = pid % tiles_n
        g = ((pid // tiles_n) % groups).to(tl.int64)
        # Packed expert weights can exceed 2 GiB; widen before address products.
        e = (pid // (tiles_n * groups)).to(tl.int64)
        ns = pn * BN + tl.arange(0, BN)
        kh = tl.arange(0, BYTES)
        v = tl.load(
            W
            + (e * n64 + ns[:, None].to(tl.int64)) * k_pack64
            + g * BYTES
            + kh[None, :],
            ns[:, None] < N,
            other=0,
        )
        if K_MAJOR:
            # Store signed INT8 in contiguous (128, 256) K-major banks per N256 panel.
            group_base = (e * groups64 + g) * n64 * 128
            bank = group_base + (pn // (256 // BN)) * (128 * 256)
            tl.store(
                Q + bank + kh[:, None] * 256 + (ns % 256)[None, :],
                tl.trans((v ^ 0x80).to(tl.int8, bitcast=True)),
            )
        else:
            tl.store(
                Q
                + ((e * groups64 + g) * n64 + ns[:, None].to(tl.int64)) * BYTES
                + kh[None, :],
                v ^ (0x88 if BITS == 4 else 0x80),
                ns[:, None] < N,
            )
        s = tl.load(S + (e * n64 + ns.to(tl.int64)) * groups64 + g, ns < N, other=0)
        tl.store(T + (e * groups64 + g) * n64 + ns.to(tl.int64), s, ns < N)


class _CachedWeightBank(NamedTuple):
    weight_ref: weakref.ref
    scale_ref: weakref.ref
    meta: tuple
    packed: torch.Tensor
    grouped_scale: torch.Tensor
    stream_id: int
    ready: object
    nbytes: int


class _WeightCache:
    """Thread-safe per-device bounded LRU cache for repacked integer weight banks."""

    def __init__(
        self,
        max_bytes: int = WEIGHT_CACHE_BYTES,
        max_entries: int = WEIGHT_CACHE_ENTRIES,
    ):
        self.banks = defaultdict(OrderedDict)
        self.lock = RLock()
        self.max_bytes = max_bytes
        self.max_entries = max_entries

    def clear(self):
        with self.lock:
            self.banks.clear()

    def _trim(self, banks: OrderedDict, required: int):
        used = sum(entry.nbytes for entry in banks.values())
        while banks and (
            len(banks) >= self.max_entries or used + required > self.max_bytes
        ):
            _, evicted = banks.popitem(last=False)
            used -= evicted.nbytes

    def get(self, dev_idx: int, key: tuple, weight, scale, meta: tuple, stream_id: int):
        with self.lock:
            banks = self.banks[dev_idx]
            entry = banks.get(key)
            if (
                entry is not None
                and entry.weight_ref() is weight
                and entry.scale_ref() is scale
                and entry.meta == meta
            ):
                banks.move_to_end(key)
            else:
                banks.pop(key, None)
                return None
        if entry.stream_id != stream_id:
            stream = torch.npu.current_stream(weight.device)
            stream.wait_event(entry.ready)
            entry.packed.record_stream(stream)
            entry.grouped_scale.record_stream(stream)
        return entry.packed, entry.grouped_scale

    def put(
        self,
        dev_idx: int,
        key: tuple,
        weight: torch.Tensor,
        scale: torch.Tensor,
        meta: tuple,
        packed: torch.Tensor,
        grouped_scale: torch.Tensor,
        stream_id: int,
    ):
        size = packed.nbytes + grouped_scale.nbytes
        if size > self.max_bytes:
            return
        ready = torch.npu.Event()
        ready.record(torch.npu.current_stream(weight.device))

        def release(ref):
            with self.lock:
                banks = self.banks.get(dev_idx)
                if banks is None:
                    return
                current = banks.get(key)
                if current is not None and (
                    current.weight_ref is ref or current.scale_ref is ref
                ):
                    del banks[key]

        w_ref = weakref.ref(weight, release)
        s_ref = weakref.ref(scale, release)
        with self.lock:
            banks = self.banks[dev_idx]
            banks.pop(key, None)
            self._trim(banks, size)
            banks[key] = _CachedWeightBank(
                w_ref, s_ref, meta, packed, grouped_scale, stream_id, ready, size
            )


_WEIGHT_CACHE = _WeightCache()


def prepare_weights(
    weight: torch.Tensor, scale: torch.Tensor, bits: int = 4, k_major: bool = False
):
    """Repack integer weights and group scales with bounded per-device LRU caching."""
    cacheable = not (weight.is_inference() or scale.is_inference())
    if cacheable:
        try:
            w_version = weight._version
            s_version = scale._version
        except RuntimeError:
            cacheable = False
            w_version = s_version = None
    else:
        w_version = s_version = None
    dev_idx = resolve_device_index(weight.device)
    stream_id = torch.npu.current_stream(weight.device).npu_stream
    key = (bits, k_major, id(weight), id(scale))
    meta = (
        bits,
        k_major,
        w_version,
        s_version,
        weight.data_ptr(),
        scale.data_ptr(),
        tuple(weight.shape),
        tuple(scale.shape),
        weight.dtype,
        scale.dtype,
    )
    if cacheable:
        hit = _WEIGHT_CACHE.get(dev_idx, key, weight, scale, meta, stream_id)
        if hit is not None:
            return hit

    expert_count, output_features, packed_k = weight.shape
    hidden_size = packed_k * (8 // bits)
    group_count = hidden_size // GROUP_SIZE
    packed_group = GROUP_SIZE // (8 // bits)
    tile_n = 32
    packed_shape = (
        (expert_count, group_count, output_features // 256, 128, 256)
        if k_major
        else (expert_count, group_count, output_features, packed_group)
    )
    packed = torch.empty(
        packed_shape,
        device=weight.device,
        dtype=torch.int8 if k_major else torch.uint8,
    )
    grouped_scale = torch.empty(
        (expert_count, group_count, output_features),
        device=scale.device,
        dtype=scale.dtype,
    )
    tasks = expert_count * group_count * triton.cdiv(output_features, tile_n)
    prepare_packed_kernel[(min(tasks, 1024),)](
        weight,
        scale,
        packed,
        grouped_scale,
        output_features,
        hidden_size,
        tile_n,
        tasks,
        bits,
        k_major,
        **no_auto_blockify_kwargs(),
    )
    if cacheable:
        _WEIGHT_CACHE.put(
            dev_idx, key, weight, scale, meta, packed, grouped_scale, stream_id
        )
    return packed, grouped_scale
