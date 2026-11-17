# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton sparse MLA attention with split-KV for low-batch decode."""

import functools

import torch

from vllm.triton_utils import LOG2E, LOGE2, tl, triton
from vllm.utils.platform_utils import num_compute_units

# fp8_ds_mla page geometry (csrc/cache_kernels.cu:~446):
#   [   0 : 512 )  512 x fp8e4m3  NoPE latent
#   [ 512 : 528 )    4 x fp32     per-128-element tile scales (amax / 448)
#   [ 528 : 656 )   64 x bf16     RoPE, stored RAW (never quantized)
_FP8_ROW_BYTES = tl.constexpr(656)
_FP8_SCALE_OFF = tl.constexpr(512)
_FP8_ROPE_OFF = tl.constexpr(528)
_FP8_TILE = tl.constexpr(128)
_FP8_N_TILES = tl.constexpr(4)
_FP8_ROW_BYTES_PY = 656


@triton.jit
def _decode_fp8e4m3(b):
    """fp8e4m3fn bytes -> fp16, in-register, without Triton's fp8e4nv.

    Bit-exact vs torch.float8_e4m3fn over all 256 byte values.
    """
    u = b.to(tl.uint16)
    sgn = (u & 0x80) << 8
    mag = (u & 0x7F) << 7
    val = (sgn | mag).to(tl.float16, bitcast=True) * 256.0
    nan = (sgn | 0x7F80).to(tl.float16, bitcast=True)
    return tl.where((u & 0x7F) == 0x7F, nan, val.to(tl.float16))


# DeepSeek-V3.2 / GLM-5 sparse MLA shape constants.
_BLOCK_DMODEL = 512
_BLOCK_DPE = 64
_BLOCK_DV = 512
_DIM_QK = _BLOCK_DMODEL + _BLOCK_DPE  # 576

_BLOCK_H = 16
# Smallest BLOCK_N the autotune sweep offers; only used for the topk-divisibility
# check at dispatch time.
_MIN_BLOCK_N = 16

# Merge kernel grid is spread across heads and DV tiles to avoid a (1,1)
# launch starving the SMs (pattern from FlashMLA's combine kernel).
_MERGE_BLOCK_H = 1
_MERGE_BLOCK_DV_TILE = 128
assert _BLOCK_DV % _MERGE_BLOCK_DV_TILE == 0
_NUM_MERGE_DV_TILES = _BLOCK_DV // _MERGE_BLOCK_DV_TILE

# Final (prefill) and split (decode) kernels each tune to their own regime.
_FINAL_AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK_N": 16}, num_warps=nw, num_stages=ns)
    for nw in (2, 4)
    for ns in (2, 4)
]
_SPLIT_AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=ns) for ns in (2, 4)
]

# Split-count candidates for `_choose_num_kv_splits`; also the set pre-compiled
# by `_warmup_autotune`.
KV_SPLITS_CANDIDATES = (1, 2, 4, 8, 16)

_MIN_TOPK_PER_SPLIT = 128  # below this, per-split work is too small to amortize
_SPLIT_MAX_OCCUPANCY = 4  # skip split when baseline grid fills >=1/4 of SMs


@triton.jit
def _sparse_mla_compute_tile(
    q_buffer,
    k_buffer,  # V is the first BLOCK_DV lanes of each row of k_buffer.
    indices_ptr,
    cur_q,
    cur_head,
    cur_kv_head_id,
    mask_h,
    split_start,
    split_end,
    seq_kv,
    stride_q_token,
    stride_q_head,
    stride_kv_token,
    stride_kv_head,
    stride_indices_token,
    stride_indices_head,
    sm_scale,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DPE: tl.constexpr,
    IS_FP8: tl.constexpr = False,
    FP8_PACKED: tl.constexpr = True,
):
    """Shared stage-1 body: load Q, run the sparse online-softmax loop over
    `[split_start, split_end)` of the topk axis, return accumulators.

    With IS_FP8, `k_buffer` is the standard `fp8_ds_mla` cache as raw uint8
    (656 B/token) and is decoded in-register -- no fp8e4nv conversion, so this
    path compiles and runs on sm_80/sm_86 where native fp8 does not exist."""
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    # NoPE MLA (GLM-5.3-Flash) passes BLOCK_DPE == 0: tl.arange(0, 0) is
    # illegal and a zero-K tl.dot is invalid, so the PE tail must be
    # compiled out with constexpr guards rather than masked.
    if BLOCK_DPE > 0:
        offs_dpe = BLOCK_DMODEL + tl.arange(0, BLOCK_DPE)
        mask_dpe = offs_dpe < BLOCK_DMODEL + BLOCK_DPE

    q = tl.load(
        q_buffer
        + cur_q * stride_q_token
        + cur_head[:, None] * stride_q_head
        + offs_d[None, :],
        mask=mask_h[:, None],
        other=0.0,
    )
    if BLOCK_DPE > 0:
        qpe = tl.load(
            q_buffer
            + cur_q * stride_q_token
            + cur_head[:, None] * stride_q_head
            + offs_dpe[None, :],
            mask=(mask_h[:, None]) & (mask_dpe[None, :]),
            other=0.0,
        )

    # Finite sentinel (not -inf) — when an entire BLOCK_N tile is masked,
    # `-inf - -inf = NaN` poisons the softmax; `sentinel - sentinel = 0`
    # gives `exp2(0) = 1` and the matching V rows are already 0.
    NEG_LARGE = -1.0e30
    e_max = tl.zeros([BLOCK_H], dtype=tl.float32) + NEG_LARGE
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, BLOCK_DV], dtype=tl.float32)

    for start_indice in range(split_start, split_end, BLOCK_N):
        offs_indice = start_indice + tl.arange(0, BLOCK_N)
        mask_indice = offs_indice < split_end
        indices = tl.load(
            indices_ptr
            + cur_q * stride_indices_token
            + cur_kv_head_id * stride_indices_head
            + offs_indice,
            mask=mask_indice,
            other=-1,
        )
        mask_kv = (indices >= 0) & (indices < seq_kv)

        if IS_FP8:
            if FP8_PACKED:
                # int64: slot * 656 exceeds int32 past ~3.3M slots.
                row = indices.to(tl.int64) * _FP8_ROW_BYTES
            else:
                # Plain fp8 layout: rows are dim_qk fp8 elements, indexed by
                # token slot (NoPE MLA, e.g. GLM-5.3-Flash fp8 cache).
                row = indices.to(tl.int64) * stride_kv_token
            kb = tl.load(
                k_buffer + row[None, :] + offs_d[:, None],
                mask=mask_kv[None, :],
                other=0,
            )
            kd = _decode_fp8e4m3(kb).to(tl.float32)
            if FP8_PACKED:
                # 4 fp32 tile scales per row; broadcast over the 128-element tile.
                sc = tl.load(
                    (k_buffer + row[None, :] + _FP8_SCALE_OFF).to(
                        tl.pointer_type(tl.float32)
                    )
                    + tl.arange(0, _FP8_N_TILES)[:, None],
                    mask=mask_kv[None, :],
                    other=0.0,
                )
                kd3 = tl.reshape(kd, (_FP8_N_TILES, _FP8_TILE, BLOCK_N))
                k = tl.reshape(
                    kd3 * sc[:, None, :], (BLOCK_DMODEL, BLOCK_N))
                k = k.to(q.dtype)
            else:
                k = tl.reshape(kd, (BLOCK_DMODEL, BLOCK_N)).to(q.dtype)
            qk = tl.dot(q, k)

            if FP8_PACKED:
                # RoPE half is stored RAW bf16 -- never quantized, never scaled.
                if BLOCK_DPE > 0:
                    kpe = tl.load(
                        (k_buffer + row[None, :] + _FP8_ROPE_OFF).to(
                            tl.pointer_type(tl.bfloat16)
                        )
                        + tl.arange(0, BLOCK_DPE)[:, None],
                        mask=mask_kv[None, :],
                        other=0.0,
                    ).to(q.dtype)
                    qk += tl.dot(qpe, kpe)
        else:
            offs_k = (
                indices[None, :] * stride_kv_token
                + cur_kv_head_id * stride_kv_head
                + offs_d[:, None]
            )
            k = tl.load(k_buffer + offs_k, mask=mask_kv[None, :], other=0.0)
            qk = tl.dot(q, k.to(q.dtype))

            if BLOCK_DPE > 0:
                offs_kpe = (
                    indices[None, :] * stride_kv_token
                    + cur_kv_head_id * stride_kv_head
                    + offs_dpe[:, None]
                )
                kpe = tl.load(
                    k_buffer + offs_kpe,
                    mask=(mask_kv[None, :]) & (mask_dpe[:, None]),
                    other=0.0,
                )
                qk += tl.dot(qpe, kpe.to(q.dtype))

        qk *= sm_scale
        qk = tl.where((mask_h[:, None]) & (mask_kv[None, :]), qk, NEG_LARGE)

        if IS_FP8:
            # MLA: V IS the NoPE half of the same rows -- reuse the block we
            # already decoded instead of re-reading and re-decoding it.
            v = tl.trans(k)
        else:
            offs_v = (
                indices[:, None] * stride_kv_token
                + cur_kv_head_id * stride_kv_head
                + offs_dv[None, :]
            )
            v = tl.load(k_buffer + offs_v, mask=mask_kv[:, None], other=0.0)

        n_e_max = tl.maximum(tl.max(qk, 1), e_max)
        re_scale = tl.exp2(e_max - n_e_max)
        p = tl.exp2(qk - n_e_max[:, None])
        acc *= re_scale[:, None]
        acc += tl.dot(p.to(v.dtype), v)
        e_sum = e_sum * re_scale + tl.sum(p, 1)
        e_max = n_e_max

    return acc, e_max, e_sum


@triton.autotune(configs=_FINAL_AUTOTUNE_CONFIGS, key=["index_topk", "kv_group_num"])
@triton.jit
def _sparse_mla_kernel_final(
    q_buffer,
    k_buffer,
    indices_ptr,
    out_ptr,
    lse_ptr,
    seq_kv,
    h_q,
    stride_q_token,
    stride_q_head,
    stride_kv_token,
    stride_kv_head,
    stride_out_token,
    stride_out_head,
    stride_indices_token,
    stride_indices_head,
    sm_scale,
    index_topk: tl.constexpr,
    kv_group_num: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DPE: tl.constexpr,
    IS_FP8: tl.constexpr,
    FP8_PACKED: tl.constexpr,
    RETURN_LSE: tl.constexpr,
    LOGE2: tl.constexpr,
):
    """Single-pass fast path: full topk, write final bf16 output directly."""
    cur_q = tl.program_id(0)
    cur_head_id = tl.program_id(1)
    cur_kv_head_id = cur_head_id // tl.cdiv(kv_group_num, BLOCK_H)

    VALID_BLOCK_H: tl.constexpr = BLOCK_H if kv_group_num > BLOCK_H else kv_group_num
    cur_head = cur_head_id * VALID_BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = (cur_head < (cur_head_id + 1) * VALID_BLOCK_H) & (cur_head < h_q)

    acc, e_max, e_sum = _sparse_mla_compute_tile(
        q_buffer,
        k_buffer,
        indices_ptr,
        cur_q,
        cur_head,
        cur_kv_head_id,
        mask_h,
        0,
        index_topk,
        seq_kv,
        stride_q_token,
        stride_q_head,
        stride_kv_token,
        stride_kv_head,
        stride_indices_token,
        stride_indices_head,
        sm_scale,
        BLOCK_H,
        BLOCK_N,
        BLOCK_DV,
        BLOCK_DMODEL,
        BLOCK_DPE,
        IS_FP8,
        FP8_PACKED,
    )

    # Guard against queries with zero valid KV (e_sum == 0 -> NaN from 0/0).
    e_sum_safe = tl.where(e_sum > 0, e_sum, 1.0)
    offs_dv = tl.arange(0, BLOCK_DV)
    tl.store(
        out_ptr
        + cur_q * stride_out_token
        + cur_head[:, None] * stride_out_head
        + offs_dv[None, :],
        (acc / e_sum_safe[:, None]).to(tl.bfloat16),
        mask=mask_h[:, None],
    )
    if RETURN_LSE:
        # Natural-log LSE: ln(sum(exp(qk))) — same formula as the split
        # kernel's per-split LSE write: (e_max + log2(e_sum)) * LOGE2.
        # e_max/e_sum are in log2 domain (sm_scale was applied as
        # sm_scale * LOG2E), so log2(e_sum) gives log2-domain LSE,
        # and * LOGE2 converts to natural log.
        lse_val = (e_max + tl.log2(e_sum_safe)) * LOGE2
        tl.store(lse_ptr + cur_q * h_q + cur_head, lse_val, mask=mask_h)


@triton.autotune(
    configs=_SPLIT_AUTOTUNE_CONFIGS,
    key=["index_topk", "NUM_KV_SPLITS", "kv_group_num"],
)
@triton.jit
def _sparse_mla_kernel_split(
    q_buffer,
    k_buffer,
    indices_ptr,
    mid_out_ptr,
    seq_kv,
    h_q,
    stride_q_token,
    stride_q_head,
    stride_kv_token,
    stride_kv_head,
    stride_mid_token,
    stride_mid_head,
    stride_mid_split,
    stride_indices_token,
    stride_indices_head,
    sm_scale,
    index_topk: tl.constexpr,
    NUM_KV_SPLITS: tl.constexpr,
    kv_group_num: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DPE: tl.constexpr,
    IS_FP8: tl.constexpr,
    FP8_PACKED: tl.constexpr,
    LOGE2: tl.constexpr,
):
    """Stage 1 of split-KV: process one slice of the topk axis and write
    its `(out_partial, lse_partial)` into the mid buffer."""
    cur_q = tl.program_id(0)
    cur_head_id = tl.program_id(1)
    split_kv_id = tl.program_id(2)
    cur_kv_head_id = cur_head_id // tl.cdiv(kv_group_num, BLOCK_H)

    VALID_BLOCK_H: tl.constexpr = BLOCK_H if kv_group_num > BLOCK_H else kv_group_num
    cur_head = cur_head_id * VALID_BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = (cur_head < (cur_head_id + 1) * VALID_BLOCK_H) & (cur_head < h_q)

    split_topk: tl.constexpr = tl.cdiv(index_topk, NUM_KV_SPLITS)
    split_start = split_kv_id * split_topk
    split_end = tl.minimum(split_start + split_topk, index_topk)

    acc, e_max, e_sum = _sparse_mla_compute_tile(
        q_buffer,
        k_buffer,
        indices_ptr,
        cur_q,
        cur_head,
        cur_kv_head_id,
        mask_h,
        split_start,
        split_end,
        seq_kv,
        stride_q_token,
        stride_q_head,
        stride_kv_token,
        stride_kv_head,
        stride_indices_token,
        stride_indices_head,
        sm_scale,
        BLOCK_H,
        BLOCK_N,
        BLOCK_DV,
        BLOCK_DMODEL,
        BLOCK_DPE,
        IS_FP8,
        FP8_PACKED,
    )

    # Partial output and natural-log LSE for stage-2 merge.
    # When a split has no valid KV (`e_sum == 0`), guard the divide so the
    # mid buffer holds 0 instead of NaN; otherwise the `0 * NaN = NaN` term
    # in stage 2 would poison every other split.
    e_sum_safe = tl.where(e_sum > 0, e_sum, 1.0)
    offs_dv = tl.arange(0, BLOCK_DV)
    mid_base_2d = (
        mid_out_ptr
        + cur_q * stride_mid_token
        + cur_head[:, None] * stride_mid_head
        + split_kv_id * stride_mid_split
    )
    tl.store(
        mid_base_2d + offs_dv[None, :],
        acc / e_sum_safe[:, None],
        mask=mask_h[:, None],
    )
    mid_lse_ptr = (
        mid_out_ptr
        + cur_q * stride_mid_token
        + cur_head * stride_mid_head
        + split_kv_id * stride_mid_split
        + BLOCK_DV
    )
    tl.store(mid_lse_ptr, (e_max + tl.log2(e_sum)) * LOGE2, mask=mask_h)


@triton.jit
def _sparse_mla_merge_kernel(
    mid_out_ptr,
    out_ptr,
    h_q,
    stride_mid_token,
    stride_mid_head,
    stride_mid_split,
    stride_out_token,
    stride_out_head,
    NUM_KV_SPLITS: tl.constexpr,
    kv_group_num: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_DV_TILE: tl.constexpr,
):
    """Stage 2: N-way online-softmax merge of per-split `(out, lse)` tiles.

    Grid is `(num_tokens, num_head_groups, num_dv_tiles)`. Each program handles
    `BLOCK_H` heads × `BLOCK_DV_TILE` output-dim lanes. The LSE reduction is
    identical across DV tiles for the same (token, head) — each program
    recomputes it locally, which is cheap (O(NUM_KV_SPLITS) scalars) and
    avoids inter-CTA synchronization.
    """
    cur_q = tl.program_id(0)
    cur_head_id = tl.program_id(1)
    cur_dv_tile = tl.program_id(2)

    VALID_BLOCK_H: tl.constexpr = BLOCK_H if kv_group_num > BLOCK_H else kv_group_num
    cur_head = cur_head_id * VALID_BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = (cur_head < (cur_head_id + 1) * VALID_BLOCK_H) & (cur_head < h_q)

    offs_dv = cur_dv_tile * BLOCK_DV_TILE + tl.arange(0, BLOCK_DV_TILE)
    mask_dv = offs_dv < BLOCK_DV
    # Finite sentinel — same NaN guard as the split kernel for empty splits.
    e_max = tl.zeros([BLOCK_H], dtype=tl.float32) - 1.0e30
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, BLOCK_DV_TILE], dtype=tl.float32)

    mid_base_2d = (
        mid_out_ptr + cur_q * stride_mid_token + cur_head[:, None] * stride_mid_head
    )
    mid_lse_1d = (
        mid_out_ptr + cur_q * stride_mid_token + cur_head * stride_mid_head + BLOCK_DV
    )

    for split_kv_id in range(NUM_KV_SPLITS):
        tv = tl.load(
            mid_base_2d + split_kv_id * stride_mid_split + offs_dv[None, :],
            mask=mask_h[:, None] & mask_dv[None, :],
            other=0.0,
        )
        tlogic = tl.load(
            mid_lse_1d + split_kv_id * stride_mid_split,
            mask=mask_h,
            other=-float("inf"),
        )
        n_e_max = tl.maximum(tlogic, e_max)
        old_scale = tl.exp(e_max - n_e_max)
        exp_logic = tl.exp(tlogic - n_e_max)
        acc = acc * old_scale[:, None] + exp_logic[:, None] * tv
        e_sum = e_sum * old_scale + exp_logic
        e_max = n_e_max

    e_sum_safe = tl.where(e_sum > 0, e_sum, 1.0)
    tl.store(
        out_ptr
        + cur_q * stride_out_token
        + cur_head[:, None] * stride_out_head
        + offs_dv[None, :],
        (acc / e_sum_safe[:, None]).to(tl.bfloat16),
        mask=mask_h[:, None] & mask_dv[None, :],
    )


@functools.lru_cache(maxsize=256)
def _choose_num_kv_splits(
    num_tokens: int, num_head_groups: int, index_topk: int, sm_count: int
) -> int:
    """Pick a power-of-2 split count that fills the device without dropping
    per-split work below _MIN_TOPK_PER_SPLIT. Returns 1 when the single-pass
    grid already reaches ~1/_SPLIT_MAX_OCCUPANCY utilization.
    """
    baseline = num_tokens * num_head_groups
    if baseline == 0 or baseline * _SPLIT_MAX_OCCUPANCY >= sm_count:
        return 1
    ideal = triton.next_power_of_2(max(1, index_topk // _MIN_TOPK_PER_SPLIT))
    max_splits = max(1, sm_count // baseline)
    max_splits = 1 << (max_splits.bit_length() - 1)  # floor to power of 2
    num_kv_splits = min(ideal, max_splits)
    while num_kv_splits > 1 and index_topk % num_kv_splits != 0:
        num_kv_splits //= 2
    return max(1, num_kv_splits)


def triton_mla_sparse_attention(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    num_kv_splits: int | None = None,
    sm_count: int | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Sparse MLA attention over topk indices.

    Args:
        q:         [num_tokens, num_heads_q, dim_qk] bf16
        kv:        [seq_kv, num_heads_kv=1, dim_qk] bf16
        indices:   [num_tokens, num_heads_kv=1, topk] int32
        sm_scale:  softmax scale
        num_kv_splits: override auto-heuristic; None/0 = auto, 1 = force single-pass.
        sm_count:  cached device SM count for the split heuristic.
        return_lse: If True, also return the natural-log softmax LSE
                    [num_tokens, num_heads_q] fp32.

    Returns:
        out:   [num_tokens, num_heads_q, _BLOCK_DV] bf16
        lse:   [num_tokens, num_heads_q] fp32 (only if return_lse=True)
    """
    num_tokens, num_heads_q, dim_qk = q.shape
    # DeepSeek-V3.2 / GLM-5 carry a 64-wide RoPE tail (dim_qk 576); GLM-5.3-Flash
    # is NoPE (qk_rope_head_dim = 0), so dim_qk is just the 512 latent. The
    # kernels zero the PE tail via mask_dpe when BLOCK_DPE == 0.
    assert dim_qk in (_BLOCK_DMODEL, _DIM_QK), (
        f"sparse MLA kernel requires dim_qk={_BLOCK_DMODEL} (NoPE) or "
        f"{_DIM_QK} (RoPE), got {dim_qk}"
    )
    block_dpe = dim_qk - _BLOCK_DMODEL
    # fp8_ds_mla: the cache arrives as raw uint8 pages (656 B/token) instead of
    # bf16 [seq_kv, 1, 576]. Decoded in-register by the kernel -- no fp8e4nv, so
    # this works on sm_80/sm_86 where native fp8 conversion does not exist.
    # uint8 = the packed fp8_ds_mla cache (656 B rows with inline scales +
    # raw-bf16 RoPE tail). float8_e4m3fn = a plain fp8 cache
    # ([.., dim_qk] elements, NoPE MLA e.g. GLM-5.3-Flash).
    is_fp8_packed = kv.dtype == torch.uint8
    is_fp8 = kv.dtype in (torch.uint8, torch.float8_e4m3fn)
    if is_fp8_packed:
        kv = kv.view(torch.uint8).reshape(-1, 1, _FP8_ROW_BYTES_PY)
        assert kv.shape[2] == _FP8_ROW_BYTES_PY
    elif kv.dtype == torch.float8_e4m3fn:
        kv = kv.view(torch.uint8)
    else:
        assert kv.shape[1] == 1 and kv.shape[2] == dim_qk
    index_topk = indices.shape[2]
    assert index_topk % _MIN_BLOCK_N == 0, (
        f"topk ({index_topk}) must be a multiple of the smallest autotune "
        f"BLOCK_N ({_MIN_BLOCK_N})"
    )

    kv_group_num = num_heads_q
    num_head_groups = triton.cdiv(num_heads_q, min(_BLOCK_H, kv_group_num))

    if num_kv_splits is None or num_kv_splits == 0:
        if sm_count is None:
            sm_count = num_compute_units(q.device.index)
        num_kv_splits = _choose_num_kv_splits(
            num_tokens, num_head_groups, index_topk, sm_count
        )

    out = torch.empty(
        (num_tokens, num_heads_q, _BLOCK_DV),
        dtype=torch.bfloat16,
        device=q.device,
    )

    # Allocate LSE buffer if requested.
    lse = None
    if return_lse:
        lse = torch.empty(
            (num_tokens, num_heads_q), dtype=torch.float32, device=q.device
        )

    if num_kv_splits == 1:
        _sparse_mla_kernel_final[(num_tokens, num_head_groups)](
            q_buffer=q,
            k_buffer=kv,
            indices_ptr=indices,
            out_ptr=out,
            lse_ptr=lse,
            seq_kv=kv.shape[0],
            h_q=num_heads_q,
            stride_q_token=q.stride(0),
            stride_q_head=q.stride(1),
            stride_kv_token=kv.stride(0),
            stride_kv_head=kv.stride(1),
            stride_out_token=out.stride(0),
            stride_out_head=out.stride(1),
            stride_indices_token=indices.stride(0),
            stride_indices_head=indices.stride(1),
            sm_scale=sm_scale * LOG2E,
            index_topk=index_topk,
            kv_group_num=kv_group_num,
            BLOCK_H=_BLOCK_H,
            BLOCK_DV=_BLOCK_DV,
            BLOCK_DMODEL=_BLOCK_DMODEL,
            BLOCK_DPE=block_dpe,
            IS_FP8=is_fp8,
            FP8_PACKED=is_fp8_packed,
            RETURN_LSE=return_lse,
            LOGE2=LOGE2,
        )
        if return_lse:
            return out, lse
        return out

    # Split-KV: partial fp32 output + LSE per (token, head, split).
    mid_out = torch.empty(
        (num_tokens, num_heads_q, num_kv_splits, _BLOCK_DV + 1),
        dtype=torch.float32,
        device=q.device,
    )
    _sparse_mla_kernel_split[(num_tokens, num_head_groups, num_kv_splits)](
        q_buffer=q,
        k_buffer=kv,
        indices_ptr=indices,
        mid_out_ptr=mid_out,
        seq_kv=kv.shape[0],
        h_q=num_heads_q,
        stride_q_token=q.stride(0),
        stride_q_head=q.stride(1),
        stride_kv_token=kv.stride(0),
        stride_kv_head=kv.stride(1),
        stride_mid_token=mid_out.stride(0),
        stride_mid_head=mid_out.stride(1),
        stride_mid_split=mid_out.stride(2),
        stride_indices_token=indices.stride(0),
        stride_indices_head=indices.stride(1),
        sm_scale=sm_scale * LOG2E,
        index_topk=index_topk,
        NUM_KV_SPLITS=num_kv_splits,
        kv_group_num=kv_group_num,
        BLOCK_H=_BLOCK_H,
        BLOCK_DV=_BLOCK_DV,
        BLOCK_DMODEL=_BLOCK_DMODEL,
        BLOCK_DPE=block_dpe,
        IS_FP8=is_fp8,
        FP8_PACKED=is_fp8_packed,
        LOGE2=LOGE2,
    )

    _sparse_mla_merge_kernel[(num_tokens, num_heads_q, _NUM_MERGE_DV_TILES)](
        mid_out_ptr=mid_out,
        out_ptr=out,
        h_q=num_heads_q,
        stride_mid_token=mid_out.stride(0),
        stride_mid_head=mid_out.stride(1),
        stride_mid_split=mid_out.stride(2),
        stride_out_token=out.stride(0),
        stride_out_head=out.stride(1),
        NUM_KV_SPLITS=num_kv_splits,
        kv_group_num=kv_group_num,
        BLOCK_H=_MERGE_BLOCK_H,
        BLOCK_DV=_BLOCK_DV,
        BLOCK_DV_TILE=_MERGE_BLOCK_DV_TILE,
        num_warps=2,
    )

    if return_lse:
        # After the merge kernel, we need to compute the final merged LSE
        # from the per-split LSE values. The merge kernel already did the
        # online-softmax reduction for the output, but we need the LSE too.
        # The per-split LSE is stored at mid_out[..., BLOCK_DV] (the +1 slot).
        # Final LSE = log(sum_over_splits(exp(lse_split)))
        #           = log(sum_over_splits(exp(e_max_split + log(e_sum_split))))
        # We compute this with a small PyTorch reduction.
        # [num_tokens, num_heads_q, num_kv_splits]
        per_split_lse = mid_out[..., _BLOCK_DV]
        # Handle empty splits (lse = -inf from sentinel) by replacing with 0
        # so they contribute nothing to the sum.
        max_lse = per_split_lse.max(dim=-1).values  # [num_tokens, num_heads_q]
        shifted = per_split_lse - max_lse.unsqueeze(-1)
        # exp(-inf) = 0, so empty splits contribute nothing
        sum_exp = shifted.exp().sum(dim=-1)  # [num_tokens, num_heads_q]
        lse = max_lse + sum_exp.log()
        return out, lse
    return out
