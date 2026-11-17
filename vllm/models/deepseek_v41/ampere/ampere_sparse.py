# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ampere (SM8x) and Thor (SM110) sparse MLA for DeepSeek V4.1.

Reuses the ROCm Triton sparse-MLA implementation wholesale: its kernels,
metadata builders, and dequantized o_proj reference path are plain
Triton/torch (the aiter-only dispatches self-disable off ROCm).

On SM8x (A100/RTX 3080), Triton refuses native fp8e4nv converts below
SM89, so the ROCm kernels' software fp8 paths supply bit-exact
equivalents.

On SM110 (Thor/Blackwell), native fp8e4nv converts are available, so
the same Triton kernels run on the fast hardware path.

The CUDA selector declines every native V4.1 backend here (FlashMLA
mega/sparse need SM90+/SM100, FlashInfer is SM120), so this module is
the portable fallback for SM8x and SM110.
"""

from vllm.models.deepseek_v41.amd.rocm import (
    DeepseekV41ROCMAiterMLAAttention,
    DeepseekV41ROCMAiterMLASparseBackend,
    DeepseekV41ROCMAiterSparseSWABackend,
)
from vllm.platforms.interface import DeviceCapability

class DeepseekV41AmpereMLASparseBackend(
    DeepseekV41ROCMAiterMLASparseBackend
):
    @staticmethod
    def get_name() -> str:
        return "TRITON_MLA_SPARSE_DSV41"

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        # SM8x (Ampere) and SM110 (Thor/Blackwell consumer).
        return capability.major in [8, 11]


class DeepseekV41AmpereSparseSWABackend(
    DeepseekV41ROCMAiterSparseSWABackend
):
    @staticmethod
    def get_name() -> str:
        return "DEEPSEEK_SPARSE_SWA"


class DeepseekV41AmpereMLAAttention(
    DeepseekV41ROCMAiterMLAAttention
):
    """SM8x/SM110 DeepSeek V4.1 attention: ROCm Triton path on CUDA."""

    backend_cls = DeepseekV41AmpereMLASparseBackend
    swa_backend_cls = DeepseekV41AmpereSparseSWABackend

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The ROCm layer routes wo_a through the ordinary MXFP8 linear
        # kernel (is_bmm=False) because its bf16 einsum dequantizes the
        # raw fp8 weight itself. On CUDA that ordinary list resolves to
        # Marlin/FlashInfer-CUTLASS, which repack the weight into a
        # packed layout that the grouped form cannot be reshaped back
        # into. Keep the grouped-BMM kernel list instead: it resolves to
        # the emulation kernel, which dequantizes wo_a to a plain bf16
        # [g*r, d] weight at load time; _get_cached_wo_a_bf16 then only
        # views it (no second dequant).
        #
        # This must be set AFTER super().__init__(): the ROCm parent's
        # __init__ sets is_bmm=False, and the base attention class sets
        # it True before that - so without this override the final
        # value on SM8x/SM110 is False and wo_a runs on a different
        # MXFP8 kernel than the rest of the CUDA path expects.
        self.wo_a.is_bmm = True
        # v0.35.0's ROCm parent enables indexer-prefill ShardQ whenever
        # attention_config.sparse_mla_shard_q is set (default True), scoring
        # only each rank's token slice with the ROCm indexer kernels. On this
        # CUDA SM8x/SM110 path the indexer is the CUDA-native SparseAttnIndexer,
        # which cannot combine ShardQ gather indices with the DSv4.1 two-level
        # candidate-block selection (assert indices is None or candidate_blocks
        # is None), and v0.34.0 had no ShardQ here at all. Keep it off.
        if self.indexer is not None:
            self.indexer.k_cache.use_shardq = False
            self.indexer.k_cache.gather_shardq_topk = False

