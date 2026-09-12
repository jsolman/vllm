# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Pin the DSv4 o-projection dispatch that the SM110 port merged.

The port combined two variants of ``deepseek_v4/nvidia/ops/o_proj.py``:

* upstream v0.34.0, which accepts a ``QuantizedActivation`` input
  (the FlashInfer RopeQuant epilogue pre-rotates and pre-casts ``o``),
  and
* the SM110 branch, which adds a BF16 grouped-GEMM fallback for
  platforms without DeepGEMM fp8 grouped GEMM (SM110 is not one of
  the DeepGEMM architectures).

Both paths must survive the merge: the QuantizedActivation branch is
reachable on SM100/SM120, and the BF16 fallback is what SM110 runs.
"""

import pytest
import torch

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8Dynamic128Sym
from vllm.models.deepseek_v4.nvidia.ops import o_proj


class _FakeWoA(torch.nn.Module):
    """Stand-in for the attention output projection (wo_a).

    ``weight`` is the grouped weight [wo_a_groups, o_lora_rank, in_size];
    forward contracts the last dim and returns
    [num_tokens, wo_a_groups, o_lora_rank].
    """

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wo_a_groups, o_lora_rank, in_size = self.weight.shape
        return torch.einsum(
            "bgi,gri->bgr", x, self.weight.reshape(wo_a_groups, o_lora_rank, in_size)
        )


def _make_wo_a(
    n_groups: int, o_lora_rank: int, head_dim: int, wo_a_groups: int | None = None
) -> _FakeWoA:
    """wo_a.weight is [wo_a_groups, o_lora_rank, n_groups * head_dim].

    ``wo_a_groups`` is the number of groups the flattened O input splits
    into: (num_heads * head_dim) // (n_groups * head_dim).
    """
    if wo_a_groups is None:
        wo_a_groups = n_groups
    return _FakeWoA(
        torch.zeros(
            wo_a_groups, o_lora_rank, n_groups * head_dim, dtype=torch.bfloat16
        )
    )


def test_bf16_fallback_used_without_deep_gemm(monkeypatch):
    """Without DeepGEMM the BF16 grouped-GEMM fallback must run."""
    monkeypatch.setattr(
        o_proj.current_platform, "support_deep_gemm", classmethod(lambda cls: False)
    )
    n_groups, heads_per_group, head_dim, o_lora_rank = 2, 4, 8, 5
    o = torch.randn(3, n_groups * heads_per_group, head_dim, dtype=torch.bfloat16)
    wo_a = _make_wo_a(
        n_groups, o_lora_rank, head_dim, wo_a_groups=heads_per_group
    )
    positions = torch.arange(3)
    cos_sin_cache = torch.randn(8, 4, dtype=torch.float32)

    seen = {}

    def fake_wo_b(z: torch.Tensor) -> torch.Tensor:
        seen["z"] = z
        return z

    out = o_proj.deep_gemm_fp8_o_proj(
        o,
        positions,
        cos_sin_cache,
        wo_a,
        fake_wo_b,
        n_groups=n_groups,
        heads_per_group=heads_per_group,
        nope_dim=4,
        rope_dim=4,
        o_lora_rank=o_lora_rank,
        einsum_recipe=(1, 1, 128),
        tma_aligned_scales=False,
    )

    # wo_a_groups = (num_heads * head_dim) // (n_groups * head_dim)
    #             = heads_per_group. The einsum yields
    # [num_tokens, wo_a_groups, o_lora_rank], flattened by wo_b.
    assert out.shape == (3, heads_per_group * o_lora_rank)
    assert "z" in seen


def test_quantized_activation_input_is_used_directly(monkeypatch):
    """A QuantizedActivation input must bypass the rotation/cast path."""
    monkeypatch.setattr(
        o_proj.current_platform, "support_deep_gemm", classmethod(lambda cls: True)
    )
    n_groups, heads_per_group, head_dim, o_lora_rank = 2, 4, 8, 5
    num_tokens = 3

    quant = QuantizedActivation(
        data=torch.zeros(num_tokens, n_groups, 8, dtype=torch.float8_e4m3fn),
        scale=torch.zeros(num_tokens, n_groups, 2, dtype=torch.int32),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((num_tokens, n_groups, 8)),
        quant_key=kFp8Dynamic128Sym,
    )

    class _Fp8WoA(_FakeWoA):
        def __init__(self):
            super().__init__(torch.zeros(n_groups, o_lora_rank, n_groups * head_dim))
            self.weight_scale = torch.ones(n_groups, o_lora_rank, 1)

    wo_a = _Fp8WoA()

    # If the QuantizedActivation branch is taken, the input is sliced
    # directly and no inverse-RoPE kernel is invoked.
    called = []

    def _fake_fp8_einsum(_eqn, _a, _b, out, recipe=None):
        out.zero_()

    monkeypatch.setattr(o_proj, "fp8_einsum", _fake_fp8_einsum)
    monkeypatch.setattr(
        o_proj,
        "fused_inv_rope_fp8_quant",
        lambda *a, **k: called.append(1) or (torch.zeros(1), torch.zeros(1)),
    )

    def fake_wo_b(z: torch.Tensor) -> torch.Tensor:
        return z

    out = o_proj.deep_gemm_fp8_o_proj(
        quant,
        torch.arange(num_tokens),
        torch.randn(8, 4, dtype=torch.float32),
        wo_a,
        fake_wo_b,
        n_groups=n_groups,
        heads_per_group=heads_per_group,
        nope_dim=4,
        rope_dim=4,
        o_lora_rank=o_lora_rank,
        einsum_recipe=(1, 1, 128),
        tma_aligned_scales=False,
    )

    assert not called, "QuantizedActivation input must not be re-rotated"
    assert out.shape == (num_tokens, n_groups * o_lora_rank)


@pytest.mark.parametrize("n_groups,heads_per_group", [(1, 1), (2, 8), (4, 16)])
def test_bf16_fallback_validates_shapes(n_groups, heads_per_group):
    """The BF16 fallback must reject a head count that does not match."""
    head_dim, o_lora_rank = 8, 5
    # Wrong head count: one head too many for the declared group layout.
    o = torch.randn(2, n_groups * heads_per_group + 1, head_dim, dtype=torch.bfloat16)
    wo_a = _make_wo_a(n_groups, o_lora_rank, head_dim)

    with pytest.raises(ValueError):
        o_proj.inv_rope_bf16_o_proj(
            o,
            torch.arange(2),
            torch.randn(8, 4, dtype=torch.float32),
            wo_a,
            n_groups=n_groups,
            heads_per_group=heads_per_group,
            nope_dim=4,
            rope_dim=4,
            o_lora_rank=o_lora_rank,
        )


def test_fp8_weight_scale_prefers_inv_scale():
    """weight_scale_inv wins over weight_scale when both are present."""
    both = torch.nn.Module()
    both.weight_scale = torch.ones(1)
    both.weight_scale_inv = torch.zeros(1)
    assert torch.equal(o_proj.get_fp8_weight_scale(both), both.weight_scale_inv)

    only_scale = torch.nn.Module()
    only_scale.weight_scale = torch.ones(1)
    assert torch.equal(o_proj.get_fp8_weight_scale(only_scale), torch.ones(1))

    assert o_proj.get_fp8_weight_scale(torch.nn.Module()) is None


def test_maybe_unpack_linear_output_unwraps_tuple():
    assert o_proj.maybe_unpack_linear_output((torch.ones(2), None)).shape == (2,)
    assert o_proj.maybe_unpack_linear_output(torch.ones(3)).shape == (3,)
