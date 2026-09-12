# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Pin the Triton kernel launch signatures of the DSv3.2 fused kernels.

The SM110 port merged two variants of
``vllm/models/deepseek_v32/common/kernels.py``: the branch's
``MLA_CACHE_NUM_BLOCKS`` bounds guard and upstream's
``SKIP_MLA_SCALE`` switch. Both are positional Triton parameters, so
a merge that reorders one without the other silently feeds the wrong
argument into the kernel - it compiles, and it corrupts every KV
write rather than failing.

These tests assert the launch arity and the positional order of the
parameters that were merged, so a future reorder fails here instead of
in the KV cache.
"""

import ast
from pathlib import Path

import pytest

KERNELS_SUBPATH = "vllm/models/deepseek_v32/common/kernels.py"
KERNELS = Path(__file__).resolve().parents[2] / KERNELS_SUBPATH


def _parse():
    return ast.parse(KERNELS.read_text())


def _kernel_params(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return [a.arg for a in node.args.args]
    raise AssertionError(f"kernel {name} not found")


def _launch(tree, name):
    """Return (positional_args, keyword_names) of the kernel launch."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if name in ast.unparse(node.func):
                pos = [ast.unparse(a) for a in node.args]
                kws = [
                    (kw.arg if kw.arg else "**" + ast.unparse(kw.value))
                    for kw in node.keywords
                ]
                return pos, kws
    raise AssertionError(f"launch of {name} not found")


@pytest.mark.parametrize(
    "name",
    [
        "_fused_norm_rope_kernel",
        "_fused_q_kernel",
        "_fused_eh_norm_kernel",
        "_fp8_quant_and_cache_write",
    ],
)
def test_launch_arity_matches_kernel_signature(name):
    """Every launch must supply every kernel parameter exactly once."""
    tree = _parse()
    params = _kernel_params(tree, name)
    pos, kws = _launch(tree, name)

    # A keyword argument named "**x" is a **kwargs splat; it covers
    # exactly one parameter (USE_PDL) in these kernels.
    splats = [k for k in kws if k.startswith("**")]
    named = {k for k in kws if not k.startswith("**")}
    # num_warps is a Triton launch option, not a kernel parameter.
    named.discard("num_warps")

    assert len(pos) + len(named) + len(splats) == len(params), (
        f"{name}: {len(pos)} positional + {len(named)} keyword "
        f"!= {len(params)} parameters"
    )
    # Every named keyword must be a real parameter.
    for k in named:
        assert k in params, f"{name}: unknown keyword argument {k}"


def test_mla_cache_params_are_in_launch_order():
    """The merged MLA cache parameters must stay in launch order.

    ``MLA_CACHE_FP8``, ``MLA_CACHE_NUM_BLOCKS`` (the SM110 bounds
    guard) and ``SKIP_MLA_SCALE`` (upstream) are all positional. The
    SM110 guard compares a block index against the allocated block
    count, and the FP8 flag selects the scaling path, so swapping them
    would guard against the wrong count and scale the wrong way.
    """
    tree = _parse()
    params = _kernel_params(tree, "_fused_norm_rope_kernel")
    pos, _ = _launch(tree, "_fused_norm_rope_kernel")

    expected = ["MLA_CACHE_FP8", "MLA_CACHE_NUM_BLOCKS", "SKIP_MLA_SCALE"]
    idx = [params.index(p) for p in expected]
    assert idx == sorted(idx), (
        f"kernel parameter order is wrong: {expected} at positions {idx}"
    )

    # And the call site must supply them in that same order.
    call_idx = [params.index(p) for p in expected]
    supplied = [pos[i] for i in call_idx]
    assert supplied[0] == "mla_cache_fp8", f"MLA_CACHE_FP8 got {supplied[0]}"
    assert "shape[0]" in supplied[1], f"MLA_CACHE_NUM_BLOCKS got {supplied[1]}"
    assert "skip_scale" in supplied[2], f"SKIP_MLA_SCALE got {supplied[2]}"


def test_mla_bounds_guard_uses_num_blocks():
    """The bounds guard must compare against MLA_CACHE_NUM_BLOCKS."""
    tree = _parse()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_fused_norm_rope_kernel":
            body = ast.unparse(node)
            break
    else:
        raise AssertionError("kernel not found")

    assert "mla_in_cache = mla_block_idx < MLA_CACHE_NUM_BLOCKS" in body
    # Every MLA cache store must be masked by it.
    assert "mask=mla_in_cache" in body


def test_indexer_bounds_guard_uses_num_blocks():
    """The indexer cache write must be guarded by the block count."""
    tree = _parse()
    helper = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "_fp8_quant_and_cache_write"
        ):
            helper = ast.unparse(node)
            break
    assert helper is not None, "helper not found"

    # The helper compares the block index against the allocated block
    # count and masks both the value and the scale store with it.
    assert "in_cache = block_idx < num_cache_blocks" in helper
    assert "mask=mask & in_cache" in helper
    assert "mask=in_cache" in helper

    # And the kernel passes INDEXER_CACHE_NUM_BLOCKS into it.
    kernel = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "_fused_norm_rope_kernel"
        ):
            kernel = ast.unparse(node)
            break
    assert kernel is not None, "kernel not found"
    assert "INDEXER_CACHE_NUM_BLOCKS" in kernel
