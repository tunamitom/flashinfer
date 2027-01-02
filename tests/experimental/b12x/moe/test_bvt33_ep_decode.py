# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Expert-parallel Regime-0 decode: remote-route compaction and planner arm selection."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("cutlass")

from b12x.moe._shared.p8.bvt33.ops import N32K64_RATE_SB_BYTES
from b12x.moe._shared.p8.bvt33.runtime import (
    Bvt33Pair8kNativeTPMoE,
    bvt33_capacity_scratch_nbytes,
)

HIDDEN, INTER, EXPERTS, TOPK = 512, 1024, 20, 16
RATES = (1, 3, 5, 6, 7)


def _is_sm12x() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12


def _runtime(*, ep_decode: bool, activation: str = "situ", **overrides):
    from b12x.moe._shared.p8.bvt33.lut import build_canonical_hyb8k_d2_u16

    torch.manual_seed(7)
    rates = [RATES[e % len(RATES)] for e in range(EXPERTS)]

    def codes(rows: int, cols: int):
        sizes = [(rows // 32) * (cols // 64) * N32K64_RATE_SB_BYTES[r] for r in rates]
        offsets = [sum(sizes[:i]) for i in range(EXPERTS)]
        return torch.randint(0, 256, (sum(sizes),), dtype=torch.uint8), torch.tensor(offsets)

    w1_codes, w1_offsets = codes(2 * INTER, HIDDEN)
    w2_codes, w2_offsets = codes(HIDDEN, INTER)
    tensors = {
        "w1_codes": w1_codes,
        "w1_expert_offsets": w1_offsets,
        "w1_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w1_row_scales": torch.full((EXPERTS, 2 * INTER), 0.01, dtype=torch.float16),
        "w2_codes": w2_codes,
        "w2_expert_offsets": w2_offsets,
        "w2_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w2_row_scales": torch.full((EXPERTS, HIDDEN), 0.01, dtype=torch.float16),
        "codebook_lut_u16": torch.from_numpy(build_canonical_hyb8k_d2_u16().copy()),
    }
    meta = {
        "codebook": "bvt33-pair8k-e4m3",
        "alphabet": "e4m3",
        "tile_layout": "hyb_n32k64",
        "sign_xor_mode": "hash_msb_d2",
        "rate_ids": "[0, 1, 3, 5, 6, 7]",
        "rate_k_step": "[3, 4, 5, 6, 7, 8]",
        "rate_s_bits": "[11, 11, 11, 10, 9, 8]",
        "gated": "1",
        "activation": activation,
        "apply_h128_in": "1",
        "apply_h128_mid": "1",
        "num_experts": str(EXPERTS),
    }
    kwargs = dict(regime0_max_r=96, use_noalloc=True, gated=True, swiglu_limit=0.0)
    kwargs.update(overrides)
    return Bvt33Pair8kNativeTPMoE(
        tensors, meta, layer=0, tp_rank=0, world_size=2, device=torch.device("cuda:0"),
        topk=TOPK, hidden=HIDDEN, intermediate=INTER, activation=activation,
        ep_decode=ep_decode, **kwargs,
    )


def _routes(name: str) -> torch.Tensor:
    remote = torch.full((6, TOPK), -1)
    if name == "no_local":
        return remote[:1]
    if name == "one_local":
        remote[0, 15] = EXPERTS - 1
        return remote[:1]
    if name == "first_token_empty":
        remote[1, :4] = torch.tensor([0, 3, 5, 7])
        return remote[:2]
    if name == "all_local":
        return torch.arange(6 * TOPK).view(6, TOPK) % EXPERTS
    generator = torch.Generator().manual_seed(3)
    for row in remote:
        slots = torch.randperm(TOPK, generator=generator)[:4]
        row[slots] = torch.randperm(EXPERTS, generator=generator)[:4]
    return remote


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
@pytest.mark.parametrize("activation", ["situ", "silu"])
def test_ep_decode_matches_per_route_decode_cuda(activation: str):
    device = torch.device("cuda:0")
    ep = _runtime(ep_decode=True, activation=activation)
    stock = _runtime(ep_decode=False, activation=activation)
    for name in ("no_local", "one_local", "first_token_empty", "all_local", "quarter_local"):
        ids = _routes(name).int().to(device)
        tokens = ids.shape[0]
        generator = torch.Generator(device).manual_seed(tokens)
        x = torch.randn(tokens, HIDDEN, device=device, generator=generator).bfloat16()
        weights = torch.rand(tokens, TOPK, device=device, generator=generator)
        outputs = []
        for runtime in (ep, ep, stock):
            out = torch.full((tokens, HIDDEN), float("nan"), dtype=torch.bfloat16, device=device)
            # NaN bytes in an exact-size arena expose stale reads.
            scratch = torch.full(
                (bvt33_capacity_scratch_nbytes(runtime.program_spec, tokens),),
                0xFF, dtype=torch.uint8, device=device,
            )
            runtime(x, weights, ids, out, scratch=scratch)
            torch.cuda.synchronize()
            outputs.append(out.double())
        first, second, reference = outputs
        assert torch.equal(first, second), name
        assert torch.isfinite(first).all(), name
        if name == "no_local":
            assert not first.any()
        else:
            assert (first - reference).norm() <= 3e-3 * reference.norm(), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Runtime construction needs a GPU")
@pytest.mark.parametrize("overrides", [dict(use_noalloc=False)])
def test_ep_decode_rejects_unsupported_settings(overrides):
    with pytest.raises((ValueError, NotImplementedError)):
        _runtime(ep_decode=True, **overrides)


def test_ep_decode_planner_keeps_recipe_thresholds():
    tuning = pytest.importorskip("b12x.moe._shared.p8.bvt33.tuning")
    from types import SimpleNamespace

    device = SimpleNamespace(compute_capability=(12, 0), sm_count=188)
    for tokens in (1, 3, 6, 8, 16, 512, 7680):
        query = tuning.Bvt33Query(
            backend=tuning.BVT33_BACKEND, package="p", options="o", num_experts=224,
            hidden_size=3584, intermediate_size=1024, top_k=16, num_tokens=tokens,
            tile_layout="hyb_n32k64", regime0_max_r=96, m16_w1_8w_min_m=1,
            m16_w1_4w_min_m=256, ep_decode=True,
        )
        assert tuning._bvt33_default_config(query, device).arm == "auto"
        space = tuning._bvt33_parameter_space(query, device)
        assert {config["arm"] for config in space.configurations()} == {"auto"}
