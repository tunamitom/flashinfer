# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small-batch BVT v4 (``hyb_n32k64``) decode kernels for expert-parallel ranks.

An expert-parallel rank receives every token's full top-k route list, with remote routes
marked ``-1``. The grid of a captured CUDA graph is fixed, so the host cannot size it from
the number of local routes. These kernels launch one occupancy-sized wave, count the local
routes on the device, and divide only the local work among the CTAs:

- ``Bvt33EpDecW1Kernel`` computes gate and up rows as separate work units and raises the
  K split while the units still fit in the wave. It writes scaled FP32 partial sums.
- ``Bvt33EpDecW2Kernel`` derives the same split from the same route list, sums the partials,
  applies the gated activation and the H128 rotation, and writes FP16 per-route outputs.

Each CTA strides through the work units by the grid size, so the codebook stays in shared
memory when the work exceeds one wave. Outputs of ``-1`` routes are not written; the top-k
reducer skips them.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, Uint32, Uint64, dsl_user_op

from b12x._lib.intrinsics.memory import shared_ptr_to_u32
from b12x.moe._shared.p8.bvt32.ops import (
    b3_fabs_f32,
    b3_fmax_f32,
    b3_had128_warp4,
    b3_k32_perm_warp4,
    b3_ld_cs_v4_f32,
    b3_ld_nc_f16_as_f32,
    b3_ld_nc_i32,
    b3_ld_nc_i64,
    b3_ld_nc_u32,
    b3_ld_nc_u8,
    b3_ld_shared_f32,
    b3_ld_shared_i32,
    b3_ld_shared_u32,
    b3_pack_f32x2_to_h2_sat,
    b3_pow2_ceil_ue8m0,
    b3_shfl_xor_f32,
    b3_st_global_f16_from_f32,
    b3_st_global_f32,
    b3_st_shared_f32,
    b3_st_shared_i32,
    b3_st_shared_u32,
)
from b12x.moe._shared.p8.bvt33.kernels_decode import _align4_u32
from b12x.moe._shared.p8.bvt33.n32k64_decode import (
    N32K64_DEFAULT_SBITS_PACKED,
    _n32k64_dec_dispatch,
)
from b12x.moe._shared.p8.bvt33.ops import (
    _p8k_sb_bytes_dyn,
    b3_act_gated,
    b33_ld_nc_v4_u32,
    b33_st_shared_v4_u32,
    b33_ue8m0_to_f32,
    bvt33_load_codebook_smem_v4_n,
)

EP_MAX_ROUTES = 128
EP_CTAS_PER_SM = 4
EP_MAX_SPLIT = 4
_SEL_U32 = 8


@dsl_user_op
def _ballot_u32(flag: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(flag).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; setp.ne.s32 p, $1, 0; vote.sync.ballot.b32 $0, p, 0xffffffff; }",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _popc_u32(v: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(v).ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _ep_scan_routes(
    ids_i64: Int64, n_routes: Int32, experts: cutlass.Constexpr[int], tid: Int32, s_sel: Uint32
):
    """Load one route per thread and publish a validity mask per warp. Sync before counting."""
    eid = Int32(-1)
    if tid < Int32(EP_MAX_ROUTES):
        if tid < n_routes:
            eid = b3_ld_nc_i32(ids_i64 + Int64(tid) * Int64(4))
            if eid >= Int32(experts):
                eid = Int32(-1)
        flag = Int32(1) if eid >= Int32(0) else Int32(0)
        mask = _ballot_u32(flag)
        if (tid & Int32(31)) == Int32(0):
            b3_st_shared_u32(s_sel + Uint32((tid >> Int32(5)) << Int32(2)), mask)
    return eid


@cute.jit
def _ep_rank_routes(eid: Int32, tid: Int32, s_sel: Uint32):
    """Return (local route count, this thread's rank among local routes or -1)."""
    m0 = b3_ld_shared_u32(s_sel)
    m1 = b3_ld_shared_u32(s_sel + Uint32(4))
    m2 = b3_ld_shared_u32(s_sel + Uint32(8))
    m3 = b3_ld_shared_u32(s_sel + Uint32(12))
    c0 = _popc_u32(m0)
    c1 = c0 + _popc_u32(m1)
    c2 = c1 + _popc_u32(m2)
    n_act = c2 + _popc_u32(m3)
    rank = Int32(-1)
    if eid >= Int32(0):
        w = tid >> Int32(5)
        below = (Uint32(1) << Uint32(tid & Int32(31))) - Uint32(1)
        pre = Int32(0)
        mine = m0
        if w == Int32(1):
            pre = c0
            mine = m1
        if w == Int32(2):
            pre = c1
            mine = m2
        if w == Int32(3):
            pre = c2
            mine = m3
        rank = pre + _popc_u32(mine & below)
    return n_act, rank


@cute.jit
def _ep_split(n_act: Int32, units: cutlass.Constexpr[int], grid: Int32, max_split: Int32):
    """Largest power-of-two K split whose units still fit in one wave."""
    s = Int32(1)
    while (s < max_split) and (n_act * Int32(units) * s * Int32(2) <= grid):
        s = s * Int32(2)
    return s


def ep_partial_nbytes(routes: int, inter: int, max_grid: int = 192 * EP_CTAS_PER_SM) -> int:
    """Bytes of the W1 partial-sum buffer. A K split above one only happens when it fits in one wave."""
    rows = max(min(int(routes), EP_MAX_ROUTES), int(max_grid) // (2 * int(inter) // 32))
    return rows * 2 * int(inter) * 4


def ep_w1_smem_u32(hidden: int, lut_entries: int, warps: int) -> int:
    return (
        int(hidden) // 4
        + _align4_u32((int(hidden) // 32 + 3) // 4)
        + 32 * int(warps)
        + _SEL_U32
        + int(lut_entries) // 2
    )


def ep_w2_smem_u32(inter: int, lut_entries: int, warps: int) -> int:
    return int(inter) // 2 + 32 * int(warps) + _SEL_U32 + int(lut_entries) // 2


class Bvt33EpDecW1Kernel:
    """Gate/up rows of the local routes -> scaled FP32 partial sums ``[rank, split, 2 * inter]``."""

    def __init__(
        self,
        *,
        experts: int,
        topk: int,
        hidden: int,
        inter: int,
        warps: int = 8,
        n32_per_cta: int = 1,
        lut_entries: int = 4096,
        sign_xor_mode: str = "hash_msb_d2",
        rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
        use_pdl: bool = True,
        max_rregcount: int = 64,
    ):
        if inter % 32 or hidden % 128 or warps % n32_per_cta or (2 * inter // 32) % n32_per_cta:
            raise ValueError("unsupported Bvt33EpDecW1Kernel shape")
        self.experts = int(experts)
        self.topk = int(topk)
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.warps = int(warps)
        self.n32_per_cta = int(n32_per_cta)
        self.lut_entries = int(lut_entries)
        self.sign_xor_mode = str(sign_xor_mode)
        self.rate_s_bits_packed = int(rate_s_bits_packed)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)
        self.units = 2 * self.inter // 32 // self.n32_per_cta

    @cute.jit
    def __call__(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        scale_flat_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        d_gu_ptr: cute.Pointer,
        n_routes: Int32,
        grid: Int32,
        max_split: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w1_codes_ptr,
            w1_offs_ptr,
            w1_rates_ptr,
            w1_scales_ptr,
            lut_ptr,
            packed_a_ptr,
            scale_flat_ptr,
            topk_ids_ptr,
            d_gu_ptr,
            n_routes,
            grid,
            max_split,
        ).launch(grid=(grid, 1, 1), block=(32 * self.warps, 1, 1), stream=stream, use_pdl=self.use_pdl)

    @cute.kernel
    def kernel(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        scale_flat_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        d_gu_ptr: cute.Pointer,
        n_routes: Int32,
        grid: Int32,
        max_split: Int32,
    ):
        nthr = 32 * self.warps
        wk_n = self.warps // self.n32_per_cta
        x_u32 = self.hidden // 4
        sf_u32 = (self.hidden // 32 + 3) // 4
        smem = cute.arch.alloc_smem(
            Uint32, ep_w1_smem_u32(self.hidden, self.lut_entries, self.warps), alignment=16
        )
        s_x = shared_ptr_to_u32(smem)
        s_sf = s_x + Uint32(x_u32 * 4)
        s_part = s_sf + Uint32(_align4_u32(sf_u32) * 4)
        s_sel = s_part + Uint32(nthr * 4)
        s_pair = s_sel + Uint32(_SEL_U32 * 4)

        bidx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        r_in_8 = lane >> Int32(2)
        t_in_4 = lane & Int32(3)
        n_sub = warp // Int32(wk_n)
        w_k = warp - n_sub * Int32(wk_n)

        # The codebook and the route list predate the preceding kernel, which triggers this launch only
        # after its own wait, so both are read before waiting for its output.
        bvt33_load_codebook_smem_v4_n(s_pair, lut_ptr, Int32(0), tid, nthr, self.lut_entries)
        my_eid = _ep_scan_routes(Int64(topk_ids_ptr.toint()), n_routes, self.experts, tid, s_sel)
        cute.arch.sync_threads()
        n_act, rank = _ep_rank_routes(my_eid, tid, s_sel)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        split = _ep_split(n_act, self.units, grid, max_split)
        per_route = Int32(self.units) * split
        n_units = n_act * per_route
        unit = Int32(bidx)
        cur = Int32(-1)
        eid = Int32(0)
        rate = Int32(0)
        while unit < n_units:
            a = unit // per_route
            rem = unit - a * per_route
            if a != cur:
                cute.arch.sync_threads()
                if rank == a:
                    b3_st_shared_i32(s_sel + Uint32(16), tid)
                    b3_st_shared_i32(s_sel + Uint32(20), my_eid)
                cute.arch.sync_threads()
                tok = b3_ld_shared_i32(s_sel + Uint32(16)) // Int32(self.topk)
                eid = b3_ld_shared_i32(s_sel + Uint32(20))
                rate = Int32(b3_ld_nc_u8(Int64(w1_rates_ptr.toint()) + Int64(eid)))
                a_base = Int64(packed_a_ptr.toint()) + Int64(tok) * Int64(self.hidden)
                sf_base = Int64(scale_flat_ptr.toint()) + Int64(tok) * Int64(self.hidden // 32)
                n_v4 = self.hidden // 16
                for it in cutlass.range_constexpr((n_v4 + nthr - 1) // nthr):
                    i = Int32(it * nthr) + tid
                    if i < Int32(n_v4):
                        q0, q1, q2, q3 = b33_ld_nc_v4_u32(a_base + Int64(i) * Int64(16))
                        b33_st_shared_v4_u32(s_x + Uint32(i << Int32(4)), q0, q1, q2, q3)
                if tid < Int32(sf_u32):
                    b3_st_shared_u32(
                        s_sf + Uint32(tid << Int32(2)),
                        b3_ld_nc_u32(sf_base + Int64(tid) * Int64(4)),
                    )
                cute.arch.sync_threads()
                cur = a
            kz = rem // Int32(self.units)
            n32_0 = (rem - kz * Int32(self.units)) * Int32(self.n32_per_cta)
            n_k64 = Int32((self.hidden + 63) // 64)
            base = (
                Int64(w1_codes_ptr.toint())
                + b3_ld_nc_i64(Int64(w1_offs_ptr.toint()) + Int64(eid) * Int64(8))
                + Int64(n32_0 + n_sub) * (Int64(n_k64) * _p8k_sb_bytes_dyn(rate))
            )
            a0, a1, a2, a3 = _n32k64_dec_dispatch(
                base,
                s_x,
                s_sf,
                s_pair,
                kz * Int32(wk_n) + w_k,
                Int32(wk_n) * split,
                n_k64,
                Int32(self.hidden // 32),
                lane,
                rate,
                Uint64(0),
                True,
                self.lut_entries,
                self.sign_xor_mode,
                False,
                rate_s_bits_packed=self.rate_s_bits_packed,
            )
            a0 = a0 + b3_shfl_xor_f32(a0, 1)
            a0 = a0 + b3_shfl_xor_f32(a0, 2)
            a1 = a1 + b3_shfl_xor_f32(a1, 1)
            a1 = a1 + b3_shfl_xor_f32(a1, 2)
            a2 = a2 + b3_shfl_xor_f32(a2, 1)
            a2 = a2 + b3_shfl_xor_f32(a2, 2)
            a3 = a3 + b3_shfl_xor_f32(a3, 1)
            a3 = a3 + b3_shfl_xor_f32(a3, 2)
            if t_in_4 == Int32(0):
                sp = s_part + Uint32((warp * Int32(32) + r_in_8) << Int32(2))
                b3_st_shared_f32(sp, a0)
                b3_st_shared_f32(sp + Uint32(32), a1)
                b3_st_shared_f32(sp + Uint32(64), a2)
                b3_st_shared_f32(sp + Uint32(96), a3)
            cute.arch.sync_threads()
            if tid < Int32(32 * self.n32_per_cta):
                sub = tid >> Int32(5)
                v = Float32(0.0)
                for j in cutlass.range_constexpr(wk_n):
                    v = v + b3_ld_shared_f32(
                        s_part
                        + Uint32(((sub * Int32(wk_n) + Int32(j)) * Int32(32) + lane) << Int32(2))
                    )
                col = (n32_0 + sub) * Int32(32) + lane
                rs = b3_ld_nc_f16_as_f32(
                    Int64(w1_scales_ptr.toint())
                    + (Int64(eid) * Int64(2 * self.inter) + Int64(col)) * Int64(2)
                )
                b3_st_global_f32(
                    Int64(d_gu_ptr.toint())
                    + (Int64(a * split + kz) * Int64(2 * self.inter) + Int64(col)) * Int64(4),
                    v * rs,
                )
            cute.arch.sync_threads()
            unit = unit + grid
        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class Bvt33EpDecW2Kernel:
    """Partial sums -> activation -> H128 -> W2 rows of the local routes -> FP16 per-route output."""

    def __init__(
        self,
        *,
        experts: int,
        hidden: int,
        inter: int,
        w1_units: int,
        warps: int = 8,
        n_tile: int = 64,
        apply_h128: bool = True,
        activation: str = "silu",
        clamp_scale: float = 0.0,
        lut_entries: int = 4096,
        sign_xor_mode: str = "hash_msb_d2",
        rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
        use_pdl: bool = True,
        max_rregcount: int = 64,
    ):
        if inter % (128 * warps) or hidden % n_tile or n_tile not in (32, 64) or warps % (n_tile // 32):
            raise ValueError("unsupported Bvt33EpDecW2Kernel shape")
        self.experts = int(experts)
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.w1_units = int(w1_units)
        self.warps = int(warps)
        self.n_tile = int(n_tile)
        self.apply_h128 = bool(apply_h128)
        self.activation = str(activation)
        self.clamp_scale = float(clamp_scale)
        self.lut_entries = int(lut_entries)
        self.sign_xor_mode = str(sign_xor_mode)
        self.rate_s_bits_packed = int(rate_s_bits_packed)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)
        self.units = self.hidden // self.n_tile

    @cute.jit
    def __call__(
        self,
        w2_codes_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        d_gu_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        routes_out_ptr: cute.Pointer,
        n_routes: Int32,
        grid: Int32,
        w1_grid: Int32,
        max_split: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w2_codes_ptr,
            w2_offs_ptr,
            w2_rates_ptr,
            w2_scales_ptr,
            lut_ptr,
            d_gu_ptr,
            topk_ids_ptr,
            routes_out_ptr,
            n_routes,
            grid,
            w1_grid,
            max_split,
        ).launch(grid=(grid, 1, 1), block=(32 * self.warps, 1, 1), stream=stream, use_pdl=self.use_pdl)

    @cute.kernel
    def kernel(
        self,
        w2_codes_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        d_gu_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        routes_out_ptr: cute.Pointer,
        n_routes: Int32,
        grid: Int32,
        w1_grid: Int32,
        max_split: Int32,
    ):
        nthr = 32 * self.warps
        nsub = self.n_tile // 32
        wk_n = self.warps // nsub
        n_blk = self.inter // (128 * self.warps)
        smem = cute.arch.alloc_smem(
            Uint32, ep_w2_smem_u32(self.inter, self.lut_entries, self.warps), alignment=16
        )
        s_x = shared_ptr_to_u32(smem)
        s_part = s_x + Uint32((self.inter // 2) * 4)
        s_sel = s_part + Uint32(nthr * 4)
        s_pair = s_sel + Uint32(_SEL_U32 * 4)

        bidx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        r_in_8 = lane >> Int32(2)
        t_in_4 = lane & Int32(3)
        n_sub = warp // Int32(wk_n)
        w_k = warp - n_sub * Int32(wk_n)

        # The codebook and the route list predate the preceding kernel, which triggers this launch only
        # after its own wait, so both are read before waiting for its output.
        bvt33_load_codebook_smem_v4_n(s_pair, lut_ptr, Int32(0), tid, nthr, self.lut_entries)
        my_eid = _ep_scan_routes(Int64(topk_ids_ptr.toint()), n_routes, self.experts, tid, s_sel)
        cute.arch.sync_threads()
        n_act, rank = _ep_rank_routes(my_eid, tid, s_sel)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        split = _ep_split(n_act, self.w1_units, w1_grid, max_split)
        n_units = n_act * Int32(self.units)
        unit = Int32(bidx)
        cur = Int32(-1)
        route = Int32(0)
        eid = Int32(0)
        rate = Int32(0)
        s_act = Float32(1.0)
        while unit < n_units:
            a = unit // Int32(self.units)
            tile = unit - a * Int32(self.units)
            if a != cur:
                cute.arch.sync_threads()
                if rank == a:
                    b3_st_shared_i32(s_sel + Uint32(16), tid)
                    b3_st_shared_i32(s_sel + Uint32(20), my_eid)
                vals = []
                amax = Float32(0.0)
                for b in cutlass.range_constexpr(n_blk):
                    col = ((warp + Int32(b * self.warps)) << Int32(7)) + (lane << Int32(2))
                    g0 = Float32(0.0)
                    g1 = Float32(0.0)
                    g2 = Float32(0.0)
                    g3 = Float32(0.0)
                    u0 = Float32(0.0)
                    u1 = Float32(0.0)
                    u2 = Float32(0.0)
                    u3 = Float32(0.0)
                    z = Int32(0)
                    while z < split:
                        gp = Int64(d_gu_ptr.toint()) + (
                            Int64(a * split + z) * Int64(2 * self.inter) + Int64(col)
                        ) * Int64(4)
                        p0, p1, p2, p3 = b3_ld_cs_v4_f32(gp)
                        q0, q1, q2, q3 = b3_ld_cs_v4_f32(gp + Int64(self.inter * 4))
                        g0 = g0 + p0
                        g1 = g1 + p1
                        g2 = g2 + p2
                        g3 = g3 + p3
                        u0 = u0 + q0
                        u1 = u1 + q1
                        u2 = u2 + q2
                        u3 = u3 + q3
                        z = z + Int32(1)
                    v0 = b3_act_gated(g0, u0, self.activation, self.clamp_scale)
                    v1 = b3_act_gated(g1, u1, self.activation, self.clamp_scale)
                    v2 = b3_act_gated(g2, u2, self.activation, self.clamp_scale)
                    v3 = b3_act_gated(g3, u3, self.activation, self.clamp_scale)
                    amax = b3_fmax_f32(
                        amax,
                        b3_fmax_f32(
                            b3_fmax_f32(b3_fabs_f32(v0), b3_fabs_f32(v1)),
                            b3_fmax_f32(b3_fabs_f32(v2), b3_fabs_f32(v3)),
                        ),
                    )
                    if cutlass.const_expr(self.apply_h128):
                        v0, v1, v2, v3 = b3_had128_warp4(v0, v1, v2, v3, lane)
                    v0, v1, v2, v3 = b3_k32_perm_warp4(v0, v1, v2, v3, lane)
                    vals.append((col, v0, v1, v2, v3))
                for sh in (16, 8, 4, 2, 1):
                    amax = b3_fmax_f32(amax, b3_shfl_xor_f32(amax, sh))
                if lane == Int32(0):
                    b3_st_shared_f32(s_part + Uint32(warp << Int32(2)), amax)
                cute.arch.sync_threads()
                route = b3_ld_shared_i32(s_sel + Uint32(16))
                eid = b3_ld_shared_i32(s_sel + Uint32(20))
                rate = Int32(b3_ld_nc_u8(Int64(w2_rates_ptr.toint()) + Int64(eid)))
                raw = Float32(0.0)
                for j in cutlass.range_constexpr(self.warps):
                    raw = b3_fmax_f32(raw, b3_ld_shared_f32(s_part + Uint32(j * 4)))
                ue_act, inv_s = b3_pow2_ceil_ue8m0(raw * Float32(512.0))
                s_act = b33_ue8m0_to_f32(ue_act)
                for b in cutlass.range_constexpr(n_blk):
                    col, v0, v1, v2, v3 = vals[b]
                    b3_st_shared_u32(
                        s_x + Uint32(col << Int32(1)),
                        b3_pack_f32x2_to_h2_sat(v0 * inv_s, v1 * inv_s),
                    )
                    b3_st_shared_u32(
                        s_x + Uint32((col << Int32(1)) + Int32(4)),
                        b3_pack_f32x2_to_h2_sat(v2 * inv_s, v3 * inv_s),
                    )
                cute.arch.sync_threads()
                cur = a
            n_k64 = Int32((self.inter + 63) // 64)
            base = (
                Int64(w2_codes_ptr.toint())
                + b3_ld_nc_i64(Int64(w2_offs_ptr.toint()) + Int64(eid) * Int64(8))
                + Int64(tile * Int32(nsub) + n_sub) * (Int64(n_k64) * _p8k_sb_bytes_dyn(rate))
            )
            a0, a1, a2, a3 = _n32k64_dec_dispatch(
                base,
                s_x,
                s_x,
                s_pair,
                w_k,
                Int32(wk_n),
                n_k64,
                Int32(self.inter // 32),
                lane,
                rate,
                Uint64(0),
                True,
                self.lut_entries,
                self.sign_xor_mode,
                True,
                rate_s_bits_packed=self.rate_s_bits_packed,
            )
            a0 = a0 + b3_shfl_xor_f32(a0, 1)
            a0 = a0 + b3_shfl_xor_f32(a0, 2)
            a1 = a1 + b3_shfl_xor_f32(a1, 1)
            a1 = a1 + b3_shfl_xor_f32(a1, 2)
            a2 = a2 + b3_shfl_xor_f32(a2, 1)
            a2 = a2 + b3_shfl_xor_f32(a2, 2)
            a3 = a3 + b3_shfl_xor_f32(a3, 1)
            a3 = a3 + b3_shfl_xor_f32(a3, 2)
            if t_in_4 == Int32(0):
                sp = s_part + Uint32((warp * Int32(32) + r_in_8) << Int32(2))
                b3_st_shared_f32(sp, a0)
                b3_st_shared_f32(sp + Uint32(32), a1)
                b3_st_shared_f32(sp + Uint32(64), a2)
                b3_st_shared_f32(sp + Uint32(96), a3)
            cute.arch.sync_threads()
            if tid < Int32(self.n_tile):
                sub = tid >> Int32(5)
                v = Float32(0.0)
                for j in cutlass.range_constexpr(wk_n):
                    v = v + b3_ld_shared_f32(
                        s_part
                        + Uint32(((sub * Int32(wk_n) + Int32(j)) * Int32(32) + lane) << Int32(2))
                    )
                col = tile * Int32(self.n_tile) + tid
                rs = b3_ld_nc_f16_as_f32(
                    Int64(w2_scales_ptr.toint())
                    + (Int64(eid) * Int64(self.hidden) + Int64(col)) * Int64(2)
                )
                b3_st_global_f16_from_f32(
                    Int64(routes_out_ptr.toint())
                    + (Int64(route) * Int64(self.hidden) + Int64(col)) * Int64(2),
                    v * (rs * s_act),
                )
            cute.arch.sync_threads()
            unit = unit + grid
        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
