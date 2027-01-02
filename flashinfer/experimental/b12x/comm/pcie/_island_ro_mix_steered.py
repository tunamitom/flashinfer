# SPDX-License-Identifier: Apache-2.0
"""Zero-fence Lamport IslandRO AllReduce + Rank-1 WARMIND DUO Steering + ResidualStream.mix (width=7168)."""

from __future__ import annotations

from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.memory import ld_global_v4_u32, st_global_v4_u32
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import (
    cuda_device_context,
    cuda_stream_from_int_or_current,
    cuda_stream_to_int,
    current_cuda_stream,
    require_min_compute_sms,
)
from b12x._lib.utils.pointers import make_ptr

from ._cute_intrinsics import pack_f32x2_to_bf16x2, unpack_bf16x2
from ._island_rs_cute import (
    _ISLAND_SIZE,
    _MAX_WORLD_SIZE,
    _add_rn_f32,
    _div_full_f32,
    _fma_rn_f32,
    _mul_rn_f32,
    _pair_tree_dot_fma_f32,
    _triton_rsqrt_7168,
)
from ._island_v4_mix import (
    _even_odd_sum_f32,
    _max_f32,
    _neg_f32,
    _sub_rn_f32,
    _tree_max_f32,
    _triton_bfly_reduce1_warps,
    _triton_bfly_reduce2_warps,
    _triton_exp_f32,
)
from ._island_ro_cute import (
    _device_index_context_key,
    _island_ro_push_full_to_final,
    _resolve_island_ro_grid,
    _ro_enter_slot,
    _ro_exit_slot,
    _slab_ptrs_arg,
    _validate_device_index,
    _wait_v4_nonzero_and_zero,
)


class _IslandROMix7168SteeredLaunch:
    """Fused TP16 Zero-Fence Lamport IslandRO AllReduce (+ optional addend) on CTAs [0..ab-1]
    with CONCURRENT committed-block AttnRes mixing on CTAs [ab..ab+rows-1], consuming
    `final_off` directly via per-vector zero-sentinel polling (bit-exact with Triton _reduced_mix)."""

    def __init__(
        self,
        rank: int,
        rows: int,
        active_blocks: int,
        sources: int,
        write: int,
        mode: int,
        aux: bool,
        has_addend: bool,
        epi_ctas: int | None = None,
        *,
        world_size: int = 16,
    ) -> None:
        if mode not in (1, 2):
            raise ValueError(
                f"IslandRO mix7168 requires mode in (1=ADD, 2=REPLACE), got {mode}"
            )
        self._rank = int(rank)
        self._island = self._rank // _ISLAND_SIZE
        self._lane = self._rank % _ISLAND_SIZE
        self._num_islands = int(world_size) // _ISLAND_SIZE
        self._rows = int(rows)
        self._ab = int(active_blocks)
        self._epi_ctas = min(self._rows, 32) if epi_ctas is None else int(epi_ctas)
        self._sources = int(sources)
        self._write = int(write)
        self._mode = int(mode)
        self._aux = bool(aux)
        self._has_addend = bool(has_addend)
        self._tile = 2 if self._sources <= 1 else 4
        self._warps = 4 if self._sources <= 1 else 8
        self._m_threads = self._warps * 32
        self._segs = 8192 // (self._m_threads * 8)
        self._nelem = self._segs * 8
        self._nwords = self._segs * 4

    @cute.jit
    def __call__(
        self,
        s0: cute.Pointer,
        s1: cute.Pointer,
        s2: cute.Pointer,
        s3: cute.Pointer,
        s4: cute.Pointer,
        s5: cute.Pointer,
        s6: cute.Pointer,
        s7: cute.Pointer,
        s8: cute.Pointer,
        s9: cute.Pointer,
        s10: cute.Pointer,
        s11: cute.Pointer,
        s12: cute.Pointer,
        s13: cute.Pointer,
        s14: cute.Pointer,
        s15: cute.Pointer,
        inp: cute.Pointer,
        addend: cute.Pointer,
        pref: cute.Pointer,
        blocks_t: cute.Pointer,
        score: cute.Pointer,
        norm: cute.Pointer,
        out: cute.Pointer,
        mix_out: cute.Pointer,
        steer_basis: cute.Pointer,
        steer_scale: cute.Pointer,
        ro_off: Int64,
        ro_slot_bytes: Int64,
        p_s: Int64,
        br_s: Int64,
        b_s: Int64,
        o_s: Int64,
        m_s: Int64,
        eps: Float32,
        oeps: Float32,
        steer_strength: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            s0,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6,
            s7,
            s8,
            s9,
            s10,
            s11,
            s12,
            s13,
            s14,
            s15,
            inp,
            addend,
            pref,
            blocks_t,
            score,
            norm,
            out,
            mix_out,
            steer_basis,
            steer_scale,
            ro_off,
            ro_slot_bytes,
            p_s,
            br_s,
            b_s,
            o_s,
            m_s,
            eps,
            oeps,
            steer_strength,
        ).launch(
            grid=(self._ab + self._epi_ctas, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        s0: cute.Pointer,
        s1: cute.Pointer,
        s2: cute.Pointer,
        s3: cute.Pointer,
        s4: cute.Pointer,
        s5: cute.Pointer,
        s6: cute.Pointer,
        s7: cute.Pointer,
        s8: cute.Pointer,
        s9: cute.Pointer,
        s10: cute.Pointer,
        s11: cute.Pointer,
        s12: cute.Pointer,
        s13: cute.Pointer,
        s14: cute.Pointer,
        s15: cute.Pointer,
        inp: cute.Pointer,
        addend: cute.Pointer,
        pref: cute.Pointer,
        blocks_t: cute.Pointer,
        score: cute.Pointer,
        norm: cute.Pointer,
        out: cute.Pointer,
        mix_out: cute.Pointer,
        steer_basis: cute.Pointer,
        steer_scale: cute.Pointer,
        ro_off: Int64,
        ro_slot_bytes: Int64,
        p_s: Int64,
        br_s: Int64,
        b_s: Int64,
        o_s: Int64,
        m_s: Int64,
        eps: Float32,
        oeps: Float32,
        steer_strength: Float32,
    ) -> None:
        slabs = (s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)
        tidx = Int32(cute.arch.thread_idx()[0])
        bidx = Int32(cute.arch.block_idx()[0])
        self_base = Int64(slabs[self._rank].toint())
        alloc = cutlass.utils.SmemAllocator()
        sh_gen = alloc.allocate_tensor(Uint32, cute.make_layout((1,)), byte_alignment=4)
        sh_red = alloc.allocate_tensor(
            Float32, cute.make_layout((32,)), byte_alignment=16
        )

        gen, slot_base = _ro_enter_slot(self_base, ro_off, ro_slot_bytes, sh_gen, tidx)
        qbytes = Int64(self._rows * (7168 // 2))
        q_v4 = Int64(self._rows * (7168 // 32))

        if bidx < Int32(self._ab):
            _island_ro_push_full_to_final(
                slabs,
                self_base,
                inp,
                addend,
                slot_base,
                q_v4,
                qbytes,
                bidx,
                tidx,
                self._island,
                self._lane,
                Int32(self._ab),
                256,
                self._has_addend,
                True,
                self._num_islands,
            )
        else:
            f_off = slot_base + Int64(8) * qbytes
            nm_addr = Int64(norm.toint())
            sw = cute.make_rmem_tensor((self._nelem,), Float32)
            for k in cutlass.range_constexpr(self._nelem):
                sw[k] = Float32(0.0)
            if cutlass.const_expr(self._sources > 0):
                if tidx < Int32(self._m_threads):
                    st_t = cute.make_tensor(score, cute.make_layout((Int64(7168),)))
                    for seg in cutlass.range_constexpr(self._segs):
                        pidx = tidx + Int32(seg * self._m_threads)
                        if pidx < Int32(896):
                            for j in cutlass.range_constexpr(8):
                                sw[seg * 8 + j] = st_t[
                                    Int64(pidx) * Int64(8) + Int64(j)
                                ]
            norm_w = cute.make_rmem_tensor((self._nwords,), Uint32)
            for k in cutlass.range_constexpr(self._nwords):
                norm_w[k] = Uint32(0)
            if tidx < Int32(self._m_threads):
                for seg in cutlass.range_constexpr(self._segs):
                    pidx = tidx + Int32(seg * self._m_threads)
                    if pidx < Int32(896):
                        nw = ld_global_v4_u32(nm_addr + Int64(pidx) * Int64(16))
                        for j in cutlass.range_constexpr(4):
                            norm_w[seg * 4 + j] = nw[j]

            row = Int64(bidx - Int32(self._ab))
            while row < Int64(self._rows):
                p_addr = Int64(pref.toint()) + row * p_s * Int64(2)
                d_addr = self_base + f_off + row * Int64(7168 * 2)
                b_base = Int64(blocks_t.toint()) + row * br_s * Int64(2)
                o_addr = Int64(out.toint()) + row * o_s * Int64(2)
                m_addr = Int64(mix_out.toint()) + row * m_s * Int64(2)

                acc = cute.make_rmem_tensor((self._nelem,), Float32)
                for k in cutlass.range_constexpr(self._nelem):
                    acc[k] = Float32(0.0)

                maximum = Float32(-float("inf"))
                total = Float32(0.0)
                last_scores_t = cute.make_rmem_tensor((self._tile,), Float32)
                last_sd_t = cute.make_rmem_tensor((self._tile,), Float32)
                last_sc_t = cute.make_rmem_tensor((self._tile,), Float32)
                for kk in cutlass.range_constexpr(self._tile):
                    last_scores_t[kk] = Float32(-float("inf"))
                    last_sd_t[kk] = Float32(0.0)
                    last_sc_t[kk] = Float32(0.0)
                num_tiles = (self._sources + self._tile) // self._tile
                last_tile = num_tiles - 1

                if cutlass.const_expr(self._sources > 0):
                    for t in cutlass.range_constexpr(last_tile):
                        t_scores = []
                        for kk in cutlass.range_constexpr(self._tile):
                            src_id = t * self._tile + kk
                            rb = cute.make_rmem_tensor((self._nelem,), Float32)
                            for k in cutlass.range_constexpr(self._nelem):
                                rb[k] = Float32(0.0)
                            if tidx < Int32(self._m_threads):
                                s_addr = b_base + Int64(src_id) * b_s * Int64(2)
                                for seg in cutlass.range_constexpr(self._segs):
                                    pidx = tidx + Int32(seg * self._m_threads)
                                    if pidx < Int32(896):
                                        bw = ld_global_v4_u32(
                                            s_addr + Int64(pidx) * Int64(16)
                                        )
                                        for j in cutlass.range_constexpr(4):
                                            vl, vh = unpack_bf16x2(bw[j])
                                            rb[seg * 8 + j * 2] = vl
                                            rb[seg * 8 + j * 2 + 1] = vh
                            ss_l = _pair_tree_dot_fma_f32(rb, rb, self._nelem)
                            sd_l = _pair_tree_dot_fma_f32(rb, sw, self._nelem)
                            ss, sd = _triton_bfly_reduce2_warps(
                                ss_l, sd_l, sh_red, tidx, self._warps
                            )
                            sc_v = _triton_rsqrt_7168(ss, eps)
                            t_scores.append(_mul_rn_f32(sd, sc_v))

                        tile_max = _tree_max_f32(t_scores)
                        peak = _max_f32(maximum, tile_max)
                        rescale = _triton_exp_f32(_sub_rn_f32(maximum, peak))
                        exps = [
                            _triton_exp_f32(_sub_rn_f32(sv, peak)) for sv in t_scores
                        ]
                        total = _fma_rn_f32(total, rescale, _even_odd_sum_f32(exps))
                        if tidx < Int32(self._m_threads):
                            for seg in cutlass.range_constexpr(self._segs):
                                pidx = tidx + Int32(seg * self._m_threads)
                                if pidx < Int32(896):
                                    raw_v = [
                                        cute.make_rmem_tensor((8,), Float32)
                                        for _ in range(self._tile)
                                    ]
                                    for kk in cutlass.range_constexpr(self._tile):
                                        src_id = t * self._tile + kk
                                        s_addr = b_base + Int64(src_id) * b_s * Int64(2)
                                        bw = ld_global_v4_u32(
                                            s_addr + Int64(pidx) * Int64(16)
                                        )
                                        for j in cutlass.range_constexpr(4):
                                            vl, vh = unpack_bf16x2(bw[j])
                                            raw_v[kk][j * 2] = vl
                                            raw_v[kk][j * 2 + 1] = vh
                                    for j in cutlass.range_constexpr(8):
                                        p01 = _fma_rn_f32(
                                            exps[0],
                                            raw_v[0][j],
                                            _mul_rn_f32(exps[1], raw_v[1][j]),
                                        )
                                        p23 = _fma_rn_f32(
                                            exps[2],
                                            raw_v[2][j],
                                            _mul_rn_f32(exps[3], raw_v[3][j]),
                                        )
                                        s_tile = _add_rn_f32(p01, p23)
                                        acc[seg * 8 + j] = _fma_rn_f32(
                                            acc[seg * 8 + j], rescale, s_tile
                                        )
                        maximum = peak

                    for kk in cutlass.range_constexpr(self._tile):
                        src_id = last_tile * self._tile + kk
                        if cutlass.const_expr(src_id < self._sources):
                            rb = cute.make_rmem_tensor((self._nelem,), Float32)
                            for k in cutlass.range_constexpr(self._nelem):
                                rb[k] = Float32(0.0)
                            if tidx < Int32(self._m_threads):
                                s_addr = b_base + Int64(src_id) * b_s * Int64(2)
                                for seg in cutlass.range_constexpr(self._segs):
                                    pidx = tidx + Int32(seg * self._m_threads)
                                    if pidx < Int32(896):
                                        bw = ld_global_v4_u32(
                                            s_addr + Int64(pidx) * Int64(16)
                                        )
                                        for j in cutlass.range_constexpr(4):
                                            vl, vh = unpack_bf16x2(bw[j])
                                            rb[seg * 8 + j * 2] = vl
                                            rb[seg * 8 + j * 2 + 1] = vh
                            ss_l = _pair_tree_dot_fma_f32(rb, rb, self._nelem)
                            sd_l = _pair_tree_dot_fma_f32(rb, sw, self._nelem)
                            ss, sd = _triton_bfly_reduce2_warps(
                                ss_l, sd_l, sh_red, tidx, self._warps
                            )
                            sc_v = _triton_rsqrt_7168(ss, eps)
                            last_scores_t[kk] = _mul_rn_f32(sd, sc_v)
                            last_sd_t[kk] = sd
                            last_sc_t[kk] = sc_v

                pref_w = cute.make_rmem_tensor((self._nwords,), Uint32)
                for k in cutlass.range_constexpr(self._nwords):
                    pref_w[k] = Uint32(0)
                if cutlass.const_expr(self._mode == 1):
                    if tidx < Int32(self._m_threads):
                        for seg in cutlass.range_constexpr(self._segs):
                            pidx = tidx + Int32(seg * self._m_threads)
                            if pidx < Int32(896):
                                pw = ld_global_v4_u32(p_addr + Int64(pidx) * Int64(16))
                                for j in cutlass.range_constexpr(4):
                                    pref_w[seg * 4 + j] = pw[j]

                # ---- ZERO-BARRIER LAMPORT CONSUME OF AR RESULT FROM final_off ----
                row_sc = cute.make_tensor(steer_scale, cute.make_layout((Int64(self._rows),)))[row]
                h_w = cute.make_rmem_tensor((self._nwords,), Uint32)
                cur_f = cute.make_rmem_tensor((self._nelem,), Float32)
                for k in cutlass.range_constexpr(self._nwords):
                    h_w[k] = Uint32(0)
                for k in cutlass.range_constexpr(self._nelem):
                    cur_f[k] = Float32(0.0)
                if tidx < Int32(self._m_threads):
                    for seg in cutlass.range_constexpr(self._segs):
                        pidx = tidx + Int32(seg * self._m_threads)
                        if pidx < Int32(896):
                            dw = _wait_v4_nonzero_and_zero(
                                d_addr + Int64(pidx) * Int64(16)
                            )
                            if cutlass.const_expr(self._mode == 2):
                                pk = dw
                            else:
                                pk = []
                                for j in cutlass.range_constexpr(4):
                                    pl, ph = unpack_bf16x2(pref_w[seg * 4 + j])
                                    dl, dh = unpack_bf16x2(dw[j])
                                    pk.append(
                                        pack_f32x2_to_bf16x2(
                                            _add_rn_f32(pl, dl), _add_rn_f32(ph, dh)
                                        )
                                    )
                            for j in cutlass.range_constexpr(4):
                                h_w[seg * 4 + j] = pk[j]
                                ul, uh = unpack_bf16x2(pk[j])
                                cur_f[seg * 8 + j * 2] = ul
                                cur_f[seg * 8 + j * 2 + 1] = uh

                # CTA-uniform rank-1 WARMIND DUO steering (0 extra loads/FLOPs and 0-ULP when row_sc == 0.0)
                if row_sc != Float32(0.0):
                    sb = cute.make_rmem_tensor((self._nelem,), Float32)
                    for k in cutlass.range_constexpr(self._nelem):
                        sb[k] = Float32(0.0)
                    if tidx < Int32(self._m_threads):
                        sb_t = cute.make_tensor(steer_basis, cute.make_layout((Int64(7168),)))
                        for seg in cutlass.range_constexpr(self._segs):
                            pidx = tidx + Int32(seg * self._m_threads)
                            if pidx < Int32(896):
                                for j in cutlass.range_constexpr(8):
                                    sb[seg * 8 + j] = sb_t[Int64(pidx) * Int64(8) + Int64(j)]
                    dot_l = _pair_tree_dot_fma_f32(cur_f, sb, self._nelem)
                    dot_v = _triton_bfly_reduce1_warps(dot_l, sh_red, tidx, self._warps)
                    neg_coeff = _neg_f32(_mul_rn_f32(dot_v, _mul_rn_f32(row_sc, steer_strength)))
                    if tidx < Int32(self._m_threads):
                        for seg in cutlass.range_constexpr(self._segs):
                            pidx = tidx + Int32(seg * self._m_threads)
                            if pidx < Int32(896):
                                for j in cutlass.range_constexpr(4):
                                    v0 = _fma_rn_f32(neg_coeff, sb[seg * 8 + j * 2], cur_f[seg * 8 + j * 2])
                                    v1 = _fma_rn_f32(neg_coeff, sb[seg * 8 + j * 2 + 1], cur_f[seg * 8 + j * 2 + 1])
                                    sp = pack_f32x2_to_bf16x2(v0, v1)
                                    h_w[seg * 4 + j] = sp
                                    sl, sh = unpack_bf16x2(sp)
                                    cur_f[seg * 8 + j * 2] = sl
                                    cur_f[seg * 8 + j * 2 + 1] = sh

                if tidx < Int32(self._m_threads):
                    for seg in cutlass.range_constexpr(self._segs):
                        pidx = tidx + Int32(seg * self._m_threads)
                        if pidx < Int32(896):
                            st_global_v4_u32(
                                p_addr + Int64(pidx) * Int64(16),
                                h_w[seg * 4],
                                h_w[seg * 4 + 1],
                                h_w[seg * 4 + 2],
                                h_w[seg * 4 + 3],
                            )
                            if cutlass.const_expr(self._write >= 0):
                                st_global_v4_u32(
                                    b_base
                                    + Int64(self._write) * b_s * Int64(2)
                                    + Int64(pidx) * Int64(16),
                                    h_w[seg * 4],
                                    h_w[seg * 4 + 1],
                                    h_w[seg * 4 + 2],
                                    h_w[seg * 4 + 3],
                                )

                mixed = cute.make_rmem_tensor((self._nelem,), Float32)
                for k in cutlass.range_constexpr(self._nelem):
                    mixed[k] = Float32(0.0)

                if cutlass.const_expr(self._sources == 0):
                    for k in cutlass.range_constexpr(self._nelem):
                        mixed[k] = cur_f[k]
                    if cutlass.const_expr(self._aux):
                        if tidx < Int32(self._m_threads):
                            for seg in cutlass.range_constexpr(self._segs):
                                pidx = tidx + Int32(seg * self._m_threads)
                                if pidx < Int32(896):
                                    pk = []
                                    for j in cutlass.range_constexpr(4):
                                        pk.append(
                                            pack_f32x2_to_bf16x2(
                                                mixed[seg * 8 + j * 2],
                                                mixed[seg * 8 + j * 2 + 1],
                                            )
                                        )
                                    st_global_v4_u32(
                                        m_addr + Int64(pidx) * Int64(16),
                                        pk[0],
                                        pk[1],
                                        pk[2],
                                        pk[3],
                                    )
                else:
                    ss_c_l = _pair_tree_dot_fma_f32(cur_f, cur_f, self._nelem)
                    sd_c_l = _pair_tree_dot_fma_f32(cur_f, sw, self._nelem)
                    ss_c, sd_c = _triton_bfly_reduce2_warps(
                        ss_c_l, sd_c_l, sh_red, tidx, self._warps
                    )
                    sc_c = _triton_rsqrt_7168(ss_c, eps)
                    cur_slot = self._sources - last_tile * self._tile
                    last_scores_t[cur_slot] = _mul_rn_f32(sd_c, sc_c)
                    last_sd_t[cur_slot] = sd_c
                    last_sc_t[cur_slot] = sc_c

                    last_scores_list = [last_scores_t[kk] for kk in range(self._tile)]
                    tile_max = _tree_max_f32(last_scores_list)
                    peak = _max_f32(maximum, tile_max)
                    rescale = _triton_exp_f32(_sub_rn_f32(maximum, peak))
                    neg_peak = _neg_f32(peak)
                    valid_in_last = self._sources + 1 - last_tile * self._tile
                    use_fma_score = (self._tile == 2) or (valid_in_last < 4)
                    exps = []
                    for kk in cutlass.range_constexpr(self._tile):
                        src_id = last_tile * self._tile + kk
                        if cutlass.const_expr(src_id > self._sources):
                            exps.append(
                                _triton_exp_f32(
                                    _sub_rn_f32(Float32(-float("inf")), peak)
                                )
                            )
                        elif cutlass.const_expr(use_fma_score):
                            exps.append(
                                _triton_exp_f32(
                                    _fma_rn_f32(last_sd_t[kk], last_sc_t[kk], neg_peak)
                                )
                            )
                        else:
                            exps.append(
                                _triton_exp_f32(_sub_rn_f32(last_scores_t[kk], peak))
                            )
                    total = _fma_rn_f32(total, rescale, _even_odd_sum_f32(exps))

                    if tidx < Int32(self._m_threads):
                        for seg in cutlass.range_constexpr(self._segs):
                            pidx = tidx + Int32(seg * self._m_threads)
                            if pidx < Int32(896):
                                raw_v = [
                                    cute.make_rmem_tensor((8,), Float32)
                                    for _ in range(self._tile)
                                ]
                                for kk in cutlass.range_constexpr(self._tile):
                                    src_id = last_tile * self._tile + kk
                                    if cutlass.const_expr(src_id > self._sources):
                                        for j in cutlass.range_constexpr(8):
                                            raw_v[kk][j] = Float32(0.0)
                                    elif cutlass.const_expr(src_id == self._sources):
                                        for j in cutlass.range_constexpr(8):
                                            raw_v[kk][j] = cur_f[seg * 8 + j]
                                    else:
                                        s_addr = b_base + Int64(src_id) * b_s * Int64(2)
                                        bw = ld_global_v4_u32(
                                            s_addr + Int64(pidx) * Int64(16)
                                        )
                                        for j in cutlass.range_constexpr(4):
                                            vl, vh = unpack_bf16x2(bw[j])
                                            raw_v[kk][j * 2] = vl
                                            raw_v[kk][j * 2 + 1] = vh
                                pk = []
                                for j in cutlass.range_constexpr(4):
                                    s_pair = []
                                    for sub in cutlass.range_constexpr(2):
                                        jj = j * 2 + sub
                                        if cutlass.const_expr(self._tile == 2):
                                            s_tile = _fma_rn_f32(
                                                exps[0],
                                                raw_v[0][jj],
                                                _mul_rn_f32(exps[1], raw_v[1][jj]),
                                            )
                                        else:
                                            p01 = _fma_rn_f32(
                                                exps[0],
                                                raw_v[0][jj],
                                                _mul_rn_f32(exps[1], raw_v[1][jj]),
                                            )
                                            p23 = _fma_rn_f32(
                                                exps[2],
                                                raw_v[2][jj],
                                                _mul_rn_f32(exps[3], raw_v[3][jj]),
                                            )
                                            s_tile = _add_rn_f32(p01, p23)
                                        a_v = _fma_rn_f32(
                                            acc[seg * 8 + jj], rescale, s_tile
                                        )
                                        s_pair.append(_div_full_f32(a_v, total))
                                    p = pack_f32x2_to_bf16x2(s_pair[0], s_pair[1])
                                    pk.append(p)
                                    ml, mh = unpack_bf16x2(p)
                                    mixed[seg * 8 + j * 2] = ml
                                    mixed[seg * 8 + j * 2 + 1] = mh
                                if cutlass.const_expr(self._aux):
                                    st_global_v4_u32(
                                        m_addr + Int64(pidx) * Int64(16),
                                        pk[0],
                                        pk[1],
                                        pk[2],
                                        pk[3],
                                    )

                tot_m = _triton_bfly_reduce1_warps(
                    _pair_tree_dot_fma_f32(mixed, mixed, self._nelem),
                    sh_red,
                    tidx,
                    self._warps,
                )
                rstd = _triton_rsqrt_7168(tot_m, oeps)
                if tidx < Int32(self._m_threads):
                    for seg in cutlass.range_constexpr(self._segs):
                        pidx = tidx + Int32(seg * self._m_threads)
                        if pidx < Int32(896):
                            ow = []
                            for j in cutlass.range_constexpr(4):
                                wl, wh = unpack_bf16x2(norm_w[seg * 4 + j])
                                np_v = pack_f32x2_to_bf16x2(
                                    _mul_rn_f32(mixed[seg * 8 + j * 2], rstd),
                                    _mul_rn_f32(mixed[seg * 8 + j * 2 + 1], rstd),
                                )
                                nl, nh = unpack_bf16x2(np_v)
                                ow.append(
                                    pack_f32x2_to_bf16x2(
                                        _mul_rn_f32(wl, nl), _mul_rn_f32(wh, nh)
                                    )
                                )
                            st_global_v4_u32(
                                o_addr + Int64(pidx) * Int64(16),
                                ow[0],
                                ow[1],
                                ow[2],
                                ow[3],
                            )
                if cutlass.const_expr(self._rows > self._epi_ctas):
                    cute.arch.barrier()
                row += Int64(self._epi_ctas)

        _ro_exit_slot(self_base, ro_off, gen, tidx)




@program_cache(context_key=_device_index_context_key(7))
def get_island_ro_mix7168_steered_launcher(
    rank: int,
    rows: int,
    sources: int,
    write: int,
    mode: int,
    aux: bool,
    has_addend: bool,
    device_index: int,
    *,
    active_blocks: int | None = None,
    sm_budget: int | None = None,
    world_size: int = 16,
) -> Callable[..., None]:
    target_device = _validate_device_index(device_index)
    default_ab = 8 if int(rows) <= 4 else (16 if int(rows) <= 16 else 24)
    ab, epi_ctas = _resolve_island_ro_grid(
        rows, default_ab, active_blocks=active_blocks, sm_budget=sm_budget
    )
    launch = _IslandROMix7168SteeredLaunch(
        rank, rows, ab, sources, write, mode, aux, has_addend, epi_ctas=epi_ctas, world_size=world_size
    )
    slab_ph = make_ptr(cutlass.Uint8, 256, cute.AddressSpace.gmem, assumed_align=256)
    bf_ph = make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    f32_ph = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
    with cuda_device_context(target_device):
        raw = b12x_compile(
            launch,
            *(slab_ph for _ in range(_MAX_WORLD_SIZE)),
            bf_ph,
            bf_ph,
            bf_ph,
            bf_ph,
            f32_ph,
            bf_ph,
            bf_ph,
            bf_ph,
            f32_ph,
            f32_ph,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            Float32(1e-6),
            Float32(1e-6),
            Float32(0.0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie.island_ro_mix7168_steered.bf16",
                4,
                (
                    int(rank),
                    int(rows),
                    int(ab),
                    int(epi_ctas),
                    int(sources),
                    int(write),
                    int(mode),
                    bool(aux),
                    bool(has_addend),
                    int(world_size),
                ),
                labels=(
                    "rank",
                    "rows",
                    "active_blocks",
                    "epi_ctas",
                    "sources",
                    "write",
                    "mode",
                    "aux",
                    "has_addend",
                    "world_size",
                ),
            ),
        )

    def run(
        slab_addresses,
        inp_addr,
        add_addr,
        pref_addr,
        blocks_addr,
        score_addr,
        norm_addr,
        out_addr,
        mix_addr,
        steer_basis_addr,
        steer_scale_addr,
        ro_off,
        ro_slot_bytes,
        p_s,
        br_s,
        b_s,
        o_s,
        m_s,
        eps,
        output_eps,
        steer_strength=0.0,
        stream=None,
    ):
        with cuda_device_context(target_device):
            launch_stream = cuda_stream_from_int_or_current(cuda_stream_to_int(stream))
            require_min_compute_sms(
                int(ab + epi_ctas),
                device=target_device,
                stream=launch_stream,
                owner="PCIe island_ro_mix7168_steered",
            )
            raw(
                *_slab_ptrs_arg(slab_addresses),
                make_ptr(
                    cutlass.BFloat16,
                    int(inp_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.BFloat16,
                    int(add_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.BFloat16,
                    int(pref_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.BFloat16,
                    int(blocks_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32,
                    int(score_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.BFloat16,
                    int(norm_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.BFloat16,
                    int(out_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.BFloat16,
                    int(mix_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32,
                    int(steer_basis_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32,
                    int(steer_scale_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                int(ro_off),
                int(ro_slot_bytes),
                int(p_s),
                int(br_s),
                int(b_s),
                int(o_s),
                int(m_s),
                Float32(float(eps)),
                Float32(float(output_eps)),
                Float32(float(steer_strength)),
                launch_stream,
            )

    return attach_programs(run, raw)




__all__ = ["get_island_ro_mix7168_steered_launcher"]
