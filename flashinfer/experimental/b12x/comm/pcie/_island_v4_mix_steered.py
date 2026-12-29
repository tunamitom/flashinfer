# SPDX-License-Identifier: Apache-2.0
"""Fused TP16 V4 Island AllReduce + Rank-1 WARMIND DUO Steering + ResidualStream.mix (width=7168).

Isolated in its own module so source-dependency hashing of `_island_rs_cute.py`,
`_island_v4_mix.py`, and `_island_v4_wide.py` never invalidates non-steered caches.

Semantics on each row CTA (1 CTA per row):
  1. Computes post-attention residual ``h_mid`` in BF16 (``attended`` if ``mode == 2``
     else ``(prefix + attended).to(bf16)``).
  2. Loads CTA-uniform ``row_sc = steer_scale[row]``.
     - If ``row_sc == 0.0``: zero extra global loads and zero extra FLOPs; preserves
       exact bit-for-bit 0-ULP stock behavior (including signed zeros and NaN payloads).
     - If ``row_sc != 0.0``: projects out rank-1 symmetric component
       ``h_mid_f -= (dot(h_mid_f, basis) * row_sc * steer_strength) * basis``, rounds to
       BF16, stores to ``prefix`` (and ``blocks`` when ``write >= 0``), and feeds directly
       into AttnRes softmax mixing + RMSNorm in registers.
"""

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
    cuda_stream_from_int_or_current,
    cuda_stream_to_int,
    current_cuda_stream,
    require_min_compute_sms,
)
from b12x._lib.utils.pointers import make_ptr
from ._cute_intrinsics import pack_f32x2_to_bf16x2, unpack_bf16x2
from ._island_rs_cute import (
    MAX_BLOCKS,
    _ACTIVE_EPOCH_OFFSET,
    _ISLAND_SIZE,
    _LOCAL_BAR_CNT_OFFSET,
    _LOCAL_BAR_DONE_OFFSET,
    _MAX_WORLD_SIZE,
    _add_rn_f32,
    _atom_acqrel_gpu_add_u32,
    _atomic_add_global_u32,
    _div_full_f32,
    _fma_rn_f32,
    _island_v4_allpush_to_final,
    _ld_cg_v4_u32,
    _load_acquire_gpu_u32,
    _mul_rn_f32,
    _pair_tree_dot_fma_f32,
    _store_relaxed_gpu_u32,
    _store_release_gpu_u32,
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
from ._island_v4_wide import _validate_wide_grid


class _IslandV4Mix7168SteeredLaunch:
    """Fused TP16 V4 AllReduce + Rank-1 WARMIND DUO + ResidualStream.mix for rows=1..32."""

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
        use_full: bool = True,
        world_size: int = _MAX_WORLD_SIZE,
    ):
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._num_islands = self._world_size // _ISLAND_SIZE
        self._island = self._rank // _ISLAND_SIZE
        self._lane = self._rank % _ISLAND_SIZE
        self._rows = int(rows)
        self._ab = int(active_blocks)
        self._sources = int(sources)
        self._write = int(write)
        self._mode = int(mode)
        self._aux = bool(aux)
        self._has_addend = bool(has_addend)
        self._use_full = bool(use_full)
        self._tile = 2 if self._sources <= 1 else 4
        self._warps = 4 if self._sources <= 1 else 8
        self._m_threads = self._warps * 32
        self._segs = 8192 // (self._m_threads * 8)
        self._nelem = self._segs * 8
        self._nwords = self._segs * 4

    @cute.jit
    def __call__(
        self,
        s0: cute.Pointer, s1: cute.Pointer, s2: cute.Pointer, s3: cute.Pointer,
        s4: cute.Pointer, s5: cute.Pointer, s6: cute.Pointer, s7: cute.Pointer,
        s8: cute.Pointer, s9: cute.Pointer, s10: cute.Pointer, s11: cute.Pointer,
        s12: cute.Pointer, s13: cute.Pointer, s14: cute.Pointer, s15: cute.Pointer,
        inp: cute.Pointer, addend: cute.Pointer, pref: cute.Pointer, blocks_t: cute.Pointer,
        score: cute.Pointer, norm: cute.Pointer, out: cute.Pointer, mix_out: cute.Pointer,
        steer_basis: cute.Pointer, steer_scale: cute.Pointer,
        stage_off: Int64, part_off: Int64, final_off: Int64, qcap: Int64,
        p_s: Int64, br_s: Int64, b_s: Int64, o_s: Int64, m_s: Int64,
        eps: Float32, oeps: Float32, steer_strength: Float32,
        grid_blocks: Int32, stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15,
            inp, addend, pref, blocks_t, score, norm, out, mix_out,
            steer_basis, steer_scale,
            stage_off, part_off, final_off, qcap, p_s, br_s, b_s, o_s, m_s,
            eps, oeps, steer_strength,
        ).launch(grid=(grid_blocks, 1, 1), block=(512, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        s0: cute.Pointer, s1: cute.Pointer, s2: cute.Pointer, s3: cute.Pointer,
        s4: cute.Pointer, s5: cute.Pointer, s6: cute.Pointer, s7: cute.Pointer,
        s8: cute.Pointer, s9: cute.Pointer, s10: cute.Pointer, s11: cute.Pointer,
        s12: cute.Pointer, s13: cute.Pointer, s14: cute.Pointer, s15: cute.Pointer,
        inp: cute.Pointer, addend: cute.Pointer, pref: cute.Pointer, blocks_t: cute.Pointer,
        score: cute.Pointer, norm: cute.Pointer, out: cute.Pointer, mix_out: cute.Pointer,
        steer_basis: cute.Pointer, steer_scale: cute.Pointer,
        stage_off: Int64, part_off: Int64, final_off: Int64, qcap: Int64,
        p_s: Int64, br_s: Int64, b_s: Int64, o_s: Int64, m_s: Int64,
        eps: Float32, oeps: Float32, steer_strength: Float32,
    ) -> None:
        slabs = (s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tidx = Int32(tidx)
        bidx = Int32(bidx)
        self_base = Int64(slabs[self._rank].toint())
        alloc = cutlass.utils.SmemAllocator()
        sh_gen = alloc.allocate_tensor(Uint32, cute.make_layout((2,)), byte_alignment=4)
        sh_red = alloc.allocate_tensor(Float32, cute.make_layout((32,)), byte_alignment=16)

        if tidx == Int32(0):
            sh_gen[0] = (
                _atomic_add_global_u32(self_base + Int64(bidx) * Int64(4), Uint32(1))
                + Uint32(1)
            )
            ep = Uint32(0)
            if bidx < Int32(self._ab):
                ep = (
                    _atomic_add_global_u32(
                        self_base + Int64(_ACTIVE_EPOCH_OFFSET) + Int64(bidx) * Int64(4),
                        Uint32(1),
                    )
                    + Uint32(1)
                )
            sh_gen[1] = ep
        cute.arch.barrier()
        call_no = Uint32(sh_gen[0])
        if call_no % Uint32(2) != Uint32(0):
            stage_off += qcap * Int64(16)
            part_off += qcap * Int64(4)
            final_off += qcap * Int64(16)

        if bidx < Int32(self._ab):
            _island_v4_allpush_to_final(
                slabs, self_base, inp, addend, stage_off, part_off, final_off, qcap,
                bidx, tidx, Uint32(sh_gen[1]), self._island, self._lane, self._rows,
                7168, self._ab, self._has_addend, self._use_full, self._num_islands,
            )
            if tidx == Int32(0):
                acnt = self_base + Int64(_LOCAL_BAR_CNT_OFFSET)
                adone = self_base + Int64(_LOCAL_BAR_DONE_OFFSET)
                old = _atom_acqrel_gpu_add_u32(acnt, Uint32(1))
                if old + Uint32(1) == Uint32(self._ab):
                    _store_relaxed_gpu_u32(acnt, Uint32(0))
                    _store_release_gpu_u32(adone, call_no)

        elif bidx < Int32(self._ab + self._rows):
            row = Int64(bidx - Int32(self._ab))
            p_addr = Int64(pref.toint()) + row * p_s * Int64(2)
            d_addr = self_base + final_off + row * Int64(7168 * 2)
            b_base = Int64(blocks_t.toint()) + row * br_s * Int64(2)
            nm_addr = Int64(norm.toint())
            o_addr = Int64(out.toint()) + row * o_s * Int64(2)
            m_addr = Int64(mix_out.toint()) + row * m_s * Int64(2)

            sw = cute.make_rmem_tensor((self._nelem,), Float32)
            acc = cute.make_rmem_tensor((self._nelem,), Float32)
            for k in cutlass.range_constexpr(self._nelem):
                sw[k] = Float32(0.0)
                acc[k] = Float32(0.0)

            maximum = Float32(-float("inf"))
            total = Float32(0.0)
            last_scores = []
            last_sd = []
            last_sc = []
            num_tiles = (self._sources + self._tile) // self._tile
            last_tile = num_tiles - 1

            if cutlass.const_expr(self._sources > 0):
                if tidx < Int32(self._m_threads):
                    st_t = cute.make_tensor(score, cute.make_layout((Int64(7168),)))
                    for seg in cutlass.range_constexpr(self._segs):
                        pidx = tidx + Int32(seg * self._m_threads)
                        if pidx < Int32(896):
                            for j in cutlass.range_constexpr(8):
                                sw[seg * 8 + j] = st_t[Int64(pidx) * Int64(8) + Int64(j)]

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
                                    bw = ld_global_v4_u32(s_addr + Int64(pidx) * Int64(16))
                                    for j in cutlass.range_constexpr(4):
                                        vl, vh = unpack_bf16x2(bw[j])
                                        rb[seg * 8 + j * 2] = vl
                                        rb[seg * 8 + j * 2 + 1] = vh
                        ss_l = _pair_tree_dot_fma_f32(rb, rb, self._nelem)
                        sd_l = _pair_tree_dot_fma_f32(rb, sw, self._nelem)
                        ss, sd = _triton_bfly_reduce2_warps(ss_l, sd_l, sh_red, tidx, self._warps)
                        sc_v = _triton_rsqrt_7168(ss, eps)
                        t_scores.append(_mul_rn_f32(sd, sc_v))

                    tile_max = _tree_max_f32(t_scores)
                    peak = _max_f32(maximum, tile_max)
                    rescale = _triton_exp_f32(_sub_rn_f32(maximum, peak))
                    exps = [_triton_exp_f32(_sub_rn_f32(sv, peak)) for sv in t_scores]
                    total = _fma_rn_f32(total, rescale, _even_odd_sum_f32(exps))
                    if tidx < Int32(self._m_threads):
                        for seg in cutlass.range_constexpr(self._segs):
                            pidx = tidx + Int32(seg * self._m_threads)
                            if pidx < Int32(896):
                                raw_v = [cute.make_rmem_tensor((8,), Float32) for _ in range(self._tile)]
                                for kk in cutlass.range_constexpr(self._tile):
                                    src_id = t * self._tile + kk
                                    s_addr = b_base + Int64(src_id) * b_s * Int64(2)
                                    bw = ld_global_v4_u32(s_addr + Int64(pidx) * Int64(16))
                                    for j in cutlass.range_constexpr(4):
                                        vl, vh = unpack_bf16x2(bw[j])
                                        raw_v[kk][j * 2] = vl
                                        raw_v[kk][j * 2 + 1] = vh
                                for j in cutlass.range_constexpr(8):
                                    p01 = _fma_rn_f32(exps[0], raw_v[0][j], _mul_rn_f32(exps[1], raw_v[1][j]))
                                    p23 = _fma_rn_f32(exps[2], raw_v[2][j], _mul_rn_f32(exps[3], raw_v[3][j]))
                                    s_tile = _add_rn_f32(p01, p23)
                                    acc[seg * 8 + j] = _fma_rn_f32(acc[seg * 8 + j], rescale, s_tile)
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
                                    bw = ld_global_v4_u32(s_addr + Int64(pidx) * Int64(16))
                                    for j in cutlass.range_constexpr(4):
                                        vl, vh = unpack_bf16x2(bw[j])
                                        rb[seg * 8 + j * 2] = vl
                                        rb[seg * 8 + j * 2 + 1] = vh
                        ss_l = _pair_tree_dot_fma_f32(rb, rb, self._nelem)
                        sd_l = _pair_tree_dot_fma_f32(rb, sw, self._nelem)
                        ss, sd = _triton_bfly_reduce2_warps(ss_l, sd_l, sh_red, tidx, self._warps)
                        sc_v = _triton_rsqrt_7168(ss, eps)
                        last_scores.append(_mul_rn_f32(sd, sc_v))
                        last_sd.append(sd)
                        last_sc.append(sc_v)
                    else:
                        last_scores.append(Float32(-float("inf")))
                        last_sd.append(Float32(0.0))
                        last_sc.append(Float32(0.0))

            # Preload Prefix (mode != 2), Norm, and CTA-uniform row steering scale while AR finishes
            row_sc = cute.make_tensor(steer_scale, cute.make_layout((Int64(self._rows),)))[row]
            pref_w = cute.make_rmem_tensor((self._nwords,), Uint32)
            for k in cutlass.range_constexpr(self._nwords):
                pref_w[k] = Uint32(0)
            if cutlass.const_expr(self._mode != 2):
                if tidx < Int32(self._m_threads):
                    for seg in cutlass.range_constexpr(self._segs):
                        pidx = tidx + Int32(seg * self._m_threads)
                        if pidx < Int32(896):
                            pw = ld_global_v4_u32(p_addr + Int64(pidx) * Int64(16))
                            for j in cutlass.range_constexpr(4):
                                pref_w[seg * 4 + j] = pw[j]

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

            # Wait for 16-GPU AllReduce
            if tidx == Int32(0):
                adone = self_base + Int64(_LOCAL_BAR_DONE_OFFSET)
                obs = _load_acquire_gpu_u32(adone)
                while Int32(obs - call_no) < Int32(0):
                    obs = _load_acquire_gpu_u32(adone)
            cute.arch.barrier()

            # Compute h_mid (BF16 in h_w, unpacked FP32 in cur_f)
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
                        if cutlass.const_expr(self._mode == 2):
                            pk = _ld_cg_v4_u32(d_addr + Int64(pidx) * Int64(16))
                        elif cutlass.const_expr(self._mode == 1):
                            dw = _ld_cg_v4_u32(d_addr + Int64(pidx) * Int64(16))
                            pk = []
                            for j in cutlass.range_constexpr(4):
                                pl, ph = unpack_bf16x2(pref_w[seg * 4 + j])
                                dl, dh = unpack_bf16x2(dw[j])
                                pk.append(pack_f32x2_to_bf16x2(_add_rn_f32(pl, dl), _add_rn_f32(ph, dh)))
                        else:
                            pk = (
                                pref_w[seg * 4], pref_w[seg * 4 + 1],
                                pref_w[seg * 4 + 2], pref_w[seg * 4 + 3],
                            )
                        for j in cutlass.range_constexpr(4):
                            h_w[seg * 4 + j] = pk[j]
                            ul, uh = unpack_bf16x2(pk[j])
                            cur_f[seg * 8 + j * 2] = ul
                            cur_f[seg * 8 + j * 2 + 1] = uh

            # CTA-uniform rank-1 WARMIND DUO steering (0 extra loads/FLOPs and bit-exact 0-ULP at row_sc == 0.0!)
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

            # Store h_mid (or steered h_mid) into prefix & optional committed block
            if tidx < Int32(self._m_threads):
                for seg in cutlass.range_constexpr(self._segs):
                    pidx = tidx + Int32(seg * self._m_threads)
                    if pidx < Int32(896):
                        if cutlass.const_expr(self._mode != 0):
                            st_global_v4_u32(
                                p_addr + Int64(pidx) * Int64(16),
                                h_w[seg * 4], h_w[seg * 4 + 1], h_w[seg * 4 + 2], h_w[seg * 4 + 3],
                            )
                        if cutlass.const_expr(self._write >= 0):
                            st_global_v4_u32(
                                b_base + Int64(self._write) * b_s * Int64(2) + Int64(pidx) * Int64(16),
                                h_w[seg * 4], h_w[seg * 4 + 1], h_w[seg * 4 + 2], h_w[seg * 4 + 3],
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
                                st_global_v4_u32(
                                    m_addr + Int64(pidx) * Int64(16),
                                    h_w[seg * 4], h_w[seg * 4 + 1], h_w[seg * 4 + 2], h_w[seg * 4 + 3],
                                )
            else:
                ss_c_l = _pair_tree_dot_fma_f32(cur_f, cur_f, self._nelem)
                sd_c_l = _pair_tree_dot_fma_f32(cur_f, sw, self._nelem)
                ss_c, sd_c = _triton_bfly_reduce2_warps(ss_c_l, sd_c_l, sh_red, tidx, self._warps)
                sc_c = _triton_rsqrt_7168(ss_c, eps)
                cur_slot = self._sources - last_tile * self._tile
                last_scores[cur_slot] = _mul_rn_f32(sd_c, sc_c)
                last_sd[cur_slot] = sd_c
                last_sc[cur_slot] = sc_c

                tile_max = _tree_max_f32(last_scores)
                peak = _max_f32(maximum, tile_max)
                rescale = _triton_exp_f32(_sub_rn_f32(maximum, peak))
                neg_peak = _neg_f32(peak)
                valid_in_last = self._sources + 1 - last_tile * self._tile
                use_fma_score = (self._tile == 2) or (valid_in_last < 4)
                exps = []
                for kk in cutlass.range_constexpr(self._tile):
                    src_id = last_tile * self._tile + kk
                    if cutlass.const_expr(src_id > self._sources):
                        exps.append(_triton_exp_f32(_sub_rn_f32(Float32(-float("inf")), peak)))
                    elif cutlass.const_expr(use_fma_score):
                        exps.append(_triton_exp_f32(_fma_rn_f32(last_sd[kk], last_sc[kk], neg_peak)))
                    else:
                        exps.append(_triton_exp_f32(_sub_rn_f32(last_scores[kk], peak)))
                total = _fma_rn_f32(total, rescale, _even_odd_sum_f32(exps))

                if tidx < Int32(self._m_threads):
                    for seg in cutlass.range_constexpr(self._segs):
                        pidx = tidx + Int32(seg * self._m_threads)
                        if pidx < Int32(896):
                            raw_v = [cute.make_rmem_tensor((8,), Float32) for _ in range(self._tile)]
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
                                    bw = ld_global_v4_u32(s_addr + Int64(pidx) * Int64(16))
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
                                        s_tile = _fma_rn_f32(exps[0], raw_v[0][jj], _mul_rn_f32(exps[1], raw_v[1][jj]))
                                    else:
                                        p01 = _fma_rn_f32(exps[0], raw_v[0][jj], _mul_rn_f32(exps[1], raw_v[1][jj]))
                                        p23 = _fma_rn_f32(exps[2], raw_v[2][jj], _mul_rn_f32(exps[3], raw_v[3][jj]))
                                        s_tile = _add_rn_f32(p01, p23)
                                    a_v = _fma_rn_f32(acc[seg * 8 + jj], rescale, s_tile)
                                    s_pair.append(_div_full_f32(a_v, total))
                                p = pack_f32x2_to_bf16x2(s_pair[0], s_pair[1])
                                pk.append(p)
                                ml, mh = unpack_bf16x2(p)
                                mixed[seg * 8 + j * 2] = ml
                                mixed[seg * 8 + j * 2 + 1] = mh
                            if cutlass.const_expr(self._aux):
                                st_global_v4_u32(m_addr + Int64(pidx) * Int64(16), pk[0], pk[1], pk[2], pk[3])

            tot_m = _triton_bfly_reduce1_warps(
                _pair_tree_dot_fma_f32(mixed, mixed, self._nelem), sh_red, tidx, self._warps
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
                            ow.append(pack_f32x2_to_bf16x2(_mul_rn_f32(wl, nl), _mul_rn_f32(wh, nh)))
                        st_global_v4_u32(o_addr + Int64(pidx) * Int64(16), ow[0], ow[1], ow[2], ow[3])


class _IslandV4Mix7168WideSteeredLaunch:
    """Fused TP16 V4 AllReduce + Rank-1 WARMIND DUO + ResidualStream.mix for rows=33..64."""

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
        world_size: int = _MAX_WORLD_SIZE,
    ):
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._num_islands = self._world_size // _ISLAND_SIZE
        self._island = self._rank // _ISLAND_SIZE
        self._lane = self._rank % _ISLAND_SIZE
        self._rows = int(rows)
        self._ab = int(active_blocks)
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
        s0: cute.Pointer, s1: cute.Pointer, s2: cute.Pointer, s3: cute.Pointer,
        s4: cute.Pointer, s5: cute.Pointer, s6: cute.Pointer, s7: cute.Pointer,
        s8: cute.Pointer, s9: cute.Pointer, s10: cute.Pointer, s11: cute.Pointer,
        s12: cute.Pointer, s13: cute.Pointer, s14: cute.Pointer, s15: cute.Pointer,
        inp: cute.Pointer, addend: cute.Pointer, pref: cute.Pointer, blocks_t: cute.Pointer,
        score: cute.Pointer, norm: cute.Pointer, out: cute.Pointer, mix_out: cute.Pointer,
        steer_basis: cute.Pointer, steer_scale: cute.Pointer,
        stage_off: Int64, part_off: Int64, final_off: Int64, qcap: Int64,
        p_s: Int64, br_s: Int64, b_s: Int64, o_s: Int64, m_s: Int64,
        eps: Float32, oeps: Float32, steer_strength: Float32,
        grid_blocks: Int32, stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15,
            inp, addend, pref, blocks_t, score, norm, out, mix_out,
            steer_basis, steer_scale,
            stage_off, part_off, final_off, qcap, p_s, br_s, b_s, o_s, m_s,
            eps, oeps, steer_strength,
        ).launch(grid=(grid_blocks, 1, 1), block=(512, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        s0: cute.Pointer, s1: cute.Pointer, s2: cute.Pointer, s3: cute.Pointer,
        s4: cute.Pointer, s5: cute.Pointer, s6: cute.Pointer, s7: cute.Pointer,
        s8: cute.Pointer, s9: cute.Pointer, s10: cute.Pointer, s11: cute.Pointer,
        s12: cute.Pointer, s13: cute.Pointer, s14: cute.Pointer, s15: cute.Pointer,
        inp: cute.Pointer, addend: cute.Pointer, pref: cute.Pointer, blocks_t: cute.Pointer,
        score: cute.Pointer, norm: cute.Pointer, out: cute.Pointer, mix_out: cute.Pointer,
        steer_basis: cute.Pointer, steer_scale: cute.Pointer,
        stage_off: Int64, part_off: Int64, final_off: Int64, qcap: Int64,
        p_s: Int64, br_s: Int64, b_s: Int64, o_s: Int64, m_s: Int64,
        eps: Float32, oeps: Float32, steer_strength: Float32,
    ) -> None:
        slabs = (s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tidx = Int32(tidx)
        bidx = Int32(bidx)
        self_base = Int64(slabs[self._rank].toint())
        alloc = cutlass.utils.SmemAllocator()
        sh_gen = alloc.allocate_tensor(Uint32, cute.make_layout((2,)), byte_alignment=4)
        sh_red = alloc.allocate_tensor(Float32, cute.make_layout((32,)), byte_alignment=16)

        if tidx == Int32(0):
            sh_gen[0] = (
                _atomic_add_global_u32(self_base + Int64(bidx) * Int64(4), Uint32(1))
                + Uint32(1)
            )
            ep = Uint32(0)
            if bidx < Int32(self._ab):
                ep = (
                    _atomic_add_global_u32(
                        self_base + Int64(_ACTIVE_EPOCH_OFFSET) + Int64(bidx) * Int64(4),
                        Uint32(1),
                    )
                    + Uint32(1)
                )
            sh_gen[1] = ep
        cute.arch.barrier()
        call_no = Uint32(sh_gen[0])
        if call_no % Uint32(2) != Uint32(0):
            stage_off += qcap * Int64(16)
            part_off += qcap * Int64(4)
            final_off += qcap * Int64(16)

        if bidx < Int32(self._ab):
            _island_v4_allpush_to_final(
                slabs, self_base, inp, addend, stage_off, part_off, final_off, qcap,
                bidx, tidx, Uint32(sh_gen[1]), self._island, self._lane, self._rows,
                7168, self._ab, self._has_addend, False, self._num_islands,
            )

        if bidx < Int32(min(max(self._ab, self._rows), MAX_BLOCKS)):
            if tidx == Int32(0):
                acnt = self_base + Int64(_LOCAL_BAR_CNT_OFFSET)
                adone = self_base + Int64(_LOCAL_BAR_DONE_OFFSET)
                if bidx < Int32(self._ab):
                    old = _atom_acqrel_gpu_add_u32(acnt, Uint32(1))
                    if old + Uint32(1) == Uint32(self._ab):
                        _store_relaxed_gpu_u32(acnt, Uint32(0))
                        _store_release_gpu_u32(adone, call_no)
                obs = _load_acquire_gpu_u32(adone)
                while Int32(obs - call_no) < Int32(0):
                    obs = _load_acquire_gpu_u32(adone)
            cute.arch.barrier()

        for _rep in cutlass.range_constexpr((self._rows + MAX_BLOCKS - 1) // MAX_BLOCKS):
            _row_i = bidx + Int32(_rep * MAX_BLOCKS)
            if _row_i < Int32(self._rows):
                    row = Int64(_row_i)
                    p_addr = Int64(pref.toint()) + row * p_s * Int64(2)
                    d_addr = self_base + final_off + row * Int64(7168 * 2)
                    b_base = Int64(blocks_t.toint()) + row * br_s * Int64(2)
                    nm_addr = Int64(norm.toint())
                    o_addr = Int64(out.toint()) + row * o_s * Int64(2)
                    m_addr = Int64(mix_out.toint()) + row * m_s * Int64(2)

                    sw = cute.make_rmem_tensor((self._nelem,), Float32)
                    acc = cute.make_rmem_tensor((self._nelem,), Float32)
                    for k in cutlass.range_constexpr(self._nelem):
                        sw[k] = Float32(0.0)
                        acc[k] = Float32(0.0)

                    maximum = Float32(-float("inf"))
                    total = Float32(0.0)
                    last_scores = []
                    last_sd = []
                    last_sc = []
                    num_tiles = (self._sources + self._tile) // self._tile
                    last_tile = num_tiles - 1

                    if cutlass.const_expr(self._sources > 0):
                        if tidx < Int32(self._m_threads):
                            st_t = cute.make_tensor(score, cute.make_layout((Int64(7168),)))
                            for seg in cutlass.range_constexpr(self._segs):
                                pidx = tidx + Int32(seg * self._m_threads)
                                if pidx < Int32(896):
                                    for j in cutlass.range_constexpr(8):
                                        sw[seg * 8 + j] = st_t[Int64(pidx) * Int64(8) + Int64(j)]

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
                                            bw = ld_global_v4_u32(s_addr + Int64(pidx) * Int64(16))
                                            for j in cutlass.range_constexpr(4):
                                                vl, vh = unpack_bf16x2(bw[j])
                                                rb[seg * 8 + j * 2] = vl
                                                rb[seg * 8 + j * 2 + 1] = vh
                                ss_l = _pair_tree_dot_fma_f32(rb, rb, self._nelem)
                                sd_l = _pair_tree_dot_fma_f32(rb, sw, self._nelem)
                                ss, sd = _triton_bfly_reduce2_warps(ss_l, sd_l, sh_red, tidx, self._warps)
                                sc_v = _triton_rsqrt_7168(ss, eps)
                                t_scores.append(_mul_rn_f32(sd, sc_v))

                            tile_max = _tree_max_f32(t_scores)
                            peak = _max_f32(maximum, tile_max)
                            rescale = _triton_exp_f32(_sub_rn_f32(maximum, peak))
                            exps = [_triton_exp_f32(_sub_rn_f32(sv, peak)) for sv in t_scores]
                            total = _fma_rn_f32(total, rescale, _even_odd_sum_f32(exps))
                            if tidx < Int32(self._m_threads):
                                for seg in cutlass.range_constexpr(self._segs):
                                    pidx = tidx + Int32(seg * self._m_threads)
                                    if pidx < Int32(896):
                                        raw_v = [cute.make_rmem_tensor((8,), Float32) for _ in range(self._tile)]
                                        for kk in cutlass.range_constexpr(self._tile):
                                            src_id = t * self._tile + kk
                                            s_addr = b_base + Int64(src_id) * b_s * Int64(2)
                                            bw = ld_global_v4_u32(s_addr + Int64(pidx) * Int64(16))
                                            for j in cutlass.range_constexpr(4):
                                                vl, vh = unpack_bf16x2(bw[j])
                                                raw_v[kk][j * 2] = vl
                                                raw_v[kk][j * 2 + 1] = vh
                                        for j in cutlass.range_constexpr(8):
                                            p01 = _fma_rn_f32(exps[0], raw_v[0][j], _mul_rn_f32(exps[1], raw_v[1][j]))
                                            p23 = _fma_rn_f32(exps[2], raw_v[2][j], _mul_rn_f32(exps[3], raw_v[3][j]))
                                            s_tile = _add_rn_f32(p01, p23)
                                            acc[seg * 8 + j] = _fma_rn_f32(acc[seg * 8 + j], rescale, s_tile)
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
                                            bw = ld_global_v4_u32(s_addr + Int64(pidx) * Int64(16))
                                            for j in cutlass.range_constexpr(4):
                                                vl, vh = unpack_bf16x2(bw[j])
                                                rb[seg * 8 + j * 2] = vl
                                                rb[seg * 8 + j * 2 + 1] = vh
                                ss_l = _pair_tree_dot_fma_f32(rb, rb, self._nelem)
                                sd_l = _pair_tree_dot_fma_f32(rb, sw, self._nelem)
                                ss, sd = _triton_bfly_reduce2_warps(ss_l, sd_l, sh_red, tidx, self._warps)
                                sc_v = _triton_rsqrt_7168(ss, eps)
                                last_scores.append(_mul_rn_f32(sd, sc_v))
                                last_sd.append(sd)
                                last_sc.append(sc_v)
                            else:
                                last_scores.append(Float32(-float("inf")))
                                last_sd.append(Float32(0.0))
                                last_sc.append(Float32(0.0))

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
                                if cutlass.const_expr(self._mode == 2):
                                    pk = _ld_cg_v4_u32(d_addr + Int64(pidx) * Int64(16))
                                elif cutlass.const_expr(self._mode == 1):
                                    pw = ld_global_v4_u32(p_addr + Int64(pidx) * Int64(16))
                                    dw = _ld_cg_v4_u32(d_addr + Int64(pidx) * Int64(16))
                                    pk = []
                                    for j in cutlass.range_constexpr(4):
                                        pl, ph = unpack_bf16x2(pw[j])
                                        dl, dh = unpack_bf16x2(dw[j])
                                        pk.append(pack_f32x2_to_bf16x2(_add_rn_f32(pl, dl), _add_rn_f32(ph, dh)))
                                else:
                                    pk = ld_global_v4_u32(p_addr + Int64(pidx) * Int64(16))
                                for j in cutlass.range_constexpr(4):
                                    h_w[seg * 4 + j] = pk[j]
                                    ul, uh = unpack_bf16x2(pk[j])
                                    cur_f[seg * 8 + j * 2] = ul
                                    cur_f[seg * 8 + j * 2 + 1] = uh

                    row_sc = cute.make_tensor(steer_scale, cute.make_layout((Int64(self._rows),)))[row]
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
                                if cutlass.const_expr(self._mode != 0):
                                    st_global_v4_u32(
                                        p_addr + Int64(pidx) * Int64(16),
                                        h_w[seg * 4], h_w[seg * 4 + 1], h_w[seg * 4 + 2], h_w[seg * 4 + 3],
                                    )
                                if cutlass.const_expr(self._write >= 0):
                                    st_global_v4_u32(
                                        b_base + Int64(self._write) * b_s * Int64(2) + Int64(pidx) * Int64(16),
                                        h_w[seg * 4], h_w[seg * 4 + 1], h_w[seg * 4 + 2], h_w[seg * 4 + 3],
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
                                        st_global_v4_u32(
                                            m_addr + Int64(pidx) * Int64(16),
                                            h_w[seg * 4], h_w[seg * 4 + 1], h_w[seg * 4 + 2], h_w[seg * 4 + 3],
                                        )
                    else:
                        ss_c_l = _pair_tree_dot_fma_f32(cur_f, cur_f, self._nelem)
                        sd_c_l = _pair_tree_dot_fma_f32(cur_f, sw, self._nelem)
                        ss_c, sd_c = _triton_bfly_reduce2_warps(ss_c_l, sd_c_l, sh_red, tidx, self._warps)
                        sc_c = _triton_rsqrt_7168(ss_c, eps)
                        cur_slot = self._sources - last_tile * self._tile
                        last_scores[cur_slot] = _mul_rn_f32(sd_c, sc_c)
                        last_sd[cur_slot] = sd_c
                        last_sc[cur_slot] = sc_c

                        tile_max = _tree_max_f32(last_scores)
                        peak = _max_f32(maximum, tile_max)
                        rescale = _triton_exp_f32(_sub_rn_f32(maximum, peak))
                        neg_peak = _neg_f32(peak)
                        valid_in_last = self._sources + 1 - last_tile * self._tile
                        use_fma_score = (self._tile == 2) or (valid_in_last < 4)
                        exps = []
                        for kk in cutlass.range_constexpr(self._tile):
                            src_id = last_tile * self._tile + kk
                            if cutlass.const_expr(src_id > self._sources):
                                exps.append(_triton_exp_f32(_sub_rn_f32(Float32(-float("inf")), peak)))
                            elif cutlass.const_expr(use_fma_score):
                                exps.append(_triton_exp_f32(_fma_rn_f32(last_sd[kk], last_sc[kk], neg_peak)))
                            else:
                                exps.append(_triton_exp_f32(_sub_rn_f32(last_scores[kk], peak)))
                        total = _fma_rn_f32(total, rescale, _even_odd_sum_f32(exps))

                        if tidx < Int32(self._m_threads):
                            for seg in cutlass.range_constexpr(self._segs):
                                pidx = tidx + Int32(seg * self._m_threads)
                                if pidx < Int32(896):
                                    raw_v = [cute.make_rmem_tensor((8,), Float32) for _ in range(self._tile)]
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
                                            bw = ld_global_v4_u32(s_addr + Int64(pidx) * Int64(16))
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
                                                s_tile = _fma_rn_f32(exps[0], raw_v[0][jj], _mul_rn_f32(exps[1], raw_v[1][jj]))
                                            else:
                                                p01 = _fma_rn_f32(exps[0], raw_v[0][jj], _mul_rn_f32(exps[1], raw_v[1][jj]))
                                                p23 = _fma_rn_f32(exps[2], raw_v[2][jj], _mul_rn_f32(exps[3], raw_v[3][jj]))
                                                s_tile = _add_rn_f32(p01, p23)
                                            a_v = _fma_rn_f32(acc[seg * 8 + jj], rescale, s_tile)
                                            s_pair.append(_div_full_f32(a_v, total))
                                        p = pack_f32x2_to_bf16x2(s_pair[0], s_pair[1])
                                        pk.append(p)
                                        ml, mh = unpack_bf16x2(p)
                                        mixed[seg * 8 + j * 2] = ml
                                        mixed[seg * 8 + j * 2 + 1] = mh
                                    if cutlass.const_expr(self._aux):
                                        st_global_v4_u32(m_addr + Int64(pidx) * Int64(16), pk[0], pk[1], pk[2], pk[3])

                    tot_m = _triton_bfly_reduce1_warps(
                        _pair_tree_dot_fma_f32(mixed, mixed, self._nelem), sh_red, tidx, self._warps
                    )
                    rstd = _triton_rsqrt_7168(tot_m, oeps)
                    if tidx < Int32(self._m_threads):
                        for seg in cutlass.range_constexpr(self._segs):
                            pidx = tidx + Int32(seg * self._m_threads)
                            if pidx < Int32(896):
                                nw = ld_global_v4_u32(nm_addr + Int64(pidx) * Int64(16))
                                ow = []
                                for j in cutlass.range_constexpr(4):
                                    wl, wh = unpack_bf16x2(nw[j])
                                    np_v = pack_f32x2_to_bf16x2(
                                        _mul_rn_f32(mixed[seg * 8 + j * 2], rstd),
                                        _mul_rn_f32(mixed[seg * 8 + j * 2 + 1], rstd),
                                    )
                                    nl, nh = unpack_bf16x2(np_v)
                                    ow.append(pack_f32x2_to_bf16x2(_mul_rn_f32(wl, nl), _mul_rn_f32(wh, nh)))
                                st_global_v4_u32(o_addr + Int64(pidx) * Int64(16), ow[0], ow[1], ow[2], ow[3])
                    cute.arch.barrier()


@program_cache
def get_island_mix7168_steered_launcher(
    rank: int,
    rows: int,
    sources: int,
    write: int,
    mode: int,
    aux: bool,
    has_addend: bool,
    device_index: int,
    *,
    blocks: int = MAX_BLOCKS,
    active_blocks: int | None = None,
    use_full: bool | None = None,
    world_size: int = _MAX_WORLD_SIZE,
) -> Callable[..., None]:
    del device_index
    req_ab = 8 if active_blocks is None else int(active_blocks)
    ab = max(1, min(req_ab, int(blocks) - int(rows)))
    full = (int(rows) <= 8) if use_full is None else bool(use_full)
    launch = _IslandV4Mix7168SteeredLaunch(
        rank, rows, ab, sources, write, mode, aux, has_addend, use_full=full, world_size=world_size
    )
    slab_ph = make_ptr(cutlass.Uint8, 256, cute.AddressSpace.gmem, assumed_align=256)
    bf_ph = make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    f32_ph = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
    f32_4_ph = make_ptr(Float32, 4, cute.AddressSpace.gmem, assumed_align=4)
    raw = b12x_compile(
        launch,
        *(slab_ph for _ in range(_MAX_WORLD_SIZE)),
        bf_ph, bf_ph, bf_ph, bf_ph, f32_ph, bf_ph, bf_ph, bf_ph,
        f32_ph, f32_4_ph,
        1, 1, 1, 1, 1, 1, 1, 1, 1,
        Float32(1e-6), Float32(1e-6), Float32(1.0),
        1, current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "comm.pcie.island_v4_mix7168_steered.bf16",
            2,
            (int(rank), int(rows), int(ab), int(sources), int(write), int(mode), bool(aux), bool(has_addend), bool(full), int(world_size)),
            labels=("rank", "rows", "active_blocks", "sources", "write", "mode", "aux", "has_addend", "use_full", "world_size"),
        ),
    )

    def run(
        slab_addresses, input_address, addend_address, prefix_address, blocks_address,
        score_address, norm_address, out_address, mix_address,
        steer_basis_address, steer_scale_address,
        stage_offset, part_offset, final_offset, quarter_capacity,
        prefix_stride, block_row_stride, block_stride, output_stride, mixture_stride,
        eps, output_eps, steer_strength, blocks, stream=None,
    ):
        launch_stream = cuda_stream_from_int_or_current(cuda_stream_to_int(stream))
        require_min_compute_sms(int(blocks), stream=launch_stream, owner="PCIe island_v4_mix7168_steered")
        padded_slabs = tuple(slab_addresses) + (slab_addresses[0],) * (_MAX_WORLD_SIZE - len(slab_addresses))
        raw(
            *(make_ptr(cutlass.Uint8, int(a), cute.AddressSpace.gmem, assumed_align=256) for a in padded_slabs),
            make_ptr(cutlass.BFloat16, int(input_address), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, int(addend_address), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, int(prefix_address), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, int(blocks_address), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, int(score_address), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, int(norm_address), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, int(out_address), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, int(mix_address), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, int(steer_basis_address), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, int(steer_scale_address), cute.AddressSpace.gmem, assumed_align=4),
            int(stage_offset), int(part_offset), int(final_offset), int(quarter_capacity),
            int(prefix_stride), int(block_row_stride), int(block_stride), int(output_stride), int(mixture_stride),
            Float32(float(eps)), Float32(float(output_eps)), Float32(float(steer_strength)),
            int(blocks), launch_stream,
        )

    return attach_programs(run, raw)


@program_cache
def get_island_mix7168_wide_steered_launcher(
    rank: int,
    rows: int,
    sources: int,
    write: int,
    mode: int,
    aux: bool,
    has_addend: bool,
    device_index: int,
    *,
    blocks: int = MAX_BLOCKS,
    active_blocks: int | None = None,
    world_size: int = _MAX_WORLD_SIZE,
) -> Callable[..., None]:
    del device_index
    req_ab = (16 if int(rows) >= 60 else 8) if active_blocks is None else int(active_blocks)
    ab = max(1, min(req_ab, int(blocks)))
    _validate_wide_grid(rows, blocks, ab)
    launch = _IslandV4Mix7168WideSteeredLaunch(rank, rows, ab, sources, write, mode, aux, has_addend, world_size=world_size)
    slab_ph = make_ptr(cutlass.Uint8, 256, cute.AddressSpace.gmem, assumed_align=256)
    bf_ph = make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    f32_ph = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
    f32_4_ph = make_ptr(Float32, 4, cute.AddressSpace.gmem, assumed_align=4)
    raw = b12x_compile(
        launch,
        *(slab_ph for _ in range(_MAX_WORLD_SIZE)),
        bf_ph, bf_ph, bf_ph, bf_ph, f32_ph, bf_ph, bf_ph, bf_ph,
        f32_ph, f32_4_ph,
        1, 1, 1, 1, 1, 1, 1, 1, 1,
        Float32(1e-6), Float32(1e-6), Float32(1.0),
        1, current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "comm.pcie.island_v4_mix7168_wide_steered.bf16",
            3,
            (int(rank), int(rows), int(ab), int(sources), int(write), int(mode), bool(aux), bool(has_addend), int(world_size)),
            labels=("rank", "rows", "active_blocks", "sources", "write", "mode", "aux", "has_addend", "world_size"),
        ),
    )

    def run(
        slab_addresses, input_address, addend_address, prefix_address, blocks_address,
        score_address, norm_address, out_address, mix_address,
        steer_basis_address, steer_scale_address,
        stage_offset, part_offset, final_offset, quarter_capacity,
        prefix_stride, block_row_stride, block_stride, output_stride, mixture_stride,
        eps, output_eps, steer_strength, blocks, stream=None,
    ):
        _validate_wide_grid(rows, blocks, ab)
        launch_stream = cuda_stream_from_int_or_current(cuda_stream_to_int(stream))
        require_min_compute_sms(int(blocks), stream=launch_stream, owner="PCIe island_v4_mix7168_wide_steered")
        padded_slabs = tuple(slab_addresses) + (slab_addresses[0],) * (_MAX_WORLD_SIZE - len(slab_addresses))
        raw(
            *(make_ptr(cutlass.Uint8, int(a), cute.AddressSpace.gmem, assumed_align=256) for a in padded_slabs),
            make_ptr(cutlass.BFloat16, int(input_address), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, int(addend_address), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, int(prefix_address), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, int(blocks_address), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, int(score_address), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, int(norm_address), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, int(out_address), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, int(mix_address), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, int(steer_basis_address), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, int(steer_scale_address), cute.AddressSpace.gmem, assumed_align=4),
            int(stage_offset), int(part_offset), int(final_offset), int(quarter_capacity),
            int(prefix_stride), int(block_row_stride), int(block_stride), int(output_stride), int(mixture_stride),
            Float32(float(eps)), Float32(float(output_eps)), Float32(float(steer_strength)),
            int(blocks), launch_stream,
        )

    return attach_programs(run, raw)


__all__ = [
    "_IslandV4Mix7168SteeredLaunch",
    "_IslandV4Mix7168WideSteeredLaunch",
    "get_island_mix7168_steered_launcher",
    "get_island_mix7168_wide_steered_launcher",
]
