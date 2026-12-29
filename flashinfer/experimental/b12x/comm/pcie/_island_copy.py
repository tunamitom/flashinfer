"""Eight-batch TP16 island reduction using local SM writes and cross-root DMA."""

from functools import partial
from weakref import finalize

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32

from b12x._lib.compile_plan import attach_programs
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    cuda_stream_to_int,
    require_min_compute_sms,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.intrinsics.math import div_rn_f32, fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_v4_u32,
    st_global_v4_f32,
    st_global_v4_u32,
)
from ._dma_kernels import (
    _compile,
    _fake_ptr,
    _ld_global_f32,
    _ld_global_u32,
    _ld_global_v2_u32,
    _pack_bf16x2,
    _pack_i8x4,
    _ptr,
    _st_global_f32,
    _st_global_u32,
    _st_global_v2_u32,
    _unpack_bf16x2,
    _unpack_i8x4,
    _warp_amax_8,
)
from ._island_rs_cute import (
    MAX_BLOCKS,
    _ACTIVE_EPOCH_OFFSET,
    _AG_ARRIVED,
    _RS_ARRIVED,
    _XS_ARRIVED,
    _accumulate_payload_words,
    _atomic_add_global_u32,
    _load_payload_words,
    _pack_payload_words,
    _store_payload_words,
    _store_release_sys_u32,
    _wait_for,
    pack_f32x2_to_bf16x2,
    unpack_bf16x2,
)

# Each rank has one generation word and sixteen single-writer arrival words.
_FLAG_BYTES = 256


class _Rendezvous:
    def __init__(self, peers):
        self.peers = peers

    @cute.jit
    def __call__(
        self, counter: cute.Pointer, tx: tuple, rx: tuple, stream: cuda.CUstream
    ):
        self.kernel(counter, tx, rx).launch(
            grid=(1, 1, 1), block=(32, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, counter: cute.Pointer, tx: tuple, rx: tuple):
        lane, _, _ = cute.arch.thread_idx()
        tag = Uint32(0)
        if lane == Int32(0):
            tag = _atomic_add_global_u32(Int64(counter.toint()), Uint32(1)) + Uint32(1)
        tag = cute.arch.shuffle_sync(tag, offset=0)
        dest, source = Int64(0), Int64(0)
        for i in cutlass.range_constexpr(self.peers):
            if lane == Int32(i):
                dest = Int64(tx[i].toint())
                source = Int64(rx[i].toint())
        if lane < Int32(self.peers):
            _store_release_sys_u32(dest, tag)
        cute.arch.barrier()
        if lane < Int32(self.peers):
            _wait_for(source, tag, 0)


class _AdvanceOwnerEpoch:
    @cute.jit
    def __call__(
        self, header: cute.Pointer, blocks: Int32, active: Int32, stream: cuda.CUstream
    ):
        self.kernel(header, blocks, active).launch(
            grid=(1, 1, 1), block=(MAX_BLOCKS, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, header: cute.Pointer, blocks: Int32, active: Int32):
        block, _, _ = cute.arch.thread_idx()
        if block < blocks:
            header[block] = header[block] + Uint32(1)
        if block < active:
            slot = Int32(_ACTIVE_EPOCH_OFFSET // 4) + block
            epoch = header[slot] + Uint32(1)
            header[slot] = epoch
            # All peers have retired their preceding SM operation. The final
            # rendezvous publishes these local arrival words before its successor.
            for peer in cutlass.range_constexpr(4):
                offset = (block * Int32(4) + Int32(peer)) * Int32(128 // 4)
                header[Int32(_RS_ARRIVED // 4) + offset] = epoch
                header[Int32(_AG_ARRIVED // 4) + offset] = epoch
                header[Int32(_XS_ARRIVED // 4) + offset] = epoch * Uint32(2) + Uint32(1)


class _ReduceFour:
    def __init__(self, threads):
        self.threads = threads

    @cute.jit
    def __call__(
        self,
        inputs: tuple,
        out: cute.Pointer,
        words: Int64,
        blocks: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(inputs, out, words, blocks).launch(
            grid=(blocks, 1, 1), block=(self.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, inputs: tuple, out: cute.Pointer, words: Int64, blocks: Int32):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        thread = Int64(bid) * Int64(self.threads) + Int64(tid)
        stride = Int64(blocks) * Int64(self.threads)
        aligned = (
            Int64(out.toint())
            | Int64(inputs[0].toint())
            | Int64(inputs[1].toint())
            | Int64(inputs[2].toint())
            | Int64(inputs[3].toint())
        ) % Int64(16) == Int64(0)
        i = thread
        if aligned:
            v4 = words // Int64(4)
            while i < v4:
                base = i * Int64(4)
                totals = (Float32(0),) * 8
                for p in cutlass.range_constexpr(4):
                    w = _load_payload_words(inputs[p], base, 4)
                    totals = _accumulate_payload_words(totals, w, 4)
                packed = _pack_payload_words(totals, 4)
                _store_payload_words(out, base, packed, 4)
                i += stride
            i = v4 * Int64(4) + thread
        while i < words:
            lo, hi = Float32(0), Float32(0)
            for p in cutlass.range_constexpr(4):
                x, y = unpack_bf16x2(inputs[p][i])
                lo += x
                hi += y
            out[i] = pack_f32x2_to_bf16x2(lo, hi)
            i += stride


class _ReduceFourAndCross:
    """Bit-exact fused local four-way BF16 reduction and multi-island cross reduction."""

    def __init__(self, threads, self_island, num_islands=4):
        self.threads = threads
        self.self_island = int(self_island)
        self.num_islands = int(num_islands)

    @cute.jit
    def __call__(
        self,
        local_inputs: tuple,
        cross_inputs: tuple,
        out: cute.Pointer,
        words: Int64,
        blocks: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(local_inputs, cross_inputs, out, words, blocks).launch(
            grid=(blocks, 1, 1), block=(self.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        local_inputs: tuple,
        cross_inputs: tuple,
        out: cute.Pointer,
        words: Int64,
        blocks: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        thread = Int64(bid) * Int64(self.threads) + Int64(tid)
        stride = Int64(blocks) * Int64(self.threads)
        mask = (
            Int64(out.toint())
            | Int64(local_inputs[0].toint())
            | Int64(local_inputs[1].toint())
            | Int64(local_inputs[2].toint())
            | Int64(local_inputs[3].toint())
        )
        for j in cutlass.range_constexpr(self.num_islands):
            if j != self.self_island:
                mask = mask | Int64(cross_inputs[j].toint())
        aligned = mask % Int64(16) == Int64(0)
        i = thread
        if aligned:
            v4 = words // Int64(4)
            while i < v4:
                base = i * Int64(4)
                local_totals = (Float32(0),) * 8
                for p in cutlass.range_constexpr(4):
                    w = _load_payload_words(local_inputs[p], base, 4)
                    local_totals = _accumulate_payload_words(local_totals, w, 4)
                local_packed = _pack_payload_words(local_totals, 4)
                totals = (Float32(0),) * 8
                for j in cutlass.range_constexpr(self.num_islands):
                    if j == self.self_island:
                        totals = _accumulate_payload_words(totals, local_packed, 4)
                    else:
                        w = _load_payload_words(cross_inputs[j], base, 4)
                        totals = _accumulate_payload_words(totals, w, 4)
                packed = _pack_payload_words(totals, 4)
                _store_payload_words(out, base, packed, 4)
                i += stride
            i = v4 * Int64(4) + thread
        while i < words:
            lo, hi = Float32(0), Float32(0)
            for p in cutlass.range_constexpr(4):
                x, y = unpack_bf16x2(local_inputs[p][i])
                lo += x
                hi += y
            local_word = pack_f32x2_to_bf16x2(lo, hi)
            tlo, thi = Float32(0), Float32(0)
            for j in cutlass.range_constexpr(self.num_islands):
                w = local_word if j == self.self_island else cross_inputs[j][i]
                x, y = unpack_bf16x2(w)
                tlo += x
                thi += y
            out[i] = pack_f32x2_to_bf16x2(tlo, thi)
            i += stride


@cute.jit
def _load_bf16x16_f32(addr: Int64):
    w0, w1, w2, w3 = ld_global_v4_u32(addr)
    w4, w5, w6, w7 = ld_global_v4_u32(addr + Int64(16))
    v0, v1 = _unpack_bf16x2(w0)
    v2, v3 = _unpack_bf16x2(w1)
    v4, v5 = _unpack_bf16x2(w2)
    v6, v7 = _unpack_bf16x2(w3)
    v8, v9 = _unpack_bf16x2(w4)
    v10, v11 = _unpack_bf16x2(w5)
    v12, v13 = _unpack_bf16x2(w6)
    v14, v15 = _unpack_bf16x2(w7)
    return (v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)


@cute.jit
def _store_bf16x16_f32(addr: Int64, vals: tuple):
    st_global_v4_u32(
        addr,
        _pack_bf16x2(vals[0], vals[1]),
        _pack_bf16x2(vals[2], vals[3]),
        _pack_bf16x2(vals[4], vals[5]),
        _pack_bf16x2(vals[6], vals[7]),
    )
    st_global_v4_u32(
        addr + Int64(16),
        _pack_bf16x2(vals[8], vals[9]),
        _pack_bf16x2(vals[10], vals[11]),
        _pack_bf16x2(vals[12], vals[13]),
        _pack_bf16x2(vals[14], vals[15]),
    )


@cute.jit
def _amax16_pair_scale(vals: tuple) -> Float32:
    am = fmax_f32(fabs_f32(vals[0]), fabs_f32(vals[1]))
    for i in cutlass.range_constexpr(2, 16):
        am = fmax_f32(am, fabs_f32(vals[i]))
    am = fmax_f32(am, cute.arch.shuffle_sync_bfly(am, offset=1))
    sc = div_rn_f32(am, Float32(127.0))
    if not (am > Float32(0.0)):
        sc = Float32(1.0)
    return sc


@cute.jit
def _pack_and_store_i8x16_v4(
    dst_payload_addr: Int64,
    scale_base: Int64,
    blk: Int64,
    n_blk: Int64,
    lane: Int32,
    vals: tuple,
    scale: Float32,
):
    if blk < n_blk:
        inv = div_rn_f32(Float32(1.0), scale)
        p0 = _pack_i8x4(vals[0] * inv, vals[1] * inv, vals[2] * inv, vals[3] * inv)
        p1 = _pack_i8x4(vals[4] * inv, vals[5] * inv, vals[6] * inv, vals[7] * inv)
        p2 = _pack_i8x4(vals[8] * inv, vals[9] * inv, vals[10] * inv, vals[11] * inv)
        p3 = _pack_i8x4(vals[12] * inv, vals[13] * inv, vals[14] * inv, vals[15] * inv)
        st_global_v4_u32(dst_payload_addr, p0, p1, p2, p3)
    # Coalesce 4 consecutive FP32 scales per 8-lane group into 16B st.global.v4.f32!
    # All 32 lanes participate in shuffle_sync for warp convergence on tail iterations.
    s0 = scale
    s1 = cute.arch.shuffle_sync(scale, offset=(lane | Int32(2)))
    s2 = cute.arch.shuffle_sync(scale, offset=(lane | Int32(4)))
    s3 = cute.arch.shuffle_sync(scale, offset=(lane | Int32(6)))
    if (lane & Int32(7)) == Int32(0) and blk < n_blk:
        if blk + Int64(3) < n_blk:
            st_global_v4_f32(scale_base + blk * Int64(4), s0, s1, s2, s3)
        else:
            _st_global_f32(scale_base + blk * Int64(4), s0)
            if blk + Int64(1) < n_blk:
                _st_global_f32(scale_base + (blk + Int64(1)) * Int64(4), s1)
            if blk + Int64(2) < n_blk:
                _st_global_f32(scale_base + (blk + Int64(2)) * Int64(4), s2)


@cute.jit
def _accum_unpack_i8x16_v4(vals: tuple, pk_addr: Int64, sc: Float32):
    q0, q1, q2, q3 = ld_global_v4_u32(pk_addr)
    u0, u1, u2, u3 = _unpack_i8x4(q0)
    u4, u5, u6, u7 = _unpack_i8x4(q1)
    u8, u9, u10, u11 = _unpack_i8x4(q2)
    u12, u13, u14, u15 = _unpack_i8x4(q3)
    return (
        vals[0] + u0 * sc,
        vals[1] + u1 * sc,
        vals[2] + u2 * sc,
        vals[3] + u3 * sc,
        vals[4] + u4 * sc,
        vals[5] + u5 * sc,
        vals[6] + u6 * sc,
        vals[7] + u7 * sc,
        vals[8] + u8 * sc,
        vals[9] + u9 * sc,
        vals[10] + u10 * sc,
        vals[11] + u11 * sc,
        vals[12] + u12 * sc,
        vals[13] + u13 * sc,
        vals[14] + u14 * sc,
        vals[15] + u15 * sc,
    )


class _LocalTransferPackInt8Blk32:
    """Pack BF16 shards to symmetric INT8 + FP32 scale per 32-element block (16B coalesced v4 PCIe stores)."""

    def __init__(self, peers, threads):
        self.peers = int(peers)
        self.threads = int(threads)

    @cute.jit
    def __call__(
        self,
        sources: tuple,
        destinations: tuple,
        lengths: tuple,
        blocks: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(sources, destinations, lengths, blocks).launch(
            grid=(blocks, self.peers, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self, sources: tuple, destinations: tuple, lengths: tuple, blocks: Int32
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, peer, _ = cute.arch.block_idx()
        lane = Int32(tid) & Int32(31)
        g_lane = lane & Int32(1)
        warp_id = (Int64(bid) * Int64(self.threads) + Int64(tid)) // Int64(32)
        n_warps = (Int64(blocks) * Int64(self.threads)) // Int64(32)
        for p in cutlass.range_constexpr(self.peers):
            if peer == Int32(p):
                src_base = Int64(sources[p].toint())
                dst_base = Int64(destinations[p].toint())
                n_blk = lengths[p] // Int64(16)
                scale_base = dst_base + n_blk * Int64(32)
                blk_base = warp_id * Int64(16)
                while blk_base < n_blk:
                    blk = blk_base + Int64(lane >> Int32(1))
                    vals = (Float32(0.0),) * 16
                    scale = Float32(1.0)
                    if blk < n_blk:
                        off_bytes = blk * Int64(64) + Int64(g_lane) * Int64(32)
                        vals = _load_bf16x16_f32(src_base + off_bytes)
                        scale = _amax16_pair_scale(vals)
                    _pack_and_store_i8x16_v4(
                        dst_base + blk * Int64(32) + Int64(g_lane) * Int64(16),
                        scale_base,
                        blk,
                        n_blk,
                        lane,
                        vals,
                        scale,
                    )
                    blk_base += n_warps * Int64(16)


class _ReduceFourUnpackPackInt8Blk32:
    """Sum 1 local BF16 shard + 3 unpacked block-32 INT8 peer shards in FP32 and pack INT8 blk32 (16B v4)."""

    def __init__(self, threads, self_lane):
        self.threads = int(threads)
        self.self_lane = int(self_lane)

    @cute.jit
    def __call__(
        self,
        inputs: tuple,
        out: cute.Pointer,
        words: Int64,
        blocks: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(inputs, out, words, blocks).launch(
            grid=(blocks, 1, 1), block=(self.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, inputs: tuple, out: cute.Pointer, words: Int64, blocks: Int32):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        lane = Int32(tid) & Int32(31)
        g_lane = lane & Int32(1)
        warp_id = (Int64(bid) * Int64(self.threads) + Int64(tid)) // Int64(32)
        n_warps = (Int64(blocks) * Int64(self.threads)) // Int64(32)
        n_blk = words // Int64(16)
        scale_off = n_blk * Int64(32)
        out_base = Int64(out.toint())
        self_base = Int64(inputs[self.self_lane].toint())
        blk_base = warp_id * Int64(16)
        while blk_base < n_blk:
            blk = blk_base + Int64(lane >> Int32(1))
            vals = (Float32(0.0),) * 16
            scale = Float32(1.0)
            pk_off = blk * Int64(32) + Int64(g_lane) * Int64(16)
            if blk < n_blk:
                off_bytes = blk * Int64(64) + Int64(g_lane) * Int64(32)
                vals = _load_bf16x16_f32(self_base + off_bytes)
                sc_off = scale_off + blk * Int64(4)
                for k in cutlass.range_constexpr(4):
                    if k != self.self_lane:
                        pbase = Int64(inputs[k].toint())
                        sc = _ld_global_f32(pbase + sc_off)
                        vals = _accum_unpack_i8x16_v4(vals, pbase + pk_off, sc)
                scale = _amax16_pair_scale(vals)
            _pack_and_store_i8x16_v4(
                out_base + pk_off,
                out_base + scale_off,
                blk,
                n_blk,
                lane,
                vals,
                scale,
            )
            blk_base += n_warps * Int64(16)


class _ReduceFourAndCrossFullUnpackInt8Blk32:
    """Sum 1 local BF16 shard + 3 local INT8 blk32 + (num_islands-1) cross INT8 blk32 -> BF16 (16B v4)."""

    def __init__(self, threads, self_lane, self_island, num_islands=4):
        self.threads = int(threads)
        self.self_lane = int(self_lane)
        self.self_island = int(self_island)
        self.num_islands = int(num_islands)

    @cute.jit
    def __call__(
        self,
        local_inputs: tuple,
        cross_inputs: tuple,
        out: cute.Pointer,
        words: Int64,
        blocks: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(local_inputs, cross_inputs, out, words, blocks).launch(
            grid=(blocks, 1, 1), block=(self.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        local_inputs: tuple,
        cross_inputs: tuple,
        out: cute.Pointer,
        words: Int64,
        blocks: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        lane = Int32(tid) & Int32(31)
        g_lane = lane & Int32(1)
        warp_id = (Int64(bid) * Int64(self.threads) + Int64(tid)) // Int64(32)
        n_warps = (Int64(blocks) * Int64(self.threads)) // Int64(32)
        n_blk = words // Int64(16)
        scale_off = n_blk * Int64(32)
        out_base = Int64(out.toint())
        self_base = Int64(local_inputs[self.self_lane].toint())
        blk_base = warp_id * Int64(16)
        while blk_base < n_blk:
            blk = blk_base + Int64(lane >> Int32(1))
            if blk < n_blk:
                off_bytes = blk * Int64(64) + Int64(g_lane) * Int64(32)
                vals = _load_bf16x16_f32(self_base + off_bytes)
                pk_off = blk * Int64(32) + Int64(g_lane) * Int64(16)
                sc_off = scale_off + blk * Int64(4)
                for k in cutlass.range_constexpr(4):
                    if k != self.self_lane:
                        pbase = Int64(local_inputs[k].toint())
                        sc = _ld_global_f32(pbase + sc_off)
                        vals = _accum_unpack_i8x16_v4(vals, pbase + pk_off, sc)
                for j in cutlass.range_constexpr(self.num_islands):
                    if j != self.self_island:
                        cbase = Int64(cross_inputs[j].toint())
                        sc = _ld_global_f32(cbase + sc_off)
                        vals = _accum_unpack_i8x16_v4(vals, cbase + pk_off, sc)
                _store_bf16x16_f32(out_base + off_bytes, vals)
            blk_base += n_warps * Int64(16)


class _ReduceFourPackInt8Blk32:
    """Sum 4 local BF16 shards in FP32 and pack symmetric INT8 + FP32 scale per 32-element block (16B v4)."""

    def __init__(self, threads):
        self.threads = int(threads)

    @cute.jit
    def __call__(
        self,
        inputs: tuple,
        out: cute.Pointer,
        words: Int64,
        blocks: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(inputs, out, words, blocks).launch(
            grid=(blocks, 1, 1), block=(self.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, inputs: tuple, out: cute.Pointer, words: Int64, blocks: Int32):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        lane = Int32(tid) & Int32(31)
        g_lane = lane & Int32(1)
        warp_id = (Int64(bid) * Int64(self.threads) + Int64(tid)) // Int64(32)
        n_warps = (Int64(blocks) * Int64(self.threads)) // Int64(32)
        n_blk = words // Int64(16)
        scale_off = n_blk * Int64(32)
        out_base = Int64(out.toint())
        in0 = Int64(inputs[0].toint())
        in1 = Int64(inputs[1].toint())
        in2 = Int64(inputs[2].toint())
        in3 = Int64(inputs[3].toint())
        blk_base = warp_id * Int64(16)
        while blk_base < n_blk:
            blk = blk_base + Int64(lane >> Int32(1))
            vals = (Float32(0.0),) * 16
            scale = Float32(1.0)
            if blk < n_blk:
                off_bytes = blk * Int64(64) + Int64(g_lane) * Int64(32)
                v0 = _load_bf16x16_f32(in0 + off_bytes)
                v1 = _load_bf16x16_f32(in1 + off_bytes)
                v2 = _load_bf16x16_f32(in2 + off_bytes)
                v3 = _load_bf16x16_f32(in3 + off_bytes)
                vals = (
                    v0[0] + v1[0] + v2[0] + v3[0],
                    v0[1] + v1[1] + v2[1] + v3[1],
                    v0[2] + v1[2] + v2[2] + v3[2],
                    v0[3] + v1[3] + v2[3] + v3[3],
                    v0[4] + v1[4] + v2[4] + v3[4],
                    v0[5] + v1[5] + v2[5] + v3[5],
                    v0[6] + v1[6] + v2[6] + v3[6],
                    v0[7] + v1[7] + v2[7] + v3[7],
                    v0[8] + v1[8] + v2[8] + v3[8],
                    v0[9] + v1[9] + v2[9] + v3[9],
                    v0[10] + v1[10] + v2[10] + v3[10],
                    v0[11] + v1[11] + v2[11] + v3[11],
                    v0[12] + v1[12] + v2[12] + v3[12],
                    v0[13] + v1[13] + v2[13] + v3[13],
                    v0[14] + v1[14] + v2[14] + v3[14],
                    v0[15] + v1[15] + v2[15] + v3[15],
                )
                scale = _amax16_pair_scale(vals)
            _pack_and_store_i8x16_v4(
                out_base + blk * Int64(32) + Int64(g_lane) * Int64(16),
                out_base + scale_off,
                blk,
                n_blk,
                lane,
                vals,
                scale,
            )
            blk_base += n_warps * Int64(16)


class _ReduceFourAndCrossUnpackInt8Blk32:
    """Sum 4 local BF16 shards + unpacked block-32 INT8 remote island shards in FP32 -> BF16 (16B v4)."""

    def __init__(self, threads, self_island, num_islands=4):
        self.threads = int(threads)
        self.self_island = int(self_island)
        self.num_islands = int(num_islands)

    @cute.jit
    def __call__(
        self,
        local_inputs: tuple,
        cross_inputs: tuple,
        out: cute.Pointer,
        words: Int64,
        blocks: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(local_inputs, cross_inputs, out, words, blocks).launch(
            grid=(blocks, 1, 1), block=(self.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        local_inputs: tuple,
        cross_inputs: tuple,
        out: cute.Pointer,
        words: Int64,
        blocks: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        lane = Int32(tid) & Int32(31)
        g_lane = lane & Int32(1)
        warp_id = (Int64(bid) * Int64(self.threads) + Int64(tid)) // Int64(32)
        n_warps = (Int64(blocks) * Int64(self.threads)) // Int64(32)
        n_blk = words // Int64(16)
        scale_off = n_blk * Int64(32)
        out_base = Int64(out.toint())
        in0 = Int64(local_inputs[0].toint())
        in1 = Int64(local_inputs[1].toint())
        in2 = Int64(local_inputs[2].toint())
        in3 = Int64(local_inputs[3].toint())
        blk_base = warp_id * Int64(16)
        while blk_base < n_blk:
            blk = blk_base + Int64(lane >> Int32(1))
            if blk < n_blk:
                off_bytes = blk * Int64(64) + Int64(g_lane) * Int64(32)
                v0 = _load_bf16x16_f32(in0 + off_bytes)
                v1 = _load_bf16x16_f32(in1 + off_bytes)
                v2 = _load_bf16x16_f32(in2 + off_bytes)
                v3 = _load_bf16x16_f32(in3 + off_bytes)
                vals = (
                    v0[0] + v1[0] + v2[0] + v3[0],
                    v0[1] + v1[1] + v2[1] + v3[1],
                    v0[2] + v1[2] + v2[2] + v3[2],
                    v0[3] + v1[3] + v2[3] + v3[3],
                    v0[4] + v1[4] + v2[4] + v3[4],
                    v0[5] + v1[5] + v2[5] + v3[5],
                    v0[6] + v1[6] + v2[6] + v3[6],
                    v0[7] + v1[7] + v2[7] + v3[7],
                    v0[8] + v1[8] + v2[8] + v3[8],
                    v0[9] + v1[9] + v2[9] + v3[9],
                    v0[10] + v1[10] + v2[10] + v3[10],
                    v0[11] + v1[11] + v2[11] + v3[11],
                    v0[12] + v1[12] + v2[12] + v3[12],
                    v0[13] + v1[13] + v2[13] + v3[13],
                    v0[14] + v1[14] + v2[14] + v3[14],
                    v0[15] + v1[15] + v2[15] + v3[15],
                )
                pk_off = blk * Int64(32) + Int64(g_lane) * Int64(16)
                sc_off = scale_off + blk * Int64(4)
                for j in cutlass.range_constexpr(self.num_islands):
                    if j != self.self_island:
                        cbase = Int64(cross_inputs[j].toint())
                        sc = _ld_global_f32(cbase + sc_off)
                        vals = _accum_unpack_i8x16_v4(vals, cbase + pk_off, sc)
                _store_bf16x16_f32(out_base + off_bytes, vals)
            blk_base += n_warps * Int64(16)


def _coalesced_shard_spans(shard_indices):
    ordered = sorted(shard_indices)
    if not ordered:
        return ()
    spans = []
    begin = prev = ordered[0]
    for idx in ordered[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            spans.append((begin, prev - begin + 1))
            begin = prev = idx
    spans.append((begin, prev - begin + 1))
    return tuple(spans)


class _LocalTransfer:
    def __init__(self, peers, threads):
        self.peers = peers
        self.threads = threads

    @cute.jit
    def __call__(
        self,
        sources: tuple,
        destinations: tuple,
        lengths: tuple,
        blocks: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(sources, destinations, lengths, blocks).launch(
            grid=(blocks, self.peers, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self, sources: tuple, destinations: tuple, lengths: tuple, blocks: Int32
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, peer, _ = cute.arch.block_idx()
        thread = Int64(bid) * Int64(self.threads) + Int64(tid)
        stride = Int64(blocks) * Int64(self.threads)
        for p in cutlass.range_constexpr(self.peers):
            if peer == Int32(p):
                src = sources[p]
                dst = destinations[p]
                words = lengths[p]
                aligned = (Int64(src.toint()) | Int64(dst.toint())) % Int64(
                    16
                ) == Int64(0)
                i = thread
                if aligned:
                    while 4 * i + 3 < words:
                        values = _load_payload_words(src, 4 * i, 4)
                        _store_payload_words(dst, 4 * i, values, 4)
                        i += stride
                    i = (words // 4) * 4 + thread
                while i < words:
                    dst[i] = src[i]
                    i += stride


class _A2APackLocalPush:
    """Pack rank-owned rows into per-destination-island blocks on all four local lanes."""

    def __init__(self, threads, num_islands=4):
        self.threads = threads
        self.num_islands = int(num_islands)
        self.world_size = 4 * self.num_islands

    @cute.jit
    def __call__(
        self,
        src: cute.Pointer,
        destinations: tuple,
        st: Int64,
        c_words: Int64,
        lane: Int32,
        blocks: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(src, destinations, st, c_words, lane, blocks).launch(
            grid=(blocks, 4, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        src: cute.Pointer,
        destinations: tuple,
        st: Int64,
        c_words: Int64,
        lane: Int32,
        blocks: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, l_dst, _ = cute.arch.block_idx()
        thread = Int64(bid) * Int64(self.threads) + Int64(tid)
        stride = Int64(blocks) * Int64(self.threads)
        for p in cutlass.range_constexpr(4):
            if l_dst == Int32(p):
                dst = destinations[p]
                aligned = (Int64(src.toint()) | Int64(dst.toint())) % Int64(
                    16
                ) == Int64(0) and c_words % Int64(4) == Int64(0)
                if aligned:
                    c_v4 = c_words // Int64(4)
                    total_v4 = Int64(self.num_islands) * st * c_v4
                    idx = thread
                    while idx < total_v4:
                        col_v4 = idx % c_v4
                        tmp = idx // c_v4
                        row = tmp % st
                        i_dst = tmp // st
                        r_dst = i_dst * Int64(4) + Int64(p)
                        src_base = (
                            (row * Int64(self.world_size) + r_dst) * c_v4 + col_v4
                        ) * Int64(4)
                        dst_base = (
                            ((i_dst * Int64(4) + Int64(lane)) * st + row) * c_v4
                            + col_v4
                        ) * Int64(4)
                        values = _load_payload_words(src, src_base, 4)
                        _store_payload_words(dst, dst_base, values, 4)
                        idx += stride
                else:
                    total = Int64(self.num_islands) * st * c_words
                    idx = thread
                    while idx < total:
                        col = idx % c_words
                        tmp = idx // c_words
                        row = tmp % st
                        i_dst = tmp // st
                        r_dst = i_dst * Int64(4) + Int64(p)
                        src_idx = (
                            row * Int64(self.world_size) + r_dst
                        ) * c_words + col
                        dst_idx = (
                            (i_dst * Int64(4) + Int64(lane)) * st + row
                        ) * c_words + col
                        dst[dst_idx] = src[src_idx]
                        idx += stride


def _island_send_root(island: int, distance: int, num_islands: int) -> int:
    if num_islands == 4:
        return island ^ distance
    return (island + distance) % num_islands


def _island_recv_root(island: int, distance: int, num_islands: int) -> int:
    if num_islands == 4:
        return island ^ distance
    return (island - distance) % num_islands


def _island_distances(num_islands: int) -> tuple[tuple[int, ...], ...]:
    steps = num_islands - 1
    return tuple(
        tuple(1 + (owner + step) % steps for step in range(steps))
        for owner in range(4)
    )


def _island_cross_peers(rank: int, num_islands: int) -> tuple[int, ...]:
    island, lane = divmod(rank, 4)
    return tuple(
        4 * _island_send_root(island, d, num_islands) + lane
        for d in range(1, num_islands)
    )


def copy_scratch_bytes(quarter_words, world_size=16):
    num_islands = world_size // 4
    packet_words = quarter_words // num_islands
    return _FLAG_BYTES + ((6 + num_islands) * packet_words + 4 * quarter_words) * 4


class PacketTransport:
    def __init__(self, device, ipc):
        self.ipc = ipc
        self.started = torch.cuda.Event()
        self.finished = torch.cuda.Event()
        # A pooled stream can later become the graph's capture stream.
        with torch.cuda.device(device):
            prio_status, _lo, hi = cuda.cuCtxGetStreamPriorityRange()
            if prio_status == cuda.CUresult.CUDA_SUCCESS:
                status, handle = cuda.cuStreamCreateWithPriority(
                    cuda.CUstream_flags.CU_STREAM_NON_BLOCKING, hi
                )
            else:
                status, handle = cuda.cuStreamCreate(
                    cuda.CUstream_flags.CU_STREAM_NON_BLOCKING
                )
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(
                    f"creating the island packet stream failed: {status}"
                )
            try:
                self.stream = torch.cuda.ExternalStream(int(handle), device=device)
            except BaseException:
                cuda.cuStreamDestroy(handle)
                raise

        def release():
            with torch.cuda.device(device):
                (status,) = cuda.cuStreamDestroy(handle)
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(
                    f"destroying the island packet stream failed: {status}"
                )

        self.stream._b12x_release = finalize(self.stream, release)
        self.stream._b12x_release.atexit = False

    def close(self):
        if self.stream is not None:
            self.stream._b12x_release()
            self.stream = None


class PacketPrograms:
    def __init__(self, run):
        self.run = run

    def bind(self, transport):
        return attach_programs(partial(self.run, transport), self)


@program_cache
def get_packet_programs(rank, threads, device_index, world_size=16):
    del device_index  # Keep device-local program handles distinct in the process cache.
    if world_size not in (12, 16):
        raise ValueError(f"island packet programs require TP12 or TP16, got TP{world_size}")
    num_islands = world_size // 4
    total_peers = 3 + (num_islands - 1)
    ptr = _fake_ptr(Uint32, 4)
    rendezvous = _compile(
        "comm.pcie.island_ce.parallel_rendezvous_v2",
        (total_peers,),
        _Rendezvous(total_peers),
        ptr,
        (ptr,) * total_peers,
        (ptr,) * total_peers,
    )
    rendezvous3 = _compile(
        "comm.pcie.island_ce.parallel_rendezvous_v2",
        (3,),
        _Rendezvous(3),
        ptr,
        (ptr,) * 3,
        (ptr,) * 3,
    )
    reduce = _compile(
        "comm.pcie.island_ce.reduce4_v2",
        (threads,),
        _ReduceFour(threads),
        (ptr,) * 4,
        ptr,
        Int64(1),
        Int32(1),
    )
    advance_owner = _compile(
        "comm.pcie.hybrid.advance_owner_epoch",
        (),
        _AdvanceOwnerEpoch(),
        ptr,
        Int32(1),
        Int32(1),
    )
    island, lane = divmod(rank, 4)
    local = tuple(rank ^ d for d in (1, 2, 3))
    cross = _island_cross_peers(rank, num_islands)

    reduce_final = _compile(
        "comm.pcie.island_ce.reduce4_cross_v2",
        (threads, island, num_islands),
        _ReduceFourAndCross(threads, island, num_islands),
        (ptr,) * 4,
        (ptr,) * num_islands,
        ptr,
        Int64(1),
        Int32(1),
    )

    distances = _island_distances(num_islands)
    transfer = _compile(
        "comm.pcie.hybrid.local_transfer",
        (3, threads),
        _LocalTransfer(3, threads),
        (ptr,) * 3,
        (ptr,) * 3,
        (Int64(1),) * 3,
        Int32(1),
    )

    def run(
        link,
        slab_addresses,
        input_address,
        output_address,
        stage_offset,
        part_offset,
        final_offset,
        quarter_capacity,
        elements,
        blocks,
        stream=None,
        active_blocks=None,
        timing_address=0,
        timing_calls=0,
        timing_blocks=0,
        timing_slices=0,
    ):
        if len(slab_addresses) != world_size:
            raise ValueError(
                f"expected {world_size} slab addresses, got {len(slab_addresses)}"
            )
        if not 1 <= int(blocks) <= MAX_BLOCKS:
            raise ValueError(f"blocks must be in [1, {MAX_BLOCKS}], got {blocks}")
        active_blocks = blocks if active_blocks is None else active_blocks
        if not 1 <= int(active_blocks) <= int(blocks):
            raise ValueError("active blocks must fit the fixed physical grid")
        if timing_calls:
            raise ValueError("copy-engine collectives have no CTA timing records")
        transport = link.stream
        started = link.started
        finished = link.finished
        transport_stream = cuda_stream_from_int_or_current(transport.cuda_stream)
        main = (
            torch.cuda.current_stream()
            if stream is None
            else stream
            if isinstance(stream, torch.cuda.Stream)
            else torch.cuda.ExternalStream(
                cuda_stream_to_int(stream), device=transport.device
            )
        )
        if main.cuda_stream == transport.cuda_stream:
            raise ValueError("island packet compute and copy streams must be distinct")
        stream = cuda_stream_from_int_or_current(main.cuda_stream)
        require_min_compute_sms(
            1, stream=stream, owner="PCIe island copy rendezvous"
        )
        quarter_bytes = quarter_capacity * 4
        # The SM protocol keeps both of its banks through the next SM invocation.
        base_offset = (final_offset + 8 * quarter_bytes + 255) // 256 * 256
        bases = tuple(ptr + base_offset for ptr in slab_addresses)
        packet_bytes = quarter_bytes // num_islands
        stage = _FLAG_BYTES
        inbox = stage + 6 * packet_bytes
        assembled = inbox + num_islands * packet_bytes
        local_base = bases[rank]

        def ptr32(address):
            return _ptr(Uint32, address, 4)

        peers = local + cross
        arrivals = tuple(ptr32(local_base + 4 + 4 * p) for p in peers)
        publications = tuple(ptr32(bases[p] + 4 + 4 * rank) for p in peers)
        counter = ptr32(local_base)
        # Bytes [128..195] inside _FLAG_BYTES=256 hold disjoint 3-peer local rendezvous slots.
        arrivals3 = tuple(ptr32(local_base + 132 + 4 * p) for p in local)
        publications3 = tuple(ptr32(bases[p] + 132 + 4 * rank) for p in local)
        counter3 = ptr32(local_base + 128)

        def barrier():
            rendezvous(counter, publications, arrivals, stream)

        def barrier_local():
            rendezvous3(counter3, publications3, arrivals3, stream)

        def reduce_four(inputs, dst, words, target_stream=stream):
            reduce(
                tuple(ptr32(p) for p in inputs),
                ptr32(dst),
                words,
                active_blocks,
                target_stream,
            )

        pairs = elements // 2
        quarter = (pairs + 3) // 4
        stripe = (quarter + num_islands - 1) // num_islands

        def shard(owner, root):
            begin = min(quarter * owner + stripe * root, (owner + 1) * quarter, pairs)
            end = min(begin + stripe, (owner + 1) * quarter, pairs)
            return 4 * begin, end - begin

        def local_slot(target, sender, generation):
            peer_index = (sender % 4 ^ target % 4) - 1
            return (
                bases[target]
                + stage
                + (3 * (generation % 2) + peer_index) * packet_bytes
            )

        self_partial = local_base + inbox + island * packet_bytes

        def local_inputs_for(root, generation):
            offset, count = shard(lane, root)
            inputs = tuple(
                input_address + offset
                if other == lane
                else local_slot(rank, 4 * island + other, generation)
                for other in range(4)
            )
            return inputs, offset, count

        def local_sum(root, generation, target_stream=stream):
            inputs, _, count = local_inputs_for(root, generation)
            reduce_four(inputs, self_partial, count, target_stream)

        total_batches = 2 * num_islands
        for batch in range(total_batches):
            if batch == num_islands:
                local_inputs, offset, count = local_inputs_for(island, num_islands - 1)
                cross_inputs = tuple(
                    local_base + inbox + j * packet_bytes for j in range(num_islands)
                )
                reduce_final(
                    tuple(ptr32(p) for p in local_inputs),
                    tuple(ptr32(p) for p in cross_inputs),
                    ptr32(local_base + assembled + offset),
                    count,
                    active_blocks,
                    stream,
                )

            if 1 <= batch <= total_batches - 2:
                reducing = batch < num_islands
                distance = distances[lane][
                    batch - 1 if reducing else batch - num_islands
                ]
                peer_root = _island_send_root(island, distance, num_islands)
                target = 4 * peer_root + lane
                started.record(main)
                transport.wait_event(started)
                if reducing:
                    local_sum(peer_root, batch - 1, transport_stream)
                    _, count = shard(lane, peer_root)
                    src = self_partial
                    dst = bases[target] + inbox + island * packet_bytes
                else:
                    offset, count = shard(lane, island)
                    src = local_base + assembled + offset
                    dst = bases[target] + assembled + offset
                if count:
                    link.ipc.cudaMemcpyAsync(dst, src, count * 4, int(transport_stream))
                finished.record(transport)

            copies = []
            for target in local:
                if batch < num_islands:
                    owner = target % 4
                    root = (
                        island
                        if batch == num_islands - 1
                        else _island_send_root(
                            island, distances[owner][batch], num_islands
                        )
                    )
                    offset, count = shard(owner, root)
                    src = input_address + offset
                    dst = local_slot(target, rank, batch)
                else:
                    root = (
                        island
                        if batch == num_islands
                        else _island_recv_root(
                            island,
                            distances[lane][batch - num_islands - 1],
                            num_islands,
                        )
                    )
                    offset, count = shard(lane, root)
                    src = local_base + assembled + offset
                    dst = bases[target] + assembled + offset
                copies.append((ptr32(src), ptr32(dst), count))
            sources, destinations, lengths = zip(*copies)
            transfer(sources, destinations, lengths, active_blocks, stream)
            if 1 <= batch <= total_batches - 2:
                main.wait_event(finished)
                barrier()
            elif batch == 0:
                barrier_local()
            else:
                # Final batch only writes intra-island slots of assembled; settle them
                # with a 3-peer local barrier so the output copy and SM owner-epoch
                # advance both retire before the final all-peer rendezvous.
                barrier_local()
                link.ipc.cudaMemcpyAsync(
                    output_address, local_base + assembled, pairs * 4, int(stream)
                )
                advance_owner(
                    ptr32(slab_addresses[rank]), blocks, active_blocks, stream
                )
                barrier()

    return attach_programs(
        PacketPrograms(run),
        reduce,
        reduce_final,
        advance_owner,
        transfer,
        rendezvous,
        rendezvous3,
    )


def _setup_packet_context(
    rank,
    link,
    slab_addresses,
    final_offset,
    quarter_capacity,
    blocks,
    active_blocks,
    stream,
    timing_calls,
    rendezvous,
    rendezvous3,
    *,
    world_size=16,
    rendezvous_cross=None,
):
    if len(slab_addresses) != world_size:
        raise ValueError(
            f"expected {world_size} slab addresses, got {len(slab_addresses)}"
        )
    num_islands = world_size // 4
    if not 1 <= int(blocks) <= MAX_BLOCKS:
        raise ValueError(f"blocks must be in [1, {MAX_BLOCKS}], got {blocks}")
    active_blocks = blocks if active_blocks is None else active_blocks
    if not 1 <= int(active_blocks) <= int(blocks):
        raise ValueError("active blocks must fit the fixed physical grid")
    if timing_calls:
        raise ValueError("copy-engine collectives have no CTA timing records")
    transport = link.stream
    started = link.started
    finished = link.finished
    transport_stream = cuda_stream_from_int_or_current(transport.cuda_stream)
    main = (
        torch.cuda.current_stream()
        if stream is None
        else stream
        if isinstance(stream, torch.cuda.Stream)
        else torch.cuda.ExternalStream(
            cuda_stream_to_int(stream), device=transport.device
        )
    )
    if main.cuda_stream == transport.cuda_stream:
        raise ValueError("island packet compute and copy streams must be distinct")
    cu_stream = cuda_stream_from_int_or_current(main.cuda_stream)
    require_min_compute_sms(
        1, stream=cu_stream, owner="PCIe island copy rendezvous"
    )
    quarter_bytes = quarter_capacity * 4
    base_offset = (final_offset + 8 * quarter_bytes + 255) // 256 * 256
    bases = tuple(ptr + base_offset for ptr in slab_addresses)
    packet_bytes = quarter_bytes // num_islands
    stage = _FLAG_BYTES
    inbox = stage + 6 * packet_bytes
    assembled = inbox + num_islands * packet_bytes
    local_base = bases[rank]

    def ptr32(address):
        return _ptr(Uint32, address, 4)

    island = rank // 4
    local = tuple(rank ^ d for d in (1, 2, 3))
    cross = _island_cross_peers(rank, num_islands)
    peers = local + cross
    arrivals = tuple(ptr32(local_base + 4 + 4 * p) for p in peers)
    publications = tuple(ptr32(bases[p] + 4 + 4 * rank) for p in peers)
    counter = ptr32(local_base)
    arrivals3 = tuple(ptr32(local_base + 132 + 4 * p) for p in local)
    publications3 = tuple(ptr32(bases[p] + 132 + 4 * rank) for p in local)
    counter3 = ptr32(local_base + 128)
    # Bytes [208..227] inside _FLAG_BYTES=256 hold disjoint cross-island rendezvous slots
    # indexed by sender island (works for both 3 and 4 islands regardless of peer order).
    arrivals_cross = tuple(ptr32(local_base + 212 + 4 * (p // 4)) for p in cross)
    publications_cross = tuple(ptr32(bases[p] + 212 + 4 * island) for p in cross)
    counter_cross = ptr32(local_base + 208)
    cross_rv = rendezvous3 if rendezvous_cross is None else rendezvous_cross

    def barrier():
        rendezvous(counter, publications, arrivals, cu_stream)

    def barrier_local():
        rendezvous3(counter3, publications3, arrivals3, cu_stream)

    def barrier_cross():
        cross_rv(counter_cross, publications_cross, arrivals_cross, cu_stream)

    return (
        main,
        cu_stream,
        transport,
        transport_stream,
        started,
        finished,
        active_blocks,
        quarter_bytes,
        packet_bytes,
        stage,
        inbox,
        assembled,
        bases,
        local_base,
        ptr32,
        barrier,
        barrier_local,
        barrier_cross,
    )


@program_cache
def get_reduce_scatter_programs(
    rank, threads, device_index, transport="sm_local", world_size=16, wire="bf16"
):
    del device_index
    if world_size not in (12, 16):
        raise ValueError(
            f"island reduce_scatter requires TP12 or TP16, got TP{world_size}"
        )
    if transport not in ("sm_local", "ce_local"):
        raise ValueError(f"unsupported island reduce_scatter transport {transport!r}")
    if wire not in ("bf16", "int8_blk32", "int8_blk32_cross"):
        raise ValueError(f"unsupported island reduce_scatter wire {wire!r}")
    use_i8_full = wire == "int8_blk32" and transport != "ce_local"
    use_i8_cross = wire == "int8_blk32_cross" or (
        wire == "int8_blk32" and transport == "ce_local"
    )
    use_i8 = use_i8_full or use_i8_cross
    num_islands = world_size // 4
    total_peers = 3 + (num_islands - 1)
    island, lane = divmod(rank, 4)
    ptr = _fake_ptr(Uint32, 4)
    rendezvous = _compile(
        "comm.pcie.island_ce.parallel_rendezvous_v2",
        (total_peers,),
        _Rendezvous(total_peers),
        ptr,
        (ptr,) * total_peers,
        (ptr,) * total_peers,
    )
    rendezvous3 = _compile(
        "comm.pcie.island_ce.parallel_rendezvous_v2",
        (3,),
        _Rendezvous(3),
        ptr,
        (ptr,) * 3,
        (ptr,) * 3,
    )
    cross_threads = 512 if transport == "ce_local" else threads
    if use_i8_full:
        reduce = _compile(
            "comm.pcie.island_ce.reduce4_unpack_pack_i8_blk32_v2",
            (cross_threads, lane),
            _ReduceFourUnpackPackInt8Blk32(cross_threads, lane),
            (ptr,) * 4,
            ptr,
            Int64(1),
            Int32(1),
        )
    elif use_i8_cross:
        reduce = _compile(
            "comm.pcie.island_ce.reduce4_pack_i8_blk32_v2",
            (cross_threads,),
            _ReduceFourPackInt8Blk32(cross_threads),
            (ptr,) * 4,
            ptr,
            Int64(1),
            Int32(1),
        )
    else:
        reduce = _compile(
            "comm.pcie.island_ce.reduce4_v2",
            (cross_threads,),
            _ReduceFour(cross_threads),
            (ptr,) * 4,
            ptr,
            Int64(1),
            Int32(1),
        )
    advance_owner = _compile(
        "comm.pcie.hybrid.advance_owner_epoch",
        (),
        _AdvanceOwnerEpoch(),
        ptr,
        Int32(1),
        Int32(1),
    )
    if use_i8_full:
        transfer = _compile(
            "comm.pcie.hybrid.local_transfer_pack_i8_blk32_v2",
            (3, threads),
            _LocalTransferPackInt8Blk32(3, threads),
            (ptr,) * 3,
            (ptr,) * 3,
            (Int64(1),) * 3,
            Int32(1),
        )
    else:
        transfer = (
            None
            if transport == "ce_local"
            else _compile(
                "comm.pcie.hybrid.local_transfer",
                (3, threads),
                _LocalTransfer(3, threads),
                (ptr,) * 3,
                (ptr,) * 3,
                (Int64(1),) * 3,
                Int32(1),
            )
        )
    local = tuple(rank ^ d for d in (1, 2, 3))
    distances = _island_distances(num_islands)
    if use_i8_full:
        reduce_final = _compile(
            "comm.pcie.island_ce.reduce4_cross_full_unpack_i8_blk32_v2",
            (threads, lane, island, num_islands),
            _ReduceFourAndCrossFullUnpackInt8Blk32(threads, lane, island, num_islands),
            (ptr,) * 4,
            (ptr,) * num_islands,
            ptr,
            Int64(1),
            Int32(1),
        )
    elif use_i8_cross:
        reduce_final = _compile(
            "comm.pcie.island_ce.reduce4_cross_unpack_i8_blk32_v2",
            (threads, island, num_islands),
            _ReduceFourAndCrossUnpackInt8Blk32(threads, island, num_islands),
            (ptr,) * 4,
            (ptr,) * num_islands,
            ptr,
            Int64(1),
            Int32(1),
        )
    else:
        reduce_final = _compile(
            "comm.pcie.island_ce.reduce4_cross_v2",
            (threads, island, num_islands),
            _ReduceFourAndCross(threads, island, num_islands),
            (ptr,) * 4,
            (ptr,) * num_islands,
            ptr,
            Int64(1),
            Int32(1),
        )

    def run(
        link,
        slab_addresses,
        input_address,
        output_address,
        stage_offset,
        part_offset,
        final_offset,
        quarter_capacity,
        elements,
        blocks,
        stream=None,
        active_blocks=None,
        timing_address=0,
        timing_calls=0,
        timing_blocks=0,
        timing_slices=0,
    ):
        del stage_offset, part_offset, timing_address, timing_blocks, timing_slices
        (
            main,
            cu_stream,
            transport_s,
            transport_stream,
            started,
            finished,
            active_blocks,
            _quarter_bytes,
            packet_bytes,
            stage,
            inbox,
            _assembled,
            bases,
            local_base,
            ptr32,
            barrier,
            barrier_local,
            _barrier_cross,
        ) = _setup_packet_context(
            rank,
            link,
            slab_addresses,
            final_offset,
            quarter_capacity,
            blocks,
            active_blocks,
            stream,
            timing_calls,
            rendezvous,
            rendezvous3,
            world_size=world_size,
        )
        pairs = elements // 2
        if elements % (world_size * 2) != 0:
            raise ValueError(
                f"island reduce_scatter requires elements divisible by {world_size * 2}, got {elements}"
            )
        shard_pairs = pairs // world_size
        if shard_pairs * 4 > packet_bytes:
            raise ValueError("island reduce_scatter shard exceeds packet buffer")
        if use_i8 and shard_pairs % 16 != 0:
            raise ValueError(
                f"island reduce_scatter wire='int8_blk32' requires 32-element aligned shard, got {shard_pairs * 2}"
            )
        cross_bytes = (shard_pairs // 16) * 36 if use_i8 else shard_pairs * 4

        def rank_shard(owner, root):
            begin = (4 * root + owner) * shard_pairs
            return 4 * begin, shard_pairs

        def local_slot(target, sender, generation):
            peer_index = (sender % 4 ^ target % 4) - 1
            return (
                bases[target]
                + stage
                + (3 * (generation % 2) + peer_index) * packet_bytes
            )

        def reduce_four(
            inputs, dst, words, target_stream=cu_stream, grid_blocks=active_blocks
        ):
            reduce(
                tuple(ptr32(p) for p in inputs),
                ptr32(dst),
                words,
                grid_blocks,
                target_stream,
            )

        self_partial = local_base + inbox + island * packet_bytes

        def local_inputs_for(root, generation):
            offset, count = rank_shard(lane, root)
            inputs = tuple(
                input_address + offset
                if other == lane
                else local_slot(rank, 4 * island + other, generation)
                for other in range(4)
            )
            return inputs, count

        def local_sum(root, generation, target_stream=cu_stream):
            inputs, count = local_inputs_for(root, generation)
            reduce_four(inputs, self_partial, count, target_stream)

        if transport == "ce_local":
            # Flipped engine assignment for compute-overlapped collectives:
            # Intra-4 (55 GB/s, 3 peers) runs on the copy engine (0 SMs), while
            # cross-island fuses reduce4 + remote store onto 1 SM CTA.
            local_copy_bytes = cross_bytes if use_i8_full else shard_pairs * 4
            for batch in range(num_islands):
                if use_i8_full and shard_pairs:
                    pack_copies = []
                    for p_idx, target in enumerate(local):
                        owner = target % 4
                        root = (
                            island
                            if batch == num_islands - 1
                            else _island_send_root(
                                island, distances[owner][batch], num_islands
                            )
                        )
                        offset, count = rank_shard(owner, root)
                        pack_dst = local_base + _assembled + p_idx * packet_bytes
                        pack_copies.append((ptr32(input_address + offset), ptr32(pack_dst), count))
                    psrc, pdst, plen = zip(*pack_copies)
                    transfer(psrc, pdst, plen, min(active_blocks, 4), cu_stream)
                started.record(main)
                transport_s.wait_event(started)
                if shard_pairs:
                    for p_idx, target in enumerate(local):
                        owner = target % 4
                        root = (
                            island
                            if batch == num_islands - 1
                            else _island_send_root(
                                island, distances[owner][batch], num_islands
                            )
                        )
                        offset, _count = rank_shard(owner, root)
                        src_addr = (
                            local_base + _assembled + p_idx * packet_bytes
                            if use_i8_full
                            else input_address + offset
                        )
                        link.ipc.cudaMemcpyAsync(
                            local_slot(target, rank, batch),
                            src_addr,
                            local_copy_bytes,
                            int(transport_stream),
                        )
                finished.record(transport_s)

                if 1 <= batch <= num_islands - 1:
                    distance = distances[lane][batch - 1]
                    peer_root = _island_send_root(island, distance, num_islands)
                    target = 4 * peer_root + lane
                    dst = bases[target] + inbox + island * packet_bytes
                    inputs, count = local_inputs_for(peer_root, batch - 1)
                    reduce_four(inputs, dst, count, cu_stream, grid_blocks=1)

                main.wait_event(finished)
                if batch == 0:
                    barrier_local()
                else:
                    barrier()

            local_inputs, _ = local_inputs_for(island, num_islands - 1)
            cross_inputs = tuple(
                local_base + inbox + j * packet_bytes for j in range(num_islands)
            )
            reduce_final(
                tuple(ptr32(p) for p in local_inputs),
                tuple(ptr32(p) for p in cross_inputs),
                ptr32(output_address),
                shard_pairs,
                min(active_blocks, 8),
                cu_stream,
            )
            advance_owner(ptr32(slab_addresses[rank]), blocks, active_blocks, cu_stream)
            barrier()
            return

        for batch in range(num_islands):
            if 1 <= batch <= num_islands - 1:
                distance = distances[lane][batch - 1]
                peer_root = _island_send_root(island, distance, num_islands)
                target = 4 * peer_root + lane
                dst = bases[target] + inbox + island * packet_bytes
                started.record(main)
                transport_s.wait_event(started)
                local_sum(peer_root, batch - 1, transport_stream)
                if cross_bytes:
                    link.ipc.cudaMemcpyAsync(
                        dst, self_partial, cross_bytes, int(transport_stream)
                    )
                finished.record(transport_s)

            copies = []
            for target in local:
                owner = target % 4
                root = (
                    island
                    if batch == num_islands - 1
                    else _island_send_root(
                        island, distances[owner][batch], num_islands
                    )
                )
                offset, count = rank_shard(owner, root)
                copies.append(
                    (
                        ptr32(input_address + offset),
                        ptr32(local_slot(target, rank, batch)),
                        count,
                    )
                )
            sources, destinations, lengths = zip(*copies)
            transfer(sources, destinations, lengths, active_blocks, cu_stream)
            if batch == 0:
                barrier_local()
            else:
                main.wait_event(finished)
                barrier()

        local_inputs, _ = local_inputs_for(island, num_islands - 1)
        cross_inputs = tuple(
            local_base + inbox + j * packet_bytes for j in range(num_islands)
        )
        reduce_final(
            tuple(ptr32(p) for p in local_inputs),
            tuple(ptr32(p) for p in cross_inputs),
            ptr32(output_address),
            shard_pairs,
            active_blocks,
            cu_stream,
        )
        # Publish SM owner-epoch updates and guarantee every peer finished
        # consuming inbox/stage before any successor writes into them.
        advance_owner(ptr32(slab_addresses[rank]), blocks, active_blocks, cu_stream)
        barrier()

    attached = (
        (reduce, reduce_final, advance_owner, rendezvous, rendezvous3)
        if transfer is None
        else (reduce, reduce_final, advance_owner, transfer, rendezvous, rendezvous3)
    )
    return attach_programs(PacketPrograms(run), *attached)


@program_cache
def get_all_gather_programs(
    rank, threads, device_index, transport="sm_local", world_size=16
):
    del device_index
    if world_size not in (12, 16):
        raise ValueError(
            f"island all_gather requires TP12 or TP16, got TP{world_size}"
        )
    if transport not in ("sm_local", "ce_local"):
        raise ValueError(f"unsupported island all_gather transport {transport!r}")
    num_islands = world_size // 4
    total_peers = 3 + (num_islands - 1)
    ptr = _fake_ptr(Uint32, 4)
    rendezvous = _compile(
        "comm.pcie.island_ce.parallel_rendezvous_v2",
        (total_peers,),
        _Rendezvous(total_peers),
        ptr,
        (ptr,) * total_peers,
        (ptr,) * total_peers,
    )
    rendezvous3 = _compile(
        "comm.pcie.island_ce.parallel_rendezvous_v2",
        (3,),
        _Rendezvous(3),
        ptr,
        (ptr,) * 3,
        (ptr,) * 3,
    )
    advance_owner = _compile(
        "comm.pcie.hybrid.advance_owner_epoch",
        (),
        _AdvanceOwnerEpoch(),
        ptr,
        Int32(1),
        Int32(1),
    )
    if transport == "ce_local":
        transfer = _compile(
            "comm.pcie.hybrid.local_transfer",
            (1, 512),
            _LocalTransfer(1, 512),
            (ptr,),
            (ptr,),
            (Int64(1),),
            Int32(1),
        )
    else:
        transfer = _compile(
            "comm.pcie.hybrid.local_transfer",
            (3, threads),
            _LocalTransfer(3, threads),
            (ptr,) * 3,
            (ptr,) * 3,
            (Int64(1),) * 3,
            Int32(1),
        )
    island, lane = divmod(rank, 4)
    local = tuple(rank ^ d for d in (1, 2, 3))
    other_lanes = tuple(other for other in range(4) if other != lane)
    distances = _island_distances(num_islands)
    # Shards settled in local assembled after each step's barrier, coalesced into
    # contiguous spans so D2D copies overlap with the next step's LocalTransfer.
    step_copy_spans = [()]
    for step in range(1, num_islands):
        if step == 1:
            settled = [4 * island + other for other in other_lanes]
        else:
            settled = [
                4
                * _island_recv_root(
                    island, distances[other][step - 2], num_islands
                )
                + other
                for other in other_lanes
            ]
        settled.append(
            4 * _island_recv_root(island, distances[lane][step - 1], num_islands)
            + lane
        )
        step_copy_spans.append(_coalesced_shard_spans(settled))
    step_copy_spans = tuple(step_copy_spans)
    tail_copy_spans = _coalesced_shard_spans(
        [
            4
            * _island_recv_root(
                island, distances[other][num_islands - 2], num_islands
            )
            + other
            for other in other_lanes
        ]
    )

    def run(
        link,
        slab_addresses,
        input_address,
        output_address,
        stage_offset,
        part_offset,
        final_offset,
        quarter_capacity,
        elements,
        blocks,
        stream=None,
        active_blocks=None,
        timing_address=0,
        timing_calls=0,
        timing_blocks=0,
        timing_slices=0,
    ):
        del stage_offset, part_offset, timing_address, timing_blocks, timing_slices
        (
            main,
            cu_stream,
            transport_s,
            transport_stream,
            started,
            finished,
            active_blocks,
            _quarter_bytes,
            packet_bytes,
            _stage,
            _inbox,
            assembled,
            bases,
            local_base,
            ptr32,
            barrier,
            barrier_local,
            _barrier_cross,
        ) = _setup_packet_context(
            rank,
            link,
            slab_addresses,
            final_offset,
            quarter_capacity,
            blocks,
            active_blocks,
            stream,
            timing_calls,
            rendezvous,
            rendezvous3,
            world_size=world_size,
        )
        if elements % 2 != 0:
            raise ValueError(
                f"island all_gather requires even shard elements, got {elements}"
            )
        shard_pairs = elements // 2
        shard_bytes = shard_pairs * 4
        if shard_bytes > packet_bytes:
            raise ValueError("island all_gather shard exceeds packet buffer")

        def rank_shard(owner, root):
            begin = (4 * root + owner) * shard_pairs
            return 4 * begin, shard_pairs

        def copy_spans(spans, target_stream_int):
            if not shard_bytes:
                return
            for begin_shard, count_shards in spans:
                offset = begin_shard * shard_bytes
                link.ipc.cudaMemcpyAsync(
                    output_address + offset,
                    local_base + assembled + offset,
                    count_shards * shard_bytes,
                    target_stream_int,
                )

        own_offset, _ = rank_shard(lane, island)

        if transport == "ce_local":
            for step in range(num_islands):
                started.record(main)
                transport_s.wait_event(started)
                if shard_bytes:
                    if step == 0:
                        src_addr = input_address
                        dst_off = own_offset
                    else:
                        root = _island_recv_root(
                            island, distances[lane][step - 1], num_islands
                        )
                        dst_off, _ = rank_shard(lane, root)
                        src_addr = local_base + assembled + dst_off
                    for target in local:
                        link.ipc.cudaMemcpyAsync(
                            bases[target] + assembled + dst_off,
                            src_addr,
                            shard_bytes,
                            int(transport_stream),
                        )
                finished.record(transport_s)

                if step < num_islands - 1 and shard_pairs:
                    distance = distances[lane][step]
                    peer_root = _island_send_root(island, distance, num_islands)
                    target = 4 * peer_root + lane
                    transfer(
                        (ptr32(input_address),),
                        (ptr32(bases[target] + assembled + own_offset),),
                        (shard_pairs,),
                        1,
                        cu_stream,
                    )
                if step == 0:
                    if shard_bytes:
                        link.ipc.cudaMemcpyAsync(
                            output_address + own_offset,
                            input_address,
                            shard_bytes,
                            int(cu_stream),
                        )
                else:
                    copy_spans(step_copy_spans[step], int(cu_stream))

                main.wait_event(finished)
                if step < num_islands - 1:
                    barrier()
                else:
                    # Final step only writes intra-island slots of assembled; settle them
                    # with a 3-peer local barrier, drain the final spans into output,
                    # then retire assembled and advance SM owner epochs together.
                    barrier_local()
                    copy_spans(tail_copy_spans, int(cu_stream))
                    advance_owner(
                        ptr32(slab_addresses[rank]), blocks, active_blocks, cu_stream
                    )
                    barrier()
            return

        for step in range(num_islands):
            started.record(main)
            transport_s.wait_event(started)
            if step < num_islands - 1:
                distance = distances[lane][step]
                peer_root = _island_send_root(island, distance, num_islands)
                target = 4 * peer_root + lane
                dst = bases[target] + assembled + own_offset
                if shard_bytes:
                    link.ipc.cudaMemcpyAsync(
                        dst, input_address, shard_bytes, int(transport_stream)
                    )
            if step == 0:
                if shard_bytes:
                    link.ipc.cudaMemcpyAsync(
                        output_address + own_offset,
                        input_address,
                        shard_bytes,
                        int(transport_stream),
                    )
            else:
                copy_spans(step_copy_spans[step], int(transport_stream))
            finished.record(transport_s)

            if step == 0:
                copies = [
                    (
                        ptr32(input_address),
                        ptr32(bases[target] + assembled + own_offset),
                        shard_pairs,
                    )
                    for target in local
                ]
            else:
                root = _island_recv_root(
                    island, distances[lane][step - 1], num_islands
                )
                offset, count = rank_shard(lane, root)
                src = local_base + assembled + offset
                copies = [
                    (ptr32(src), ptr32(bases[target] + assembled + offset), count)
                    for target in local
                ]
            sources, destinations, lengths = zip(*copies)
            transfer(sources, destinations, lengths, active_blocks, cu_stream)
            main.wait_event(finished)
            if step < num_islands - 1:
                barrier()
            else:
                barrier_local()
                copy_spans(tail_copy_spans, int(cu_stream))
                advance_owner(
                    ptr32(slab_addresses[rank]), blocks, active_blocks, cu_stream
                )
                barrier()

    return attach_programs(
        PacketPrograms(run), advance_owner, transfer, rendezvous, rendezvous3
    )


@program_cache
def get_row_to_col_all_to_all_programs(rank, threads, device_index, world_size=16):
    del device_index
    if world_size not in (12, 16):
        raise ValueError(
            f"island row_to_col_all_to_all requires TP12 or TP16, got TP{world_size}"
        )
    num_islands = world_size // 4
    cross_peers = num_islands - 1
    total_peers = 3 + cross_peers
    ptr = _fake_ptr(Uint32, 4)
    rendezvous = _compile(
        "comm.pcie.island_ce.parallel_rendezvous_v2",
        (total_peers,),
        _Rendezvous(total_peers),
        ptr,
        (ptr,) * total_peers,
        (ptr,) * total_peers,
    )
    rendezvous3 = _compile(
        "comm.pcie.island_ce.parallel_rendezvous_v2",
        (3,),
        _Rendezvous(3),
        ptr,
        (ptr,) * 3,
        (ptr,) * 3,
    )
    rendezvous_cross = (
        rendezvous3
        if cross_peers == 3
        else _compile(
            "comm.pcie.island_ce.parallel_rendezvous_v2",
            (cross_peers,),
            _Rendezvous(cross_peers),
            ptr,
            (ptr,) * cross_peers,
            (ptr,) * cross_peers,
        )
    )
    advance_owner = _compile(
        "comm.pcie.hybrid.advance_owner_epoch",
        (),
        _AdvanceOwnerEpoch(),
        ptr,
        Int32(1),
        Int32(1),
    )
    pack_local = _compile(
        "comm.pcie.hybrid.a2a_pack_local_push_v2",
        (threads, num_islands),
        _A2APackLocalPush(threads, num_islands),
        ptr,
        (ptr,) * 4,
        Int64(1),
        Int64(1),
        Int32(0),
        Int32(1),
    )
    island, lane = divmod(rank, 4)
    distances = _island_distances(num_islands)

    def run(
        link,
        slab_addresses,
        input_address,
        output_address,
        stage_offset,
        part_offset,
        final_offset,
        quarter_capacity,
        st,
        c_elems,
        blocks,
        stream=None,
        active_blocks=None,
        timing_address=0,
        timing_calls=0,
        timing_blocks=0,
        timing_slices=0,
    ):
        del stage_offset, part_offset, timing_address, timing_blocks, timing_slices
        (
            main,
            cu_stream,
            transport,
            transport_stream,
            started,
            finished,
            active_blocks,
            quarter_bytes,
            _packet_bytes,
            _stage,
            _inbox,
            assembled,
            bases,
            local_base,
            ptr32,
            barrier,
            barrier_local,
            barrier_cross,
        ) = _setup_packet_context(
            rank,
            link,
            slab_addresses,
            final_offset,
            quarter_capacity,
            blocks,
            active_blocks,
            stream,
            timing_calls,
            rendezvous,
            rendezvous3,
            world_size=world_size,
            rendezvous_cross=rendezvous_cross,
        )
        if st <= 0 or c_elems <= 0 or c_elems % 2 != 0:
            raise ValueError(
                f"island row_to_col_all_to_all requires positive st and even c, got ({st}, {c_elems})"
            )
        c_words = c_elems // 2
        total_bytes = st * world_size * c_words * 4
        hop2_delta = 2 * quarter_bytes
        if total_bytes > hop2_delta:
            raise ValueError(
                "island row_to_col_all_to_all payload exceeds half of assembled slab"
            )
        chunk_bytes = total_bytes // num_islands

        # Hop 1: pack and push columns to all four lanes in our own island.
        local_dsts = tuple(
            ptr32(bases[4 * island + l_dst] + assembled) for l_dst in range(4)
        )
        pack_local(
            ptr32(input_address),
            local_dsts,
            Int64(st),
            Int64(c_words),
            Int32(lane),
            Int32(active_blocks),
            cu_stream,
        )
        barrier_local()

        # Hop 2: cross-island CE DMA of each pre-packed island chunk into hop2.
        started.record(main)
        transport.wait_event(started)
        for step in range(cross_peers):
            peer_island = _island_send_root(island, distances[lane][step], num_islands)
            target = 4 * peer_island + lane
            src = local_base + assembled + peer_island * chunk_bytes
            dst = bases[target] + assembled + hop2_delta + island * chunk_bytes
            link.ipc.cudaMemcpyAsync(dst, src, chunk_bytes, int(transport_stream))
        finished.record(transport)

        # Copy own island's chunk directly to output on main while cross-island DMA runs.
        link.ipc.cudaMemcpyAsync(
            output_address + island * chunk_bytes,
            local_base + assembled + island * chunk_bytes,
            chunk_bytes,
            int(cu_stream),
        )
        main.wait_event(finished)
        # Settle cross-island writes into hop2, copy them out of assembled, then retire
        # assembled and publish SM owner-epoch updates before returning.
        barrier_cross()
        for begin_island, count_islands in _coalesced_shard_spans(
            [j for j in range(num_islands) if j != island]
        ):
            offset = begin_island * chunk_bytes
            link.ipc.cudaMemcpyAsync(
                output_address + offset,
                local_base + assembled + hop2_delta + offset,
                count_islands * chunk_bytes,
                int(cu_stream),
            )
        advance_owner(ptr32(slab_addresses[rank]), blocks, active_blocks, cu_stream)
        barrier()

    attached = (
        (advance_owner, pack_local, rendezvous, rendezvous3)
        if rendezvous_cross is rendezvous3
        else (advance_owner, pack_local, rendezvous, rendezvous3, rendezvous_cross)
    )
    return attach_programs(PacketPrograms(run), *attached)
