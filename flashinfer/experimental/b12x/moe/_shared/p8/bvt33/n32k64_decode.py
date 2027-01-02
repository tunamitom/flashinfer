# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``hyb_n32k64`` decode loop from upstream #1006 (151b81acc), used only by ``kernels_decode_ep``.

The definitions are verbatim copies. Importing them here keeps every other v4.1 kernel
unchanged; delete this module when the tree is rebased onto #1006.
"""

from __future__ import annotations

from typing import Tuple

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import (
    Float32,
    Int32,
    Int64,
    T,
    Uint32,
    Uint64,
    dsl_user_op,
)

from b12x.moe._shared.p8.bvt32.ops import (
    RATE_200,
    RATE_250,
    RATE_300,
    RATE_350,
    b3_ld_cs_u32,
    b3_ld_cs_v2_u32,
    b3_ld_cs_v4_u32,
    b3_ld_shared_u32,
    b3_ld_shared_u8,
    b3_ld_shared_v2_u32,
    b3_prmt,
    b3_shf_r,
)
from b12x.moe._shared.p8.bvt33.ops import (
    N32K64_RATE_IDS,
    N32K64_RATE_ID_TO_SLOT,
    N32K64_RATE_KSTEP,
    N32K64_RATE_SBITS_FLAGSHIP,
    RATE_150,
    b33_e4m3x8_to_h2x4_unscaled,
    b33_fma_f32,
    b33_ld_na_evict_u32,
    b33_ld_na_evict_v2_u32,
    b33_ld_na_evict_v4_u32,
    b33_ld_na_u32,
    b33_ld_na_v2_u32,
    b33_ue8m0_to_f32,
)

@dsl_user_op
def b33_ld_na_v4_u32(
    addr: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """L1::no_allocate streaming load WITHOUT L2::evict_first (bypasses L1, caches hot experts in L2)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def b33_e4m3x2x4_dot_h2x4_f32(
    p0: Uint32,
    p1: Uint32,
    p2: Uint32,
    p3: Uint32,
    x0: Uint32,
    x1: Uint32,
    x2: Uint32,
    x3: Uint32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    """Blackwell native cvt.rn.f16x2.e4m3x2 x 4 + overflow-free HFMA2 dot -> FP32.

    Callers pre-scale x0..x3 to |x| <= 14.0 (2^-5 in b33_e4m3x8_to_h2x4_unscaled or
    pow2_ceil(raw_amax * 512.0) in DecW2), bounding every 4-pair f16x2 dot by
    4 * 14.0 * 448.0 = 25,088 < 65,504 (mathematically impossible to overflow FP16)
    while reducing PTX ops from 38 to 11.
    """
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Uint32(v).ir_value(loc=loc, ip=ip)
                for v in (p0, p1, p2, p3, x0, x1, x2, x3)
            ],
            """
            {
                .reg .b16 q, h0, h1;
                .reg .b32 w, acc;
                .reg .f32 f0, f1;
                cvt.u16.u32 q, $1; cvt.rn.f16x2.e4m3x2 w, q; mul.rn.f16x2 acc, w, $5;
                cvt.u16.u32 q, $2; cvt.rn.f16x2.e4m3x2 w, q; fma.rn.f16x2 acc, w, $6, acc;
                cvt.u16.u32 q, $3; cvt.rn.f16x2.e4m3x2 w, q; fma.rn.f16x2 acc, w, $7, acc;
                cvt.u16.u32 q, $4; cvt.rn.f16x2.e4m3x2 w, q; fma.rn.f16x2 acc, w, $8, acc;
                mov.b32 {h0, h1}, acc;
                cvt.f32.f16 f0, h0;
                cvt.f32.f16 f1, h1;
                add.f32 $0, f0, f1;
            }
            """,
            "=f,r,r,r,r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b33_hyb_octant_decode_u16(
    w_raw: Uint32,
    s_lut: Uint32,
    win_mask: cutlass.Constexpr[int],
    shift_r: cutlass.Constexpr[int],
    lut_bits: cutlass.Constexpr[int],
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Ultra-lean 3-reg HYB-E4M3 single-pair decode: 1-IMAD + 1-LDS + D4 swap + sign-XOR."""
    wm = int(win_mask)
    sr = int(shift_r)
    lb = int(lut_bits)
    asm = (
        "{\n"
        "  .reg .u32 t, h, a, sw;\n"
        "  .reg .u16 q;\n"
        "  .reg .pred psw;\n"
        f"  and.b32 t, $1, {wm};\n"
        "  mad.lo.u32 h, t, 0x61C86A4D, 0x85EBCA6B;\n"
        f"  bfe.u32 t, h, {sr}, {lb};\n"
        "  shl.b32 t, t, 1;\n"
        "  add.u32 a, $2, t;\n"
        "  ld.shared.u16 q, [a];\n"
        "  cvt.u32.u16 a, q;\n"
        "  and.b32 t, h, 0x20000000;\n"
        "  setp.ne.u32 psw, t, 0;\n"
        "  prmt.b32 sw, a, 0, 0x7701;\n"
        "  selp.b32 a, sw, a, psw;\n"
        "  shr.u32 t, h, 30;\n"
        "  mul.lo.u32 t, t, 0x4080;\n"
        "  lop3.b32 $0, a, t, 0x8080, 0x78;\n"
        "}"
    )
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(w_raw).ir_value(loc=loc, ip=ip),
                Uint32(s_lut).ir_value(loc=loc, ip=ip),
            ],
            asm,
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b33_hyb_d2_decode_u16(
    win: Uint32,
    s_lut: Uint32,
    win_mask: cutlass.Constexpr[int],
    sr: cutlass.Constexpr[int],
    lb: cutlass.Constexpr[int],
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """HYB-8K-D2 pair decode: 1 IMAD + quadrant LUT + 2 independent sign bits (ZERO PRMT!)."""
    wm = int(win_mask)
    srb = int(sr) - 1
    bm = ((1 << int(lb)) - 1) << 1
    asm = (
        "{\n"
        "  .reg .u32 h, idx, p, sgn;\n"
        "  .reg .u16 q;\n"
        f"  and.b32 idx, $1, {wm};\n"
        "  mad.lo.u32 h, idx, 0x61C86A4D, 0x85EBCA6B;\n"
        f"  shr.u32 idx, h, {srb}; and.b32 idx, idx, {bm}; add.u32 idx, $2, idx;\n"
        "  ld.shared.u16 q, [idx];\n"
        "  cvt.u32.u16 p, q;\n"
        "  shr.u32 sgn, h, 30; mul.lo.u32 sgn, sgn, 0x4080;\n"
        "  lop3.b32 $0, p, sgn, 0x8080, 0x78;\n"
        "}"
    )
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(win).ir_value(loc=loc, ip=ip),
                Uint32(s_lut).ir_value(loc=loc, ip=ip),
            ],
            asm,
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


N32K64_RATE_SB_BYTES = {
    0: 384,
    1: 512,
    3: 640,
    5: 768,
    6: 896,
    7: 1024,
    8: 1280,
    12: 1152,
}


def pack_n32k64_rate_sbits(s_bits) -> int:
    """Pack 6 per-rate s_bits nibbles for rate_ids=(0,1,3,5,6,7) into a 24-bit int.

    Validates each s_bits in [1, 15] and window L = s_bits + k_step <= 18 (16-bit wrap halo + uint32 window).
    """
    seq = tuple(int(x) for x in s_bits)
    if len(seq) != 6:
        raise ValueError(
            f"Expected 6 rate_s_bits entries for {N32K64_RATE_IDS}; got {list(seq)}"
        )
    packed = 0
    for i, sb in enumerate(seq):
        if not (1 <= sb <= 15):
            raise ValueError(f"rate_s_bits[{i}]={sb} out of valid range [1, 15]")
        ks = N32K64_RATE_KSTEP[N32K64_RATE_IDS[i]]
        if sb + ks > 18:
            raise ValueError(
                f"rate_s_bits[{i}]={sb} + k_step={ks} = {sb + ks} exceeds max L=18 window"
            )
        packed |= (sb & 0xF) << (4 * i)
    return packed


N32K64_DEFAULT_SBITS_PACKED = pack_n32k64_rate_sbits(N32K64_RATE_SBITS_FLAGSHIP)


def n32k64_win_bits(
    rate: int, rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED
) -> int:
    """Return L = s_bits + k_step for a single-plane rate id under the header-driven schedule."""
    r = int(rate)
    slot = N32K64_RATE_ID_TO_SLOT[r]
    sb = (int(rate_s_bits_packed) >> (4 * slot)) & 0xF
    return sb + N32K64_RATE_KSTEP[r]


@dsl_user_op
def b33_shfl_idx_u32(val: Uint32, src_lane: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(val).ir_value(loc=loc, ip=ip),
                Int32(src_lane).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def bvt33_ldg_n32k64_raw(
    sb_ptr: Int64,
    lane: Int32,
    rate: cutlass.Constexpr[int],
    l2_policy: Uint64,
    use_noalloc: cutlass.Constexpr[bool] = True,
    evict_first: cutlass.Constexpr[bool] = True,
):
    """Issue raw coalesced LDG.E.128/64/32 weight loads for one (N32, K64) superblock (NO shfl stall).

    When use_noalloc=True and evict_first=False, emits ld.global.nc.L1::no_allocate (bypasses L1,
    keeps hot Zipf experts resident in GB202's 96 MiB L2 across consecutive M16/M128 tiles).
    """
    r = int(rate)
    l64 = Int64(lane)
    if cutlass.const_expr(r == RATE_150):
        if cutlass.const_expr(use_noalloc and evict_first):
            w0, w1 = b33_ld_na_evict_v2_u32(sb_ptr + (l64 << Int64(3)), l2_policy)
            w2 = b33_ld_na_evict_u32(sb_ptr + Int64(256) + (l64 << Int64(2)), l2_policy)
        elif cutlass.const_expr(use_noalloc):
            w0, w1 = b33_ld_na_v2_u32(sb_ptr + (l64 << Int64(3)))
            w2 = b33_ld_na_u32(sb_ptr + Int64(256) + (l64 << Int64(2)))
        else:
            w0, w1 = b3_ld_cs_v2_u32(sb_ptr + (l64 << Int64(3)))
            w2 = b3_ld_cs_u32(sb_ptr + Int64(256) + (l64 << Int64(2)))
        return (w0, w1, w2)
    elif cutlass.const_expr(r == RATE_200):
        if cutlass.const_expr(use_noalloc and evict_first):
            w0, w1, w2, w3 = b33_ld_na_evict_v4_u32(
                sb_ptr + (l64 << Int64(4)), l2_policy
            )
        elif cutlass.const_expr(use_noalloc):
            w0, w1, w2, w3 = b33_ld_na_v4_u32(sb_ptr + (l64 << Int64(4)))
        else:
            w0, w1, w2, w3 = b3_ld_cs_v4_u32(sb_ptr + (l64 << Int64(4)))
        return (w0, w1, w2, w3)
    elif cutlass.const_expr(r == RATE_250):
        if cutlass.const_expr(use_noalloc and evict_first):
            w0, w1, w2, w3 = b33_ld_na_evict_v4_u32(
                sb_ptr + (l64 << Int64(4)), l2_policy
            )
            w4 = b33_ld_na_evict_u32(sb_ptr + Int64(512) + (l64 << Int64(2)), l2_policy)
        elif cutlass.const_expr(use_noalloc):
            w0, w1, w2, w3 = b33_ld_na_v4_u32(sb_ptr + (l64 << Int64(4)))
            w4 = b33_ld_na_u32(sb_ptr + Int64(512) + (l64 << Int64(2)))
        else:
            w0, w1, w2, w3 = b3_ld_cs_v4_u32(sb_ptr + (l64 << Int64(4)))
            w4 = b3_ld_cs_u32(sb_ptr + Int64(512) + (l64 << Int64(2)))
        return (w0, w1, w2, w3, w4)
    elif cutlass.const_expr(r == RATE_300):
        if cutlass.const_expr(use_noalloc and evict_first):
            w0, w1, w2, w3 = b33_ld_na_evict_v4_u32(
                sb_ptr + (l64 << Int64(4)), l2_policy
            )
            w4, w5 = b33_ld_na_evict_v2_u32(
                sb_ptr + Int64(512) + (l64 << Int64(3)), l2_policy
            )
        elif cutlass.const_expr(use_noalloc):
            w0, w1, w2, w3 = b33_ld_na_v4_u32(sb_ptr + (l64 << Int64(4)))
            w4, w5 = b33_ld_na_v2_u32(sb_ptr + Int64(512) + (l64 << Int64(3)))
        else:
            w0, w1, w2, w3 = b3_ld_cs_v4_u32(sb_ptr + (l64 << Int64(4)))
            w4, w5 = b3_ld_cs_v2_u32(sb_ptr + Int64(512) + (l64 << Int64(3)))
        return (w0, w1, w2, w3, w4, w5)
    elif cutlass.const_expr(r == RATE_350):
        if cutlass.const_expr(use_noalloc and evict_first):
            w0, w1, w2, w3 = b33_ld_na_evict_v4_u32(
                sb_ptr + (l64 << Int64(4)), l2_policy
            )
            w4, w5 = b33_ld_na_evict_v2_u32(
                sb_ptr + Int64(512) + (l64 << Int64(3)), l2_policy
            )
            w6 = b33_ld_na_evict_u32(sb_ptr + Int64(768) + (l64 << Int64(2)), l2_policy)
        elif cutlass.const_expr(use_noalloc):
            w0, w1, w2, w3 = b33_ld_na_v4_u32(sb_ptr + (l64 << Int64(4)))
            w4, w5 = b33_ld_na_v2_u32(sb_ptr + Int64(512) + (l64 << Int64(3)))
            w6 = b33_ld_na_u32(sb_ptr + Int64(768) + (l64 << Int64(2)))
        else:
            w0, w1, w2, w3 = b3_ld_cs_v4_u32(sb_ptr + (l64 << Int64(4)))
            w4, w5 = b3_ld_cs_v2_u32(sb_ptr + Int64(512) + (l64 << Int64(3)))
            w6 = b3_ld_cs_u32(sb_ptr + Int64(768) + (l64 << Int64(2)))
        return (w0, w1, w2, w3, w4, w5, w6)
    else:
        if cutlass.const_expr(use_noalloc and evict_first):
            w0, w1, w2, w3 = b33_ld_na_evict_v4_u32(
                sb_ptr + (l64 << Int64(4)), l2_policy
            )
            w4, w5, w6, w7 = b33_ld_na_evict_v4_u32(
                sb_ptr + Int64(512) + (l64 << Int64(4)), l2_policy
            )
        elif cutlass.const_expr(use_noalloc):
            w0, w1, w2, w3 = b33_ld_na_v4_u32(sb_ptr + (l64 << Int64(4)))
            w4, w5, w6, w7 = b33_ld_na_v4_u32(sb_ptr + Int64(512) + (l64 << Int64(4)))
        else:
            w0, w1, w2, w3 = b3_ld_cs_v4_u32(sb_ptr + (l64 << Int64(4)))
            w4, w5, w6, w7 = b3_ld_cs_v4_u32(sb_ptr + Int64(512) + (l64 << Int64(4)))
        return (w0, w1, w2, w3, w4, w5, w6, w7)


@cute.jit
def bvt33_halo_n32k64_const(
    raw,
    lane: Int32,
    rate: cutlass.Constexpr[int],
):
    """Complete shfl.sync.idx.b32 halo grab on raw LDG tuple -> (sl_a, sl_b)."""
    r = int(rate)
    src_lane = (lane & Int32(0x1C)) | ((lane + Int32(1)) & Int32(3))
    if cutlass.const_expr(r == RATE_150):
        w0, w1, w2 = raw
        ab0 = b3_prmt(w0, w1, Uint32(0x7610))
        halo_ab = b33_shfl_idx_u32(ab0, src_lane)
        a1 = b3_prmt(w1, halo_ab, Uint32(0x5410))
        halo_b = halo_ab >> Uint32(16)
        return (w0, a1), (w1, w2, halo_b)
    elif cutlass.const_expr(r == RATE_200):
        w0, w1, w2, w3 = raw
        ab0 = b3_prmt(w0, w2, Uint32(0x5410))
        halo_ab = b33_shfl_idx_u32(ab0, src_lane)
        halo_a = halo_ab & Uint32(0xFFFF)
        halo_b = halo_ab >> Uint32(16)
        return (w0, w1, halo_a), (w2, w3, halo_b)
    elif cutlass.const_expr(r == RATE_250):
        w0, w1, w2, w3, w4 = raw
        ab0 = b3_prmt(w0, w2, Uint32(0x7610))
        halo_ab = b33_shfl_idx_u32(ab0, src_lane)
        a2 = b3_prmt(w2, halo_ab, Uint32(0x5410))
        halo_b = halo_ab >> Uint32(16)
        return (w0, w1, a2), (w2, w3, w4, halo_b)
    elif cutlass.const_expr(r == RATE_300):
        w0, w1, w2, w3, w4, w5 = raw
        ab0 = b3_prmt(w0, w3, Uint32(0x5410))
        halo_ab = b33_shfl_idx_u32(ab0, src_lane)
        halo_a = halo_ab & Uint32(0xFFFF)
        halo_b = halo_ab >> Uint32(16)
        return (w0, w1, w2, halo_a), (w3, w4, w5, halo_b)
    elif cutlass.const_expr(r == RATE_350):
        w0, w1, w2, w3, w4, w5, w6 = raw
        ab0 = b3_prmt(w0, w3, Uint32(0x7610))
        halo_ab = b33_shfl_idx_u32(ab0, src_lane)
        a3 = b3_prmt(w3, halo_ab, Uint32(0x5410))
        halo_b = halo_ab >> Uint32(16)
        return (w0, w1, w2, a3), (w3, w4, w5, w6, halo_b)
    else:
        w0, w1, w2, w3, w4, w5, w6, w7 = raw
        ab0 = b3_prmt(w0, w4, Uint32(0x5410))
        halo_ab = b33_shfl_idx_u32(ab0, src_lane)
        halo_a = halo_ab & Uint32(0xFFFF)
        halo_b = halo_ab >> Uint32(16)
        return (w0, w1, w2, w3, halo_a), (w4, w5, w6, w7, halo_b)


@cute.jit
def bvt33_load_n32k64_const(
    sb_ptr: Int64,
    lane: Int32,
    rate: cutlass.Constexpr[int],
    l2_policy: Uint64,
    use_noalloc: cutlass.Constexpr[bool] = True,
    evict_first: cutlass.Constexpr[bool] = True,
):
    """Coalesced warp-striped (N32, K64) superblock load + 1 early shfl.sync.idx.b32 halo grab.

    ZERO LDG.U16! Uses 128B-aligned coalesced LDG.E.128 (v4) on R200..R400:
      R150 (384B):  v2 @ [0..255] + u32 @ [256..383]
      R200 (512B):  v4 @ [0..511]
      R250 (640B):  v4 @ [0..511] + u32 @ [512..639]
      R300 (768B):  v4 @ [0..511] + v2  @ [512..767]
      R350 (896B):  v4 @ [0..511] + v2  @ [512..767] + u32 @ [768..895]
      R400 (1024B): v4 @ [0..511] + v4  @ [512..1023]
    Returns (sl_a, sl_b) where sl_a is bit-0 aligned for k32_a and sl_b is bit-0 (even k_step)
    or bit-16 (odd k_step) aligned for independent k32_b.
    """
    raw = bvt33_ldg_n32k64_raw(sb_ptr, lane, rate, l2_policy, use_noalloc, evict_first)
    return bvt33_halo_n32k64_const(raw, lane, rate)


@cute.jit
def _extract_n32k64_win(
    sl,
    p_idx: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    base_bit: cutlass.Constexpr[int] = 0,
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
) -> Uint32:
    """Extract L-bit window (L up to 18) in full uint32 from warp-striped slice tuple."""
    k_step = N32K64_RATE_KSTEP[int(rate)]
    win_bits = n32k64_win_bits(int(rate), int(rate_s_bits_packed))
    bpos = int(base_bit) + int(p_idx) * k_step
    wi = bpos >> 5
    sh = bpos & 31
    if cutlass.const_expr(sh == 0):
        return sl[wi]
    if cutlass.const_expr(sh + win_bits <= 32):
        return sl[wi] >> Uint32(sh)
    return b3_shf_r(sl[wi], sl[wi + 1], sh)


@cute.jit
def bvt33_dot_n32k64_h2x4_ni(
    sl,
    s_lut: Uint32,
    x0: Uint32,
    x1: Uint32,
    x2: Uint32,
    x3: Uint32,
    ni: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    base_bit: cutlass.Constexpr[int] = 0,
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "hash_msb_d2",
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
) -> Float32:
    """Decode row ni (0..3) from N32K64 slice and compute native half2x4 FMA dot -> FP32."""
    win_bits = n32k64_win_bits(int(rate), int(rate_s_bits_packed))
    win_mask = (1 << win_bits) - 1
    p0_idx = int(ni) * 4
    w0 = _extract_n32k64_win(sl, p0_idx + 0, rate, base_bit, rate_s_bits_packed)
    w1 = _extract_n32k64_win(sl, p0_idx + 1, rate, base_bit, rate_s_bits_packed)
    w2 = _extract_n32k64_win(sl, p0_idx + 2, rate, base_bit, rate_s_bits_packed)
    w3 = _extract_n32k64_win(sl, p0_idx + 3, rate, base_bit, rate_s_bits_packed)
    if cutlass.const_expr(str(sign_xor_mode) == "pair_msb_swap"):
        eff_entries = 2048 if int(lut_entries) >= 4096 else int(lut_entries)
        lb = eff_entries.bit_length() - 1
        sr = 29 - lb
        p0 = b33_hyb_octant_decode_u16(w0, s_lut, win_mask, sr, lb)
        p1 = b33_hyb_octant_decode_u16(w1, s_lut, win_mask, sr, lb)
        p2 = b33_hyb_octant_decode_u16(w2, s_lut, win_mask, sr, lb)
        p3 = b33_hyb_octant_decode_u16(w3, s_lut, win_mask, sr, lb)
    else:
        # Explicit sign_xor_mode == "hash_msb_d2": h[30]->bit 7, h[31]->bit 15 via LOP3 0x78
        eff_entries = int(lut_entries)
        lb = eff_entries.bit_length() - 1
        sr = 30 - lb
        p0 = b33_hyb_d2_decode_u16(w0, s_lut, win_mask, sr, lb)
        p1 = b33_hyb_d2_decode_u16(w1, s_lut, win_mask, sr, lb)
        p2 = b33_hyb_d2_decode_u16(w2, s_lut, win_mask, sr, lb)
        p3 = b33_hyb_d2_decode_u16(w3, s_lut, win_mask, sr, lb)
    return b33_e4m3x2x4_dot_h2x4_f32(p0, p1, p2, p3, x0, x1, x2, x3)


@cute.jit
def _n32k64_dec_compact_loop(
    base_n32: Int64,
    s_x_e4m3: Uint32,
    s_sf_u8: Uint32,
    s_pair: Uint32,
    k64_start: Int32,
    k64_step: Int32,
    n_k64: Int32,
    n_k32: Int32,
    lane: Int32,
    l2_policy: Uint64,
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "hash_msb_d2",
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
    evict_first: cutlass.Constexpr[bool] = False,
):
    """Warp-striped (N32, K64) compact MXFP8 decode loop: coalesced LDG.E.128 + pipelined halo."""
    t4 = lane & Int32(3)
    sb_bytes = Int64(N32K64_RATE_SB_BYTES[int(rate)])
    r_hi = 3 if int(rate) in (8, 12) else int(rate)
    r_lo = 1 if int(rate) == 12 else 3
    k_step_hi = N32K64_RATE_KSTEP[r_hi]
    bb_hi = 16 if (k_step_hi & 1) != 0 else 0
    k_step_lo = N32K64_RATE_KSTEP[r_lo]
    bb_lo = 16 if (k_step_lo & 1) != 0 else 0
    s_lut_lo = s_pair + Uint32(lut_entries)
    acc0 = Float32(0.0)
    acc1 = Float32(0.0)
    acc2 = Float32(0.0)
    acc3 = Float32(0.0)
    k64 = k64_start
    # 2-stage raw-LDG software pipelining: issue BOTH k64 & k64_n LDG.E.128 BEFORE shfl.idx halo stall!
    if cutlass.const_expr(int(rate) not in (8, 12)):
        k64_step2 = k64_step + k64_step
        while k64 + k64_step < n_k64:
            k64_n = k64 + k64_step
            raw0 = bvt33_ldg_n32k64_raw(
                base_n32 + Int64(k64) * sb_bytes,
                lane,
                r_hi,
                l2_policy,
                use_noalloc,
                evict_first,
            )
            raw1 = bvt33_ldg_n32k64_raw(
                base_n32 + Int64(k64_n) * sb_bytes,
                lane,
                r_hi,
                l2_policy,
                use_noalloc,
                evict_first,
            )
            sl0_a, sl0_b = bvt33_halo_n32k64_const(raw0, lane, r_hi)
            # --- Stage 0: k64 ---
            k32_a0 = k64 << Int32(1)
            xba0 = (k32_a0 << Int32(5)) + (t4 << Int32(2))
            saa0 = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32_a0)))
            x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(
                b3_ld_shared_u32(s_x_e4m3 + Uint32(xba0)),
                b3_ld_shared_u32(s_x_e4m3 + Uint32(xba0 + Int32(16))),
            )
            acc0 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl0_a,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    0,
                    r_hi,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa0,
                acc0,
            )
            acc1 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl0_a,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    1,
                    r_hi,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa0,
                acc1,
            )
            acc2 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl0_a,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    2,
                    r_hi,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa0,
                acc2,
            )
            acc3 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl0_a,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    3,
                    r_hi,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa0,
                acc3,
            )
            k32_b0 = k32_a0 + Int32(1)
            xbb0 = (k32_b0 << Int32(5)) + (t4 << Int32(2))
            sab0 = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32_b0)))
            x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(
                b3_ld_shared_u32(s_x_e4m3 + Uint32(xbb0)),
                b3_ld_shared_u32(s_x_e4m3 + Uint32(xbb0 + Int32(16))),
            )
            acc0 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl0_b,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    0,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                sab0,
                acc0,
            )
            acc1 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl0_b,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    1,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                sab0,
                acc1,
            )
            acc2 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl0_b,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    2,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                sab0,
                acc2,
            )
            acc3 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl0_b,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    3,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                sab0,
                acc3,
            )
            # --- Stage 1: k64_n (raw1 already returned during Stage 0!) ---
            sl1_a, sl1_b = bvt33_halo_n32k64_const(raw1, lane, r_hi)
            k32_a1 = k64_n << Int32(1)
            xba1 = (k32_a1 << Int32(5)) + (t4 << Int32(2))
            saa1 = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32_a1)))
            x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(
                b3_ld_shared_u32(s_x_e4m3 + Uint32(xba1)),
                b3_ld_shared_u32(s_x_e4m3 + Uint32(xba1 + Int32(16))),
            )
            acc0 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl1_a,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    0,
                    r_hi,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa1,
                acc0,
            )
            acc1 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl1_a,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    1,
                    r_hi,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa1,
                acc1,
            )
            acc2 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl1_a,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    2,
                    r_hi,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa1,
                acc2,
            )
            acc3 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl1_a,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    3,
                    r_hi,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa1,
                acc3,
            )
            k32_b1 = k32_a1 + Int32(1)
            if k32_b1 < n_k32:
                xbb1 = (k32_b1 << Int32(5)) + (t4 << Int32(2))
                sab1 = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32_b1)))
                x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(
                    b3_ld_shared_u32(s_x_e4m3 + Uint32(xbb1)),
                    b3_ld_shared_u32(s_x_e4m3 + Uint32(xbb1 + Int32(16))),
                )
                acc0 = b33_fma_f32(
                    bvt33_dot_n32k64_h2x4_ni(
                        sl1_b,
                        s_pair,
                        x0,
                        x1,
                        x2,
                        x3,
                        0,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    sab1,
                    acc0,
                )
                acc1 = b33_fma_f32(
                    bvt33_dot_n32k64_h2x4_ni(
                        sl1_b,
                        s_pair,
                        x0,
                        x1,
                        x2,
                        x3,
                        1,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    sab1,
                    acc1,
                )
                acc2 = b33_fma_f32(
                    bvt33_dot_n32k64_h2x4_ni(
                        sl1_b,
                        s_pair,
                        x0,
                        x1,
                        x2,
                        x3,
                        2,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    sab1,
                    acc2,
                )
                acc3 = b33_fma_f32(
                    bvt33_dot_n32k64_h2x4_ni(
                        sl1_b,
                        s_pair,
                        x0,
                        x1,
                        x2,
                        x3,
                        3,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    sab1,
                    acc3,
                )
            k64 = k64 + k64_step2
    while k64 < n_k64:
        sb_p = base_n32 + Int64(k64) * sb_bytes
        sl_a, sl_b = bvt33_load_n32k64_const(
            sb_p, lane, r_hi, l2_policy, use_noalloc, evict_first
        )
        k32_a = k64 << Int32(1)
        xba = (k32_a << Int32(5)) + (t4 << Int32(2))
        saa = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32_a)))
        x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(
            b3_ld_shared_u32(s_x_e4m3 + Uint32(xba)),
            b3_ld_shared_u32(s_x_e4m3 + Uint32(xba + Int32(16))),
        )
        acc0 = b33_fma_f32(
            bvt33_dot_n32k64_h2x4_ni(
                sl_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                0,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            ),
            saa,
            acc0,
        )
        acc1 = b33_fma_f32(
            bvt33_dot_n32k64_h2x4_ni(
                sl_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                1,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            ),
            saa,
            acc1,
        )
        acc2 = b33_fma_f32(
            bvt33_dot_n32k64_h2x4_ni(
                sl_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                2,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            ),
            saa,
            acc2,
        )
        acc3 = b33_fma_f32(
            bvt33_dot_n32k64_h2x4_ni(
                sl_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                3,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            ),
            saa,
            acc3,
        )
        k32_b = k32_a + Int32(1)
        if k32_b < n_k32:
            xbb = (k32_b << Int32(5)) + (t4 << Int32(2))
            sab = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32_b)))
            y0, y1, y2, y3 = b33_e4m3x8_to_h2x4_unscaled(
                b3_ld_shared_u32(s_x_e4m3 + Uint32(xbb)),
                b3_ld_shared_u32(s_x_e4m3 + Uint32(xbb + Int32(16))),
            )
            acc0 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl_b,
                    s_pair,
                    y0,
                    y1,
                    y2,
                    y3,
                    0,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                sab,
                acc0,
            )
            acc1 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl_b,
                    s_pair,
                    y0,
                    y1,
                    y2,
                    y3,
                    1,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                sab,
                acc1,
            )
            acc2 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl_b,
                    s_pair,
                    y0,
                    y1,
                    y2,
                    y3,
                    2,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                sab,
                acc2,
            )
            acc3 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl_b,
                    s_pair,
                    y0,
                    y1,
                    y2,
                    y3,
                    3,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                sab,
                acc3,
            )
        if cutlass.const_expr(int(rate) in (8, 12)):
            sl_la, sl_lb = bvt33_load_n32k64_const(
                sb_p + Int64(640), lane, r_lo, l2_policy, use_noalloc, evict_first
            )
            saa_lo = saa * Float32(0.25)
            acc0 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl_la,
                    s_lut_lo,
                    x0,
                    x1,
                    x2,
                    x3,
                    0,
                    r_lo,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa_lo,
                acc0,
            )
            acc1 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl_la,
                    s_lut_lo,
                    x0,
                    x1,
                    x2,
                    x3,
                    1,
                    r_lo,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa_lo,
                acc1,
            )
            acc2 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl_la,
                    s_lut_lo,
                    x0,
                    x1,
                    x2,
                    x3,
                    2,
                    r_lo,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa_lo,
                acc2,
            )
            acc3 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl_la,
                    s_lut_lo,
                    x0,
                    x1,
                    x2,
                    x3,
                    3,
                    r_lo,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa_lo,
                acc3,
            )
            if k32_b < n_k32:
                xbb = (k32_b << Int32(5)) + (t4 << Int32(2))
                sab_lo = b33_ue8m0_to_f32(
                    b3_ld_shared_u8(s_sf_u8 + Uint32(k32_b))
                ) * Float32(0.25)
                z0, z1, z2, z3 = b33_e4m3x8_to_h2x4_unscaled(
                    b3_ld_shared_u32(s_x_e4m3 + Uint32(xbb)),
                    b3_ld_shared_u32(s_x_e4m3 + Uint32(xbb + Int32(16))),
                )
                acc0 = b33_fma_f32(
                    bvt33_dot_n32k64_h2x4_ni(
                        sl_lb,
                        s_lut_lo,
                        z0,
                        z1,
                        z2,
                        z3,
                        0,
                        r_lo,
                        bb_lo,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    sab_lo,
                    acc0,
                )
                acc1 = b33_fma_f32(
                    bvt33_dot_n32k64_h2x4_ni(
                        sl_lb,
                        s_lut_lo,
                        z0,
                        z1,
                        z2,
                        z3,
                        1,
                        r_lo,
                        bb_lo,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    sab_lo,
                    acc1,
                )
                acc2 = b33_fma_f32(
                    bvt33_dot_n32k64_h2x4_ni(
                        sl_lb,
                        s_lut_lo,
                        z0,
                        z1,
                        z2,
                        z3,
                        2,
                        r_lo,
                        bb_lo,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    sab_lo,
                    acc2,
                )
                acc3 = b33_fma_f32(
                    bvt33_dot_n32k64_h2x4_ni(
                        sl_lb,
                        s_lut_lo,
                        z0,
                        z1,
                        z2,
                        z3,
                        3,
                        r_lo,
                        bb_lo,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    sab_lo,
                    acc3,
                )
        k64 = k64 + k64_step
    return (
        acc0 * Float32(32.0),
        acc1 * Float32(32.0),
        acc2 * Float32(32.0),
        acc3 * Float32(32.0),
    )


@cute.jit
def _n32k64_dec_preexp_loop(
    base_n32: Int64,
    s_x_h2: Uint32,
    s_pair: Uint32,
    k64_start: Int32,
    k64_step: Int32,
    n_k64: Int32,
    n_k32: Int32,
    lane: Int32,
    l2_policy: Uint64,
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "hash_msb_d2",
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
    evict_first: cutlass.Constexpr[bool] = False,
):
    """Warp-striped (N32, K64) pre-expanded half2 decode loop (DecW2 / pre_expand_x)."""
    t4 = lane & Int32(3)
    sb_bytes = Int64(N32K64_RATE_SB_BYTES[int(rate)])
    r_hi = 3 if int(rate) in (8, 12) else int(rate)
    r_lo = 1 if int(rate) == 12 else 3
    k_step_hi = N32K64_RATE_KSTEP[r_hi]
    bb_hi = 16 if (k_step_hi & 1) != 0 else 0
    k_step_lo = N32K64_RATE_KSTEP[r_lo]
    bb_lo = 16 if (k_step_lo & 1) != 0 else 0
    s_lut_lo = s_pair + Uint32(lut_entries)
    acc0 = Float32(0.0)
    acc1 = Float32(0.0)
    acc2 = Float32(0.0)
    acc3 = Float32(0.0)
    k64 = k64_start
    if cutlass.const_expr(int(rate) not in (8, 12)):
        k64_step2 = k64_step + k64_step
        while k64 + k64_step < n_k64:
            k64_n = k64 + k64_step
            raw0 = bvt33_ldg_n32k64_raw(
                base_n32 + Int64(k64) * sb_bytes,
                lane,
                r_hi,
                l2_policy,
                use_noalloc,
                evict_first,
            )
            raw1 = bvt33_ldg_n32k64_raw(
                base_n32 + Int64(k64_n) * sb_bytes,
                lane,
                r_hi,
                l2_policy,
                use_noalloc,
                evict_first,
            )
            sl0_a, sl0_b = bvt33_halo_n32k64_const(raw0, lane, r_hi)
            k32_a0 = k64 << Int32(1)
            xha0 = (k32_a0 << Int32(4)) + (t4 << Int32(1))
            x0, x1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xha0 << Int32(2)))
            x2, x3 = b3_ld_shared_v2_u32(s_x_h2 + Uint32((xha0 + Int32(8)) << Int32(2)))
            acc0 = acc0 + bvt33_dot_n32k64_h2x4_ni(
                sl0_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                0,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc1 = acc1 + bvt33_dot_n32k64_h2x4_ni(
                sl0_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                1,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc2 = acc2 + bvt33_dot_n32k64_h2x4_ni(
                sl0_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                2,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc3 = acc3 + bvt33_dot_n32k64_h2x4_ni(
                sl0_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                3,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            k32_b0 = k32_a0 + Int32(1)
            xhb0 = (k32_b0 << Int32(4)) + (t4 << Int32(1))
            x0, x1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xhb0 << Int32(2)))
            x2, x3 = b3_ld_shared_v2_u32(s_x_h2 + Uint32((xhb0 + Int32(8)) << Int32(2)))
            acc0 = acc0 + bvt33_dot_n32k64_h2x4_ni(
                sl0_b,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                0,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc1 = acc1 + bvt33_dot_n32k64_h2x4_ni(
                sl0_b,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                1,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc2 = acc2 + bvt33_dot_n32k64_h2x4_ni(
                sl0_b,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                2,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc3 = acc3 + bvt33_dot_n32k64_h2x4_ni(
                sl0_b,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                3,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            sl1_a, sl1_b = bvt33_halo_n32k64_const(raw1, lane, r_hi)
            k32_a1 = k64_n << Int32(1)
            xha1 = (k32_a1 << Int32(4)) + (t4 << Int32(1))
            x0, x1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xha1 << Int32(2)))
            x2, x3 = b3_ld_shared_v2_u32(s_x_h2 + Uint32((xha1 + Int32(8)) << Int32(2)))
            acc0 = acc0 + bvt33_dot_n32k64_h2x4_ni(
                sl1_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                0,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc1 = acc1 + bvt33_dot_n32k64_h2x4_ni(
                sl1_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                1,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc2 = acc2 + bvt33_dot_n32k64_h2x4_ni(
                sl1_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                2,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc3 = acc3 + bvt33_dot_n32k64_h2x4_ni(
                sl1_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                3,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            k32_b1 = k32_a1 + Int32(1)
            if k32_b1 < n_k32:
                xhb1 = (k32_b1 << Int32(4)) + (t4 << Int32(1))
                x0, x1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xhb1 << Int32(2)))
                x2, x3 = b3_ld_shared_v2_u32(
                    s_x_h2 + Uint32((xhb1 + Int32(8)) << Int32(2))
                )
                acc0 = acc0 + bvt33_dot_n32k64_h2x4_ni(
                    sl1_b,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    0,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                )
                acc1 = acc1 + bvt33_dot_n32k64_h2x4_ni(
                    sl1_b,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    1,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                )
                acc2 = acc2 + bvt33_dot_n32k64_h2x4_ni(
                    sl1_b,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    2,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                )
                acc3 = acc3 + bvt33_dot_n32k64_h2x4_ni(
                    sl1_b,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    3,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                )
            k64 = k64 + k64_step2
    while k64 < n_k64:
        sb_p = base_n32 + Int64(k64) * sb_bytes
        sl_a, sl_b = bvt33_load_n32k64_const(
            sb_p, lane, r_hi, l2_policy, use_noalloc, evict_first
        )
        k32_a = k64 << Int32(1)
        xha = (k32_a << Int32(4)) + (t4 << Int32(1))
        x0, x1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xha << Int32(2)))
        x2, x3 = b3_ld_shared_v2_u32(s_x_h2 + Uint32((xha + Int32(8)) << Int32(2)))
        acc0 = acc0 + bvt33_dot_n32k64_h2x4_ni(
            sl_a,
            s_pair,
            x0,
            x1,
            x2,
            x3,
            0,
            r_hi,
            0,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed=rate_s_bits_packed,
        )
        acc1 = acc1 + bvt33_dot_n32k64_h2x4_ni(
            sl_a,
            s_pair,
            x0,
            x1,
            x2,
            x3,
            1,
            r_hi,
            0,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed=rate_s_bits_packed,
        )
        acc2 = acc2 + bvt33_dot_n32k64_h2x4_ni(
            sl_a,
            s_pair,
            x0,
            x1,
            x2,
            x3,
            2,
            r_hi,
            0,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed=rate_s_bits_packed,
        )
        acc3 = acc3 + bvt33_dot_n32k64_h2x4_ni(
            sl_a,
            s_pair,
            x0,
            x1,
            x2,
            x3,
            3,
            r_hi,
            0,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed=rate_s_bits_packed,
        )
        k32_b = k32_a + Int32(1)
        if k32_b < n_k32:
            xhb = (k32_b << Int32(4)) + (t4 << Int32(1))
            y0, y1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xhb << Int32(2)))
            y2, y3 = b3_ld_shared_v2_u32(s_x_h2 + Uint32((xhb + Int32(8)) << Int32(2)))
            acc0 = acc0 + bvt33_dot_n32k64_h2x4_ni(
                sl_b,
                s_pair,
                y0,
                y1,
                y2,
                y3,
                0,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc1 = acc1 + bvt33_dot_n32k64_h2x4_ni(
                sl_b,
                s_pair,
                y0,
                y1,
                y2,
                y3,
                1,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc2 = acc2 + bvt33_dot_n32k64_h2x4_ni(
                sl_b,
                s_pair,
                y0,
                y1,
                y2,
                y3,
                2,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc3 = acc3 + bvt33_dot_n32k64_h2x4_ni(
                sl_b,
                s_pair,
                y0,
                y1,
                y2,
                y3,
                3,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        if cutlass.const_expr(int(rate) in (8, 12)):
            sl_la, sl_lb = bvt33_load_n32k64_const(
                sb_p + Int64(640), lane, r_lo, l2_policy, use_noalloc, evict_first
            )
            acc0 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl_la,
                    s_lut_lo,
                    x0,
                    x1,
                    x2,
                    x3,
                    0,
                    r_lo,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                Float32(0.25),
                acc0,
            )
            acc1 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl_la,
                    s_lut_lo,
                    x0,
                    x1,
                    x2,
                    x3,
                    1,
                    r_lo,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                Float32(0.25),
                acc1,
            )
            acc2 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl_la,
                    s_lut_lo,
                    x0,
                    x1,
                    x2,
                    x3,
                    2,
                    r_lo,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                Float32(0.25),
                acc2,
            )
            acc3 = b33_fma_f32(
                bvt33_dot_n32k64_h2x4_ni(
                    sl_la,
                    s_lut_lo,
                    x0,
                    x1,
                    x2,
                    x3,
                    3,
                    r_lo,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                Float32(0.25),
                acc3,
            )
            if k32_b < n_k32:
                xhb = (k32_b << Int32(4)) + (t4 << Int32(1))
                z0, z1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xhb << Int32(2)))
                z2, z3 = b3_ld_shared_v2_u32(
                    s_x_h2 + Uint32((xhb + Int32(8)) << Int32(2))
                )
                acc0 = b33_fma_f32(
                    bvt33_dot_n32k64_h2x4_ni(
                        sl_lb,
                        s_lut_lo,
                        z0,
                        z1,
                        z2,
                        z3,
                        0,
                        r_lo,
                        bb_lo,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    Float32(0.25),
                    acc0,
                )
                acc1 = b33_fma_f32(
                    bvt33_dot_n32k64_h2x4_ni(
                        sl_lb,
                        s_lut_lo,
                        z0,
                        z1,
                        z2,
                        z3,
                        1,
                        r_lo,
                        bb_lo,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    Float32(0.25),
                    acc1,
                )
                acc2 = b33_fma_f32(
                    bvt33_dot_n32k64_h2x4_ni(
                        sl_lb,
                        s_lut_lo,
                        z0,
                        z1,
                        z2,
                        z3,
                        2,
                        r_lo,
                        bb_lo,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    Float32(0.25),
                    acc2,
                )
                acc3 = b33_fma_f32(
                    bvt33_dot_n32k64_h2x4_ni(
                        sl_lb,
                        s_lut_lo,
                        z0,
                        z1,
                        z2,
                        z3,
                        3,
                        r_lo,
                        bb_lo,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    Float32(0.25),
                    acc3,
                )
        k64 = k64 + k64_step
    return acc0, acc1, acc2, acc3


@cute.jit
def _n32k64_dec_dispatch(
    base_n32: Int64,
    s_x: Uint32,
    s_sf_u8: Uint32,
    s_pair: Uint32,
    k64_start: Int32,
    k64_step: Int32,
    n_k64: Int32,
    n_k32: Int32,
    lane: Int32,
    rate: Int32,
    l2_policy: Uint64,
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int],
    sign_xor_mode: cutlass.Constexpr[str],
    pre_expand_x: cutlass.Constexpr[bool],
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
):
    a0 = Float32(0.0)
    a1 = Float32(0.0)
    a2 = Float32(0.0)
    a3 = Float32(0.0)
    if cutlass.const_expr(pre_expand_x):
        if rate == Int32(0):
            a0, a1, a2, a3 = _n32k64_dec_preexp_loop(
                base_n32,
                s_x,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                0,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif rate == Int32(1):
            a0, a1, a2, a3 = _n32k64_dec_preexp_loop(
                base_n32,
                s_x,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                1,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif rate == Int32(3):
            a0, a1, a2, a3 = _n32k64_dec_preexp_loop(
                base_n32,
                s_x,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                3,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif rate == Int32(5):
            a0, a1, a2, a3 = _n32k64_dec_preexp_loop(
                base_n32,
                s_x,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                5,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif rate == Int32(6):
            a0, a1, a2, a3 = _n32k64_dec_preexp_loop(
                base_n32,
                s_x,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                6,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif rate == Int32(7):
            a0, a1, a2, a3 = _n32k64_dec_preexp_loop(
                base_n32,
                s_x,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                7,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif cutlass.const_expr(
            str(sign_xor_mode) == "pair_msb_swap" and int(lut_entries) >= 4096
        ):
            if rate == Int32(8):
                a0, a1, a2, a3 = _n32k64_dec_preexp_loop(
                    base_n32,
                    s_x,
                    s_pair,
                    k64_start,
                    k64_step,
                    n_k64,
                    n_k32,
                    lane,
                    l2_policy,
                    8,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                )
            else:
                a0, a1, a2, a3 = _n32k64_dec_preexp_loop(
                    base_n32,
                    s_x,
                    s_pair,
                    k64_start,
                    k64_step,
                    n_k64,
                    n_k32,
                    lane,
                    l2_policy,
                    12,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                )
    else:
        if rate == Int32(0):
            a0, a1, a2, a3 = _n32k64_dec_compact_loop(
                base_n32,
                s_x,
                s_sf_u8,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                0,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif rate == Int32(1):
            a0, a1, a2, a3 = _n32k64_dec_compact_loop(
                base_n32,
                s_x,
                s_sf_u8,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                1,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif rate == Int32(3):
            a0, a1, a2, a3 = _n32k64_dec_compact_loop(
                base_n32,
                s_x,
                s_sf_u8,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                3,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif rate == Int32(5):
            a0, a1, a2, a3 = _n32k64_dec_compact_loop(
                base_n32,
                s_x,
                s_sf_u8,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                5,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif rate == Int32(6):
            a0, a1, a2, a3 = _n32k64_dec_compact_loop(
                base_n32,
                s_x,
                s_sf_u8,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                6,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif rate == Int32(7):
            a0, a1, a2, a3 = _n32k64_dec_compact_loop(
                base_n32,
                s_x,
                s_sf_u8,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                7,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif cutlass.const_expr(
            str(sign_xor_mode) == "pair_msb_swap" and int(lut_entries) >= 4096
        ):
            if rate == Int32(8):
                a0, a1, a2, a3 = _n32k64_dec_compact_loop(
                    base_n32,
                    s_x,
                    s_sf_u8,
                    s_pair,
                    k64_start,
                    k64_step,
                    n_k64,
                    n_k32,
                    lane,
                    l2_policy,
                    8,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                )
            else:
                a0, a1, a2, a3 = _n32k64_dec_compact_loop(
                    base_n32,
                    s_x,
                    s_sf_u8,
                    s_pair,
                    k64_start,
                    k64_step,
                    n_k64,
                    n_k32,
                    lane,
                    l2_policy,
                    12,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                )
    return a0, a1, a2, a3
