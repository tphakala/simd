//go:build arm64

#include "textflag.h"

// int16 (de)interleave on ARM64 (NEON / ASIMD).
//
// ZIP1/ZIP2/UZP1/UZP2 on .8H operands and the VLD1/VST1 .H8 loads/stores all
// move 16-bit lanes by bit pattern, so these kernels mirror the int32 .4S
// kernels in ../i32/i32_arm64.s with the lane width halved (8 lanes per 128-bit
// register instead of 4). They write ZIP and UZP as WORD, although the Go
// assembler has the mnemonics; the trailing comment is the decoded form and is
// cross-checked by asmcheck_test.go. They have no scalar tail either: the last 8
// pairs go first, in a block that may overlap the last one of the loop, and 4 to 7
// pairs are two blocks of 4. So they need at least 4 pairs.

// func interleave2NEON(dst, a, b []int16)
// Interleaves: dst[0]=a[0], dst[1]=b[0], dst[2]=a[1], dst[3]=b[1], ...
TEXT ·interleave2NEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0    // dst pointer
    MOVD a_base+24(FP), R1     // a pointer
    MOVD a_len+32(FP), R3      // n = len(a)
    MOVD b_base+48(FP), R2     // b pointer
    ADD  R3<<2, R0, R4         // the ends of the slices
    ADD  R3<<1, R1, R5
    ADD  R3<<1, R2, R6
    SUBS $8, R3
    BLT  interleave2_neon_halves

    FMOVQ -16(R5), F0          // the last 8 pairs, which may overlap those in front of them
    FMOVQ -16(R6), F1
    WORD $0x4E413802           // ZIP1 V2.8H, V0.8H, V1.8H
    WORD $0x4E417803           // ZIP2 V3.8H, V0.8H, V1.8H
    FMOVQ F2, -32(R4)
    FMOVQ F3, -16(R4)
    CBZ  R3, interleave2_neon_done

interleave2_neon_loop8:
    VLD1.P 16(R1), [V0.H8]     // V0 = [a0, a1, a2, a3, a4, a5, a6, a7]
    VLD1.P 16(R2), [V1.H8]     // V1 = [b0, b1, b2, b3, b4, b5, b6, b7]
    WORD $0x4E413802           // ZIP1 V2.8H, V0.8H, V1.8H -> [a0,b0,a1,b1,a2,b2,a3,b3]
    WORD $0x4E417803           // ZIP2 V3.8H, V0.8H, V1.8H -> [a4,b4,a5,b5,a6,b6,a7,b7]
    VST1.P [V2.H8], 16(R0)     // Store [a0,b0,a1,b1,a2,b2,a3,b3]
    VST1.P [V3.H8], 16(R0)     // Store [a4,b4,a5,b5,a6,b6,a7,b7]
    SUBS $8, R3
    BGT  interleave2_neon_loop8

interleave2_neon_done:
    RET

interleave2_neon_halves:
    FMOVD (R1), F0             // 4 to 7 pairs: the first 4 and the last 4
    FMOVD (R2), F1
    FMOVD -8(R5), F4
    FMOVD -8(R6), F5
    WORD $0x4E413802           // ZIP1 V2.8H, V0.8H, V1.8H
    WORD $0x4E453883           // ZIP1 V3.8H, V4.8H, V5.8H
    FMOVQ F2, (R0)
    FMOVQ F3, -16(R4)
    RET

// func deinterleave2NEON(a, b, src []int16)
// Deinterleaves: a[0]=src[0], b[0]=src[1], a[1]=src[2], b[1]=src[3], ...
TEXT ·deinterleave2NEON(SB), NOSPLIT, $0-72
    MOVD a_base+0(FP), R0      // a pointer
    MOVD a_len+8(FP), R3       // n = len(a)
    MOVD b_base+24(FP), R1     // b pointer
    MOVD src_base+48(FP), R2   // src pointer
    ADD  R3<<1, R0, R4         // the ends of the slices
    ADD  R3<<1, R1, R5
    ADD  R3<<2, R2, R6
    SUBS $8, R3
    BLT  deinterleave2_neon_halves

    FMOVQ -32(R6), F0          // the last 8 pairs, which may overlap those in front of them
    FMOVQ -16(R6), F1
    WORD $0x4E411802           // UZP1 V2.8H, V0.8H, V1.8H
    WORD $0x4E415803           // UZP2 V3.8H, V0.8H, V1.8H
    FMOVQ F2, -16(R4)
    FMOVQ F3, -16(R5)
    CBZ  R3, deinterleave2_neon_done

deinterleave2_neon_loop8:
    VLD1.P 16(R2), [V0.H8]     // V0 = [a0,b0,a1,b1,a2,b2,a3,b3]
    VLD1.P 16(R2), [V1.H8]     // V1 = [a4,b4,a5,b5,a6,b6,a7,b7]
    WORD $0x4E411802           // UZP1 V2.8H, V0.8H, V1.8H -> [a0,a1,a2,a3,a4,a5,a6,a7]
    WORD $0x4E415803           // UZP2 V3.8H, V0.8H, V1.8H -> [b0,b1,b2,b3,b4,b5,b6,b7]
    VST1.P [V2.H8], 16(R0)     // Store a
    VST1.P [V3.H8], 16(R1)     // Store b
    SUBS $8, R3
    BGT  deinterleave2_neon_loop8

deinterleave2_neon_done:
    RET

deinterleave2_neon_halves:
    FMOVQ (R2), F0             // 4 to 7 pairs: the first 4 and the last 4
    FMOVQ -16(R6), F1
    SUB  $8, R4
    SUB  $8, R5
    WORD $0x4E411802           // UZP1 V2.8H, V0.8H, V1.8H
    WORD $0x4E415803           // UZP2 V3.8H, V0.8H, V1.8H
    FMOVD F2, (R0)
    VST1 V2.D[1], (R4)
    FMOVD F3, (R1)
    VST1 V3.D[1], (R5)
    RET

// func dotNEON(a, b []int16) int32
// Handles mismatched slice lengths: uses min(len(a), len(b)).
//
// Widening int16 dot product. SMLAL/SMLAL2 each multiply four int16 pairs into
// int32 and accumulate, so one iteration retires 16 products into four
// independent accumulators; the four chains keep the multiply-accumulate
// latency off the critical path. VADD folds them, ADDV reduces, and an 8-wide
// block plus a scalar tail finish n mod 16 (short CELT bands are common, so the
// 8-wide block earns its keep).
//
// Accumulation wraps in int32, matching dotGo bit-for-bit: SMLAL wraps per lane
// and wrapping addition is associative, so the lane split and the ADDV
// reduction cannot change the result.
//
// The Go assembler has no mnemonic for any integer vector multiply (SMLAL and
// friends are all "unrecognized instruction"), so these are hand-encoded as
// WORD; the trailing comment is the decoded form and asmcheck_test.go
// cross-checks it against arm64asm.
TEXT ·dotNEON(SB), NOSPLIT, $0-52
    MOVD a_base+0(FP), R0      // a pointer
    MOVD a_len+8(FP), R2
    MOVD b_len+32(FP), R3
    CMP  R3, R2
    CSEL LT, R2, R3, R2        // R2 = n = min(len(a), len(b))
    MOVD b_base+24(FP), R1     // b pointer

    VEOR V16.B16, V16.B16, V16.B16
    VEOR V17.B16, V17.B16, V17.B16
    VEOR V18.B16, V18.B16, V18.B16
    VEOR V19.B16, V19.B16, V19.B16

    LSR  $4, R2, R4            // R4 = n / 16
    CBZ  R4, dot_neon_block8

dot_neon_loop16:
    VLD1.P 32(R0), [V0.H8, V1.H8]
    VLD1.P 32(R1), [V2.H8, V3.H8]
    WORD $0x0E628010           // SMLAL V16.4S, V0.4H, V2.4H
    WORD $0x4E628011           // SMLAL2 V17.4S, V0.8H, V2.8H
    WORD $0x0E638032           // SMLAL V18.4S, V1.4H, V3.4H
    WORD $0x4E638033           // SMLAL2 V19.4S, V1.8H, V3.8H
    SUB  $1, R4
    CBNZ R4, dot_neon_loop16

dot_neon_block8:
    AND  $15, R2, R3           // R3 = n mod 16
    TBZ  $3, R3, dot_neon_fold // bit 3 clear => fewer than 8 left
    VLD1.P 16(R0), [V0.H8]
    VLD1.P 16(R1), [V2.H8]
    WORD $0x0E628010           // SMLAL V16.4S, V0.4H, V2.4H
    WORD $0x4E628011           // SMLAL2 V17.4S, V0.8H, V2.8H

dot_neon_fold:
    VADD V17.S4, V16.S4, V16.S4
    VADD V19.S4, V18.S4, V18.S4
    VADD V18.S4, V16.S4, V16.S4
    VADDV V16.S4, V16          // ADDV S16, V16.4S
    FMOVS F16, R5              // R5 = vector partial sum

    AND  $7, R2, R3            // R3 = n mod 8
    CBZ  R3, dot_neon_done

dot_neon_scalar:
    MOVH.P 2(R0), R6           // sign-extending 16-bit load
    MOVH.P 2(R1), R7
    MUL  R7, R6, R6
    ADDW R6, R5, R5            // 32-bit add: wraps like dotGo
    SUB  $1, R3
    CBNZ R3, dot_neon_scalar

dot_neon_done:
    MOVW R5, ret+48(FP)
    RET

// func xcorr4NEON(dst []int32, x, y []int16)
// Evaluates four consecutive correlation lags in one pass.
//
// This is the libopus xcorr_kernel shape: load eight x elements once, then
// multiply-accumulate them against four overlapping y windows at element
// offsets 0/1/2/3. Reusing the x load across four lags is the whole point of
// the op, and it is why this beats calling the dot kernel once per lag. Eight
// accumulators (two per lag) keep four independent SMLAL chains in flight.
//
// The four y loads are deliberately unaligned relative to each other: NEON
// loads have no alignment requirement, so the overlapping windows are just
// loads at +0/+2/+4/+6 bytes. That is cheaper than VEXT-ing the window along,
// and it is why no aligned-load instruction may ever be substituted here.
//
// Accumulation wraps in int32 exactly as dotNEON's does, so dst[k] is
// bit-identical to DotProduct(x, y[k:]).
//
// The rest behind the blocks of 8 takes a block of 4, and the last 1 to 3 samples one
// more, which ends with the last sample. Zeros replace the samples of x that are already
// counted. That block needs n >= 4: a smaller n gives zeros.
//
// n = min(len(x), len(y)-3) is a safety net rather than a semantic: the
// dispatcher hands this kernel a y window of exactly len(x)+3 elements, so the
// clamp never fires in practice. It is here so that a wrapper bug becomes a
// wrong number instead of an out-of-bounds read.
TEXT ·xcorr4NEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD x_base+24(FP), R1
    MOVD x_len+32(FP), R2
    MOVD y_base+48(FP), R3
    MOVD y_len+56(FP), R4

    // Two accumulators per lag: V16/V17 lag0, V18/V19 lag1, V20/V21 lag2,
    // V22/V23 lag3.
    VEOR V16.B16, V16.B16, V16.B16
    VEOR V17.B16, V17.B16, V17.B16
    VEOR V18.B16, V18.B16, V18.B16
    VEOR V19.B16, V19.B16, V19.B16
    VEOR V20.B16, V20.B16, V20.B16
    VEOR V21.B16, V21.B16, V21.B16
    VEOR V22.B16, V22.B16, V22.B16
    VEOR V23.B16, V23.B16, V23.B16

    SUBS $3, R4, R4            // R4 = len(y) - 3
    BLE  xcorr4_neon_empty     // len(y) <= 3: no lag has a window
    CMP  R4, R2
    CSEL LT, R2, R4, R2        // R2 = n = min(len(x), len(y)-3)
    B    xcorr4_neon_blocks

xcorr4_neon_empty:
    MOVD $0, R2                // n = 0: fold zeroed accumulators, store zeros

xcorr4_neon_blocks:
    LSR  $3, R2, R5            // R5 = n / 8
    CBZ  R5, xcorr4_neon_block4

xcorr4_neon_loop8:
    VLD1.P 16(R1), [V0.H8]     // x[j..j+8), consumed by all four lags
    VLD1   (R3), [V1.H8]       // y[j+0 .. j+8)  lag 0
    ADD    $2, R3, R6
    VLD1   (R6), [V2.H8]       // y[j+1 .. j+9)  lag 1
    ADD    $2, R6, R6
    VLD1   (R6), [V3.H8]       // y[j+2 .. j+10) lag 2
    ADD    $2, R6, R6
    VLD1   (R6), [V4.H8]       // y[j+3 .. j+11) lag 3
    ADD    $16, R3             // advance y by 8 elements
    WORD $0x0E618010           // SMLAL V16.4S, V0.4H, V1.4H
    WORD $0x4E618011           // SMLAL2 V17.4S, V0.8H, V1.8H
    WORD $0x0E628012           // SMLAL V18.4S, V0.4H, V2.4H
    WORD $0x4E628013           // SMLAL2 V19.4S, V0.8H, V2.8H
    WORD $0x0E638014           // SMLAL V20.4S, V0.4H, V3.4H
    WORD $0x4E638015           // SMLAL2 V21.4S, V0.8H, V3.8H
    WORD $0x0E648016           // SMLAL V22.4S, V0.4H, V4.4H
    WORD $0x4E648017           // SMLAL2 V23.4S, V0.8H, V4.8H
    SUB  $1, R5
    CBNZ R5, xcorr4_neon_loop8

xcorr4_neon_block4:
    TBZ  $2, R2, xcorr4_neon_tail
    FMOVD.P 8(R1), F0
    FMOVD (R3), F1
    FMOVD 2(R3), F2
    FMOVD 4(R3), F3
    FMOVD 6(R3), F4
    ADD  $8, R3
    WORD $0x0E618010           // SMLAL V16.4S, V0.4H, V1.4H
    WORD $0x0E628012           // SMLAL V18.4S, V0.4H, V2.4H
    WORD $0x0E638014           // SMLAL V20.4S, V0.4H, V3.4H
    WORD $0x0E648016           // SMLAL V22.4S, V0.4H, V4.4H

xcorr4_neon_tail:
    ANDS $3, R2, R11
    BEQ  xcorr4_neon_fold
    CMP  $4, R2
    BLT  xcorr4_neon_fold
    // The last R11 samples: a block of 4 that ends with them, and zeros for those in front.
    SUB  $4, R11, R5
    ADD  R5<<1, R1, R1
    ADD  R5<<1, R3, R3
    MOVD (R1), R12
    FMOVD (R3), F1
    FMOVD 2(R3), F2
    FMOVD 4(R3), F3
    FMOVD 6(R3), F4
    NEG  R11<<4, R13           // a shift by 64 - 16*R11, modulo 64
    LSR  R13, R12, R12
    LSL  R13, R12, R12
    FMOVD R12, F0
    WORD $0x0E618010           // SMLAL V16.4S, V0.4H, V1.4H
    WORD $0x0E628012           // SMLAL V18.4S, V0.4H, V2.4H
    WORD $0x0E638014           // SMLAL V20.4S, V0.4H, V3.4H
    WORD $0x0E648016           // SMLAL V22.4S, V0.4H, V4.4H

xcorr4_neon_fold:
    VADD V17.S4, V16.S4, V16.S4
    VADD V19.S4, V18.S4, V18.S4
    VADD V21.S4, V20.S4, V20.S4
    VADD V23.S4, V22.S4, V22.S4
    VADDV V16.S4, V16          // ADDV S16, V16.4S
    VADDV V18.S4, V18          // ADDV S18, V18.4S
    VADDV V20.S4, V20          // ADDV S20, V20.4S
    VADDV V22.S4, V22          // ADDV S22, V22.4S
    FMOVS F16, 0(R0)
    FMOVS F18, 4(R0)
    FMOVS F20, 8(R0)
    FMOVS F22, 12(R0)
    RET

// Tier-3 element-wise and reduction kernels (NEON / ASIMD).
//
// All three receive pre-clamped slices from the public API, so unlike
// dotNEON there is no in-assembly length clamp anywhere below: dst_len (or
// a_len) is the trusted element count. SMULL/RSHRN/ABS/UMAXV have no Go
// assembler mnemonics and are hand-encoded as WORD with the decoded form in
// the trailing comment (cross-checked by asmcheck_test.go); VUMAX does have a
// mnemonic and uses it.

// func mulQ15NEON(dst, a, b []int16)
// Rounding Q15 multiply, 8 lanes per iteration: SMULL/SMULL2 widen the int16
// products to int32, then RSHRN/RSHRN2 #15 do the rounding shift and narrow in
// one instruction: the rounding shift ((p + 2^14) >> 15, computed on a wider
// intermediate, and |p| <= 2^30 anyway, so the rounding add cannot overflow)
// narrowed back to int16 by truncation, which is the wrap: the one product
// outside int16 range, (-32768)^2 -> +32768, lands as -32768, matching
// mulQ15Go. RSHRN keeps the low 16 bits of the rounded result, bit-identical to
// the earlier two-step SRSHR .4S #15 + XTN/XTN2 (a logical and an arithmetic
// shift by 15 differ only at and above bit 17, which the 4S->4H narrow discards).
//
// SQRDMULH would also fuse this but must never be used: it SATURATES exactly
// that pair to 32767 (see mulq15.go). RSHRN carries no Q, so it does NOT
// saturate and preserves the wrap.
//
// The last 8 elements are a block of their own, which may overlap the one before it. It is
// loaded first and stored last, because dst may be a or b. 4 to 7 elements are two blocks
// of 4, both loaded before the first store. So it needs len(dst) >= 4.
TEXT ·mulQ15NEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVD b_base+48(FP), R2
    ADD  R3<<1, R0, R4         // the ends of the slices
    ADD  R3<<1, R1, R5
    ADD  R3<<1, R2, R6
    SUBS $8, R3
    BLT  mulq15_neon_halves

    FMOVQ -16(R5), F0          // the last block, loaded before the first store
    FMOVQ -16(R6), F1
    WORD $0x0E61C002           // SMULL V2.4S, V0.4H, V1.4H
    WORD $0x4E61C003           // SMULL2 V3.4S, V0.8H, V1.8H
    WORD $0x0F118C45           // RSHRN V5.4H, V2.4S, #15
    WORD $0x4F118C65           // RSHRN2 V5.8H, V3.4S, #15
    CBZ  R3, mulq15_neon_last

mulq15_neon_loop8:
    VLD1.P 16(R1), [V0.H8]
    VLD1.P 16(R2), [V1.H8]
    WORD $0x0E61C002           // SMULL V2.4S, V0.4H, V1.4H
    WORD $0x4E61C003           // SMULL2 V3.4S, V0.8H, V1.8H
    WORD $0x0F118C44           // RSHRN V4.4H, V2.4S, #15   (rounding >>15 then low 16)
    WORD $0x4F118C64           // RSHRN2 V4.8H, V3.4S, #15
    VST1.P [V4.H8], 16(R0)
    SUBS $8, R3
    BGT  mulq15_neon_loop8

mulq15_neon_last:
    FMOVQ F5, -16(R4)
    RET

mulq15_neon_halves:
    FMOVD (R1), F0             // 4 to 7 elements: the first 4 and the last 4
    FMOVD (R2), F1
    FMOVD -8(R5), F3
    FMOVD -8(R6), F4
    WORD $0x0E61C002           // SMULL V2.4S, V0.4H, V1.4H
    WORD $0x0E64C063           // SMULL V3.4S, V3.4H, V4.4H
    WORD $0x0F118C44           // RSHRN V4.4H, V2.4S, #15
    WORD $0x0F118C65           // RSHRN V5.4H, V3.4S, #15
    FMOVD F4, (R0)
    FMOVD F5, -8(R4)
    RET

// func absNEON(dst, a []int16)
// Wrapping absolute value, 8 lanes per iteration: vector ABS wraps at the
// type minimum (abs(-32768) = -32768 in a 16-bit lane), which is absGo's
// contract. The last elements are handled as in mulQ15NEON, so it needs len(dst) >= 4.
TEXT ·absNEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    ADD  R3<<1, R0, R4         // the ends of the slices
    ADD  R3<<1, R1, R5
    SUBS $8, R3
    BLT  abs_neon_halves

    FMOVQ -16(R5), F1          // the last block, loaded before the first store
    WORD $0x4E60B821           // ABS V1.8H, V1.8H
    CBZ  R3, abs_neon_last

abs_neon_loop8:
    VLD1.P 16(R1), [V0.H8]
    WORD $0x4E60B800           // ABS V0.8H, V0.8H
    VST1.P [V0.H8], 16(R0)
    SUBS $8, R3
    BGT  abs_neon_loop8

abs_neon_last:
    FMOVQ F1, -16(R4)
    RET

abs_neon_halves:
    FMOVD (R1), F0             // 4 to 7 elements: the first 4 and the last 4
    FMOVD -8(R5), F1
    WORD $0x4E60B800           // ABS V0.8H, V0.8H
    WORD $0x4E60B821           // ABS V1.8H, V1.8H
    FMOVD F0, (R0)
    FMOVD F1, -8(R4)
    RET

// func maxAbsNEON(a []int16) int
// Per-frame abs-max (the headroom probe): ABS maps each lane to its magnitude
// (abs(-32768) -> 0x8000, i.e. 32768 read unsigned), VUMAX folds 8-lane
// blocks into an unsigned-max accumulator, and UMAXV reduces it to one halfword.
// The accumulator starts with the last 8 elements, or with the first 4 and the last
// 4 of 4 to 7, and an element may count twice. That needs len(a) >= 4. UMAXV clears
// the upper bits of the register, so 0x8000 is returned as 32768.
TEXT ·maxAbsNEON(SB), NOSPLIT, $0-32
    MOVD a_base+0(FP), R1
    MOVD a_len+8(FP), R3
    ADD  R3<<1, R1, R4            // the end of a
    SUBS $8, R3
    BLT  maxabs_neon_halves

    FMOVQ -16(R4), F2             // the last block, which may overlap the one in front of it
    WORD $0x4E60B842              // ABS V2.8H, V2.8H
    CBZ  R3, maxabs_neon_reduce

maxabs_neon_loop8:
    VLD1.P 16(R1), [V0.H8]
    WORD $0x4E60B800             // ABS V0.8H, V0.8H
    VUMAX V0.H8, V2.H8, V2.H8    // unsigned max accumulate
    SUBS $8, R3
    BGT  maxabs_neon_loop8

maxabs_neon_reduce:
    WORD $0x6E70A841             // UMAXV H1, V2.8H
    FMOVD F1, ret+24(FP)          // zero-extended
    RET

maxabs_neon_halves:
    SUB  $8, R4                   // 4 to 7 elements: the first 4 and the last 4 fill one block
    FMOVD (R1), F2
    VLD1 (R4), V2.D[1]
    WORD $0x4E60B842              // ABS V2.8H, V2.8H
    B    maxabs_neon_reduce

// func sumNEON(a []int16) int32
// Widening int16 sum. The 32-wide main loop feeds four independent SADALP chains
// (V16..V19), each pairwise-accumulating one .8H block into a 4-lane int32
// accumulator. On Cortex-A76 SADALP has an accumulate-forwarding path and is
// single-pipe throughput-bound, so the four accumulators mainly amortize the loop
// overhead rather than hide accumulate latency (measured ~21% faster at n=4096 on
// Cortex-A76 than the single-accumulator form, #282). The three extra accumulators
// are zeroed and folded only inside the wide-loop branch, so small n keeps the
// single-accumulator cost. The four chains are then summed, an 8-wide loop absorbs
// the (n mod 32) blocks, ADDV folds the lanes, and a scalar tail adds the (n mod 8)
// remainder. Accumulation wraps in int32 exactly as sumGo does, and wrapping add is
// associative and commutative, so any lane grouping is bit-identical to Sum's
// pure-Go reference for every input, including overflow.
TEXT ·sumNEON(SB), NOSPLIT, $0-28
    MOVD a_base+0(FP), R1
    MOVD a_len+8(FP), R3

    VEOR V16.B16, V16.B16, V16.B16   // primary int32 accumulator = 0
    LSR  $5, R3, R4               // R4 = n / 32
    CBZ  R4, sum_i16_cleanup       // no 32-wide block: single-accumulator path only

    VEOR V17.B16, V17.B16, V17.B16   // three more accumulators, zeroed only when the
    VEOR V18.B16, V18.B16, V18.B16   // 32-wide main loop runs, so small n keeps the
    VEOR V19.B16, V19.B16, V19.B16   // single-accumulator cost

sum_i16_loop32:
    VLD1.P 64(R1), [V0.H8, V1.H8, V2.H8, V3.H8]
    WORD $0x4E606810             // SADALP V16.4S, V0.8H
    WORD $0x4E606831             // SADALP V17.4S, V1.8H
    WORD $0x4E606852             // SADALP V18.4S, V2.8H
    WORD $0x4E606873             // SADALP V19.4S, V3.8H
    SUB  $1, R4
    CBNZ R4, sum_i16_loop32

    VADD V17.S4, V16.S4, V16.S4
    VADD V19.S4, V18.S4, V18.S4
    VADD V18.S4, V16.S4, V16.S4   // four chains -> V16

sum_i16_cleanup:
    AND  $31, R3, R2             // R2 = n mod 32
    LSR  $3, R2, R4             // R4 = (n mod 32) / 8, in {0,1,2,3}
    CBZ  R4, sum_i16_reduce

sum_i16_loop8:
    VLD1.P 16(R1), [V0.H8]
    WORD $0x4E606810             // SADALP V16.4S, V0.8H
    SUB  $1, R4
    CBNZ R4, sum_i16_loop8

sum_i16_reduce:
    WORD $0x4EB1BA10            // ADDV S16, V16.4S
    FMOVS F16, R5                // R5 = vector total (low 32)

    AND  $7, R3
    CBZ  R3, sum_i16_done

sum_i16_scalar:
    MOVH.P 2(R1), R6             // sign-extending 16-bit load
    ADDW R6, R5, R5             // 32-bit wrapping add
    SUB  $1, R3
    CBNZ R3, sum_i16_scalar

sum_i16_done:
    MOVW R5, ret+24(FP)
    RET

// func minMaxNEON(a []int16) (minVal, maxVal int16)
// Signed int16 min and max in one pass. Block 0 seeds two min accumulators (V0,V5)
// and two max accumulators (V1,V6); the 16-wide main loop keeps two independent
// SMIN and two independent SMAX chains so the compare latency stays off the
// loop-carried critical path (measured ~37% faster at n=4096 on Cortex-A76 than
// the single-accumulator-pair form, #282). A possible odd trailing block folds
// into the first pair, the two pairs are combined, and when (n mod 8) != 0 the
// last 8 elements a[n-8:n] are folded in as one overlapping .8H block so every
// element stays on the SIMD path (no scalar tail); SMINV/SMAXV then reduce each
// accumulator across its 8 lanes to a halfword. The dispatch gates n >= 8, so
// block 0 and the a[n-8] overlap block are always in range. Signed min/max is
// idempotent and has no accumulation order, so the result is bit-identical to
// minMaxGo; seeding both accumulator pairs from block 0, and re-counting the
// overlap of already-processed elements, both double-count harmlessly. The
// overlap block replaces a scalar tail of up to 7 CSEL iterations: measured
// roughly -24% to -41% at ragged sizes (n mod 8 != 0) on Cortex-A76, and neutral
// when n is a multiple of 8 (no tail to replace) (#283).
TEXT ·minMaxNEON(SB), NOSPLIT, $0-28
    MOVD a_base+0(FP), R2
    MOVD a_len+8(FP), R3

    LSR  $3, R3, R4               // R4 = full 8-wide blocks (>=1)
    VLD1 (R2), [V0.H8]           // min1 = block 0
    VLD1 (R2), [V1.H8]           // max1 = block 0
    VLD1 (R2), [V5.H8]           // min2 = block 0 (idempotent seed)
    VLD1.P 16(R2), [V6.H8]       // max2 = block 0 (advance past block 0)
    SUB  $1, R4                   // blocks after block 0
    // Single block: V0/V1 already hold block 0, so foldpairs would be a no-op
    // self-fold. Skip it and go straight to the overlap check (which must still
    // run so the tail is not dropped, the #285 hazard), rather than jumping past
    // both straight to the reduce.
    CBZ  R4, mm_i16_overlap

    LSR  $1, R4, R7             // R7 = pairs = (blocks after 0) / 2
    CBZ  R7, mm_i16_odd

mm_i16_loop:
    VLD1.P 32(R2), [V2.H8, V3.H8]
    WORD $0x4E626C00             // SMIN V0.8H, V0.8H, V2.8H
    WORD $0x4E626421             // SMAX V1.8H, V1.8H, V2.8H
    WORD $0x4E636CA5             // SMIN V5.8H, V5.8H, V3.8H
    WORD $0x4E6364C6             // SMAX V6.8H, V6.8H, V3.8H
    SUB  $1, R7
    CBNZ R7, mm_i16_loop

mm_i16_odd:
    TBZ  $0, R4, mm_i16_foldpairs   // R4 (blocks after block 0) even => no leftover block
    VLD1.P 16(R2), [V2.H8]
    WORD $0x4E626C00             // SMIN V0.8H, V0.8H, V2.8H
    WORD $0x4E626421             // SMAX V1.8H, V1.8H, V2.8H

mm_i16_foldpairs:
    WORD $0x4E656C00             // SMIN V0.8H, V0.8H, V5.8H
    WORD $0x4E666421             // SMAX V1.8H, V1.8H, V6.8H

mm_i16_overlap:
    // Overlapping tail: when (n mod 8) != 0, fold the last 8 elements a[n-8:n] in
    // as one .8H block before the horizontal reduce, so every element stays on the
    // SIMD path (no scalar tail). Idempotency makes re-counting the overlap of
    // already-processed elements harmless; the n >= 8 gate keeps a[n-8] in range.
    AND  $7, R3, R4
    CBZ  R4, mm_i16_reduce
    SUB  $8, R3, R7             // R7 = n - 8 (element index of the overlap block)
    LSL  $1, R7, R7            // R7 = (n-8)*2 bytes
    MOVD a_base+0(FP), R2       // reload base (R2 was advanced past the full blocks)
    ADD  R7, R2, R2            // R2 = &a[n-8]
    VLD1 (R2), [V2.H8]
    WORD $0x4E626C00             // SMIN V0.8H, V0.8H, V2.8H
    WORD $0x4E626421             // SMAX V1.8H, V1.8H, V2.8H

mm_i16_reduce:
    WORD $0x4E71A803             // SMINV H3, V0.8H
    WORD $0x4E70A824             // SMAXV H4, V1.8H
    FMOVS F3, R5                  // min halfword in the low 16 bits
    FMOVS F4, R6                  // max halfword in the low 16 bits

mm_i16_done:
    // MOVH stores only the low halfword, so the reduced result needs no sign-extension.
    MOVH R5, minVal+24(FP)
    MOVH R6, maxVal+26(FP)
    RET

// func dotShiftedNEON(a, b []int16, shift int) int32
// Sums (a[i]*b[i]) >> shift in wrapping int32 lanes over len(a) elements; b must be at
// least as long. SMLAL would add a product before the shift, so each product is formed
// on its own. SSHL by a negative count is an arithmetic right shift.
TEXT ·dotShiftedNEON(SB), NOSPLIT, $0-60
    MOVD a_base+0(FP), R0
    MOVD a_len+8(FP), R2
    MOVD b_base+24(FP), R1
    MOVD shift+48(FP), R4
    NEG  R4, R5
    VDUP R5, V16.S4              // -shift in every lane
    VEOR V0.B16, V0.B16, V0.B16
    VEOR V1.B16, V1.B16, V1.B16
    SUBS $16, R2
    BLT  dotshifted_neon_block8

dotshifted_neon_loop16:
    VLD1.P 32(R0), [V2.H8, V3.H8]
    VLD1.P 32(R1), [V4.H8, V5.H8]
    WORD $0x0E64C046             // SMULL V6.4S, V2.4H, V4.4H
    WORD $0x4E64C047             // SMULL2 V7.4S, V2.8H, V4.8H
    WORD $0x0E65C071             // SMULL V17.4S, V3.4H, V5.4H
    WORD $0x4E65C072             // SMULL2 V18.4S, V3.8H, V5.8H
    WORD $0x4EB044C6             // SSHL V6.4S, V6.4S, V16.4S
    WORD $0x4EB044E7             // SSHL V7.4S, V7.4S, V16.4S
    WORD $0x4EB04631             // SSHL V17.4S, V17.4S, V16.4S
    WORD $0x4EB04652             // SSHL V18.4S, V18.4S, V16.4S
    VADD V6.S4, V0.S4, V0.S4
    VADD V7.S4, V1.S4, V1.S4
    VADD V17.S4, V0.S4, V0.S4
    VADD V18.S4, V1.S4, V1.S4
    SUBS $16, R2
    BGE  dotshifted_neon_loop16

dotshifted_neon_block8:
    TBZ  $3, R2, dotshifted_neon_block4  // R2 = n % 16 - 16: its low four bits are n % 16
    VLD1.P 16(R0), [V2.H8]
    VLD1.P 16(R1), [V4.H8]
    WORD $0x0E64C046             // SMULL V6.4S, V2.4H, V4.4H
    WORD $0x4E64C047             // SMULL2 V7.4S, V2.8H, V4.8H
    WORD $0x4EB044C6             // SSHL V6.4S, V6.4S, V16.4S
    WORD $0x4EB044E7             // SSHL V7.4S, V7.4S, V16.4S
    VADD V6.S4, V0.S4, V0.S4
    VADD V7.S4, V1.S4, V1.S4

dotshifted_neon_block4:
    TBZ  $2, R2, dotshifted_neon_fold
    VLD1.P 8(R0), [V2.H4]
    VLD1.P 8(R1), [V4.H4]
    WORD $0x0E64C046             // SMULL V6.4S, V2.4H, V4.4H
    WORD $0x4EB044C6             // SSHL V6.4S, V6.4S, V16.4S
    VADD V6.S4, V0.S4, V0.S4

dotshifted_neon_fold:
    VADD  V1.S4, V0.S4, V0.S4
    VADDV V0.S4, V0
    VMOV  V0.S[0], R5            // R5 = sum
    ANDS  $3, R2
    BEQ   dotshifted_neon_done

dotshifted_neon_scalar:
    MOVH.P 2(R0), R6
    MOVH.P 2(R1), R7
    MULW R7, R6, R6
    ASRW R4, R6, R6
    ADDW R6, R5
    SUBS $1, R2
    BNE  dotshifted_neon_scalar

dotshifted_neon_done:
    MOVW R5, ret+56(FP)
    RET
