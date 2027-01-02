//go:build arm64

#include "textflag.h"

// int8 SIMD kernels on ARM64 (NEON / ASIMD), with an SDOT (FEAT_DotProd) fast
// path for DotProduct.
//
// NEON instructions without a Go assembler mnemonic are hand-encoded as WORD
// with the decoded GNU form in the trailing comment; asmcheck_test.go
// cross-checks every WORD (arm64asm directly, or aarch64 objdump for SDOT, which
// arm64asm cannot decode). All encodings were verified with aarch64-linux-gnu-as
// + objdump. Scratch lives in R0-R10, V0-V7, and V16-V19 (the reductions); R28 (g),
// R18, R27, R16/R17, and the frame/link registers are left untouched (see AGENTS.md).
//
// Elements that do not fill a block are taken by a block that ends with the slice, so the minimum
// lengths in i8_arm64.go are a correctness floor: a shorter call would load, and a kernel with a dst
// would also store, in front of the slice. Only toI32NEON, which finishes one element at a time, and the
// 4-row kernel take any length.
//   - Element-wise (dst may be a, b or both): the last 16 elements are loaded and computed before the
//     first store, because a result must not be an input again, and stored at the very end, behind
//     the loop for what is in front of them. 8 to 15 elements are the first 8 and the last 8.
//   - Sums: each element counts once, so behind the loop come a block of 8 and then the last 8
//     elements with zeros for those already counted. FMOVD clears the upper half of its register, so
//     both can use the 16-byte instructions, which keep all four lanes of the accumulator.
//   - Conversions, MinMax and MaxAbs: dst cannot alias src, or there is no dst, and taking an element
//     twice changes nothing. The last block just overlaps the one in front of it, and a call shorter
//     than a block takes two halves that overlap (Quantize: blocks of 4).
//
// Saturating arithmetic (SQADD/SQSUB) clamps each byte lane to [-128, 127]. The
// reductions widen to int16/int32 and accumulate in int32 lanes; int32 wrapping
// addition is associative, so the lane-parallel total matches the scalar
// reference modulo 2^32, and the int8 products never overflow their lane.

// func addSatNEON(dst, a, b []int8)
TEXT ·addSatNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVD b_base+48(FP), R2
    ADD  R3, R0, R4               // the ends of the slices
    ADD  R3, R1, R5
    ADD  R3, R2, R6
    SUBS $16, R3
    BLT  addsat_halves

    FMOVQ -16(R5), F4             // the last block, loaded before the first store
    FMOVQ -16(R6), F5
    WORD $0x4E250C84             // SQADD V4.16B, V4.16B, V5.16B
    CBZ  R3, addsat_last

addsat_loop16:
    VLD1.P 16(R1), [V0.B16]
    VLD1.P 16(R2), [V1.B16]
    WORD $0x4E210C02             // SQADD V2.16B, V0.16B, V1.16B
    VST1.P [V2.B16], 16(R0)
    SUBS $16, R3
    BGT  addsat_loop16

addsat_last:
    FMOVQ F4, -16(R4)
    RET

addsat_halves:
    FMOVD (R1), F0                // 8 to 15 elements: the first 8 and the last 8
    FMOVD (R2), F1
    FMOVD -8(R5), F4
    FMOVD -8(R6), F5
    WORD $0x4E210C02             // SQADD V2.16B, V0.16B, V1.16B
    WORD $0x4E250C84             // SQADD V4.16B, V4.16B, V5.16B
    FMOVD F2, (R0)
    FMOVD F4, -8(R4)
    RET

// func subSatNEON(dst, a, b []int8)
TEXT ·subSatNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVD b_base+48(FP), R2
    ADD  R3, R0, R4               // the ends of the slices
    ADD  R3, R1, R5
    ADD  R3, R2, R6
    SUBS $16, R3
    BLT  subsat_halves

    FMOVQ -16(R5), F4             // the last block, loaded before the first store
    FMOVQ -16(R6), F5
    WORD $0x4E252C84             // SQSUB V4.16B, V4.16B, V5.16B
    CBZ  R3, subsat_last

subsat_loop16:
    VLD1.P 16(R1), [V0.B16]
    VLD1.P 16(R2), [V1.B16]
    WORD $0x4E212C02             // SQSUB V2.16B, V0.16B, V1.16B
    VST1.P [V2.B16], 16(R0)
    SUBS $16, R3
    BGT  subsat_loop16

subsat_last:
    FMOVQ F4, -16(R4)
    RET

subsat_halves:
    FMOVD (R1), F0                // 8 to 15 elements: the first 8 and the last 8
    FMOVD (R2), F1
    FMOVD -8(R5), F4
    FMOVD -8(R6), F5
    WORD $0x4E212C02             // SQSUB V2.16B, V0.16B, V1.16B
    WORD $0x4E252C84             // SQSUB V4.16B, V4.16B, V5.16B
    FMOVD F2, (R0)
    FMOVD F4, -8(R4)
    RET

// func toI16NEON(dst []int16, src []int8)
// Sign-extends 16 int8 -> 16 int16 per iteration (SXTL low half, SXTL2 high half).
TEXT ·toI16NEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD src_base+24(FP), R1
    MOVD src_len+32(FP), R3
    ADD  R3<<1, R0, R4            // the ends of the slices
    ADD  R3, R1, R5
    SUBS $16, R3
    BLT  toi16_halves

    FMOVQ -16(R5), F0             // the last block, which may overlap the one in front of it
    WORD $0x0F08A401             // SXTL  V1.8H, V0.8B   (low 8 -> int16)
    WORD $0x4F08A402             // SXTL2 V2.8H, V0.16B  (high 8 -> int16)
    FMOVQ F1, -32(R4)
    FMOVQ F2, -16(R4)
    CBZ  R3, toi16_done

toi16_loop16:
    VLD1.P 16(R1), [V0.B16]
    WORD $0x0F08A401             // SXTL  V1.8H, V0.8B
    WORD $0x4F08A402             // SXTL2 V2.8H, V0.16B
    VST1.P [V1.H8], 16(R0)
    VST1.P [V2.H8], 16(R0)
    SUBS $16, R3
    BGT  toi16_loop16

toi16_done:
    RET

toi16_halves:
    FMOVD (R1), F0                // 8 to 15 elements: the first 8 and the last 8
    FMOVD -8(R5), F3
    WORD $0x0F08A401             // SXTL  V1.8H, V0.8B
    WORD $0x0F08A462             // SXTL  V2.8H, V3.8B
    FMOVQ F1, (R0)
    FMOVQ F2, -16(R4)
    RET

// func toI32NEON(dst []int32, src []int8)
// Sign-extends 8 int8 -> 8 int32 per iteration: SXTL to int16, then SXTL/SXTL2
// to int32 for the low and high halves.
TEXT ·toI32NEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD src_base+24(FP), R1
    MOVD src_len+32(FP), R3

    LSR  $3, R3, R4               // R4 = n / 8
    CBZ  R4, toi32_remainder

toi32_loop8:
    VLD1.P 8(R1), [V0.B8]
    WORD $0x0F08A401             // SXTL  V1.8H, V0.8B   (8 int8 -> 8 int16)
    WORD $0x0F10A422             // SXTL  V2.4S, V1.4H   (low 4 -> int32)
    WORD $0x4F10A423             // SXTL2 V3.4S, V1.8H   (high 4 -> int32)
    VST1.P [V2.S4], 16(R0)
    VST1.P [V3.S4], 16(R0)
    SUB  $1, R4
    CBNZ R4, toi32_loop8

toi32_remainder:
    AND  $7, R3
    CBZ  R3, toi32_done

toi32_scalar:
    MOVB (R1), R5
    MOVW R5, (R0)
    ADD  $1, R1
    ADD  $4, R0
    SUB  $1, R3
    CBNZ R3, toi32_scalar

toi32_done:
    RET

// func sumNEON(a []int8) int32
// Pairwise widen-accumulate with four independent int32 accumulators (V16..V19),
// processing 64 int8 per iteration: SADDLP folds each 16 int8 to 8 int16 into a
// fresh temporary (V4..V7), SADALP accumulates those into one of four parallel
// int32 chains, a 16-wide cleanup loop folds the (n mod 64)/16 residual blocks,
// and ADDV reduces to a scalar. The widening is exact and int32 accumulation wraps and is associative, so the
// four-way split and the reduction order are bit-identical to sumGo. Measured
// roughly -20% at n=1024 and -24% at n=4096 on Cortex-A76 against an
// alignment-matched baseline (#283); the win comes from the 64-wide unroll, so
// below it the 16-wide path dominates and is alignment-sensitive as before,
// leaving small-to-medium n unchanged in character.
TEXT ·sumNEON(SB), NOSPLIT, $0-28
    MOVD a_base+0(FP), R1
    MOVD a_len+8(FP), R3

    VEOR V16.B16, V16.B16, V16.B16   // primary int32 accumulator = 0
    LSR  $6, R3, R4               // R4 = n / 64
    CBZ  R4, sum_cleanup           // no 64-wide block: single-accumulator path only

    VEOR V17.B16, V17.B16, V17.B16   // three more accumulators, zeroed only when the
    VEOR V18.B16, V18.B16, V18.B16   // 64-wide main loop runs, so small n keeps the
    VEOR V19.B16, V19.B16, V19.B16   // single-accumulator cost

sum_loop64:
    VLD1.P 64(R1), [V0.B16, V1.B16, V2.B16, V3.B16]
    WORD $0x4E202804             // SADDLP V4.8H, V0.16B
    WORD $0x4E606890             // SADALP V16.4S, V4.8H
    WORD $0x4E202825             // SADDLP V5.8H, V1.16B
    WORD $0x4E6068B1             // SADALP V17.4S, V5.8H
    WORD $0x4E202846             // SADDLP V6.8H, V2.16B
    WORD $0x4E6068D2             // SADALP V18.4S, V6.8H
    WORD $0x4E202867             // SADDLP V7.8H, V3.16B
    WORD $0x4E6068F3             // SADALP V19.4S, V7.8H
    SUB  $1, R4
    CBNZ R4, sum_loop64

    VADD V17.S4, V16.S4, V16.S4
    VADD V19.S4, V18.S4, V18.S4
    VADD V18.S4, V16.S4, V16.S4   // four chains -> V16

sum_cleanup:
    AND  $63, R3, R2             // R2 = n mod 64
    LSR  $4, R2, R4             // R4 = (n mod 64) / 16, in {0,1,2,3}
    CBZ  R4, sum_block8

sum_loop16:
    VLD1.P 16(R1), [V0.B16]
    WORD $0x4E202801             // SADDLP V1.8H, V0.16B
    WORD $0x4E606830             // SADALP V16.4S, V1.8H
    SUB  $1, R4
    CBNZ R4, sum_loop16

sum_block8:
    TBZ  $3, R3, sum_tail
    FMOVD.P 8(R1), F0             // the upper half is zero
    WORD $0x4E202801             // SADDLP V1.8H, V0.16B
    WORD $0x4E606830             // SADALP V16.4S, V1.8H

sum_tail:
    // The last R4 elements: a block of 8 that ends with them, and zeros for those in front.
    ANDS $7, R3, R4
    BEQ  sum_reduce
    ADD  R4, R1
    MOVD -8(R1), R5
    NEG  R4<<3, R6                // a shift by 64 - 8*R4, modulo 64
    LSR  R6, R5, R5
    FMOVD R5, F0
    WORD $0x4E202801             // SADDLP V1.8H, V0.16B
    WORD $0x4E606830             // SADALP V16.4S, V1.8H

sum_reduce:
    WORD $0x4EB1BA10             // ADDV S16, V16.4S
    FMOVS F16, ret+24(FP)
    RET

// func dotNEON(a, b []int8) int32
// Base-NEON dot product: SMULL/SMULL2 multiply 8-bit lanes into int16 products,
// SADALP pairwise-accumulates them into a 4-lane int32 accumulator; ADDV folds
// the lanes.
TEXT ·dotNEON(SB), NOSPLIT, $0-52
    MOVD a_base+0(FP), R1
    MOVD a_len+8(FP), R3
    MOVD b_base+24(FP), R2

    VEOR V4.B16, V4.B16, V4.B16   // int32 accumulator = 0
    LSR  $4, R3, R4
    CBZ  R4, dotn_block8

dotn_loop16:
    VLD1.P 16(R1), [V0.B16]
    VLD1.P 16(R2), [V1.B16]
    WORD $0x0E21C002             // SMULL  V2.8H, V0.8B,  V1.8B
    WORD $0x4E21C003             // SMULL2 V3.8H, V0.16B, V1.16B
    WORD $0x4E606844             // SADALP V4.4S, V2.8H
    WORD $0x4E606864             // SADALP V4.4S, V3.8H
    SUB  $1, R4
    CBNZ R4, dotn_loop16

dotn_block8:
    TBZ  $3, R3, dotn_tail
    FMOVD.P 8(R1), F0
    FMOVD.P 8(R2), F1
    WORD $0x0E21C002             // SMULL  V2.8H, V0.8B,  V1.8B
    WORD $0x4E606844             // SADALP V4.4S, V2.8H

dotn_tail:
    // The last R4 elements: a block of 8 that ends with them, and zeros for those in front.
    ANDS $7, R3, R4
    BEQ  dotn_reduce
    ADD  R4, R1
    ADD  R4, R2
    MOVD -8(R1), R5
    FMOVD -8(R2), F1
    NEG  R4<<3, R6                // a shift by 64 - 8*R4, modulo 64
    LSR  R6, R5, R5               // clears the bytes in front, whose products are then zero
    LSL  R6, R5, R5
    FMOVD R5, F0
    WORD $0x0E21C002             // SMULL  V2.8H, V0.8B,  V1.8B
    WORD $0x4E606844             // SADALP V4.4S, V2.8H

dotn_reduce:
    WORD $0x4EB1B885             // ADDV S5, V4.4S
    FMOVS F5, ret+48(FP)
    RET

// func dotSDOT(a, b []int8) int32
// FEAT_DotProd fast path: SDOT accumulates 16 int8 multiply-adds into a 4-lane
// int32 accumulator per iteration; ADDV folds the lanes. arm64asm cannot decode
// SDOT, so asmcheck cross-checks it via objdump.
TEXT ·dotSDOT(SB), NOSPLIT, $0-52
    MOVD a_base+0(FP), R1
    MOVD a_len+8(FP), R3
    MOVD b_base+24(FP), R2

    VEOR V2.B16, V2.B16, V2.B16   // int32 accumulator = 0
    LSR  $4, R3, R4
    CBZ  R4, dots_block8

dots_loop16:
    VLD1.P 16(R1), [V0.B16]
    VLD1.P 16(R2), [V1.B16]
    WORD $0x4E819402             // SDOT V2.4S, V0.16B, V1.16B
    SUB  $1, R4
    CBNZ R4, dots_loop16

dots_block8:
    TBZ  $3, R3, dots_tail
    FMOVD.P 8(R1), F0             // the upper halves are zero
    FMOVD.P 8(R2), F1
    WORD $0x4E819402             // SDOT V2.4S, V0.16B, V1.16B

dots_tail:
    // The last R4 elements: a block of 8 that ends with them, and zeros for those in front.
    ANDS $7, R3, R4
    BEQ  dots_reduce
    ADD  R4, R1
    ADD  R4, R2
    MOVD -8(R1), R5
    FMOVD -8(R2), F1
    NEG  R4<<3, R6                // a shift by 64 - 8*R4, modulo 64
    LSR  R6, R5, R5               // clears the bytes in front, whose products are then zero
    LSL  R6, R5, R5
    FMOVD R5, F0
    WORD $0x4E819402             // SDOT V2.4S, V0.16B, V1.16B

dots_reduce:
    WORD $0x4EB1B843             // ADDV S3, V2.4S
    FMOVS F3, ret+48(FP)
    RET

// func minMaxNEON(a []int8) (minVal, maxVal int8)
// Signed byte min and max in one pass. Block 0 seeds two min accumulators (V0,V5)
// and two max accumulators (V1,V6); the 2-block-unrolled main loop keeps two
// independent SMIN and two independent SMAX chains so the compare latency stays
// off the loop-carried critical path (same latency-hiding rewrite as the i16 and
// i32 minMaxNEON, #283). A possible odd trailing block folds into the first pair,
// the two pairs are combined, and when (n mod 16) != 0 the last 16 elements
// a[n-16:n] are folded in as one overlapping .16B block; SMINV/SMAXV then reduce
// each accumulator across its 16 lanes to a byte. 8 to 15 elements fill one block
// with two halves that overlap. Signed min/max is idempotent and has no
// accumulation order, so the result is bit-identical to minMaxGo; seeding both
// accumulator pairs from block 0, and re-counting the overlap of already-processed
// elements, both double-count harmlessly.
TEXT ·minMaxNEON(SB), NOSPLIT, $0-26
    MOVD a_base+0(FP), R2
    MOVD a_len+8(FP), R3

    LSR  $4, R3, R4               // R4 = full 16-byte blocks
    CBZ  R4, mm_i8_halves
    VLD1 (R2), [V0.B16]           // min1 = block 0
    VLD1 (R2), [V1.B16]           // max1 = block 0
    VLD1 (R2), [V5.B16]           // min2 = block 0 (idempotent seed)
    VLD1.P 16(R2), [V6.B16]       // max2 = block 0 (advance past block 0)
    SUB  $1, R4                   // blocks after block 0
    // Single block: V0/V1 already hold block 0, so foldpairs would be a no-op
    // self-fold. Skip it and go straight to the overlap check (which must still
    // run so the tail is not dropped, the #285 hazard), rather than jumping past
    // both straight to the reduce.
    CBZ  R4, mm_i8_overlap

    LSR  $1, R4, R7             // R7 = pairs = (blocks after 0) / 2
    CBZ  R7, mm_i8_odd

mm_i8_loop:
    VLD1.P 32(R2), [V2.B16, V3.B16]
    WORD $0x4E226C00             // SMIN V0.16B, V0.16B, V2.16B
    WORD $0x4E226421             // SMAX V1.16B, V1.16B, V2.16B
    WORD $0x4E236CA5             // SMIN V5.16B, V5.16B, V3.16B
    WORD $0x4E2364C6             // SMAX V6.16B, V6.16B, V3.16B
    SUB  $1, R7
    CBNZ R7, mm_i8_loop

mm_i8_odd:
    TBZ  $0, R4, mm_i8_foldpairs   // R4 (blocks after block 0) even => no leftover block
    VLD1.P 16(R2), [V2.B16]
    WORD $0x4E226C00             // SMIN V0.16B, V0.16B, V2.16B
    WORD $0x4E226421             // SMAX V1.16B, V1.16B, V2.16B

mm_i8_foldpairs:
    WORD $0x4E256C00             // SMIN V0.16B, V0.16B, V5.16B
    WORD $0x4E266421             // SMAX V1.16B, V1.16B, V6.16B

mm_i8_overlap:
    // The last 16 elements a[n-16:n], when n is not a multiple of 16.
    AND  $15, R3, R4
    CBZ  R4, mm_i8_reduce
    SUB  $16, R3, R7            // R7 = n - 16 (element index of the overlap block)
    MOVD a_base+0(FP), R2       // reload base (R2 was advanced past the full blocks)
    ADD  R7, R2, R2            // R2 = &a[n-16] (int8 => 1 byte per element)
    VLD1 (R2), [V2.B16]
    WORD $0x4E226C00             // SMIN V0.16B, V0.16B, V2.16B
    WORD $0x4E226421             // SMAX V1.16B, V1.16B, V2.16B

mm_i8_reduce:
    WORD $0x4E31A803             // SMINV B3, V0.16B
    WORD $0x4E30A824             // SMAXV B4, V1.16B
    FMOVS F3, R5                  // min byte in the low 8 bits
    FMOVS F4, R6                  // max byte in the low 8 bits

mm_i8_done:
    // MOVB stores only the low byte, so the reduced result needs no sign-extension.
    MOVB R5, minVal+24(FP)
    MOVB R6, maxVal+25(FP)
    RET

mm_i8_halves:
    ADD  R3, R2, R4             // 8 to 15 elements: the first 8 and the last 8 fill one block
    SUB  $8, R4
    FMOVD (R2), F0
    VLD1 (R4), V0.D[1]
    VMOV V0.B16, V1.B16
    B    mm_i8_reduce

// func minNEON(dst, a, b []int8)
// Element-wise signed min: SMIN.
TEXT ·minNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVD b_base+48(FP), R2
    ADD  R3, R0, R4               // the ends of the slices
    ADD  R3, R1, R5
    ADD  R3, R2, R6
    SUBS $16, R3
    BLT  min_halves

    FMOVQ -16(R5), F4             // the last block, loaded before the first store
    FMOVQ -16(R6), F5
    WORD $0x4E256C84             // SMIN V4.16B, V4.16B, V5.16B
    CBZ  R3, min_last

min_loop16:
    VLD1.P 16(R1), [V0.B16]
    VLD1.P 16(R2), [V1.B16]
    WORD $0x4E216C02             // SMIN V2.16B, V0.16B, V1.16B
    VST1.P [V2.B16], 16(R0)
    SUBS $16, R3
    BGT  min_loop16

min_last:
    FMOVQ F4, -16(R4)
    RET

min_halves:
    FMOVD (R1), F0                // 8 to 15 elements: the first 8 and the last 8
    FMOVD (R2), F1
    FMOVD -8(R5), F4
    FMOVD -8(R6), F5
    WORD $0x4E216C02             // SMIN V2.16B, V0.16B, V1.16B
    WORD $0x4E256C84             // SMIN V4.16B, V4.16B, V5.16B
    FMOVD F2, (R0)
    FMOVD F4, -8(R4)
    RET

// func maxNEON(dst, a, b []int8)
// Element-wise signed max: SMAX.
TEXT ·maxNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVD b_base+48(FP), R2
    ADD  R3, R0, R4               // the ends of the slices
    ADD  R3, R1, R5
    ADD  R3, R2, R6
    SUBS $16, R3
    BLT  max_halves

    FMOVQ -16(R5), F4             // the last block, loaded before the first store
    FMOVQ -16(R6), F5
    WORD $0x4E256484             // SMAX V4.16B, V4.16B, V5.16B
    CBZ  R3, max_last

max_loop16:
    VLD1.P 16(R1), [V0.B16]
    VLD1.P 16(R2), [V1.B16]
    WORD $0x4E216402             // SMAX V2.16B, V0.16B, V1.16B
    VST1.P [V2.B16], 16(R0)
    SUBS $16, R3
    BGT  max_loop16

max_last:
    FMOVQ F4, -16(R4)
    RET

max_halves:
    FMOVD (R1), F0                // 8 to 15 elements: the first 8 and the last 8
    FMOVD (R2), F1
    FMOVD -8(R5), F4
    FMOVD -8(R6), F5
    WORD $0x4E216402             // SMAX V2.16B, V0.16B, V1.16B
    WORD $0x4E256484             // SMAX V4.16B, V4.16B, V5.16B
    FMOVD F2, (R0)
    FMOVD F4, -8(R4)
    RET

// func clampNEON(dst, src []int8, lo, hi int8)
// Activation clip: DUP lo/hi into all 16 lanes, then SMAX(src, lo) and
// SMIN(., hi) per block. With lo > hi every element maps to hi.
TEXT ·clampNEON(SB), NOSPLIT, $0-50
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD src_base+24(FP), R1
    MOVB lo+48(FP), R6
    MOVB hi+49(FP), R7
    WORD $0x4E010CC3             // DUP V3.16B, W6   (lo in all 16 lanes)
    WORD $0x4E010CE6             // DUP V6.16B, W7   (hi in all 16 lanes)
    ADD  R3, R0, R4               // the ends of the slices
    ADD  R3, R1, R5
    SUBS $16, R3
    BLT  clamp_halves

    FMOVQ -16(R5), F4             // the last block, loaded before the first store
    WORD $0x4E236484             // SMAX V4.16B, V4.16B, V3.16B
    WORD $0x4E266C84             // SMIN V4.16B, V4.16B, V6.16B
    CBZ  R3, clamp_last

clamp_loop16:
    VLD1.P 16(R1), [V0.B16]
    WORD $0x4E236402             // SMAX V2.16B, V0.16B, V3.16B
    WORD $0x4E266C42             // SMIN V2.16B, V2.16B, V6.16B
    VST1.P [V2.B16], 16(R0)
    SUBS $16, R3
    BGT  clamp_loop16

clamp_last:
    FMOVQ F4, -16(R4)
    RET

clamp_halves:
    FMOVD (R1), F0                // 8 to 15 elements: the first 8 and the last 8
    FMOVD -8(R5), F4
    WORD $0x4E236402             // SMAX V2.16B, V0.16B, V3.16B
    WORD $0x4E266C42             // SMIN V2.16B, V2.16B, V6.16B
    WORD $0x4E236484             // SMAX V4.16B, V4.16B, V3.16B
    WORD $0x4E266C84             // SMIN V4.16B, V4.16B, V6.16B
    FMOVD F2, (R0)
    FMOVD F4, -8(R4)
    RET

// func absNEON(dst, a []int8)
// Saturating absolute value: SQABS clamps abs(-128) to 127.
TEXT ·absNEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    ADD  R3, R0, R4               // the ends of the slices
    ADD  R3, R1, R5
    SUBS $16, R3
    BLT  abs_halves

    FMOVQ -16(R5), F4             // the last block, loaded before the first store
    WORD $0x4E207884             // SQABS V4.16B, V4.16B
    CBZ  R3, abs_last

abs_loop16:
    VLD1.P 16(R1), [V0.B16]
    WORD $0x4E207802             // SQABS V2.16B, V0.16B
    VST1.P [V2.B16], 16(R0)
    SUBS $16, R3
    BGT  abs_loop16

abs_last:
    FMOVQ F4, -16(R4)
    RET

abs_halves:
    FMOVD (R1), F0                // 8 to 15 elements: the first 8 and the last 8
    FMOVD -8(R5), F4
    WORD $0x4E207802             // SQABS V2.16B, V0.16B
    WORD $0x4E207884             // SQABS V4.16B, V4.16B
    FMOVD F2, (R0)
    FMOVD F4, -8(R4)
    RET

// func negNEON(dst, a []int8)
// Saturating negation: SQNEG clamps neg(-128) to 127.
TEXT ·negNEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    ADD  R3, R0, R4               // the ends of the slices
    ADD  R3, R1, R5
    SUBS $16, R3
    BLT  neg_halves

    FMOVQ -16(R5), F4             // the last block, loaded before the first store
    WORD $0x6E207884             // SQNEG V4.16B, V4.16B
    CBZ  R3, neg_last

neg_loop16:
    VLD1.P 16(R1), [V0.B16]
    WORD $0x6E207802             // SQNEG V2.16B, V0.16B
    VST1.P [V2.B16], 16(R0)
    SUBS $16, R3
    BGT  neg_loop16

neg_last:
    FMOVQ F4, -16(R4)
    RET

neg_halves:
    FMOVD (R1), F0                // 8 to 15 elements: the first 8 and the last 8
    FMOVD -8(R5), F4
    WORD $0x6E207802             // SQNEG V2.16B, V0.16B
    WORD $0x6E207884             // SQNEG V4.16B, V4.16B
    FMOVD F2, (R0)
    FMOVD F4, -8(R4)
    RET

// func maxAbsNEON(a []int8) int
// Per-tensor abs-max for dynamic quantization: ABS maps each byte to its
// magnitude (abs(-128) -> 0x80, i.e. 128 read unsigned) and UMAX folds 16-byte
// blocks into an unsigned-max accumulator. A 2-block unroll keeps two independent
// UMAX chains (V2, V4) so the compare latency stays off the loop-carried critical
// path (same latency-hiding rewrite as minMaxNEON, #283); a possible odd trailing
// block folds into the first chain, the two chains are combined, and when
// (n mod 16) != 0 the last 16 elements a[n-16:n] are folded in as one overlapping
// .16B block. UMAXV then reduces the accumulator to a byte. 8 to 15 elements fill
// one block with two halves that overlap. UMAX-of-ABS is idempotent and
// has no accumulation order, so re-counting the overlap of already-processed
// elements double-counts harmlessly and the result is bit-identical to maxAbsGo.
// The byte is read zero-extended, so the result lands in [0, 128].
TEXT ·maxAbsNEON(SB), NOSPLIT, $0-32
    MOVD a_base+0(FP), R1
    MOVD a_len+8(FP), R3

    LSR  $4, R3, R4               // R4 = full 16-byte blocks
    CBZ  R4, maxabs_halves
    VEOR V2.B16, V2.B16, V2.B16   // unsigned-max accumulator 1 = 0
    VEOR V4.B16, V4.B16, V4.B16   // unsigned-max accumulator 2 = 0
    LSR  $1, R4, R7             // R7 = pairs = blocks / 2
    CBZ  R7, maxabs_odd

maxabs_loop32:
    VLD1.P 32(R1), [V0.B16, V1.B16]
    WORD $0x4E20B800             // ABS  V0.16B, V0.16B   (|a|; abs(-128)=0x80)
    WORD $0x4E20B821             // ABS  V1.16B, V1.16B
    WORD $0x6E206442             // UMAX V2.16B, V2.16B, V0.16B
    WORD $0x6E216484             // UMAX V4.16B, V4.16B, V1.16B
    SUB  $1, R7
    CBNZ R7, maxabs_loop32

maxabs_odd:
    TBZ  $0, R4, maxabs_foldpairs   // R4 (full blocks) even => no leftover block
    VLD1.P 16(R1), [V0.B16]
    WORD $0x4E20B800             // ABS  V0.16B, V0.16B
    WORD $0x6E206442             // UMAX V2.16B, V2.16B, V0.16B

maxabs_foldpairs:
    WORD $0x6E246442             // UMAX V2.16B, V2.16B, V4.16B   (combine the two chains)

maxabs_overlap:
    // The last 16 elements a[n-16:n], when n is not a multiple of 16.
    AND  $15, R3, R4
    CBZ  R4, maxabs_reduce
    SUB  $16, R3, R7            // R7 = n - 16 (element index of the overlap block)
    MOVD a_base+0(FP), R1       // reload base (R1 was advanced past the full blocks)
    ADD  R7, R1, R1            // R1 = &a[n-16] (int8 => 1 byte per element)
    VLD1 (R1), [V0.B16]
    WORD $0x4E20B800             // ABS  V0.16B, V0.16B
    WORD $0x6E206442             // UMAX V2.16B, V2.16B, V0.16B

maxabs_reduce:
    WORD $0x6E30A843             // UMAXV B3, V2.16B
    FMOVS F3, R5                  // R5 = abs-max byte (zero-extended)
    AND  $0xFF, R5, R5            // defensively keep only the byte, [0, 128]
    MOVD R5, ret+24(FP)
    RET

maxabs_halves:
    ADD  R3, R1, R4             // 8 to 15 elements: the first 8 and the last 8 fill one block
    SUB  $8, R4
    FMOVD (R1), F0
    VLD1 (R4), V0.D[1]
    WORD $0x4E20B802             // ABS  V2.16B, V0.16B
    B    maxabs_reduce

// func absDiffNEON(dst, a, b []int8)
// Saturating absolute difference clamped to [0, 127]: SABD computes |a-b| as an
// unsigned byte in [0, 255], and an unsigned min with a broadcast 127 saturates
// it, so |127 - (-128)| = 255 maps to 127.
TEXT ·absDiffNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVD b_base+48(FP), R2
    MOVD $127, R7
    WORD $0x4E010CE3             // DUP V3.16B, W7   (127 in all 16 lanes)
    ADD  R3, R0, R4               // the ends of the slices
    ADD  R3, R1, R5
    ADD  R3, R2, R6
    SUBS $16, R3
    BLT  absdiff_halves

    FMOVQ -16(R5), F4             // the last block, loaded before the first store
    FMOVQ -16(R6), F5
    WORD $0x4E257484             // SABD V4.16B, V4.16B, V5.16B
    WORD $0x6E236C84             // UMIN V4.16B, V4.16B, V3.16B
    CBZ  R3, absdiff_last

absdiff_loop16:
    VLD1.P 16(R1), [V0.B16]
    VLD1.P 16(R2), [V1.B16]
    WORD $0x4E217402             // SABD V2.16B, V0.16B, V1.16B
    WORD $0x6E236C42             // UMIN V2.16B, V2.16B, V3.16B
    VST1.P [V2.B16], 16(R0)
    SUBS $16, R3
    BGT  absdiff_loop16

absdiff_last:
    FMOVQ F4, -16(R4)
    RET

absdiff_halves:
    FMOVD (R1), F0                // 8 to 15 elements: the first 8 and the last 8
    FMOVD (R2), F1
    FMOVD -8(R5), F4
    FMOVD -8(R6), F5
    WORD $0x4E217402             // SABD V2.16B, V0.16B, V1.16B
    WORD $0x6E236C42             // UMIN V2.16B, V2.16B, V3.16B
    WORD $0x4E257484             // SABD V4.16B, V4.16B, V5.16B
    WORD $0x6E236C84             // UMIN V4.16B, V4.16B, V3.16B
    FMOVD F2, (R0)
    FMOVD F4, -8(R4)
    RET

// func addScalarSatNEON(dst, a []int8, s int8)
// Broadcast s into all 16 lanes (DUP) and add with signed saturation (SQADD).
TEXT ·addScalarSatNEON(SB), NOSPLIT, $0-49
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVB s+48(FP), R6             // s (sign-extended)
    WORD $0x4E010CC3             // DUP V3.16B, W6   (s in all 16 lanes)
    ADD  R3, R0, R4               // the ends of the slices
    ADD  R3, R1, R5
    SUBS $16, R3
    BLT  addscalar_halves

    FMOVQ -16(R5), F4             // the last block, loaded before the first store
    WORD $0x4E230C84             // SQADD V4.16B, V4.16B, V3.16B
    CBZ  R3, addscalar_last

addscalar_loop16:
    VLD1.P 16(R1), [V0.B16]
    WORD $0x4E230C02             // SQADD V2.16B, V0.16B, V3.16B
    VST1.P [V2.B16], 16(R0)
    SUBS $16, R3
    BGT  addscalar_loop16

addscalar_last:
    FMOVQ F4, -16(R4)
    RET

addscalar_halves:
    FMOVD (R1), F0                // 8 to 15 elements: the first 8 and the last 8
    FMOVD -8(R5), F4
    WORD $0x4E230C02             // SQADD V2.16B, V0.16B, V3.16B
    WORD $0x4E230C84             // SQADD V4.16B, V4.16B, V3.16B
    FMOVD F2, (R0)
    FMOVD F4, -8(R4)
    RET

// func subScalarSatNEON(dst, a []int8, s int8)
// Broadcast s into all 16 lanes (DUP) and subtract with signed saturation
// (SQSUB).
TEXT ·subScalarSatNEON(SB), NOSPLIT, $0-49
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVB s+48(FP), R6             // s (sign-extended)
    WORD $0x4E010CC3             // DUP V3.16B, W6   (s in all 16 lanes)
    ADD  R3, R0, R4               // the ends of the slices
    ADD  R3, R1, R5
    SUBS $16, R3
    BLT  subscalar_halves

    FMOVQ -16(R5), F4             // the last block, loaded before the first store
    WORD $0x4E232C84             // SQSUB V4.16B, V4.16B, V3.16B
    CBZ  R3, subscalar_last

subscalar_loop16:
    VLD1.P 16(R1), [V0.B16]
    WORD $0x4E232C02             // SQSUB V2.16B, V0.16B, V3.16B
    VST1.P [V2.B16], 16(R0)
    SUBS $16, R3
    BGT  subscalar_loop16

subscalar_last:
    FMOVQ F4, -16(R4)
    RET

subscalar_halves:
    FMOVD (R1), F0                // 8 to 15 elements: the first 8 and the last 8
    FMOVD -8(R5), F4
    WORD $0x4E232C02             // SQSUB V2.16B, V0.16B, V3.16B
    WORD $0x4E232C84             // SQSUB V4.16B, V4.16B, V3.16B
    FMOVD F2, (R0)
    FMOVD F4, -8(R4)
    RET

// func sumAbsNEON(a []int8) int32
// L1 norm: ABS maps each byte to its magnitude, UADDLP folds 16 bytes to 8
// halfwords, UADALP accumulates those into a 4-lane int32 accumulator; ADDV
// folds the lanes. int32 wrapping addition is associative, so the lane-parallel total matches the reference.
TEXT ·sumAbsNEON(SB), NOSPLIT, $0-28
    MOVD a_base+0(FP), R1
    MOVD a_len+8(FP), R3

    VEOR V2.B16, V2.B16, V2.B16   // int32 accumulator = 0
    LSR  $4, R3, R4               // R4 = n / 16
    CBZ  R4, sumabs_block8

sumabs_loop16:
    VLD1.P 16(R1), [V0.B16]
    WORD $0x4E20B800             // ABS    V0.16B, V0.16B
    WORD $0x6E202801            // UADDLP V1.8H, V0.16B
    WORD $0x6E606822            // UADALP V2.4S, V1.8H
    SUB  $1, R4
    CBNZ R4, sumabs_loop16

sumabs_block8:
    TBZ  $3, R3, sumabs_tail
    FMOVD.P 8(R1), F0             // the upper half is zero
    WORD $0x4E20B800             // ABS    V0.16B, V0.16B
    WORD $0x6E202801             // UADDLP V1.8H, V0.16B
    WORD $0x6E606822             // UADALP V2.4S, V1.8H

sumabs_tail:
    // The last R4 elements: a block of 8 that ends with them, and zeros for those in front.
    ANDS $7, R3, R4
    BEQ  sumabs_reduce
    ADD  R4, R1
    MOVD -8(R1), R5
    NEG  R4<<3, R6                // a shift by 64 - 8*R4, modulo 64
    LSR  R6, R5, R5
    FMOVD R5, F0
    WORD $0x4E20B800             // ABS    V0.16B, V0.16B
    WORD $0x6E202801             // UADDLP V1.8H, V0.16B
    WORD $0x6E606822             // UADALP V2.4S, V1.8H

sumabs_reduce:
    WORD $0x4EB1B843             // ADDV S3, V2.4S
    FMOVS F3, ret+24(FP)
    RET

// func sadNEON(a, b []int8) int32
// Sum of absolute differences: SABD computes the true unsigned |a-b| per byte
// (0..255), UADDLP/UADALP widen-accumulate into a 4-lane int32 accumulator; ADDV
// folds the lanes. No +128 offset is needed (SABD handles the signed inputs directly).
TEXT ·sadNEON(SB), NOSPLIT, $0-52
    MOVD a_base+0(FP), R1
    MOVD a_len+8(FP), R3
    MOVD b_base+24(FP), R2

    VEOR V4.B16, V4.B16, V4.B16   // int32 accumulator = 0
    LSR  $4, R3, R4
    CBZ  R4, sad_block8

sad_loop16:
    VLD1.P 16(R1), [V0.B16]
    VLD1.P 16(R2), [V1.B16]
    WORD $0x4E217402            // SABD   V2.16B, V0.16B, V1.16B
    WORD $0x6E202843            // UADDLP V3.8H, V2.16B
    WORD $0x6E606864            // UADALP V4.4S, V3.8H
    SUB  $1, R4
    CBNZ R4, sad_loop16

sad_block8:
    TBZ  $3, R3, sad_tail
    FMOVD.P 8(R1), F0             // the upper halves are zero
    FMOVD.P 8(R2), F1
    WORD $0x4E217402             // SABD   V2.16B, V0.16B, V1.16B
    WORD $0x6E202843             // UADDLP V3.8H, V2.16B
    WORD $0x6E606864             // UADALP V4.4S, V3.8H

sad_tail:
    // The last R4 elements: a block of 8 that ends with them, and zeros for those in front.
    ANDS $7, R3, R4
    BEQ  sad_reduce
    ADD  R4, R1
    ADD  R4, R2
    MOVD -8(R1), R5
    MOVD -8(R2), R7
    NEG  R4<<3, R6                // a shift by 64 - 8*R4, modulo 64
    LSR  R6, R5, R5
    LSR  R6, R7, R7
    FMOVD R5, F0
    FMOVD R7, F1
    WORD $0x4E217402             // SABD   V2.16B, V0.16B, V1.16B
    WORD $0x6E202843             // UADDLP V3.8H, V2.16B
    WORD $0x6E606864             // UADALP V4.4S, V3.8H

sad_reduce:
    WORD $0x4EB1B885             // ADDV S5, V4.4S
    FMOVS F5, ret+48(FP)
    RET

// -----------------------------------------------------------------------------
// Quantization kernels (Part of #132). All three are baseline NEON (ASIMD) and
// gate on hasNEON. The elements behind the last full block are taken by a block
// that ends with the slice, and a shorter call, where the dispatch lets one in, by
// smaller blocks that overlap the same way (dst and src have distinct element types
// and cannot alias, so the re-store of identical values is safe). Every new vector op is hand-encoded as
// WORD with its decoded GNU mnemonic; TestArm64WordEncodings cross-checks each.
// -----------------------------------------------------------------------------

// func quantizeNEON(dst []int8, src []float32, scale float32, zeroPoint int8)
// dst[i] = clamp(rne(src[i]/scale) + zeroPoint, -128, 127), 16 lanes/iteration.
// The clamp bounds lo=-128-zp and hi=127-zp are built as int32 then converted to
// float32 (SCVTF, exact); FMAX/FMIN propagate NaN so FCVTNS(NaN)=0 lands on
// zeroPoint, and they map +Inf to hi (=127 after +zp) and -Inf to lo (=-128).
// FCVTNS rounds to nearest even. The int32 lanes are narrowed to int8 with
// SQXTN/SQXTN2 (saturation is a no-op since they are already in range).
TEXT ·quantizeNEON(SB), NOSPLIT, $0-53
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD src_base+24(FP), R1

    MOVWU scale+48(FP), R5
    WORD $0x4E040CA4              // DUP V4.4S, W5    (scale x4)
    MOVB zeroPoint+52(FP), R6
    WORD $0x4E040CC7              // DUP V7.4S, W6    (zeroPoint int32 x4)
    MOVD $-128, R7
    SUB  R6, R7, R7              // R7 = -128 - zp
    WORD $0x4E040CE5              // DUP V5.4S, W7    (lo int32 x4)
    WORD $0x4E21D8A5              // SCVTF V5.4S, V5.4S  (lo -> float32)
    MOVD $127, R8
    SUB  R6, R8, R8             // R8 = 127 - zp
    WORD $0x4E040D06             // DUP V6.4S, W8    (hi int32 x4)
    WORD $0x4E21D8C6             // SCVTF V6.4S, V6.4S  (hi -> float32)

    SUBS $16, R3, R4
    BLT  quant_short
    LSR  $4, R3, R4             // R4 = n / 16

quant_loop16:
    VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]  // 16 float32
    WORD $0x6E24FC00             // FDIV V0.4S, V0.4S, V4.4S
    WORD $0x6E24FC21             // FDIV V1.4S, V1.4S, V4.4S
    WORD $0x6E24FC42             // FDIV V2.4S, V2.4S, V4.4S
    WORD $0x6E24FC63             // FDIV V3.4S, V3.4S, V4.4S
    WORD $0x4E25F400             // FMAX V0.4S, V0.4S, V5.4S
    WORD $0x4E25F421             // FMAX V1.4S, V1.4S, V5.4S
    WORD $0x4E25F442             // FMAX V2.4S, V2.4S, V5.4S
    WORD $0x4E25F463             // FMAX V3.4S, V3.4S, V5.4S
    WORD $0x4EA6F400             // FMIN V0.4S, V0.4S, V6.4S
    WORD $0x4EA6F421             // FMIN V1.4S, V1.4S, V6.4S
    WORD $0x4EA6F442             // FMIN V2.4S, V2.4S, V6.4S
    WORD $0x4EA6F463             // FMIN V3.4S, V3.4S, V6.4S
    WORD $0x4E21A800             // FCVTNS V0.4S, V0.4S
    WORD $0x4E21A821             // FCVTNS V1.4S, V1.4S
    WORD $0x4E21A842             // FCVTNS V2.4S, V2.4S
    WORD $0x4E21A863             // FCVTNS V3.4S, V3.4S
    WORD $0x4EA78400             // ADD V0.4S, V0.4S, V7.4S
    WORD $0x4EA78421             // ADD V1.4S, V1.4S, V7.4S
    WORD $0x4EA78442             // ADD V2.4S, V2.4S, V7.4S
    WORD $0x4EA78463             // ADD V3.4S, V3.4S, V7.4S
    WORD $0x0E614800             // SQXTN V0.4H, V0.4S
    WORD $0x4E614820             // SQXTN2 V0.8H, V1.4S
    WORD $0x0E614841             // SQXTN V1.4H, V2.4S
    WORD $0x4E614861             // SQXTN2 V1.8H, V3.4S
    WORD $0x0E214800             // SQXTN V0.8B, V0.8H
    WORD $0x4E214820             // SQXTN2 V0.16B, V1.8H
    VST1.P [V0.B16], 16(R0)     // 16 int8
    SUB  $1, R4
    CBNZ R4, quant_loop16

quant_tail:
    AND  $15, R3, R5           // n % 16
    CBZ  R5, quant_done
    SUB  $16, R3, R6           // n - 16
    LSL  $2, R6, R7            // (n-16) * 4 src bytes
    MOVD src_base+24(FP), R1
    ADD  R7, R1, R1           // &src[n-16]
    MOVD dst_base+0(FP), R0
    ADD  R6, R0, R0           // &dst[n-16]
    VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
    WORD $0x6E24FC00             // FDIV V0.4S, V0.4S, V4.4S
    WORD $0x6E24FC21             // FDIV V1.4S, V1.4S, V4.4S
    WORD $0x6E24FC42             // FDIV V2.4S, V2.4S, V4.4S
    WORD $0x6E24FC63             // FDIV V3.4S, V3.4S, V4.4S
    WORD $0x4E25F400             // FMAX V0.4S, V0.4S, V5.4S
    WORD $0x4E25F421             // FMAX V1.4S, V1.4S, V5.4S
    WORD $0x4E25F442             // FMAX V2.4S, V2.4S, V5.4S
    WORD $0x4E25F463             // FMAX V3.4S, V3.4S, V5.4S
    WORD $0x4EA6F400             // FMIN V0.4S, V0.4S, V6.4S
    WORD $0x4EA6F421             // FMIN V1.4S, V1.4S, V6.4S
    WORD $0x4EA6F442             // FMIN V2.4S, V2.4S, V6.4S
    WORD $0x4EA6F463             // FMIN V3.4S, V3.4S, V6.4S
    WORD $0x4E21A800             // FCVTNS V0.4S, V0.4S
    WORD $0x4E21A821             // FCVTNS V1.4S, V1.4S
    WORD $0x4E21A842             // FCVTNS V2.4S, V2.4S
    WORD $0x4E21A863             // FCVTNS V3.4S, V3.4S
    WORD $0x4EA78400             // ADD V0.4S, V0.4S, V7.4S
    WORD $0x4EA78421             // ADD V1.4S, V1.4S, V7.4S
    WORD $0x4EA78442             // ADD V2.4S, V2.4S, V7.4S
    WORD $0x4EA78463             // ADD V3.4S, V3.4S, V7.4S
    WORD $0x0E614800             // SQXTN V0.4H, V0.4S
    WORD $0x4E614820             // SQXTN2 V0.8H, V1.4S
    WORD $0x0E614841             // SQXTN V1.4H, V2.4S
    WORD $0x4E614861             // SQXTN2 V1.8H, V3.4S
    WORD $0x0E214800             // SQXTN V0.8B, V0.8H
    WORD $0x4E214820             // SQXTN2 V0.16B, V1.8H
    VST1 [V0.B16], (R0)

quant_done:
    RET

quant_short:
    // 4 to 15 elements: 4 at a time. The last step ends with the slice and may overlap the one before
    // it. A Cortex-A72 spends most of the time in FDIV, so this divides no more than it has to.
    ADD  $12, R4                // n - 4
quant_loop4:
    FMOVQ.P 16(R1), F0
    WORD $0x6E24FC00             // FDIV V0.4S, V0.4S, V4.4S
    WORD $0x4E25F400             // FMAX V0.4S, V0.4S, V5.4S
    WORD $0x4EA6F400             // FMIN V0.4S, V0.4S, V6.4S
    WORD $0x4E21A800             // FCVTNS V0.4S, V0.4S
    WORD $0x4EA78400             // ADD V0.4S, V0.4S, V7.4S
    WORD $0x0E614800             // SQXTN V0.4H, V0.4S
    WORD $0x0E214800             // SQXTN V0.8B, V0.8H
    FMOVS.P F0, 4(R0)
    SUBS $4, R4
    BGE  quant_loop4
    CMN  $4, R4                 // R4 + 4 elements are left
    BEQ  quant_done
    ADD  R4<<2, R1, R1          // R4 is negative: step back to the last 4
    ADD  R4, R0, R0
    MOVD ZR, R4
    B    quant_loop4

// func dequantizeNEON(dst []float32, src []int8, scale float32, zeroPoint int8)
// dst[i] = float32(int32(src[i]) - zeroPoint) * scale, 8 lanes/iteration. SXTL
// widens int8 -> int16 -> int32; the subtract is exact and SCVTF is exact
// (|x-zp| <= 255), so the single FMUL is the only rounding.
TEXT ·dequantizeNEON(SB), NOSPLIT, $0-53
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3    // n (== len(src); the two kernels agree with quantize/requantize)
    MOVD src_base+24(FP), R1

    MOVWU scale+48(FP), R5
    WORD $0x4E040CA4              // DUP V4.4S, W5    (scale x4)
    MOVB zeroPoint+52(FP), R6
    WORD $0x4E040CC5              // DUP V5.4S, W6    (zeroPoint int32 x4)

    LSR  $3, R3, R4             // R4 = n / 8
    CBZ  R4, dequant_tail

dequant_loop8:
    VLD1.P 8(R1), [V0.B8]       // 8 int8
    WORD $0x0F08A400             // SXTL V0.8H, V0.8B   (8 int8 -> 8 int16)
    WORD $0x0F10A401             // SXTL V1.4S, V0.4H   (low 4 -> int32)
    WORD $0x4F10A402             // SXTL2 V2.4S, V0.8H  (high 4 -> int32)
    WORD $0x6EA58421             // SUB V1.4S, V1.4S, V5.4S   (- zeroPoint)
    WORD $0x6EA58442             // SUB V2.4S, V2.4S, V5.4S
    WORD $0x4E21D821             // SCVTF V1.4S, V1.4S  (-> float32)
    WORD $0x4E21D842             // SCVTF V2.4S, V2.4S
    WORD $0x6E24DC21             // FMUL V1.4S, V1.4S, V4.4S  (* scale)
    WORD $0x6E24DC42             // FMUL V2.4S, V2.4S, V4.4S
    VST1.P [V1.S4, V2.S4], 32(R0)  // 8 float32
    SUB  $1, R4
    CBNZ R4, dequant_loop8

dequant_tail:
    AND  $7, R3, R5            // n % 8
    CBZ  R5, dequant_done
    SUB  $8, R3, R6           // n - 8
    MOVD src_base+24(FP), R1
    ADD  R6, R1, R1          // &src[n-8]
    LSL  $2, R6, R7          // (n-8) * 4 dst bytes
    MOVD dst_base+0(FP), R0
    ADD  R7, R0, R0         // &dst[n-8]
    VLD1 (R1), [V0.B8]
    WORD $0x0F08A400             // SXTL V0.8H, V0.8B
    WORD $0x0F10A401             // SXTL V1.4S, V0.4H
    WORD $0x4F10A402             // SXTL2 V2.4S, V0.8H
    WORD $0x6EA58421             // SUB V1.4S, V1.4S, V5.4S
    WORD $0x6EA58442             // SUB V2.4S, V2.4S, V5.4S
    WORD $0x4E21D821             // SCVTF V1.4S, V1.4S
    WORD $0x4E21D842             // SCVTF V2.4S, V2.4S
    WORD $0x6E24DC21             // FMUL V1.4S, V1.4S, V4.4S
    WORD $0x6E24DC42             // FMUL V2.4S, V2.4S, V4.4S
    VST1 [V1.S4, V2.S4], (R0)

dequant_done:
    RET

// func requantizeNEON(dst []int8, acc []int32, multiplier int32, shift int, zeroPoint int8)
// The gemmlowp double-rounding epilogue, 8 lanes/iteration. left = max(shift,0)
// feeds SSHL; -right = min(shift,0) feeds SRSHL. SQRDMULH is exactly SRDHM
// (including the saturation guard). RoundingDivideByPOT is the gemmlowp NEON
// trick: fixup = (y & shiftVec) >> 31 (SSHR), which is -1 for negative y only
// when right > 0 (shiftVec = -right is 0 at right==0, so the AND zeroes the
// fixup and the divide is an exact identity, per caution A); then SQADD the
// fixup and SRSHL by -right. The zeroPoint SQADD plus the SQXTN/SQXTN2
// narrow-saturate is the clamp to int8.
TEXT ·requantizeNEON(SB), NOSPLIT, $0-65
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD acc_base+24(FP), R1

    MOVW multiplier+48(FP), R5
    WORD $0x4E040CA4              // DUP V4.4S, W5    (multiplier x4)
    MOVD shift+56(FP), R6
    MOVD $0, R7
    CMP  $0, R6
    CSEL GT, R6, R7, R8          // R8 = max(shift, 0) = left
    CSEL LT, R6, R7, R11         // R11 = min(shift, 0) = -right
    MOVB zeroPoint+64(FP), R12
    WORD $0x4E040D05             // DUP V5.4S, W8    (left x4)
    WORD $0x4E040D66             // DUP V6.4S, W11   (-right x4)
    WORD $0x4E040D87             // DUP V7.4S, W12   (zeroPoint int32 x4)

    LSR  $3, R3, R4             // R4 = n / 8
    CBZ  R4, requant_halves

requant_loop8:
    VLD1.P 32(R1), [V0.S4, V1.S4]  // 8 int32
    WORD $0x4EA54400             // SSHL V0.4S, V0.4S, V5.4S    (x = acc << left)
    WORD $0x4EA54421             // SSHL V1.4S, V1.4S, V5.4S
    WORD $0x6EA4B400             // SQRDMULH V0.4S, V0.4S, V4.4S  (y = SRDHM)
    WORD $0x6EA4B421             // SQRDMULH V1.4S, V1.4S, V4.4S
    WORD $0x4E261C10             // AND V16.16B, V0.16B, V6.16B   (y & shiftVec)
    WORD $0x4E261C31             // AND V17.16B, V1.16B, V6.16B
    WORD $0x4F210610             // SSHR V16.4S, V16.4S, #31      (fixup)
    WORD $0x4F210631             // SSHR V17.4S, V17.4S, #31
    WORD $0x4EB00C00             // SQADD V0.4S, V0.4S, V16.4S    (y + fixup)
    WORD $0x4EB10C21             // SQADD V1.4S, V1.4S, V17.4S
    WORD $0x4EA65400             // SRSHL V0.4S, V0.4S, V6.4S     (rounding >> right)
    WORD $0x4EA65421             // SRSHL V1.4S, V1.4S, V6.4S
    WORD $0x4EA70C00             // SQADD V0.4S, V0.4S, V7.4S     (+ zeroPoint)
    WORD $0x4EA70C21             // SQADD V1.4S, V1.4S, V7.4S
    WORD $0x0E614800             // SQXTN V0.4H, V0.4S            (narrow-saturate)
    WORD $0x4E614820             // SQXTN2 V0.8H, V1.4S
    WORD $0x0E214800             // SQXTN V0.8B, V0.8H
    VST1.P [V0.B8], 8(R0)       // 8 int8
    SUB  $1, R4
    CBNZ R4, requant_loop8

requant_tail:
    AND  $7, R3, R5            // n % 8
    CBZ  R5, requant_done
    SUB  $8, R3, R6           // n - 8
    LSL  $2, R6, R7           // (n-8) * 4 acc bytes
    MOVD acc_base+24(FP), R1
    ADD  R7, R1, R1          // &acc[n-8]
    MOVD dst_base+0(FP), R0
    ADD  R6, R0, R0         // &dst[n-8]
    VLD1 (R1), [V0.S4, V1.S4]
    WORD $0x4EA54400             // SSHL V0.4S, V0.4S, V5.4S
    WORD $0x4EA54421             // SSHL V1.4S, V1.4S, V5.4S
    WORD $0x6EA4B400             // SQRDMULH V0.4S, V0.4S, V4.4S
    WORD $0x6EA4B421             // SQRDMULH V1.4S, V1.4S, V4.4S
    WORD $0x4E261C10             // AND V16.16B, V0.16B, V6.16B
    WORD $0x4E261C31             // AND V17.16B, V1.16B, V6.16B
    WORD $0x4F210610             // SSHR V16.4S, V16.4S, #31
    WORD $0x4F210631             // SSHR V17.4S, V17.4S, #31
    WORD $0x4EB00C00             // SQADD V0.4S, V0.4S, V16.4S
    WORD $0x4EB10C21             // SQADD V1.4S, V1.4S, V17.4S
    WORD $0x4EA65400             // SRSHL V0.4S, V0.4S, V6.4S
    WORD $0x4EA65421             // SRSHL V1.4S, V1.4S, V6.4S
    WORD $0x4EA70C00             // SQADD V0.4S, V0.4S, V7.4S
    WORD $0x4EA70C21             // SQADD V1.4S, V1.4S, V7.4S
    WORD $0x0E614800             // SQXTN V0.4H, V0.4S
    WORD $0x4E614820             // SQXTN2 V0.8H, V1.4S
    WORD $0x0E214800             // SQXTN V0.8B, V0.8H
    VST1 [V0.B8], (R0)

requant_done:
    RET

requant_halves:
    // 4 to 7 elements: the first 4 and the last 4.
    ADD  R3<<2, R1, R5
    ADD  R3, R0, R6
    SUB  $4, R6
    FMOVQ (R1), F0
    FMOVQ -16(R5), F1
    WORD $0x4EA54400             // SSHL V0.4S, V0.4S, V5.4S
    WORD $0x4EA54421             // SSHL V1.4S, V1.4S, V5.4S
    WORD $0x6EA4B400             // SQRDMULH V0.4S, V0.4S, V4.4S
    WORD $0x6EA4B421             // SQRDMULH V1.4S, V1.4S, V4.4S
    WORD $0x4E261C10             // AND V16.16B, V0.16B, V6.16B
    WORD $0x4E261C31             // AND V17.16B, V1.16B, V6.16B
    WORD $0x4F210610             // SSHR V16.4S, V16.4S, #31
    WORD $0x4F210631             // SSHR V17.4S, V17.4S, #31
    WORD $0x4EB00C00             // SQADD V0.4S, V0.4S, V16.4S
    WORD $0x4EB10C21             // SQADD V1.4S, V1.4S, V17.4S
    WORD $0x4EA65400             // SRSHL V0.4S, V0.4S, V6.4S
    WORD $0x4EA65421             // SRSHL V1.4S, V1.4S, V6.4S
    WORD $0x4EA70C00             // SQADD V0.4S, V0.4S, V7.4S
    WORD $0x4EA70C21             // SQADD V1.4S, V1.4S, V7.4S
    WORD $0x0E614800             // SQXTN V0.4H, V0.4S
    WORD $0x4E614820             // SQXTN2 V0.8H, V1.4S
    WORD $0x0E214800             // SQXTN V0.8B, V0.8H
    FMOVS F0, (R0)
    VST1 V0.S[1], (R6)
    RET

// func dotProduct4SDOT(res []int32, r0, r1, r2, r3, vec []int8)
// Four-row quantized matrix-vector kernel: res[k] = sum_j r_k[j]*vec[j] (int32,
// two's-complement wraparound), for k in 0..3. vec is loaded once per 16-byte
// block into V3 and shared across the four rows' SDOT accumulators (V4..V7), so
// the query stays in a register instead of being re-streamed per row (the
// DotProductBatch win). Each row is at least len(vec) long (the caller's 4-row
// group gate), so vec_len drives the element count. ADDV folds each accumulator's
// four lanes. Fewer than 8 elements go one at a time. int32 addition is associative, so
// the block order is bit-identical to the scalar dotGo reference. arm64asm cannot
// decode SDOT/ADDV, so asmcheck cross-checks the WORD encodings via objdump.
TEXT ·dotProduct4SDOT(SB), NOSPLIT, $0-144
    MOVD res_base+0(FP), R0
    MOVD r0_base+24(FP), R1
    MOVD r1_base+48(FP), R2
    MOVD r2_base+72(FP), R3
    MOVD r3_base+96(FP), R4
    MOVD vec_base+120(FP), R5
    MOVD vec_len+128(FP), R6

    VEOR V4.B16, V4.B16, V4.B16   // acc r0 = 0
    VEOR V5.B16, V5.B16, V5.B16   // acc r1 = 0
    VEOR V6.B16, V6.B16, V6.B16   // acc r2 = 0
    VEOR V7.B16, V7.B16, V7.B16   // acc r3 = 0

    CMP  $8, R6
    BLT  b4s_short
    LSR  $4, R6, R7               // R7 = n / 16
    CBZ  R7, b4s_block8

b4s_loop16:
    VLD1.P 16(R5), [V3.B16]       // vec (loaded once, shared across the 4 rows)
    VLD1.P 16(R1), [V0.B16]
    WORD $0x4E839404             // SDOT V4.4S, V0.16B, V3.16B
    VLD1.P 16(R2), [V0.B16]
    WORD $0x4E839405             // SDOT V5.4S, V0.16B, V3.16B
    VLD1.P 16(R3), [V0.B16]
    WORD $0x4E839406             // SDOT V6.4S, V0.16B, V3.16B
    VLD1.P 16(R4), [V0.B16]
    WORD $0x4E839407             // SDOT V7.4S, V0.16B, V3.16B
    SUB  $1, R7
    CBNZ R7, b4s_loop16

b4s_block8:
    TBZ  $3, R6, b4s_tail
    FMOVD.P 8(R5), F3             // the upper halves are zero
    FMOVD.P 8(R1), F0
    WORD $0x4E839404             // SDOT V4.4S, V0.16B, V3.16B
    FMOVD.P 8(R2), F0
    WORD $0x4E839405             // SDOT V5.4S, V0.16B, V3.16B
    FMOVD.P 8(R3), F0
    WORD $0x4E839406             // SDOT V6.4S, V0.16B, V3.16B
    FMOVD.P 8(R4), F0
    WORD $0x4E839407             // SDOT V7.4S, V0.16B, V3.16B

b4s_tail:
    ANDS $7, R6, R7
    BEQ  b4s_reduce
    SUB  $8, R7, R9
    MOVD (R5)(R9), R10            // the last 8 of vec without those already counted
    NEG  R7<<3, R8                // a shift by 64 - 8*R7, modulo 64
    LSR  R8, R10, R10             // clears the bytes in front, whose products are then zero
    LSL  R8, R10, R10
    FMOVD R10, F3
    FMOVD (R1)(R9), F0
    WORD $0x4E839404             // SDOT V4.4S, V0.16B, V3.16B
    FMOVD (R2)(R9), F0
    WORD $0x4E839405             // SDOT V5.4S, V0.16B, V3.16B
    FMOVD (R3)(R9), F0
    WORD $0x4E839406             // SDOT V6.4S, V0.16B, V3.16B
    FMOVD (R4)(R9), F0
    WORD $0x4E839407             // SDOT V7.4S, V0.16B, V3.16B

b4s_reduce:
    WORD $0x4EB1B884             // ADDV S4, V4.4S
    FMOVS F4, R8
    MOVW R8, 0(R0)
    WORD $0x4EB1B8A5             // ADDV S5, V5.4S
    FMOVS F5, R8
    MOVW R8, 4(R0)
    WORD $0x4EB1B8C6             // ADDV S6, V6.4S
    FMOVS F6, R8
    MOVW R8, 8(R0)
    WORD $0x4EB1B8E7             // ADDV S7, V7.4S
    FMOVS F7, R8
    MOVW R8, 12(R0)

    RET

b4s_short:
    VST1 [V4.S4], (R0)            // fewer than 8 elements, one at a time
    CBZ  R6, b4s_done

b4s_scalar:
    MOVB.P 1(R5), R8             // vec[j], shared across the four rows
    MOVB.P 1(R1), R9
    MUL  R8, R9, R9
    MOVW 0(R0), R10
    ADDW R9, R10, R10
    MOVW R10, 0(R0)
    MOVB.P 1(R2), R9
    MUL  R8, R9, R9
    MOVW 4(R0), R10
    ADDW R9, R10, R10
    MOVW R10, 4(R0)
    MOVB.P 1(R3), R9
    MUL  R8, R9, R9
    MOVW 8(R0), R10
    ADDW R9, R10, R10
    MOVW R10, 8(R0)
    MOVB.P 1(R4), R9
    MUL  R8, R9, R9
    MOVW 12(R0), R10
    ADDW R9, R10, R10
    MOVW R10, 12(R0)
    SUB  $1, R6
    CBNZ R6, b4s_scalar

b4s_done:
    RET
