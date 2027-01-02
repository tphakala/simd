//go:build arm64

#include "textflag.h"

// int32 (de)interleave on ARM64 (NEON / ASIMD).
//
// ZIP1/ZIP2/UZP1/UZP2 on .4S operands and the VLD1/VST1 .S4 loads/stores all
// move 32-bit lanes by bit pattern, so these kernels are the int32 counterparts
// of interleave2NEON / deinterleave2NEON in ../f32/f32_arm64.s with identical
// vector bodies; only the scalar tails differ (integer MOVW instead of FMOVS).
// They write ZIP and UZP as WORD, as the f32 kernels do, although the Go assembler
// has the mnemonics; the trailing comment is the decoded form and is cross-checked
// by asmcheck_test.go.

// func interleave2NEON(dst, a, b []int32)
// Interleaves: dst[0]=a[0], dst[1]=b[0], dst[2]=a[1], dst[3]=b[1], ...
TEXT ·interleave2NEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0    // dst pointer
    MOVD a_base+24(FP), R1     // a pointer
    MOVD a_len+32(FP), R3      // n = len(a)
    MOVD b_base+48(FP), R2     // b pointer

    // Process 4 pairs at a time
    LSR $2, R3, R4             // R4 = n / 4
    CBZ R4, interleave2_neon_remainder

interleave2_neon_loop4:
    VLD1.P 16(R1), [V0.S4]     // V0 = [a0, a1, a2, a3]
    VLD1.P 16(R2), [V1.S4]     // V1 = [b0, b1, b2, b3]
    WORD $0x4E813802           // ZIP1 V2.4S, V0.4S, V1.4S -> [a0, b0, a1, b1]
    WORD $0x4E817803           // ZIP2 V3.4S, V0.4S, V1.4S -> [a2, b2, a3, b3]
    VST1.P [V2.S4], 16(R0)     // Store [a0, b0, a1, b1]
    VST1.P [V3.S4], 16(R0)     // Store [a2, b2, a3, b3]
    SUB $1, R4
    CBNZ R4, interleave2_neon_loop4

interleave2_neon_remainder:
    AND $3, R3
    CBZ R3, interleave2_neon_done

interleave2_neon_loop1:
    MOVW (R1), R5
    MOVW (R2), R6
    MOVW R5, (R0)
    MOVW R6, 4(R0)
    ADD $4, R1
    ADD $4, R2
    ADD $8, R0
    SUB $1, R3
    CBNZ R3, interleave2_neon_loop1

interleave2_neon_done:
    RET

// func deinterleave2NEON(a, b, src []int32)
// Deinterleaves: a[0]=src[0], b[0]=src[1], a[1]=src[2], b[1]=src[3], ...
TEXT ·deinterleave2NEON(SB), NOSPLIT, $0-72
    MOVD a_base+0(FP), R0      // a pointer
    MOVD a_len+8(FP), R3       // n = len(a)
    MOVD b_base+24(FP), R1     // b pointer
    MOVD src_base+48(FP), R2   // src pointer

    // Process 4 pairs at a time
    LSR $2, R3, R4             // R4 = n / 4
    CBZ R4, deinterleave2_neon_remainder

deinterleave2_neon_loop4:
    VLD1.P 16(R2), [V0.S4]     // V0 = [a0, b0, a1, b1]
    VLD1.P 16(R2), [V1.S4]     // V1 = [a2, b2, a3, b3]
    WORD $0x4E811802           // UZP1 V2.4S, V0.4S, V1.4S -> [a0, a1, a2, a3]
    WORD $0x4E815803           // UZP2 V3.4S, V0.4S, V1.4S -> [b0, b1, b2, b3]
    VST1.P [V2.S4], 16(R0)     // Store a
    VST1.P [V3.S4], 16(R1)     // Store b
    SUB $1, R4
    CBNZ R4, deinterleave2_neon_loop4

deinterleave2_neon_remainder:
    AND $3, R3
    CBZ R3, deinterleave2_neon_done

deinterleave2_neon_loop1:
    MOVW (R2), R5
    MOVW 4(R2), R6
    MOVW R5, (R0)
    MOVW R6, (R1)
    ADD $8, R2
    ADD $4, R0
    ADD $4, R1
    SUB $1, R3
    CBNZ R3, deinterleave2_neon_loop1

deinterleave2_neon_done:
    RET

// Arithmetic and reduction kernels (NEON / ASIMD).
//
// These do integer ALU work on .4S vectors (4 int32/iter). Each vector lane is
// 32 bits, so the SIMD path wraps exactly like the int32 Go reference; the
// scalar tails use the W-register (32-bit) ALU forms (ADDW/SUBW/...) so they
// wrap identically. SMIN/SMAX/SMINV/SMAXV and vector ABS have no Go assembler
// mnemonics and are hand-encoded as WORD with the decoded GNU form in the
// trailing comment (cross-checked by asmcheck_test.go). The ADD/SUB vector
// WORDs below are hand-encoded too even though the assembler does accept the
// native VADD/VSUB spellings on .S4 operands (sumNEON uses one); they stay as
// verified WORD encodings rather than churn. Dispatched from i32_arm64.go
// gated on the NEON CPU feature, with the pure-Go reference as the fallback.

// func addNEON(dst, a, b []int32)
TEXT ·addNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVD b_base+48(FP), R2

    LSR $2, R3, R4
    CBZ R4, add_neon_remainder

add_neon_loop4:
    VLD1.P 16(R1), [V0.S4]
    VLD1.P 16(R2), [V1.S4]
    WORD $0x4EA18402           // ADD V2.4S, V0.4S, V1.4S
    VST1.P [V2.S4], 16(R0)
    SUB $1, R4
    CBNZ R4, add_neon_loop4

add_neon_remainder:
    AND $3, R3
    CBZ R3, add_neon_done

add_neon_loop1:
    MOVW (R1), R5
    MOVW (R2), R6
    ADDW R6, R5, R5
    MOVW R5, (R0)
    ADD $4, R1
    ADD $4, R2
    ADD $4, R0
    SUB $1, R3
    CBNZ R3, add_neon_loop1

add_neon_done:
    RET

// func subNEON(dst, a, b []int32)
TEXT ·subNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVD b_base+48(FP), R2

    LSR $2, R3, R4
    CBZ R4, sub_neon_remainder

sub_neon_loop4:
    VLD1.P 16(R1), [V0.S4]
    VLD1.P 16(R2), [V1.S4]
    WORD $0x6EA18402           // SUB V2.4S, V0.4S, V1.4S
    VST1.P [V2.S4], 16(R0)
    SUB $1, R4
    CBNZ R4, sub_neon_loop4

sub_neon_remainder:
    AND $3, R3
    CBZ R3, sub_neon_done

sub_neon_loop1:
    MOVW (R1), R5
    MOVW (R2), R6
    SUBW R6, R5, R5
    MOVW R5, (R0)
    ADD $4, R1
    ADD $4, R2
    ADD $4, R0
    SUB $1, R3
    CBNZ R3, sub_neon_loop1

sub_neon_done:
    RET

// func minMaxNEON(res []int32) (minVal, maxVal int32)
// Signed int32 min and max over res in one pass, with a 2-block unroll that keeps
// two independent SMIN and two independent SMAX chains so the compare latency
// stays off the loop-carried critical path (same rewrite as the i16 minMaxNEON,
// #282). The dispatch gates len(res) >= 4, so block 0 always exists: it seeds both
// accumulator pairs (min1=V0,max1=V1, min2=V5,max2=V6); the loop folds 2 blocks
// per iteration, a possible odd trailing block folds into the first pair, the two
// pairs are combined, and when (n mod 4) != 0 the last 4 elements res[n-4:n] are
// folded in as one overlapping .4S block before the horizontal reduce, so every
// element stays on the SIMD path (no scalar tail). SMINV/SMAXV then reduce each
// accumulator across its 4 lanes to a scalar. SMIN/SMAX/SMINV/SMAXV have no Go
// assembler mnemonic, so they are hand-encoded WORD directives (the trailing
// comment is the decoded form, cross-checked by asmcheck_test.go). Every compare
// is signed and min/max is idempotent (seeding both pairs from block 0, and
// re-counting the overlap of already-processed elements, both double-count
// harmlessly), so the result matches minMaxGo exactly. The overlap block replaces
// a scalar tail of up to 3 CSEL iterations: measured roughly -13% to -17% at
// ragged sizes n=7..63 on Cortex-A76, tapering to neutral by n>=1023 as the tail
// becomes a negligible fraction of the work (#286). The one exception is a
// single-block residue-1 input (n=5), where re-folding a whole .4S block costs
// ~0.4 ns more than the single CSEL it replaces; that is a measured tradeoff left
// documented rather than special-cased.
TEXT ·minMaxNEON(SB), NOSPLIT, $0-32
    MOVD res_base+0(FP), R2
    MOVD res_len+8(FP), R3

    LSR  $2, R3, R4                  // R4 = full 4-element blocks (>=1)
    VLD1 (R2), [V0.S4]               // min1 = block 0
    VLD1 (R2), [V1.S4]               // max1 = block 0
    VLD1 (R2), [V5.S4]               // min2 = block 0 (idempotent seed)
    VLD1.P 16(R2), [V6.S4]           // max2 = block 0 (advance past block 0)
    SUB  $1, R4                      // blocks after block 0
    // Single block: V0/V1 already hold block 0, so foldpairs would be a no-op
    // self-fold. Skip it and go straight to the overlap check (which must still
    // run so the tail is not dropped, the #285 hazard), rather than jumping past
    // both straight to the reduce.
    CBZ  R4, mm_neon_overlap

    LSR  $1, R4, R7                 // R7 = pairs = (blocks after 0) / 2
    CBZ  R7, mm_neon_odd

mm_neon_loop:
    VLD1.P 32(R2), [V2.S4, V3.S4]
    WORD $0x4EA26C00                 // SMIN V0.4S, V0.4S, V2.4S
    WORD $0x4EA26421                 // SMAX V1.4S, V1.4S, V2.4S
    WORD $0x4EA36CA5                 // SMIN V5.4S, V5.4S, V3.4S
    WORD $0x4EA364C6                 // SMAX V6.4S, V6.4S, V3.4S
    SUB  $1, R7
    CBNZ R7, mm_neon_loop

mm_neon_odd:
    TBZ  $0, R4, mm_neon_foldpairs   // R4 (blocks after block 0) even => no leftover block
    VLD1.P 16(R2), [V2.S4]
    WORD $0x4EA26C00                 // SMIN V0.4S, V0.4S, V2.4S
    WORD $0x4EA26421                 // SMAX V1.4S, V1.4S, V2.4S

mm_neon_foldpairs:
    WORD $0x4EA56C00                 // SMIN V0.4S, V0.4S, V5.4S
    WORD $0x4EA66421                 // SMAX V1.4S, V1.4S, V6.4S

mm_neon_overlap:
    // Overlapping tail: when (n mod 4) != 0, fold the last 4 elements res[n-4:n]
    // in as one .4S block before the horizontal reduce, so every element stays on
    // the SIMD path (no scalar tail). Idempotency makes re-counting the overlap of
    // already-processed elements harmless; the n >= 4 gate keeps res[n-4] in range.
    AND  $3, R3, R4
    CBZ  R4, mm_neon_reduce
    SUB  $4, R3, R7                  // R7 = n - 4 (element index of the overlap block)
    LSL  $2, R7, R7                 // R7 = (n-4)*4 bytes
    MOVD res_base+0(FP), R2          // reload base (R2 was advanced past the full blocks)
    ADD  R7, R2, R2                 // R2 = &res[n-4]
    VLD1 (R2), [V2.S4]
    WORD $0x4EA26C00                 // SMIN V0.4S, V0.4S, V2.4S
    WORD $0x4EA26421                 // SMAX V1.4S, V1.4S, V2.4S

mm_neon_reduce:
    WORD $0x4EB1A803                 // SMINV S3, V0.4S
    WORD $0x4EB0A824                 // SMAXV S4, V1.4S
    FMOVS F3, R5                     // R5 = running min (low 32 = int32)
    FMOVS F4, R6                     // R6 = running max (low 32 = int32)

mm_neon_done:
    MOVW R5, minVal+24(FP)
    MOVW R6, maxVal+28(FP)
    RET

// func sumNEON(a []int32) int32
// Wrapping int32 sum with four independent VADD accumulators (V16..V19), so the
// accumulate latency stays off the loop-carried critical path: the 16-wide main
// loop keeps four parallel int32 chains, a 4-wide cleanup loop folds the
// (n mod 16)/4 residual blocks, ADDV reduces to a scalar, and a 32-bit scalar
// tail adds the (n mod 4) remainder. Every add wraps in a 32-bit lane, and
// wrapping addition is associative, so the four-way lane split and the reduction
// order are bit-identical to sumGo for every input, including forced overflow.
// The slice arrives pre-clamped from the public Sum, so a_len is the trusted
// element count. Same latency-hiding rewrite as the i16 sumNEON (#282): measured
// roughly -55% at n=1024 and -56% at n=4096 on Cortex-A76 (#283). Below n=32 the
// two-level tail's extra addressing costs ~1-2 ns over the old single-accumulator
// form; the win starts around n=63.
TEXT ·sumNEON(SB), NOSPLIT, $0-28
    MOVD a_base+0(FP), R1
    MOVD a_len+8(FP), R3

    VEOR V16.B16, V16.B16, V16.B16   // primary int32 accumulator = 0
    LSR  $4, R3, R4              // R4 = n / 16
    CBZ  R4, sum_neon_cleanup    // no 16-wide block: single-accumulator path only

    VEOR V17.B16, V17.B16, V17.B16   // three more accumulators, zeroed only when the
    VEOR V18.B16, V18.B16, V18.B16   // 16-wide main loop runs, so small n keeps the
    VEOR V19.B16, V19.B16, V19.B16   // single-accumulator cost

sum_neon_loop16:
    VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
    VADD V0.S4, V16.S4, V16.S4
    VADD V1.S4, V17.S4, V17.S4
    VADD V2.S4, V18.S4, V18.S4
    VADD V3.S4, V19.S4, V19.S4
    SUB  $1, R4
    CBNZ R4, sum_neon_loop16

    VADD V17.S4, V16.S4, V16.S4
    VADD V19.S4, V18.S4, V18.S4
    VADD V18.S4, V16.S4, V16.S4   // four chains -> V16

sum_neon_cleanup:
    AND  $15, R3, R2            // R2 = n mod 16
    LSR  $2, R2, R4            // R4 = (n mod 16) / 4, in {0,1,2,3}
    CBZ  R4, sum_neon_reduce

sum_neon_loop4:
    VLD1.P 16(R1), [V0.S4]
    VADD V0.S4, V16.S4, V16.S4
    SUB  $1, R4
    CBNZ R4, sum_neon_loop4

sum_neon_reduce:
    WORD $0x4EB1BA10           // ADDV S16, V16.4S
    FMOVS F16, R5              // vector partial sum (low 32 = int32)

    AND  $3, R3
    CBZ  R3, sum_neon_done

sum_neon_scalar:
    MOVW.P 4(R1), R6
    ADDW R6, R5, R5            // 32-bit add: wraps like sumGo
    SUB  $1, R3
    CBNZ R3, sum_neon_scalar

sum_neon_done:
    MOVW R5, ret+24(FP)
    RET

// func absNEON(dst, a []int32)
// Wrapping absolute value, 4 lanes per iteration: vector ABS wraps at the
// type minimum (abs(MinInt32) = MinInt32 in a 32-bit lane), which is absGo's
// contract. The scalar tail computes |v| in a 64-bit GPR, where -(MinInt32)
// is +2^31, and the MOVW store keeps the low 32 bits, wrapping it back to
// MinInt32 identically.
TEXT ·absNEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1

    LSR  $2, R3, R4            // R4 = n / 4
    CBZ  R4, abs_neon_remainder

abs_neon_loop4:
    VLD1.P 16(R1), [V0.S4]
    WORD $0x4EA0B801           // ABS V1.4S, V0.4S
    VST1.P [V1.S4], 16(R0)
    SUB  $1, R4
    CBNZ R4, abs_neon_loop4

abs_neon_remainder:
    AND  $3, R3
    CBZ  R3, abs_neon_done

abs_neon_scalar:
    MOVW.P 4(R1), R5           // v, sign-extended
    NEG  R5, R6                // -v
    CMP  $0, R5
    CSEL LT, R6, R5, R5        // |v| = v < 0 ? -v : v   (can be 2^31)
    MOVW.P R5, 4(R0)           // low 32 bits: 2^31 wraps to MinInt32
    SUB  $1, R3
    CBNZ R3, abs_neon_scalar

abs_neon_done:
    RET

// func negWhereNegNEON(dst, mag []int32, sign []float32)
// Branchless conditional negate, 4 lanes per iteration. SSHR V1.4S,#31 broadcasts
// each sign lane's IEEE-754 sign bit to a full-width int32 mask m (all-ones iff
// the sign bit is set, so -0.0/-Inf/-NaN negate); EOR then SUB apply (mag ^ m) -
// m, which is -mag when m = -1 (MinInt32 wraps to itself) and mag when m = 0.
// Bit-identical to negWhereNegGo. The scalar tail does the same in 64-bit GPRs:
// ASR $31 of the sign-extended sign word yields m = 0 or -1, and the MOVW store
// keeps the low 32 bits so -MinInt32 wraps back to MinInt32. The SSHR/EOR/SUB
// WORDs are cross-checked against arm64asm by TestArm64WordEncodings. Frame is 3
// slice headers: dst+0, mag+24, sign+48.
TEXT ·negWhereNegNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD mag_base+24(FP), R1
    MOVD sign_base+48(FP), R2

    LSR  $2, R3, R4            // R4 = n / 4
    CBZ  R4, negwhereneg_neon_remainder

negwhereneg_neon_loop4:
    VLD1.P 16(R2), [V1.S4]     // sign
    WORD $0x4F210421           // SSHR V1.4S, V1.4S, #31   -> mask m
    VLD1.P 16(R1), [V0.S4]     // mag
    WORD $0x6E211C00           // EOR V0.16B, V0.16B, V1.16B  -> mag ^ m
    WORD $0x6EA18400           // SUB V0.4S, V0.4S, V1.4S     -> (mag ^ m) - m
    VST1.P [V0.S4], 16(R0)
    SUB  $1, R4
    CBNZ R4, negwhereneg_neon_loop4

negwhereneg_neon_remainder:
    AND  $3, R3
    CBZ  R3, negwhereneg_neon_done

negwhereneg_neon_scalar:
    MOVW.P 4(R2), R6           // sign bits, sign-extended
    ASR  $31, R6, R6           // m = sign >> 31 = 0 or -1
    MOVW.P 4(R1), R5           // mag, sign-extended
    EOR  R6, R5, R5            // mag ^ m
    SUB  R6, R5, R5            // (mag ^ m) - m
    MOVW.P R5, 4(R0)           // low 32 bits: -MinInt32 wraps to MinInt32
    SUB  $1, R3
    CBNZ R3, negwhereneg_neon_scalar

negwhereneg_neon_done:
    RET

// Fixed-point multiply kernels (NEON / ASIMD): the two scales, the gain and, further down,
// the two Q15 FIRs. In the first three dst may alias a exactly, as each block and each
// scalar lane reads a before it stores dst.
//
// SQDMULH(x, k) is x*k >> 31 in one instruction: the high half of the doubled 64-bit
// product, truncated. That is MULT32_32_Q31, and with k = c<<16 it is MULT16_32_Q15,
// x*c >> 15. It saturates for x = k = MinInt32 alone, where the contract is to wrap, so a
// call that has a coefficient of MinInt32 (-32768 in Q15) runs in the scalar loop. That loop
// multiplies in 64 bits and keeps the low 32.
//
// SQDMULH and SSHL have no mnemonic in the assembler of Go 1.26. They are WORDs with the
// decoded form in the trailing comment (cross-checked against arm64asm by
// TestArm64WordEncodings).

// SCALEVEC sets dst[i] = SQDMULH(a[i], V1) for the whole blocks of scaleQ31NEON and
// scaleQ15NEON, 8 int32 per pass and then 4, and leaves the rest of the count in R3. The
// pointers move by ADD and not by post-increment: a Cortex-A72 mispredicts the branch of a
// shorter loop in every call that makes two passes.
#define SCALEVEC \
    SUBS $8, R3                  \
    BLT  block4                  \
loop8: \
    VLD1 (R1), [V2.S4, V3.S4]    \
    ADD  $32, R1                 \
    WORD $0x4EA1B442             \ // SQDMULH V2.4S, V2.4S, V1.4S
    WORD $0x4EA1B463             \ // SQDMULH V3.4S, V3.4S, V1.4S
    VST1 [V2.S4, V3.S4], (R0)    \
    ADD  $32, R0                 \
    SUBS $8, R3                  \
    BGE  loop8                   \
block4: \
    TBZ  $2, R3, rest            \ // R3 = n % 8 - 8: its low three bits are n % 8
    VLD1.P 16(R1), [V2.S4]       \
    WORD $0x4EA1B442             \ // SQDMULH V2.4S, V2.4S, V1.4S
    VST1.P [V2.S4], 16(R0)       \
rest: \
    AND  $3, R3

// func scaleQ31NEON(dst, a []int32, k int32)
TEXT ·scaleQ31NEON(SB), NOSPLIT, $0-52
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVW k+48(FP), R2                // int64(k), also for the scalar loop
    CMPW $1, R2                      // k - 1 overflows for MinInt32 alone
    BVS  scaleq31_neon_tail
    VDUP R2, V1.S4
    SCALEVEC

scaleq31_neon_tail:
    CBZ  R3, scaleq31_neon_done

scaleq31_neon_scalar:
    MOVW.P 4(R1), R5                 // a[i], sign-extended to 64-bit
    MUL  R2, R5, R5                  // k * a[i] (64-bit, |p| <= 2^62)
    ASR  $31, R5, R5
    MOVW.P R5, 4(R0)                 // low 32 bits: wraps like int32()
    SUB  $1, R3
    CBNZ R3, scaleq31_neon_scalar

scaleq31_neon_done:
    RET

// func scaleQ15NEON(dst, a []int32, k int16)
TEXT ·scaleQ15NEON(SB), NOSPLIT, $0-50
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVH k+48(FP), R2                // int64(k), also for the scalar loop
    CMNW $32768, R2
    BEQ  scaleq15_neon_tail
    LSLW $16, R2, R4
    VDUP R4, V1.S4
    SCALEVEC

scaleq15_neon_tail:
    CBZ  R3, scaleq15_neon_done

scaleq15_neon_scalar:
    MOVW.P 4(R1), R5                 // a[i], sign-extended to 64-bit
    MUL  R2, R5, R5                  // k * a[i] (64-bit, |p| <= 2^46)
    ASR  $15, R5, R5
    MOVW.P R5, 4(R0)                 // low 32 bits: wraps like int32()
    SUB  $1, R3
    CBNZ R3, scaleq15_neon_scalar

scaleq15_neon_done:
    RET

// func gainQ31NEON(dst, a []int32, gain int32, preShift, postShift int)
// dst[i] = PSHR32(MULT32_32_Q31(SHL32(a[i], preShift), gain), postShift), both shifts in
// [0, 31]. SSHL by preShift is the wrapping left shift, so any int32 can reach the multiply.
// SSHL by -postShift is the arithmetic right shift. The rounding bias is added before it,
// wrapping, as libopus PSHR32 does; SRSHL would round without that wrap. The bias is
// (int32(1)<<postShift)>>1 from 32-bit shifts: 0 for postShift 0, 0xC0000000 for 31.
TEXT ·gainQ31NEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVW gain+48(FP), R2             // int64(gain), also for the scalar loop
    MOVD preShift+56(FP), R6
    MOVD postShift+64(FP), R7
    MOVD $1, R9
    LSLW R7, R9, R9
    ASRW $1, R9, R9                  // bias
    CMPW $1, R2                      // gain - 1 overflows for MinInt32 alone
    BVS  gainq31_neon_tail
    NEG  R7, R8
    VDUP R2, V1.S4
    VDUP R6, V5.S4
    VDUP R8, V6.S4
    VDUP R9, V7.S4
    SUBS $8, R3
    BLT  gainq31_neon_block4

gainq31_neon_loop8:
    VLD1.P 32(R1), [V2.S4, V3.S4]
    WORD $0x4EA54442                 // SSHL V2.4S, V2.4S, V5.4S
    WORD $0x4EA54463                 // SSHL V3.4S, V3.4S, V5.4S
    WORD $0x4EA1B442                 // SQDMULH V2.4S, V2.4S, V1.4S
    WORD $0x4EA1B463                 // SQDMULH V3.4S, V3.4S, V1.4S
    VADD V7.S4, V2.S4, V2.S4
    VADD V7.S4, V3.S4, V3.S4
    WORD $0x4EA64442                 // SSHL V2.4S, V2.4S, V6.4S
    WORD $0x4EA64463                 // SSHL V3.4S, V3.4S, V6.4S
    VST1.P [V2.S4, V3.S4], 32(R0)
    SUBS $8, R3
    BGE  gainq31_neon_loop8

gainq31_neon_block4:
    TBZ  $2, R3, gainq31_neon_rest   // R3 = n % 8 - 8: its low three bits are n % 8
    VLD1.P 16(R1), [V2.S4]
    WORD $0x4EA54442                 // SSHL V2.4S, V2.4S, V5.4S
    WORD $0x4EA1B442                 // SQDMULH V2.4S, V2.4S, V1.4S
    VADD V7.S4, V2.S4, V2.S4
    WORD $0x4EA64442                 // SSHL V2.4S, V2.4S, V6.4S
    VST1.P [V2.S4], 16(R0)

gainq31_neon_rest:
    AND  $3, R3

gainq31_neon_tail:
    CBZ  R3, gainq31_neon_done

gainq31_neon_scalar:
    MOVW.P 4(R1), R5
    LSLW R6, R5, R5                  // x = a[i] << preShift, wraps in the W register
    MOVW R5, R5                      // sign-extend the wrapped x
    MUL  R2, R5, R5                  // x * gain (|p| <= 2^62)
    ASR  $31, R5, R5
    ADDW R9, R5, R5                  // + bias, wraps in 32 bits
    ASRW R7, R5, R5
    MOVW.P R5, 4(R0)
    SUB  $1, R3
    CBNZ R3, gainq31_neon_scalar

gainq31_neon_done:
    RET

// func butterflyNEON(lo, hi []int32)
// In-place radix-2 butterfly, 4 int32 per iteration: each block loads lo and hi,
// forms the wrapping sum (ADD .4S -> V2) and difference (SUB .4S -> V3) BEFORE
// storing either, then writes lo = lo+hi and hi = lo-hi. Both loads precede both
// stores, so each block of lo and hi is read in full before either is written;
// that ordering is what makes the in-place update safe (and why lo and hi must not
// overlap). The loads are plain VLD1 with a manual ADD $16 advance because each
// slice uses a single pointer register for both its load and its store, so a
// post-increment load (VLD1.P) would advance that pointer before the in-place store
// and misaddress it. The ADD/SUB .4S
// WORDs are the addNEON/subNEON encodings with the destination lane in V2 (sum)
// and V3 (diff); they are cross-checked against arm64asm by TestArm64WordEncodings.
// The scalar tail computes both results from the unmodified lo/hi in W registers
// (ADDW/SUBW) so it wraps identically. Frame is two slice headers: lo+0, hi+24.
TEXT ·butterflyNEON(SB), NOSPLIT, $0-48
    MOVD lo_base+0(FP), R0
    MOVD lo_len+8(FP), R3
    MOVD hi_base+24(FP), R1

    LSR  $2, R3, R4            // R4 = n / 4
    CBZ  R4, butterfly_neon_remainder

butterfly_neon_loop4:
    VLD1 (R0), [V0.S4]         // lo
    VLD1 (R1), [V1.S4]         // hi
    WORD $0x4EA18402           // ADD V2.4S, V0.4S, V1.4S   (sum = lo + hi)
    WORD $0x6EA18403           // SUB V3.4S, V0.4S, V1.4S   (diff = lo - hi)
    VST1 [V2.S4], (R0)         // lo = lo + hi
    VST1 [V3.S4], (R1)         // hi = lo - hi
    ADD  $16, R0
    ADD  $16, R1
    SUB  $1, R4
    CBNZ R4, butterfly_neon_loop4

butterfly_neon_remainder:
    AND  $3, R3
    CBZ  R3, butterfly_neon_done

butterfly_neon_loop1:
    MOVW (R0), R5             // lo
    MOVW (R1), R6             // hi
    ADDW R6, R5, R7           // R7 = lo + hi (wraps in 32-bit)
    SUBW R6, R5, R8           // R8 = lo - hi
    MOVW R7, (R0)             // lo = lo + hi
    MOVW R8, (R1)             // hi = lo - hi
    ADD  $4, R0
    ADD  $4, R1
    SUB  $1, R3
    CBNZ R3, butterfly_neon_loop1

butterfly_neon_done:
    RET

// func maxAbsNEON(a []int32) int32
// Peak magnitude with celtMaxabs32 semantics, built on the same signed int32
// min/max reduction as minMaxNEON. Block 0 seeds the running min/max (V0,V1); when
// there are two or more further blocks a wide path adds a second accumulator pair
// (V5,V6) and folds two blocks per iteration, keeping two independent SMIN and two
// independent SMAX chains so the compare latency stays off the loop-carried critical
// path (same latency-hiding rewrite as minMaxNEON, #283). The second pair is set up
// only inside that wide branch, so a small input (a single further block) keeps the
// single-accumulator cost and pays nothing for the unroll (the same guard sumNEON
// uses for its extra accumulators; measured to avoid a small-n regression). A
// possible odd trailing block folds into the running accumulators, and when
// (n mod 4) != 0 the last 4 elements a[n-4:n] are folded in as one overlapping .4S
// block before the horizontal reduce, so every element stays on the SIMD path (no
// scalar tail). SMINV/SMAXV then reduce into R5=min/R6=max via FMOVS, and a combine
// forms max(maxVal, -minVal). NEG forms -minVal with the two's-complement wrap
// (-MinInt32 == MinInt32); the low 32 bits of the negate are correct regardless of
// the accumulator's upper bits (FMOVS zero-extends), so the combine compares in
// 32-bit CMPW and the MOVW store keeps the low 32 bits. The signed CSEL GE picks the
// larger of maxVal and -minVal. The dispatch gates len(a) >= 4, so block 0 and the
// a[n-4] overlap block are always in range; signed min/max is idempotent with no
// accumulation order (re-counting the overlap of already-processed elements, and
// seeding the second pair from block 0, both double-count harmlessly), so the result
// matches maxAbsGo. The SMIN/SMAX/SMINV/SMAXV WORDs are the minMaxNEON encodings
// verbatim (cross-checked by asmcheck_test.go). On Cortex-A76 the overlap tail
// removes the scalar CSEL remainder (up to 3 iterations) and the 2-block unroll
// hides the SMIN/SMAX latency in the mid/large-n body: measured about -15% at n=63
// rising to -30% at n=255 and -38% at n=1023 against the single-accumulator overlap
// kernel, with the narrow-path guard keeping the smallest inputs (a single further
// block) from paying for the unroll. Frame is one slice header plus the int32
// return: a+0, ret+24.
TEXT ·maxAbsNEON(SB), NOSPLIT, $0-28
    MOVD a_base+0(FP), R2
    MOVD a_len+8(FP), R3
    LSR  $2, R3, R4                  // R4 = full 4-element blocks (>=1, gate floor)
    VLD1 (R2), [V0.S4]               // min = block 0 (R2 not advanced)
    VLD1 (R2), [V1.S4]               // max = block 0 (R2 not advanced)
    SUB  $1, R4                      // R4 = blocks after block 0
    CBZ  R4, maxabs_neon_overlap     // single block: V0/V1 hold it
    LSR  $1, R4, R7                 // R7 = pairs = (blocks after 0) / 2
    CBZ  R7, maxabs_neon_narrow      // one further block only: single-accumulator

    // Wide path: seed a second accumulator pair (V5 min, V6 max) from block 0 and
    // fold two blocks per iteration. Set up only here, so small n keeps the
    // single-accumulator cost.
    VLD1 (R2), [V5.S4]               // min2 = block 0
    VLD1.P 16(R2), [V6.S4]           // max2 = block 0, advance past block 0
maxabs_neon_loop:
    VLD1.P 32(R2), [V2.S4, V3.S4]
    WORD $0x4EA26C00                 // SMIN V0.4S, V0.4S, V2.4S
    WORD $0x4EA26421                 // SMAX V1.4S, V1.4S, V2.4S
    WORD $0x4EA36CA5                 // SMIN V5.4S, V5.4S, V3.4S
    WORD $0x4EA364C6                 // SMAX V6.4S, V6.4S, V3.4S
    SUB  $1, R7
    CBNZ R7, maxabs_neon_loop
    WORD $0x4EA56C00                 // SMIN V0.4S, V0.4S, V5.4S   (fold the pair)
    WORD $0x4EA66421                 // SMAX V1.4S, V1.4S, V6.4S
    TBZ  $0, R4, maxabs_neon_overlap // R4 even => no odd trailing block
    VLD1.P 16(R2), [V2.S4]           // odd trailing block
    WORD $0x4EA26C00                 // SMIN V0.4S, V0.4S, V2.4S
    WORD $0x4EA26421                 // SMAX V1.4S, V1.4S, V2.4S
    JMP  maxabs_neon_overlap

maxabs_neon_narrow:
    // Exactly one block after block 0 (R4 == 1). Block 0 is in V0/V1 and R2 still
    // points at block 0; advance and fold the one remaining block single-accumulator.
    ADD  $16, R2, R2                 // advance past block 0
    VLD1 (R2), [V2.S4]               // block 1
    WORD $0x4EA26C00                 // SMIN V0.4S, V0.4S, V2.4S
    WORD $0x4EA26421                 // SMAX V1.4S, V1.4S, V2.4S

maxabs_neon_overlap:
    // Overlapping tail: when (n mod 4) != 0, fold the last 4 elements a[n-4:n] in
    // as one .4S block before the horizontal reduce, so every element stays on the
    // SIMD path (no scalar tail). Idempotency makes re-counting the overlap of
    // already-processed elements harmless; the n >= 4 gate keeps a[n-4] in range.
    AND  $3, R3, R4
    CBZ  R4, maxabs_neon_reduce
    SUB  $4, R3, R7                  // R7 = n - 4 (element index of the overlap block)
    LSL  $2, R7, R7                 // R7 = (n-4)*4 bytes
    MOVD a_base+0(FP), R2            // reload base (R2 was advanced past the full blocks)
    ADD  R7, R2, R2                 // R2 = &a[n-4]
    VLD1 (R2), [V2.S4]
    WORD $0x4EA26C00                 // SMIN V0.4S, V0.4S, V2.4S
    WORD $0x4EA26421                 // SMAX V1.4S, V1.4S, V2.4S

maxabs_neon_reduce:
    WORD $0x4EB1A803                 // SMINV S3, V0.4S
    WORD $0x4EB0A824                 // SMAXV S4, V1.4S
    FMOVS F3, R5                     // R5 = running min (low 32 = int32)
    FMOVS F4, R6                     // R6 = running max (low 32 = int32)

    // combine: max(maxVal, -minVal)
    NEG  R5, R7                      // R7 = -min (low 32 = wrapping int32 negate)
    CMPW R7, R6                      // (R6 - R7), signed 32-bit: max vs -min
    CSEL GE, R6, R7, R0             // R0 = max(R6, R7) = max(maxVal, -minVal)
    MOVW R0, ret+24(FP)
    RET

// func sumSqShiftedQ31NEON(a []int32, shift int) int32
// Wrapping int32 sum of pre-shifted Q31 squares, 4 int32 per iteration. Each block
// left-shifts the four int32 lanes by the runtime shift count (SSHL .4S applies
// SHL32 in 32-bit lanes, so the value stays in int32 range BEFORE the widen), then
// squares them with a widen-shift-narrow: SMULL/SMULL2 multiply each
// shifted lane by ITSELF into int64 (lanes 0,1 then 2,3), then SHRN/SHRN2 #31 shift each
// product right 31 and narrow the low 32 bits back to int32 in one instruction (the
// square is non-negative and <= 2^62, so the logical shift equals the arithmetic one and
// the <= 2^31 result narrows exactly: a shifted lane of MinInt32 gives 2^62 >> 31 = 2^31,
// whose low 32 = MinInt32). VADD .4S accumulates
// the four terms into a wrapping int32 accumulator, VADDV folds it to a scalar, and
// the scalar tail closes out (n mod 4): LSLW wraps x in 32 bits, MOVW re-sign-extends
// it, MUL forms x*x (|x| <= 2^31 so |p| <= 2^62), ASR #31 takes the term, and ADDW
// accumulates it wrapping. Because wrapping int32 addition is associative, the 4-lane
// split plus the VADDV fold is bit-identical to sumSqShiftedQ31Go for every input.
// It stays with SMULL because SQDMULH would saturate for a shifted lane of MinInt32, which
// depends on the data. The dispatch guarantees shift in [0,31]. Registers R1=a, R3=n,
// R4=blocks, R5=total, R6=shift, R7=tail sample; V0/V2/V3/V4/V5/V6. Frame: a+0, shift+24,
// ret+32.
TEXT ·sumSqShiftedQ31NEON(SB), NOSPLIT, $0-36
    MOVD a_base+0(FP), R1
    MOVD a_len+8(FP), R3
    MOVD shift+24(FP), R6
    WORD $0x4E040CC5             // DUP V5.4S, W6   (shift in all 4 lanes, SSHL count)
    VEOR V6.B16, V6.B16, V6.B16  // wrapping int32 accumulator = 0

    LSR  $2, R3, R4             // R4 = n / 4
    CBZ  R4, sumsq_neon_reduce

sumsq_neon_loop4:
    VLD1.P 16(R1), [V0.S4]      // a[i..i+3]
    WORD $0x4EA54400            // SSHL V0.4S, V0.4S, V5.4S    (x = a << shift, wrapping)
    WORD $0x0EA0C002           // SMULL V2.2D, V0.2S, V0.2S   (lanes 0,1 squared -> 2 int64)
    WORD $0x4EA0C003           // SMULL2 V3.2D, V0.4S, V0.4S  (lanes 2,3 squared -> 2 int64)
    WORD $0x0F218444           // SHRN V4.2S, V2.2D, #31   (terms 0,1: >>31 then low 32)
    WORD $0x4F218464           // SHRN2 V4.4S, V3.2D, #31  (terms 2,3)
    VADD V4.S4, V6.S4, V6.S4   // accumulate (wrapping int32 lanes)
    SUB  $1, R4
    CBNZ R4, sumsq_neon_loop4

sumsq_neon_reduce:
    VADDV V6.S4, V6            // ADDV S6, V6.4S: horizontal wrapping int32 sum
    FMOVS F6, R5              // R5 = vector total (low 32 = int32)

    AND  $3, R3
    CBZ  R3, sumsq_neon_done

sumsq_neon_scalar:
    MOVW.P 4(R1), R7           // a[i], sign-extended
    LSLW R6, R7, R7           // x = a << shift (wraps in the W register)
    MOVW R7, R7               // re-sign-extend the WRAPPED x to 64-bit
    MUL  R7, R7, R7           // x * x (|x| <= 2^31 so |p| <= 2^62)
    ASR  $31, R7, R7          // MULT32_32_Q31 (square >= 0, arithmetic == logical)
    ADDW R7, R5, R5           // + term, wrapping int32 add
    SUB  $1, R3
    CBNZ R3, sumsq_neon_scalar

sumsq_neon_done:
    MOVW R5, ret+32(FP)
    RET

// COEF puts the next int16 coefficient at R8, shifted left by 16, in each lane of V31.
// Clobbers R2.
#define COEF \
    MOVH.P 2(R8), R2 \
    LSLW $16, R2, R2 \
    VDUP R2, V31.S4

// func firValidQ15NEON(dst, x []int32, taps []int16)
// Vectorized over the output index: 8 outputs per pass, then 4. Of the rest, 2 or 3 outputs
// step back and take the block of 4 again, and a single one is done in scalar code, as is the
// whole call for a tap of -32768. At least 4 outputs. The window of tap j supplies its product for every output of the block, and each product is
// truncated before it is added. At least one tap. The last window of a block of w outputs
// ends at x[i+w-1 + len(taps)-1], so no load passes x[n-1 + len(taps)-1]. dst must not
// overlap x.
TEXT ·firValidQ15NEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3           // outputs left
    MOVD x_base+24(FP), R1           // window of the next output
    MOVD taps_base+48(FP), R6
    MOVD taps_len+56(FP), R5

    MOVD R6, R8
    MOVD R5, R9
fir_neon_scan:
    MOVH.P 2(R8), R2
    CMNW $32768, R2
    BEQ  fir_neon_tail
    SUB  $1, R9
    CBNZ R9, fir_neon_scan

    SUBS $8, R3
    BLT  fir_neon_block4
fir_neon_block8:
    VEOR V16.B16, V16.B16, V16.B16   // sums
    VEOR V17.B16, V17.B16, V17.B16
    MOVD R1, R7                      // window of tap j
    MOVD R6, R8
    MOVD R5, R9
fir_neon_tap8:
    COEF
    VLD1 (R7), [V0.S4, V1.S4]        // x[i+j .. i+j+7]
    ADD  $4, R7
    WORD $0x4EBFB400                 // SQDMULH V0.4S, V0.4S, V31.4S
    WORD $0x4EBFB421                 // SQDMULH V1.4S, V1.4S, V31.4S
    VADD V0.S4, V16.S4, V16.S4
    VADD V1.S4, V17.S4, V17.S4
    SUB  $1, R9
    CBNZ R9, fir_neon_tap8
    VST1.P [V16.S4, V17.S4], 32(R0)
    ADD  $32, R1
    SUBS $8, R3
    BGE  fir_neon_block8
fir_neon_block4:
    TBZ  $2, R3, fir_neon_rest       // R3 = n % 8 - 8: its low three bits are n % 8
    VEOR V16.B16, V16.B16, V16.B16   // sums
    MOVD R1, R7                      // window of tap j
    MOVD R6, R8
    MOVD R5, R9
fir_neon_tap4:
    COEF
    VLD1 (R7), [V0.S4]               // x[i+j .. i+j+3]
    ADD  $4, R7
    WORD $0x4EBFB400                 // SQDMULH V0.4S, V0.4S, V31.4S
    VADD V0.S4, V16.S4, V16.S4
    SUB  $1, R9
    CBNZ R9, fir_neon_tap4
    VST1.P [V16.S4], 16(R0)
    ADD  $16, R1

fir_neon_rest:
    ANDS $3, R3
    BEQ  fir_neon_done
    CMP  $1, R3                      // one alone costs less than another block
    BEQ  fir_neon_tail
    SUB  $4, R3                      // step back: one more block of 4, which ends with the last output
    ADD  R3<<2, R0, R0
    ADD  R3<<2, R1, R1
    MOVD $4, R3
    B    fir_neon_block4
fir_neon_tail:
    CBZ  R3, fir_neon_done
fir_neon_tail_out:
    MOVD $0, R11                // acc32 = 0
    MOVD R1, R7                 // R7 = window pointer for this output
    MOVD R6, R8                 // R8 = taps pointer
    MOVD R5, R9                 // R9 = tap counter
fir_neon_tail_tap:
    MOVH.P 2(R8), R10          // R10 = int64(taps[j]), sign-extended
    MOVW.P 4(R7), R12          // R12 = int64(x[i+j]), sign-extended
    MUL  R10, R12, R12         // taps[j] * x[i+j] (|p| <= 2^46)
    ASR  $15, R12, R12         // Q15 truncating arithmetic shift
    ADDW R12, R11, R11         // acc32 += low 32 (wrapping)
    SUB  $1, R9
    CBNZ R9, fir_neon_tail_tap
    MOVW.P R11, 4(R0)          // store output
    ADD  $4, R1                // next output window base
    SUB  $1, R3
    CBNZ R3, fir_neon_tail_out

fir_neon_done:
    RET

// func firSymValidQ15NEON(dst, x []int32, center int16, pairs []int16)
// firValidQ15NEON for a symmetric window of 2K+1 taps, K = len(pairs) >= 0, with c = i+K
// the center of output i. The two mirror samples of a pair are added, wrapping, BEFORE the
// one truncating multiply, as libopus comb_filter_const_c does. The right window of pair K
// in a block of w outputs ends at x[i+w-1 + 2K], so no load passes x[n-1 + 2K], and the
// left one starts at x[i]. dst must not overlap x.
TEXT ·firSymValidQ15NEON(SB), NOSPLIT, $0-80
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3           // outputs left
    MOVD x_base+24(FP), R1
    MOVD pairs_base+56(FP), R6
    MOVD pairs_len+64(FP), R5        // K
    ADD  R5<<2, R1, R7               // center window of the next output

    MOVH center+48(FP), R2
    CMNW $32768, R2
    BEQ  sym_neon_tail
    LSLW $16, R2, R2
    VDUP R2, V30.S4                  // center<<16
    CBZ  R5, sym_neon_blocks
    MOVD R6, R8
    MOVD R5, R9
sym_neon_scan:
    MOVH.P 2(R8), R2
    CMNW $32768, R2
    BEQ  sym_neon_tail
    SUB  $1, R9
    CBNZ R9, sym_neon_scan

sym_neon_blocks:
    SUBS $8, R3
    BLT  sym_neon_block4
sym_neon_block8:
    VLD1 (R7), [V16.S4, V17.S4]      // center window x[c .. c+7]
    WORD $0x4EBEB610                 // SQDMULH V16.4S, V16.4S, V30.4S
    WORD $0x4EBEB631                 // SQDMULH V17.4S, V17.4S, V30.4S
    MOVD R5, R9
    CBZ  R9, sym_neon_store8
    SUB  $4, R7, R10                 // left window of pair 1
    ADD  $4, R7, R11                 // right window of pair 1
    MOVD R6, R8
sym_neon_pair8:
    COEF
    VLD1 (R10), [V0.S4, V1.S4]
    VLD1 (R11), [V4.S4, V5.S4]
    SUB  $4, R10
    ADD  $4, R11
    VADD V4.S4, V0.S4, V0.S4         // the fold, wrapping, before the multiply
    VADD V5.S4, V1.S4, V1.S4
    WORD $0x4EBFB400                 // SQDMULH V0.4S, V0.4S, V31.4S
    WORD $0x4EBFB421                 // SQDMULH V1.4S, V1.4S, V31.4S
    VADD V0.S4, V16.S4, V16.S4
    VADD V1.S4, V17.S4, V17.S4
    SUB  $1, R9
    CBNZ R9, sym_neon_pair8
sym_neon_store8:
    VST1.P [V16.S4, V17.S4], 32(R0)
    ADD  $32, R7
    SUBS $8, R3
    BGE  sym_neon_block8
sym_neon_block4:
    TBZ  $2, R3, sym_neon_rest       // R3 = n % 8 - 8: its low three bits are n % 8
    VLD1 (R7), [V16.S4]              // center window x[c .. c+3]
    WORD $0x4EBEB610                 // SQDMULH V16.4S, V16.4S, V30.4S
    MOVD R5, R9
    CBZ  R9, sym_neon_store4
    SUB  $4, R7, R10                 // left window of pair 1
    ADD  $4, R7, R11                 // right window of pair 1
    MOVD R6, R8
sym_neon_pair4:
    COEF
    VLD1 (R10), [V0.S4]
    VLD1 (R11), [V4.S4]
    SUB  $4, R10
    ADD  $4, R11
    VADD V4.S4, V0.S4, V0.S4         // the fold, wrapping, before the multiply
    WORD $0x4EBFB400                 // SQDMULH V0.4S, V0.4S, V31.4S
    VADD V0.S4, V16.S4, V16.S4
    SUB  $1, R9
    CBNZ R9, sym_neon_pair4
sym_neon_store4:
    VST1.P [V16.S4], 16(R0)
    ADD  $16, R7

sym_neon_rest:
    ANDS $3, R3
    BEQ  sym_neon_done
    CMP  $1, R3                      // one alone costs less than another block
    BEQ  sym_neon_tail
    SUB  $4, R3                      // step back: one more block of 4, which ends with the last output
    ADD  R3<<2, R0, R0
    ADD  R3<<2, R7, R7
    MOVD $4, R3
    B    sym_neon_block4
sym_neon_tail:
    CBZ  R3, sym_neon_done
sym_neon_tail_out:
    // center contribution
    MOVH center+48(FP), R2      // center, sign-extended
    MOVW (R7), R12              // int64(x[c]), sign-extended
    MUL  R2, R12, R14           // center * x[c] (|p| <= 2^46)
    ASR  $15, R14, R14          // Q15 truncating shift; acc in R14
    MOVD R5, R9                 // R9 = pair counter = K
    CBZ  R9, sym_neon_tail_store // K == 0
    SUB  $4, R7, R10            // left pointer = center - 1
    ADD  $4, R7, R11            // right pointer = center + 1
    MOVD R6, R8                 // coeff pointer
sym_neon_tail_pair:
    MOVH.P 2(R8), R2           // int64(pairs[k-1]), sign-extended, post-inc
    MOVWU (R10), R12           // left, zero-extended low 32
    MOVWU (R11), R13           // right, zero-extended low 32
    ADDW  R13, R12, R12        // (left+right) mod 2^32, wrapping int32, BEFORE truncation
    MOVW  R12, R12             // sign-extend the int32 sum to int64
    MUL   R2, R12, R12         // coeff * sum (|p| <= 2^46)
    ASR   $15, R12, R12        // Q15 truncating shift
    ADD   R12, R14, R14        // acc += (wrapping; low 32 significant)
    SUB   $4, R10, R10         // next pair
    ADD   $4, R11, R11
    SUB   $1, R9, R9
    CBNZ  R9, sym_neon_tail_pair
sym_neon_tail_store:
    MOVW.P R14, 4(R0)          // store output (low 32), post-inc dst
    ADD  $4, R7, R7            // next output center base
    SUB  $1, R3
    CBNZ R3, sym_neon_tail_out

sym_neon_done:
    RET

// func dotNEON(a, b []int32) int64
// Sums int64(a[i])*int64(b[i]) in wrapping int64 lanes over len(a) elements; b must be
// at least as long.
TEXT ·dotNEON(SB), NOSPLIT, $0-56
    MOVD a_base+0(FP), R0
    MOVD a_len+8(FP), R2
    MOVD b_base+24(FP), R1
    VEOR V0.B16, V0.B16, V0.B16
    VEOR V1.B16, V1.B16, V1.B16
    VEOR V2.B16, V2.B16, V2.B16
    VEOR V3.B16, V3.B16, V3.B16
    SUBS $8, R2
    BLT  dot_neon_block4

dot_neon_loop8:
    VLD1.P 32(R0), [V4.S4, V5.S4]
    VLD1.P 32(R1), [V6.S4, V7.S4]
    WORD $0x0EA68080                 // SMLAL V0.2D, V4.2S, V6.2S
    WORD $0x4EA68081                 // SMLAL2 V1.2D, V4.4S, V6.4S
    WORD $0x0EA780A2                 // SMLAL V2.2D, V5.2S, V7.2S
    WORD $0x4EA780A3                 // SMLAL2 V3.2D, V5.4S, V7.4S
    SUBS $8, R2
    BGE  dot_neon_loop8

dot_neon_block4:
    TBZ  $2, R2, dot_neon_fold       // R2 = n % 8 - 8: its low three bits are n % 8
    VLD1.P 16(R0), [V4.S4]
    VLD1.P 16(R1), [V6.S4]
    WORD $0x0EA68080                 // SMLAL V0.2D, V4.2S, V6.2S
    WORD $0x4EA68081                 // SMLAL2 V1.2D, V4.4S, V6.4S

dot_neon_fold:
    VADD  V1.D2, V0.D2, V0.D2
    VADD  V3.D2, V2.D2, V2.D2
    VADD  V2.D2, V0.D2, V0.D2
    VADDP V0.D2, V0.D2, V0.D2
    VMOV  V0.D[0], R5                // R5 = sum
    ANDS  $3, R2
    BEQ   dot_neon_done

dot_neon_scalar:
    MOVW.P 4(R0), R6
    MOVW.P 4(R1), R7
    MADD R7, R5, R6, R5              // R5 += R6 * R7
    SUBS $1, R2
    BNE  dot_neon_scalar

dot_neon_done:
    MOVD R5, ret+48(FP)
    RET

// func shiftRightNEON(dst, a []int32, bias int32, shift int)
// dst[i] = (a[i] + bias) >> shift for len(dst) elements, the addition wrapping; a must
// be at least as long. SSHL by a negative count is an arithmetic right shift. SRSHL would
// round by itself, but it does not wrap the addition.
TEXT ·shiftRightNEON(SB), NOSPLIT, $0-64
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R2
    MOVD a_base+24(FP), R1
    MOVW bias+48(FP), R3
    MOVD shift+56(FP), R4
    VDUP R3, V16.S4
    NEG  R4, R5
    VDUP R5, V17.S4                  // -shift in every lane
    SUBS $8, R2
    BLT  shift_neon_block4

shift_neon_loop8:
    VLD1.P 32(R1), [V0.S4, V1.S4]
    VADD V16.S4, V0.S4, V0.S4
    VADD V16.S4, V1.S4, V1.S4
    WORD $0x4EB14400                 // SSHL V0.4S, V0.4S, V17.4S
    WORD $0x4EB14421                 // SSHL V1.4S, V1.4S, V17.4S
    VST1.P [V0.S4, V1.S4], 32(R0)
    SUBS $8, R2
    BGE  shift_neon_loop8

shift_neon_block4:
    TBZ  $2, R2, shift_neon_tail     // R2 = n % 8 - 8: its low three bits are n % 8
    VLD1.P 16(R1), [V0.S4]
    VADD V16.S4, V0.S4, V0.S4
    WORD $0x4EB14400                 // SSHL V0.4S, V0.4S, V17.4S
    VST1.P [V0.S4], 16(R0)

shift_neon_tail:
    ANDS $3, R2
    BEQ  shift_neon_done

shift_neon_scalar:
    MOVW.P 4(R1), R5
    ADDW R3, R5
    ASRW R4, R5, R5
    MOVW.P R5, 4(R0)
    SUBS $1, R2
    BNE  shift_neon_scalar

shift_neon_done:
    RET

// func sumAbsShiftedNEON(a []int32, shift int) int32
// Wrapping sum of |a[i] >> shift|. ABS leaves MinInt32 as it is, which is its magnitude
// modulo 2^32.
TEXT ·sumAbsShiftedNEON(SB), NOSPLIT, $0-36
    MOVD a_base+0(FP), R1
    MOVD a_len+8(FP), R2
    MOVD shift+24(FP), R4
    NEG  R4, R5
    VDUP R5, V17.S4                  // -shift in every lane
    VEOR V16.B16, V16.B16, V16.B16
    SUBS $16, R2
    BLT  sumabs_neon_block4
    VEOR V18.B16, V18.B16, V18.B16
    VEOR V19.B16, V19.B16, V19.B16
    VEOR V20.B16, V20.B16, V20.B16

sumabs_neon_loop16:
    VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
    WORD $0x4EB14400                 // SSHL V0.4S, V0.4S, V17.4S
    WORD $0x4EB14421                 // SSHL V1.4S, V1.4S, V17.4S
    WORD $0x4EB14442                 // SSHL V2.4S, V2.4S, V17.4S
    WORD $0x4EB14463                 // SSHL V3.4S, V3.4S, V17.4S
    WORD $0x4EA0B800                 // ABS V0.4S, V0.4S
    WORD $0x4EA0B821                 // ABS V1.4S, V1.4S
    WORD $0x4EA0B842                 // ABS V2.4S, V2.4S
    WORD $0x4EA0B863                 // ABS V3.4S, V3.4S
    VADD V0.S4, V16.S4, V16.S4
    VADD V1.S4, V18.S4, V18.S4
    VADD V2.S4, V19.S4, V19.S4
    VADD V3.S4, V20.S4, V20.S4
    SUBS $16, R2
    BGE  sumabs_neon_loop16
    VADD V18.S4, V16.S4, V16.S4
    VADD V20.S4, V19.S4, V19.S4
    VADD V19.S4, V16.S4, V16.S4

sumabs_neon_block4:
    ADDS $12, R2                     // R2 = n % 16 - 4
    BLT  sumabs_neon_reduce

sumabs_neon_loop4:
    VLD1.P 16(R1), [V0.S4]
    WORD $0x4EB14400                 // SSHL V0.4S, V0.4S, V17.4S
    WORD $0x4EA0B800                 // ABS V0.4S, V0.4S
    VADD V0.S4, V16.S4, V16.S4
    SUBS $4, R2
    BGE  sumabs_neon_loop4

sumabs_neon_reduce:
    VADDV V16.S4, V16
    FMOVS F16, R5
    ANDS $3, R2
    BEQ  sumabs_neon_done

sumabs_neon_scalar:
    MOVW.P 4(R1), R6
    ASRW R4, R6, R6
    CMPW $0, R6
    CNEGW LT, R6, R6                 // wraps at MinInt32
    ADDW R6, R5
    SUBS $1, R2
    BNE  sumabs_neon_scalar

sumabs_neon_done:
    MOVW R5, ret+32(FP)
    RET

// func clampNEON(dst, a []int32, minVal, maxVal int32)
// dst[i] = min(max(a[i], minVal), maxVal) for len(dst) elements; a must be at least as long. The
// maximum comes first, so a minVal above maxVal gives maxVal.
TEXT ·clampNEON(SB), NOSPLIT, $0-56
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R2
    MOVD a_base+24(FP), R1
    MOVW minVal+48(FP), R3
    MOVW maxVal+52(FP), R4
    VDUP R3, V16.S4
    VDUP R4, V17.S4
    SUBS $8, R2
    BLT  clamp_neon_block4

clamp_neon_loop8:
    VLD1.P 32(R1), [V0.S4, V1.S4]
    WORD $0x4EB06400                 // SMAX V0.4S, V0.4S, V16.4S
    WORD $0x4EB06421                 // SMAX V1.4S, V1.4S, V16.4S
    WORD $0x4EB16C00                 // SMIN V0.4S, V0.4S, V17.4S
    WORD $0x4EB16C21                 // SMIN V1.4S, V1.4S, V17.4S
    VST1.P [V0.S4, V1.S4], 32(R0)
    SUBS $8, R2
    BGE  clamp_neon_loop8

clamp_neon_block4:
    TBZ  $2, R2, clamp_neon_tail     // R2 = n % 8 - 8: its low three bits are n % 8
    VLD1.P 16(R1), [V0.S4]
    WORD $0x4EB06400                 // SMAX V0.4S, V0.4S, V16.4S
    WORD $0x4EB16C00                 // SMIN V0.4S, V0.4S, V17.4S
    VST1.P [V0.S4], 16(R0)

clamp_neon_tail:
    ANDS $3, R2
    BEQ  clamp_neon_done

clamp_neon_scalar:
    FMOVS.P 4(R1), F0                // the other lanes are not stored
    WORD $0x4EB06400                 // SMAX V0.4S, V0.4S, V16.4S
    WORD $0x4EB16C00                 // SMIN V0.4S, V0.4S, V17.4S
    FMOVS.P F0, 4(R0)
    SUBS $1, R2
    BNE  clamp_neon_scalar

clamp_neon_done:
    RET

// int32 samples to and from little-endian PCM bytes, one channel or two (NEON). This holds for
// all kernels with Int16LE or Int24LE in their name.
//
// They work in blocks of 8 frames, a frame being one sample of each channel. The last block
// ends at the last frame and overlaps the one before it when the length is not a multiple of
// 8, so there is no scalar tail. The kernels for one channel and the saturating ones take 4 to 7
// frames as two blocks of 4, the second of which ends at the last frame. A kernel called with
// fewer frames than that, or fewer than 8 in the others, returns without a load or a store. The first []int32 argument gives the number of frames. b has to
// hold as many samples, and dst or src the bytes of all frames.

// func interleave2Int16LENEON(dst []byte, a, b []int32)
// Writes the low 16 bits of a[i] and of b[i] to dst[4*i:]. TRN1 on halfwords takes the even
// ones of both sources in turn, and those are the low halves of the 32-bit lanes.
TEXT ·interleave2Int16LENEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD a_base+24(FP), R1
    MOVD a_len+32(FP), R3
    MOVD b_base+48(FP), R2
    CMP  $8, R3
    BLT  int16le_neon_done
    SUBS $16, R3
    BLT  int16le_neon_block8

int16le_neon_loop16:
    FLDPQ (R1), (F0, F1)
    FLDPQ 32(R1), (F2, F3)
    FLDPQ (R2), (F4, F5)
    FLDPQ 32(R2), (F6, F7)
    ADD  $64, R1
    ADD  $64, R2
    VTRN1 V4.H8, V0.H8, V0.H8        // a0 b0 a1 b1 ...
    VTRN1 V5.H8, V1.H8, V1.H8
    VTRN1 V6.H8, V2.H8, V2.H8
    VTRN1 V7.H8, V3.H8, V3.H8
    FSTPQ (F0, F1), (R0)
    FSTPQ (F2, F3), 32(R0)
    ADD  $64, R0
    SUBS $16, R3
    BGE  int16le_neon_loop16

int16le_neon_block8:
    TBZ  $3, R3, int16le_neon_last8  // R3 = n % 16 - 16: its low four bits are n % 16
    FLDPQ.P 32(R1), (F0, F1)
    FLDPQ.P 32(R2), (F4, F5)
    VTRN1 V4.H8, V0.H8, V0.H8
    VTRN1 V5.H8, V1.H8, V1.H8
    FSTPQ.P (F0, F1), 32(R0)

int16le_neon_last8:
    ANDS $7, R3
    BEQ  int16le_neon_done
    ADD  R3<<2, R1, R1               // step to the end of the slices
    ADD  R3<<2, R2, R2
    ADD  R3<<2, R0, R0
    FLDPQ -32(R1), (F0, F1)
    FLDPQ -32(R2), (F4, F5)
    VTRN1 V4.H8, V0.H8, V0.H8
    VTRN1 V5.H8, V1.H8, V1.H8
    FSTPQ (F0, F1), -32(R0)

int16le_neon_done:
    RET

// Byte indexes for interleave2Int24LENEON. A block of 8 frames is 48 bytes, or three
// registers: the first takes its bytes from samples 0 to 2, the second from 2 to 5 and the
// third from 5 to 7. Each TBL reads a register pair with four samples of a in the first
// register and the same four of b in the second.
DATA int24le_tbl<>+0(SB)/8, $0x0504121110020100   // samples 0 to 3
DATA int24le_tbl<>+8(SB)/8, $0x180a090816151406
DATA int24le_tbl<>+16(SB)/8, $0x1615140605041211  // samples 2 to 5
DATA int24le_tbl<>+24(SB)/8, $0x0d0c1a19180a0908
DATA int24le_tbl<>+32(SB)/8, $0x180a090816151406  // samples 4 to 7
DATA int24le_tbl<>+40(SB)/8, $0x1e1d1c0e0d0c1a19
GLOBL int24le_tbl<>(SB), RODATA|NOPTR, $48

// func interleave2Int24LENEON(dst []byte, a, b []int32)
// Writes the low 24 bits of a[i] and of b[i] to dst[6*i:]. The stores of a block touch nothing
// past it. An ST3 of three byte planes writes the same bytes and is slower on a Cortex-A76.
TEXT ·interleave2Int24LENEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD a_base+24(FP), R1
    MOVD a_len+32(FP), R3
    MOVD b_base+48(FP), R2
    SUBS $8, R3
    BLT  int24le_neon_done
    MOVD $int24le_tbl<>(SB), R4
    VLD1 (R4), [V16.B16, V17.B16, V18.B16]

int24le_neon_loop8:
    FMOVQ 8(R1), F4                  // a[2:6]
    FMOVQ 8(R2), F5                  // b[2:6]
    FLDPQ (R1), (F0, F2)
    FLDPQ (R2), (F1, F3)
    ADD  $32, R1
    ADD  $32, R2
    VTBL V16.B16, [V0.B16, V1.B16], V0.B16
    VTBL V17.B16, [V4.B16, V5.B16], V1.B16
    VTBL V18.B16, [V2.B16, V3.B16], V2.B16
    FSTPQ (F0, F1), (R0)
    FMOVQ F2, 32(R0)
    ADD  $48, R0
    SUBS $8, R3
    BGE  int24le_neon_loop8

    CMN  $8, R3                      // R3 = n % 8 - 8
    BEQ  int24le_neon_done
    ADD  R3<<2, R1, R1               // step back to the last 8 frames
    ADD  R3<<2, R2, R2
    ADD  R3<<2, R0, R0
    ADD  R3<<1, R0, R0
    MOVD ZR, R3
    B    int24le_neon_loop8

int24le_neon_done:
    RET

// func shiftLeftNEON(dst, a []int32, shift int)
// dst[i] = a[i] << shift for len(dst) elements; a must be at least as long.
TEXT ·shiftLeftNEON(SB), NOSPLIT, $0-56
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R2
    MOVD a_base+24(FP), R1
    MOVD shift+48(FP), R4
    VDUP R4, V17.S4
    SUBS $16, R2
    BLT  left_neon_block8

left_neon_loop16:
    FLDPQ (R1), (F0, F1)
    FLDPQ 32(R1), (F2, F3)
    ADD  $64, R1
    WORD $0x6EB14400                 // USHL V0.4S, V0.4S, V17.4S
    WORD $0x6EB14421                 // USHL V1.4S, V1.4S, V17.4S
    WORD $0x6EB14442                 // USHL V2.4S, V2.4S, V17.4S
    WORD $0x6EB14463                 // USHL V3.4S, V3.4S, V17.4S
    FSTPQ (F0, F1), (R0)
    FSTPQ (F2, F3), 32(R0)
    ADD  $64, R0
    SUBS $16, R2
    BGE  left_neon_loop16

left_neon_block8:
    TBZ  $3, R2, left_neon_block4    // R2 = n % 16 - 16: its low four bits are n % 16
    FLDPQ.P 32(R1), (F0, F1)
    WORD $0x6EB14400                 // USHL V0.4S, V0.4S, V17.4S
    WORD $0x6EB14421                 // USHL V1.4S, V1.4S, V17.4S
    FSTPQ.P (F0, F1), 32(R0)

left_neon_block4:
    TBZ  $2, R2, left_neon_tail
    FMOVQ.P 16(R1), F0
    WORD $0x6EB14400                 // USHL V0.4S, V0.4S, V17.4S
    FMOVQ.P F0, 16(R0)

left_neon_tail:
    ANDS $3, R2
    BEQ  left_neon_done

left_neon_scalar:
    MOVW.P 4(R1), R5
    LSLW R4, R5, R5
    MOVW.P R5, 4(R0)
    SUBS $1, R2
    BNE  left_neon_scalar

left_neon_done:
    RET

// func packInt16LENEON(dst []byte, a []int32)
// Writes the low 16 bits of a[i] to dst[2*i:]. UZP1 on halfwords keeps the even ones, which are
// the low halves of the 32-bit lanes.
TEXT ·packInt16LENEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD a_base+24(FP), R1
    MOVD a_len+32(FP), R3
    CMP  $8, R3
    BLT  pack16_neon_halves
    SUBS $32, R3
    BLT  pack16_neon_tail

pack16_neon_loop32:
    FLDPQ (R1), (F0, F1)
    FLDPQ 32(R1), (F2, F3)
    VUZP1 V1.H8, V0.H8, V0.H8
    VUZP1 V3.H8, V2.H8, V1.H8
    FSTPQ (F0, F1), (R0)
    FLDPQ 64(R1), (F4, F5)
    FLDPQ 96(R1), (F6, F7)
    ADD  $128, R1
    VUZP1 V5.H8, V4.H8, V4.H8
    VUZP1 V7.H8, V6.H8, V5.H8
    SUBS $32, R3
    FSTPQ (F4, F5), 32(R0)
    ADD  $64, R0
    BGE  pack16_neon_loop32

pack16_neon_tail:
    ADDS $24, R3                     // n % 32 - 8
    BLT  pack16_neon_last8

pack16_neon_loop8:
    FLDPQ.P 32(R1), (F0, F1)
    VUZP1 V1.H8, V0.H8, V0.H8
    SUBS $8, R3
    FMOVQ.P F0, 16(R0)
    BGE  pack16_neon_loop8

pack16_neon_last8:
    ANDS $7, R3
    BEQ  pack16_neon_done
    ADD  R3<<2, R1, R1               // step to the end of the slices
    ADD  R3<<1, R0, R0
    FLDPQ -32(R1), (F0, F1)
    VUZP1 V1.H8, V0.H8, V0.H8
    FMOVQ F0, -16(R0)

pack16_neon_done:
    RET

pack16_neon_halves:
    SUBS $4, R3                      // 4 to 7 frames: the first 4 and the last 4
    BLT  pack16_neon_done
    ADD  R3<<2, R1, R5
    ADD  R3<<1, R0, R4
    FMOVQ (R1), F0
    FMOVQ (R5), F1
    VUZP1 V1.H8, V0.H8, V0.H8
    FMOVD F0, (R0)
    VST1 V0.D[1], (R4)
    RET

// Byte indexes for packInt24LENEON. 16 samples are 48 bytes, or three registers: the first
// takes its bytes from samples 0 to 5, the second from 5 to 10 and the third from 10 to 15.
// Each TBL reads the two registers that hold those samples.
DATA pack24_tbl<>+0(SB)/8, $0x0908060504020100
DATA pack24_tbl<>+8(SB)/8, $0x141211100e0d0c0a
DATA pack24_tbl<>+16(SB)/8, $0x0e0d0c0a09080605
DATA pack24_tbl<>+24(SB)/8, $0x1918161514121110
DATA pack24_tbl<>+32(SB)/8, $0x141211100e0d0c0a
DATA pack24_tbl<>+40(SB)/8, $0x1e1d1c1a19181615
GLOBL pack24_tbl<>(SB), RODATA|NOPTR, $48

// func packInt24LENEON(dst []byte, a []int32)
// Writes the low 24 bits of a[i] to dst[3*i:].
TEXT ·packInt24LENEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD a_base+24(FP), R1
    MOVD a_len+32(FP), R3
    MOVD $pack24_tbl<>(SB), R4
    VLD1 (R4), [V16.B16, V17.B16, V18.B16]
    CMP  $8, R3
    BLT  pack24_neon_halves
    SUBS $16, R3
    BLT  pack24_neon_tail

pack24_neon_loop16:
    FLDPQ (R1), (F0, F1)
    FLDPQ 32(R1), (F2, F3)
    ADD  $64, R1
    VTBL V16.B16, [V0.B16, V1.B16], V4.B16
    VTBL V17.B16, [V1.B16, V2.B16], V5.B16
    VTBL V18.B16, [V2.B16, V3.B16], V6.B16
    SUBS $16, R3
    FSTPQ (F4, F5), (R0)
    FMOVQ F6, 32(R0)
    ADD  $48, R0
    BGE  pack24_neon_loop16

pack24_neon_tail:
    ADDS $8, R3                      // n % 16 - 8
    BLT  pack24_neon_last8

pack24_neon_block8:
    FLDPQ.P 32(R1), (F0, F1)
    VTBL V16.B16, [V0.B16, V1.B16], V4.B16
    VTBL V17.B8, [V1.B16], V5.B8     // samples 5 to 7, whose bytes are all in V1
    FMOVQ F4, (R0)
    FMOVD F5, 16(R0)
    ADD  $24, R0
    SUB  $8, R3

pack24_neon_last8:
    CMN  $8, R3                      // R3 = n % 8 - 8
    BEQ  pack24_neon_done
    ADD  R3<<2, R1, R1               // step back to the last 8 samples
    ADD  R3<<1, R0, R0
    ADD  R3, R0, R0
    MOVD ZR, R3
    B    pack24_neon_block8

pack24_neon_done:
    RET

pack24_neon_halves:
    SUBS $4, R3                      // 4 to 7 frames: the first 4 and the last 4
    BLT  pack24_neon_done
    ADD  R3<<2, R1, R5
    ADD  R3<<1, R0, R4
    ADD  R3, R4, R4
    FMOVQ (R1), F0
    FMOVQ (R5), F1
    VTBL V16.B16, [V0.B16], V4.B16   // 12 bytes
    VTBL V16.B16, [V1.B16], V5.B16
    VEXT $8, V4.B16, V4.B16, V6.B16
    VEXT $8, V5.B16, V5.B16, V7.B16
    FMOVD F4, (R0)
    FMOVS F6, 8(R0)
    FMOVD F5, (R4)
    FMOVS F7, 8(R4)
    RET

// func unpackInt16LENEON(dst []int32, src []byte)
// Sets dst[i] to the int16 at src[2*i:]. SADDL with zero sign-extends as SXTL does, but a
// Cortex-A76 runs it on both vector pipes and shifts on one.
TEXT ·unpackInt16LENEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD src_base+24(FP), R1
    VEOR V31.B16, V31.B16, V31.B16
    CMP  $8, R3
    BLT  unpack16_neon_halves
    SUBS $16, R3
    BLT  unpack16_neon_block8

unpack16_neon_loop16:
    FLDPQ.P 32(R1), (F0, F1)
    WORD $0x0E7F0002                 // SADDL V2.4S, V0.4H, V31.4H
    WORD $0x4E7F0003                 // SADDL2 V3.4S, V0.8H, V31.8H
    WORD $0x0E7F0024                 // SADDL V4.4S, V1.4H, V31.4H
    WORD $0x4E7F0025                 // SADDL2 V5.4S, V1.8H, V31.8H
    SUBS $16, R3
    FSTPQ (F2, F3), (R0)
    FSTPQ (F4, F5), 32(R0)
    ADD  $64, R0
    BGE  unpack16_neon_loop16

unpack16_neon_block8:
    TBZ  $3, R3, unpack16_neon_last8 // R3 = n % 16 - 16: its low four bits are n % 16
    FMOVQ.P 16(R1), F0
    WORD $0x0E7F0002                 // SADDL V2.4S, V0.4H, V31.4H
    WORD $0x4E7F0003                 // SADDL2 V3.4S, V0.8H, V31.8H
    FSTPQ.P (F2, F3), 32(R0)

unpack16_neon_last8:
    ANDS $7, R3
    BEQ  unpack16_neon_done
    ADD  R3<<1, R1, R1               // step to the end of the slices
    ADD  R3<<2, R0, R0
    FMOVQ -16(R1), F0
    WORD $0x0E7F0002                 // SADDL V2.4S, V0.4H, V31.4H
    WORD $0x4E7F0003                 // SADDL2 V3.4S, V0.8H, V31.8H
    FSTPQ (F2, F3), -32(R0)

unpack16_neon_done:
    RET

unpack16_neon_halves:
    SUBS $4, R3                      // 4 to 7 frames: the first 4 and the last 4
    BLT  unpack16_neon_done
    ADD  R3<<1, R1, R5
    ADD  R3<<2, R0, R4
    FMOVD (R1), F0
    FMOVD (R5), F1
    WORD $0x0E7F0002                 // SADDL V2.4S, V0.4H, V31.4H
    WORD $0x0E7F0024                 // SADDL V4.4S, V1.4H, V31.4H
    FMOVQ F2, (R0)
    FMOVQ F4, (R4)
    RET

// Byte indexes for unpackInt24LENEON. Each puts four samples into the top three bytes of their
// lanes, and an arithmetic shift by 8 brings them down with their sign. The first is for samples
// that start at byte 0 of a load. The second is for a load from 4 bytes before its samples, which
// keeps the load inside the block.
DATA unpack24_tbl<>+0(SB)/8, $0x0504038002010080
DATA unpack24_tbl<>+8(SB)/8, $0x0b0a098008070680
DATA unpack24_tbl<>+16(SB)/8, $0x0908078006050480
DATA unpack24_tbl<>+24(SB)/8, $0x0f0e0d800c0b0a80
GLOBL unpack24_tbl<>(SB), RODATA|NOPTR, $32

// func unpackInt24LENEON(dst []int32, src []byte)
// Sets dst[i] to the 24-bit integer at src[3*i:].
TEXT ·unpackInt24LENEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD src_base+24(FP), R1
    MOVD $unpack24_tbl<>(SB), R4
    VLD1 (R4), [V16.B16, V17.B16]
    CMP  $8, R3
    BLT  unpack24_neon_halves
    SUBS $16, R3
    BLT  unpack24_neon_tail

unpack24_neon_loop16:
    FMOVQ (R1), F0
    FMOVQ 8(R1), F1
    FMOVQ 24(R1), F2
    FMOVQ 32(R1), F3
    ADD  $48, R1
    VTBL V16.B16, [V0.B16], V4.B16
    VTBL V17.B16, [V1.B16], V5.B16
    VTBL V16.B16, [V2.B16], V6.B16
    VTBL V17.B16, [V3.B16], V7.B16
    WORD $0x4F380484                 // SSHR V4.4S, V4.4S, #8
    WORD $0x4F3804A5                 // SSHR V5.4S, V5.4S, #8
    WORD $0x4F3804C6                 // SSHR V6.4S, V6.4S, #8
    WORD $0x4F3804E7                 // SSHR V7.4S, V7.4S, #8
    SUBS $16, R3
    FSTPQ (F4, F5), (R0)
    FSTPQ (F6, F7), 32(R0)
    ADD  $64, R0
    BGE  unpack24_neon_loop16

unpack24_neon_tail:
    ADDS $8, R3                      // n % 16 - 8
    BLT  unpack24_neon_last8

unpack24_neon_block8:
    FMOVQ (R1), F0
    FMOVQ 8(R1), F1                  // samples 4 to 7
    ADD  $24, R1
    VTBL V16.B16, [V0.B16], V4.B16
    VTBL V17.B16, [V1.B16], V5.B16
    WORD $0x4F380484                 // SSHR V4.4S, V4.4S, #8
    WORD $0x4F3804A5                 // SSHR V5.4S, V5.4S, #8
    FSTPQ.P (F4, F5), 32(R0)
    SUB  $8, R3

unpack24_neon_last8:
    CMN  $8, R3                      // R3 = n % 8 - 8
    BEQ  unpack24_neon_done
    ADD  R3<<2, R0, R0               // step back to the last 8 samples
    ADD  R3<<1, R1, R1
    ADD  R3, R1, R1
    MOVD ZR, R3
    B    unpack24_neon_block8

unpack24_neon_done:
    RET

unpack24_neon_halves:
    SUBS $4, R3                      // 4 to 7 frames: the first 4 and the last 4
    BLT  unpack24_neon_done
    ADD  R3<<1, R1, R5
    ADD  R3, R5, R5
    ADD  R3<<2, R0, R4
    FMOVD.P 8(R1), F0
    FMOVD.P 8(R5), F1
    VLD1 (R1), V0.S[2]               // 12 bytes
    VLD1 (R5), V1.S[2]
    VTBL V16.B16, [V0.B16], V4.B16
    VTBL V16.B16, [V1.B16], V5.B16
    WORD $0x4F380484                 // SSHR V4.4S, V4.4S, #8
    WORD $0x4F3804A5                 // SSHR V5.4S, V5.4S, #8
    FMOVQ F4, (R0)
    FMOVQ F5, (R4)
    RET

// func deinterleave2Int16LENEON(a, b []int32, src []byte)
// Sets a[i] and b[i] to the two int16 values at src[4*i:]. b is the upper half of each lane. The
// lower halves are gathered in one register and widened as in unpackInt16LENEON.
TEXT ·deinterleave2Int16LENEON(SB), NOSPLIT, $0-72
    MOVD a_base+0(FP), R0
    MOVD a_len+8(FP), R3
    MOVD b_base+24(FP), R2
    MOVD src_base+48(FP), R1
    SUBS $8, R3
    BLT  deint16_neon_done
    VEOR V31.B16, V31.B16, V31.B16

deint16_neon_loop8:
    FLDPQ.P 32(R1), (F0, F1)
    VUZP1 V1.H8, V0.H8, V2.H8
    WORD $0x4F300406                 // SSHR V6.4S, V0.4S, #16
    WORD $0x4F300427                 // SSHR V7.4S, V1.4S, #16
    WORD $0x0E7F0044                 // SADDL V4.4S, V2.4H, V31.4H
    WORD $0x4E7F0045                 // SADDL2 V5.4S, V2.8H, V31.8H
    SUBS $8, R3
    FSTPQ.P (F4, F5), 32(R0)
    FSTPQ.P (F6, F7), 32(R2)
    BGE  deint16_neon_loop8

    CMN  $8, R3                      // R3 = n % 8 - 8
    BEQ  deint16_neon_done
    ADD  R3<<2, R0, R0               // step back to the last 8 frames
    ADD  R3<<2, R1, R1
    ADD  R3<<2, R2, R2
    MOVD ZR, R3
    B    deint16_neon_loop8

deint16_neon_done:
    RET

// Byte indexes for deinterleave2Int24LENEON, for the shift in unpackInt24LENEON. The first two
// take a and b of frames 0 to 3 from bytes 0 to 31 of a block, the other two those of frames 4
// to 7 from bytes 16 to 47.
DATA deint24_tbl<>+0(SB)/8, $0x0807068002010080
DATA deint24_tbl<>+8(SB)/8, $0x141312800e0d0c80
DATA deint24_tbl<>+16(SB)/8, $0x0b0a098005040380
DATA deint24_tbl<>+24(SB)/8, $0x1716158011100f80
DATA deint24_tbl<>+32(SB)/8, $0x100f0e800a090880
DATA deint24_tbl<>+40(SB)/8, $0x1c1b1a8016151480
DATA deint24_tbl<>+48(SB)/8, $0x131211800d0c0b80
DATA deint24_tbl<>+56(SB)/8, $0x1f1e1d8019181780
GLOBL deint24_tbl<>(SB), RODATA|NOPTR, $64

// func deinterleave2Int24LENEON(a, b []int32, src []byte)
// Sets a[i] and b[i] to the two 24-bit integers at src[6*i:].
TEXT ·deinterleave2Int24LENEON(SB), NOSPLIT, $0-72
    MOVD a_base+0(FP), R0
    MOVD a_len+8(FP), R3
    MOVD b_base+24(FP), R2
    MOVD src_base+48(FP), R1
    SUBS $8, R3
    BLT  deint24_neon_done
    MOVD $deint24_tbl<>(SB), R4
    VLD1 (R4), [V16.B16, V17.B16, V18.B16, V19.B16]

deint24_neon_loop8:
    FLDPQ (R1), (F0, F1)
    FMOVQ 32(R1), F2
    ADD  $48, R1
    VTBL V16.B16, [V0.B16, V1.B16], V4.B16
    VTBL V17.B16, [V0.B16, V1.B16], V6.B16
    VTBL V18.B16, [V1.B16, V2.B16], V5.B16
    VTBL V19.B16, [V1.B16, V2.B16], V7.B16
    WORD $0x4F380484                 // SSHR V4.4S, V4.4S, #8
    WORD $0x4F3804C6                 // SSHR V6.4S, V6.4S, #8
    WORD $0x4F3804A5                 // SSHR V5.4S, V5.4S, #8
    WORD $0x4F3804E7                 // SSHR V7.4S, V7.4S, #8
    SUBS $8, R3
    FSTPQ.P (F4, F5), 32(R0)
    FSTPQ.P (F6, F7), 32(R2)
    BGE  deint24_neon_loop8

    CMN  $8, R3                      // R3 = n % 8 - 8
    BEQ  deint24_neon_done
    ADD  R3<<2, R0, R0               // step back to the last 8 frames
    ADD  R3<<2, R2, R2
    ADD  R3<<2, R1, R1
    ADD  R3<<1, R1, R1
    MOVD ZR, R3
    B    deint24_neon_loop8

deint24_neon_done:
    RET

// The next two kernels shift a sample left by 16-shift, add 1<<15 and keep the upper halfword.
// Both steps saturate, and a sample that they limit is outside of the int16 range anyway. SQSHL by
// a negative count, for a shift above 16, is an arithmetic right shift. It drops only bits below
// the ones that the sum rounds, so the result is exact.

// func packInt16LESaturateNEON(dst []byte, a []int32, shift int)
// Writes a[i] / 2^shift, rounded and limited to the int16 range, to dst[2*i:].
TEXT ·packInt16LESaturateNEON(SB), NOSPLIT, $0-56
    MOVD dst_base+0(FP), R0
    MOVD a_base+24(FP), R1
    MOVD a_len+32(FP), R3
    MOVD shift+48(FP), R4
    MOVD $16, R5
    SUB  R4, R5, R5
    VDUP R5, V16.S4                  // 16 - shift in every lane
    MOVD $0x8000, R5
    VDUP R5, V17.S4
    SUBS $8, R3
    BLT  satpack16_neon_halves

satpack16_neon_loop8:
    FLDPQ.P 32(R1), (F0, F1)
    WORD $0x4EB04C00                 // SQSHL V0.4S, V0.4S, V16.4S
    WORD $0x4EB10C00                 // SQADD V0.4S, V0.4S, V17.4S
    WORD $0x4EB04C21                 // SQSHL V1.4S, V1.4S, V16.4S
    WORD $0x4EB10C21                 // SQADD V1.4S, V1.4S, V17.4S
    VUZP2 V1.H8, V0.H8, V0.H8        // the upper halves
    FMOVQ.P F0, 16(R0)
    SUBS $8, R3
    BGE  satpack16_neon_loop8

    CMN  $8, R3                      // R3 + 8 samples are left, 0 to 7
    BEQ  satpack16_neon_done
    ADD  R3<<2, R1, R1               // R3 is negative: step back to the last block
    ADD  R3<<1, R0, R0
    MOVD $0, R3
    B    satpack16_neon_loop8

satpack16_neon_done:
    RET

satpack16_neon_halves:
    ADDS $4, R3                      // 4 to 7 frames: the first 4 and the last 4
    BLT  satpack16_neon_done
    ADD  R3<<2, R1, R5
    ADD  R3<<1, R0, R4
    FMOVQ (R1), F0
    FMOVQ (R5), F1
    WORD $0x4EB04C00                 // SQSHL V0.4S, V0.4S, V16.4S
    WORD $0x4EB04C21                 // SQSHL V1.4S, V1.4S, V16.4S
    WORD $0x4EB10C00                 // SQADD V0.4S, V0.4S, V17.4S
    WORD $0x4EB10C21                 // SQADD V1.4S, V1.4S, V17.4S
    VUZP2 V1.H8, V0.H8, V0.H8
    FMOVD F0, (R0)
    VST1 V0.D[1], (R4)
    RET

// func interleave2Int16LESaturateNEON(dst []byte, a, b []int32, shift int)
// Writes a[i] and b[i], each one as packInt16LESaturateNEON does it, to dst[4*i:]. TRN2 on
// halfwords takes the odd ones of both sources in turn, and those are the upper halves. The order of
// the instructions keeps both vector pipes of a Cortex-A76 busy.
TEXT ·interleave2Int16LESaturateNEON(SB), NOSPLIT, $0-80
    MOVD dst_base+0(FP), R0
    MOVD a_base+24(FP), R1
    MOVD a_len+32(FP), R3
    MOVD b_base+48(FP), R2
    MOVD shift+72(FP), R4
    MOVD $16, R5
    SUB  R4, R5, R5
    VDUP R5, V16.S4                  // 16 - shift in every lane
    MOVD $0x8000, R5
    VDUP R5, V17.S4
    SUBS $8, R3
    BLT  satint16_neon_halves

satint16_neon_loop8:
    FLDPQ.P 32(R1), (F0, F1)
    WORD $0x4EB04C00                 // SQSHL V0.4S, V0.4S, V16.4S
    FLDPQ.P 32(R2), (F2, F3)
    WORD $0x4EB04C21                 // SQSHL V1.4S, V1.4S, V16.4S
    WORD $0x4EB10C00                 // SQADD V0.4S, V0.4S, V17.4S
    WORD $0x4EB04C63                 // SQSHL V3.4S, V3.4S, V16.4S
    WORD $0x4EB10C21                 // SQADD V1.4S, V1.4S, V17.4S
    WORD $0x4EB04C42                 // SQSHL V2.4S, V2.4S, V16.4S
    WORD $0x4EB10C42                 // SQADD V2.4S, V2.4S, V17.4S
    VTRN2 V2.H8, V0.H8, V0.H8        // a0 b0 a1 b1 ...
    WORD $0x4EB10C63                 // SQADD V3.4S, V3.4S, V17.4S
    VTRN2 V3.H8, V1.H8, V1.H8
    FSTPQ.P (F0, F1), 32(R0)
    SUBS $8, R3
    BGE  satint16_neon_loop8

    CMN  $8, R3                      // R3 + 8 frames are left, 0 to 7
    BEQ  satint16_neon_done
    ADD  R3<<2, R1, R1               // R3 is negative: step back to the last block
    ADD  R3<<2, R2, R2
    ADD  R3<<2, R0, R0
    MOVD $0, R3
    B    satint16_neon_loop8

satint16_neon_done:
    RET

satint16_neon_halves:
    ADDS $4, R3                      // 4 to 7 frames: the first 4 and the last 4
    BLT  satint16_neon_done
    ADD  R3<<2, R1, R5
    ADD  R3<<2, R2, R6
    ADD  R3<<2, R0, R4
    FMOVQ (R1), F0
    FMOVQ (R5), F1
    FMOVQ (R2), F2
    FMOVQ (R6), F3
    WORD $0x4EB04C00                 // SQSHL V0.4S, V0.4S, V16.4S
    WORD $0x4EB04C21                 // SQSHL V1.4S, V1.4S, V16.4S
    WORD $0x4EB04C42                 // SQSHL V2.4S, V2.4S, V16.4S
    WORD $0x4EB04C63                 // SQSHL V3.4S, V3.4S, V16.4S
    WORD $0x4EB10C00                 // SQADD V0.4S, V0.4S, V17.4S
    WORD $0x4EB10C21                 // SQADD V1.4S, V1.4S, V17.4S
    WORD $0x4EB10C42                 // SQADD V2.4S, V2.4S, V17.4S
    WORD $0x4EB10C63                 // SQADD V3.4S, V3.4S, V17.4S
    VTRN2 V2.H8, V0.H8, V0.H8
    VTRN2 V3.H8, V1.H8, V1.H8
    FMOVQ F0, (R0)
    FMOVQ F1, (R4)
    RET

// The byte indexes that reverse four 32-bit lanes.
DATA window_rev<>+0(SB)/8, $0x0b0a09080f0e0d0c
DATA window_rev<>+8(SB)/8, $0x0302010007060504
GLOBL window_rev<>(SB), RODATA|NOPTR, $16

// func windowOverlapAddQ31NEON(dst, a, b, w []int32)
// For i in [0, n) and j = 2*n-1-i, n = len(a):
//     dst[i] = r(a[i]*w[j] - b[n-1-i]*w[i])
//     dst[j] = r(a[i]*w[i] + b[n-1-i]*w[j])
// with r(p) = int32((p + 1<<30) >> 31). RADDHN of a sum with itself gives that: it computes
// (2*p + 1<<31) >> 32, and the bit that 2*p loses is not part of the result.
//
// One pointer into a, one into w and one into dst go up from the start, the others go down from the
// end. When n is not a multiple of 4, the loop runs once more for the last 4 values of i. That
// writes some elements of dst again, with the same values. A kernel called with n < 4 returns
// without a load or a store.
//
// The loop is bound by the 8 long multiplications, for which a Cortex-A76 has one pipe. The order of
// the instructions keeps the others off that pipe.
TEXT ·windowOverlapAddQ31NEON(SB), NOSPLIT, $0-96
    MOVD dst_base+0(FP), R0
    MOVD a_base+24(FP), R1
    MOVD a_len+32(FP), R4
    MOVD b_base+48(FP), R2
    MOVD w_base+72(FP), R3
    SUBS $4, R4
    BLT  window_neon_done
    ADD  R4<<2, R2, R2               // the last 4 elements of b, of w and of dst
    ADD  R4<<3, R3, R6
    ADD  $16, R6
    ADD  R4<<3, R0, R5
    ADD  $16, R5
    MOVD $window_rev<>(SB), R7
    VLD1 (R7), [V16.B16]

window_neon_loop4:
    FMOVQ.P -16(R6), F3
    FMOVQ.P 16(R1), F0               // a[i]
    FMOVQ.P -16(R2), F1
    FMOVQ.P 16(R3), F2               // w[i]
    WORD $0x0EA2C006                 // SMULL V6.2D, V0.2S, V2.2S
    VTBL V16.B16, [V3.B16], V3.B16   // w[2n-1-i]
    WORD $0x4EA3C005                 // SMULL2 V5.2D, V0.4S, V3.4S
    VTBL V16.B16, [V1.B16], V1.B16   // b[n-1-i]
    WORD $0x4EA2C007                 // SMULL2 V7.2D, V0.4S, V2.4S
    WORD $0x4EA38027                 // SMLAL2 V7.2D, V1.4S, V3.4S
    WORD $0x0EA3C004                 // SMULL V4.2D, V0.2S, V3.2S
    WORD $0x2EA740E7                 // RADDHN V7.2S, V7.2D, V7.2D
    WORD $0x4EA2A025                 // SMLSL2 V5.2D, V1.4S, V2.4S
    WORD $0x0EA2A024                 // SMLSL V4.2D, V1.2S, V2.2S
    WORD $0x2EA44084                 // RADDHN V4.2S, V4.2D, V4.2D
    WORD $0x6EA540A4                 // RADDHN2 V4.4S, V5.2D, V5.2D
    FMOVQ.P F4, 16(R0)
    WORD $0x0EA38026                 // SMLAL V6.2D, V1.2S, V3.2S
    WORD $0x6EA640C7                 // RADDHN2 V7.4S, V6.2D, V6.2D
    VREV64 V7.S4, V7.S4              // the halves are swapped already
    FMOVQ.P F7, -16(R5)
    SUBS $4, R4
    BGE  window_neon_loop4

    CMN  $4, R4                      // R4 + 4 values of i are left, 0 to 3
    BEQ  window_neon_done
    ADD  R4<<2, R1, R1               // R4 is negative: every pointer steps back to the last block
    ADD  R4<<2, R3, R3
    ADD  R4<<2, R0, R0
    SUB  R4<<2, R2, R2
    SUB  R4<<2, R6, R6
    SUB  R4<<2, R5, R5
    MOVD $0, R4
    B    window_neon_loop4

window_neon_done:
    RET
