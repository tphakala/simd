//go:build arm64

#include "textflag.h"

// Fixed-point complex arithmetic kernels (NEON / ASIMD).
//
// Add and Sub are flat wrapping int32 lane ops (ADD / SUB .4S), 4 int32 per iteration
// with a scalar tail. MulByScalar is i32 ScaleQ15 applied in place over the flat lane
// view. Mul and MulConj are the C_MUL / conjugated complex multiply, deinterleaved with
// LD2 and re-interleaved with ST2. dst may alias a exactly: each block reads its whole a
// and tw block before it stores dst.
//
// S_MUL(x, c) is SQDMULH(x, c<<16): the doubled product 2*x*c<<16 has x*c >> 15 in its high
// half, truncated. The instruction saturates for x = MinInt32 and c = -32768 alone, where
// S_MUL wraps. Mul, MulConj and MulByScalar send a -32768 to their scalar loops, which
// multiply in 64 bits and keep the low 32, so they wrap.
//
// SQDMULH and XTN are WORDs: the assembler of Go 1.26 has no mnemonic for them. Add and
// Sub pin ADD/SUB .4S as WORDs too (matching i32). Each has the decoded GNU form in its
// trailing comment, cross-checked against golang.org/x/arch/arm64asm by
// TestArm64WordEncodings.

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

// func mulByScalarNEON(a []int32, s int16)
// The kernel of i32 scaleQ15NEON in place. A scale of -32768 runs in the scalar loop alone.
// The pointers move by ADD and not by post-increment: a Cortex-A72 mispredicts the branch of
// a shorter loop in every call that makes two passes.
TEXT ·mulByScalarNEON(SB), NOSPLIT, $0-26
    MOVD a_base+0(FP), R0
    MOVD R0, R1                      // R1 loads, R0 stores
    MOVD a_len+8(FP), R3
    MOVH s+24(FP), R2                // int64(s), also for the scalar loop
    CMNW $32768, R2
    BEQ  mulbyscalar_neon_tail
    LSLW $16, R2, R4
    VDUP R4, V1.S4
    SUBS $8, R3
    BLT  mulbyscalar_neon_block4

mulbyscalar_neon_loop8:
    VLD1 (R1), [V2.S4, V3.S4]
    ADD  $32, R1
    WORD $0x4EA1B442                 // SQDMULH V2.4S, V2.4S, V1.4S
    WORD $0x4EA1B463                 // SQDMULH V3.4S, V3.4S, V1.4S
    VST1 [V2.S4, V3.S4], (R0)
    ADD  $32, R0
    SUBS $8, R3
    BGE  mulbyscalar_neon_loop8

mulbyscalar_neon_block4:
    TBZ  $2, R3, mulbyscalar_neon_rest // R3 = n % 8 - 8: its low three bits are n % 8
    VLD1.P 16(R1), [V2.S4]
    WORD $0x4EA1B442                 // SQDMULH V2.4S, V2.4S, V1.4S
    VST1.P [V2.S4], 16(R0)

mulbyscalar_neon_rest:
    AND  $3, R3

mulbyscalar_neon_tail:
    CBZ  R3, mulbyscalar_neon_done

mulbyscalar_neon_scalar:
    MOVW.P 4(R1), R5                 // a[i], sign-extended
    MUL  R2, R5, R5                  // s * a[i] (64-bit, |p| <= 2^46)
    ASR  $15, R5, R5
    MOVW.P R5, 4(R0)                 // low 32 bits: wraps like int32()
    SUB  $1, R3
    CBNZ R3, mulbyscalar_neon_scalar

mulbyscalar_neon_done:
    RET

// TWMASK puts the mask of QMUL in V29. Clobbers R5.
#define TWMASK \
    MOVD $0xFFFF0000, R5 \
    VDUP R5, V29.S4

// QMUL forms the four S_MUL products of the data V0 (re), V1 (im) and the four twiddles
// loaded to V2 as they lie in memory, re | im<<16 in each word: V4 = rr, V5 = ii, V6 = ri,
// V7 = ir. V29 holds 0xFFFF0000 in each word. Clobbers V2, V3.
#define QMUL \
    VSHL $16, V2.S4, V3.S4 \
    VAND V29.B16, V2.B16, V2.B16 \
    WORD $0x4EA3B404 \ // SQDMULH V4.4S, V0.4S, V3.4S
    WORD $0x4EA2B425 \ // SQDMULH V5.4S, V1.4S, V2.4S
    WORD $0x4EA2B406 \ // SQDMULH V6.4S, V0.4S, V2.4S
    WORD $0x4EA3B427 // SQDMULH V7.4S, V1.4S, V3.4S

#define RE(dst) VSUB V5.S4, V4.S4, dst.S4
#define IM(dst) VADD V7.S4, V6.S4, dst.S4

// TWLOAD loads the four twiddles at R2 to V2 as QMUL takes them, or leaves through exact
// when one of their parts is -32768. V31 holds that value in each halfword; the narrowed
// comparison leaves one byte per part in R4. R2 does not move, as the scalar loop reads the
// block again. Clobbers V3, R4.
#define TWLOAD(exact) \
    VLD1 (R2), [V2.H8] \
    VCMEQ V31.H8, V2.H8, V3.H8 \
    WORD $0x0E212863 \ // XTN V3.8B, V3.8H
    FMOVD F3, R4 \
    CBNZ R4, exact

// func mulNEON(dst, a []int32, tw []int16)
// C_MUL, 4 complex (8 int32) per pass. A block that has a -32768 goes through the scalar
// loop, and the vector loop resumes after it. The test comes before the block is read from
// a or stored, so dst may be a.
TEXT ·mulNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVD tw_base+48(FP), R2
    LSR  $1, R3                      // complex values left
    TWMASK
    MOVD $0x8000, R5
    VDUP R5, V31.H8
mul_neon_block:
    SUBS $4, R3
    BLT  mul_neon_tail
mul_neon_loop:
    TWLOAD(mul_neon_exact)
    ADD  $16, R2
    VLD2.P 32(R1), [V0.S4, V1.S4]
    QMUL
    RE(V16)
    IM(V17)
    VST2.P [V16.S4, V17.S4], 32(R0)
    SUBS $4, R3
    BGE  mul_neon_loop
mul_neon_tail:
    ADDS $4, R3, R4                  // 0 to 3 left; R3 stays negative
    BNE  mul_neon_scalar
    RET
mul_neon_exact:
    MOVD $4, R4
mul_neon_scalar:
    MOVW.P 4(R1), R5           // ar (sign-extended)
    MOVW.P 4(R1), R6           // ai
    MOVH.P 2(R2), R7           // br (sign-extended int16)
    MOVH.P 2(R2), R8           // bi
    MUL  R7, R5, R9            // ar*br
    ASR  $15, R9, R9           // prr
    MUL  R8, R6, R10           // ai*bi
    ASR  $15, R10, R10         // pii
    SUBW R10, R9, R11          // re = prr - pii (32-bit)
    MOVW.P R11, 4(R0)          // dst[2k] = re
    MUL  R8, R5, R12           // ar*bi
    ASR  $15, R12, R12         // pri
    MUL  R7, R6, R13           // ai*br
    ASR  $15, R13, R13         // pir
    ADDW R13, R12, R11         // im = pri + pir (32-bit)
    MOVW.P R11, 4(R0)          // dst[2k+1] = im
    SUBS $1, R4
    BNE  mul_neon_scalar
    TBZ  $63, R3, mul_neon_block          // after the tail R3 is negative
    RET

// func mulConjNEON(dst, a []int32, tw []int16)
// The same four products as mulNEON, but the real combine adds (rr + ii) and the imaginary
// combine subtracts (ir - ri).
TEXT ·mulConjNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVD tw_base+48(FP), R2
    LSR  $1, R3                      // complex values left
    TWMASK
    MOVD $0x8000, R5
    VDUP R5, V31.H8
mulconj_neon_block:
    SUBS $4, R3
    BLT  mulconj_neon_tail
mulconj_neon_loop:
    TWLOAD(mulconj_neon_exact)
    ADD  $16, R2
    VLD2.P 32(R1), [V0.S4, V1.S4]
    QMUL
    VADD V5.S4, V4.S4, V16.S4        // re = rr + ii
    VSUB V6.S4, V7.S4, V17.S4        // im = ir - ri
    VST2.P [V16.S4, V17.S4], 32(R0)
    SUBS $4, R3
    BGE  mulconj_neon_loop
mulconj_neon_tail:
    ADDS $4, R3, R4                  // 0 to 3 left; R3 stays negative
    BNE  mulconj_neon_scalar
    RET
mulconj_neon_exact:
    MOVD $4, R4
mulconj_neon_scalar:
    MOVW.P 4(R1), R5           // ar
    MOVW.P 4(R1), R6           // ai
    MOVH.P 2(R2), R7           // br
    MOVH.P 2(R2), R8           // bi
    MUL  R7, R5, R9            // ar*br
    ASR  $15, R9, R9           // prr
    MUL  R8, R6, R10           // ai*bi
    ASR  $15, R10, R10         // pii
    ADDW R10, R9, R11          // re = prr + pii (32-bit)
    MOVW.P R11, 4(R0)          // dst[2k] = re
    MUL  R8, R5, R12           // ar*bi
    ASR  $15, R12, R12         // pri
    MUL  R7, R6, R13           // ai*br
    ASR  $15, R13, R13         // pir
    SUBW R12, R13, R11         // im = pir - pri (32-bit)
    MOVW.P R11, 4(R0)          // dst[2k+1] = im
    SUBS $1, R4
    BNE  mulconj_neon_scalar
    TBZ  $63, R3, mulconj_neon_block          // after the tail R3 is negative
    RET
