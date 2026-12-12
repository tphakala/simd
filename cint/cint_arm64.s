//go:build arm64

#include "textflag.h"

// Fixed-point complex arithmetic kernels (NEON / ASIMD).
//
// Add and Sub are flat wrapping int32 lane ops (ADD / SUB .4S), 4 int32 per
// iteration with a scalar tail. MulByScalar is the truncating Q15 scale-by-scalar
// (MULT16_32_Q15) applied in place over the flat lane view, reusing the i32
// ScaleQ15 widen-shift-narrow. Mul and MulConj are the C_MUL / conjugated complex
// multiply, deinterleaved with LD2 and re-interleaved with ST2.
//
// The truncating Q15 product is a clean widen-shift-narrow: SMULL/SMULL2 multiply
// the int32 lanes into int64 products, then SHRN/SHRN2 #15 shift each product
// right by 15 and narrow the low 32 bits back to int32 in one op (the narrowing
// is the int32 wrap, so MinInt32 * MinInt16 = 2^46 >> 15 = 2^31 lands as
// MinInt32). SHRN's shift is logical, but the result is bit-exact with the
// arithmetic SSHR .2D #15 + XTN/XTN2 it replaces, which truncates toward -inf
// with no rounding: a 2D -> 2S narrow at #15 keeps product bits [15:46], and a
// logical and an arithmetic shift by 15 differ only at and above bit 49, which
// the narrow discards. The complex kernels
// deinterleave a into V_ar/V_ai with LD2 .4S and the int16 twiddle into V_br/V_bi
// with LD2 .4H, sign-extend the twiddle to int32 with SXTL (the #0 shift alias of
// SSHLL), form the four half-products, combine with ADD/SUB .4S, and ST2 the
// [re, im] pair back to interleaved [r0,i0,r1,i1,...]. dst may alias a exactly:
// each block deinterleaves its whole a and tw block before it stores dst.
//
// SXTL/SMULL/SMULL2/SHRN/SHRN2/DUP have no Go assembler mnemonic, and the
// standalone Add/Sub kernels pin ADD/SUB .4S as verified WORD encodings (matching
// i32); all are hand-encoded WORD directives with the decoded GNU form in the
// trailing comment, cross-checked against golang.org/x/arch/arm64asm by
// TestArm64WordEncodings. The Mul/MulConj re/im combines use the Go VADD/VSUB
// mnemonics, and LD2/ST2 use VLD2/VST2. Reserved registers (g in R28, R27/R18/R16/R17) are
// untouched. The scalar tails use the W-register (32-bit) ALU forms so they wrap
// identically to the vector lanes.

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
// In-place truncating Q15 scale, 4 int32 per iteration: the i32 scaleQ15NEON
// widen-shift-narrow with the load and store sharing R0 (dst aliases a). s is a
// signed int16 broadcast with DUP from W2 (MOVH sign-extends it), and int64(s) in
// R2 also serves the scalar tail. Frame is one slice header plus the int16 scalar:
// a+0, s+24.
TEXT ·mulByScalarNEON(SB), NOSPLIT, $0-26
    MOVD a_base+0(FP), R0
    MOVD a_len+8(FP), R3
    MOVH s+24(FP), R2          // R2 = int64(s), sign-extended int16 (also tail s)
    WORD $0x4E040C41           // DUP V1.4S, W2   (s in all 4 int32 lanes)

    LSR  $2, R3, R4            // R4 = n / 4
    CBZ  R4, mulbyscalar_neon_remainder

mulbyscalar_neon_loop4:
    VLD1 (R0), [V0.S4]         // a[i..i+3] (no advance; in-place store reuses R0)
    WORD $0x0EA1C002           // SMULL V2.2D, V0.2S, V1.2S
    WORD $0x4EA1C003           // SMULL2 V3.2D, V0.4S, V1.4S
    WORD $0x0F318444           // SHRN V4.2S, V2.2D, #15   (results 0,1: >>15 then low 32)
    WORD $0x4F318464           // SHRN2 V4.4S, V3.2D, #15  (results 2,3)
    VST1 [V4.S4], (R0)         // in place
    ADD  $16, R0
    SUB  $1, R4
    CBNZ R4, mulbyscalar_neon_loop4

mulbyscalar_neon_remainder:
    AND  $3, R3
    CBZ  R3, mulbyscalar_neon_done

mulbyscalar_neon_scalar:
    MOVW (R0), R5              // a[i], sign-extended
    MUL  R2, R5, R5            // s * a[i] (64-bit, |p| <= 2^46)
    ASR  $15, R5, R5           // arithmetic shift right 15
    MOVW.P R5, 4(R0)           // low 32 bits: wraps like int32(); store + advance
    SUB  $1, R3
    CBNZ R3, mulbyscalar_neon_scalar

mulbyscalar_neon_done:
    RET

// func mulNEON(dst, a []int32, tw []int16)
// C_MUL complex multiply, 4 complex (8 int32) per iteration. dst+0, a+24, tw+48.
TEXT ·mulNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3     // n (int32 count, even)
    MOVD a_base+24(FP), R1
    MOVD tw_base+48(FP), R2

    LSR  $3, R3, R4            // R4 = n / 8 = 4-complex blocks
    CBZ  R4, mul_neon_tail

mul_neon_loop:
    VLD2.P 32(R1), [V0.S4, V1.S4]    // V0=ar[0..3], V1=ai[0..3]
    VLD2.P 16(R2), [V2.H4, V3.H4]    // V2=br[0..3] int16, V3=bi[0..3] int16
    WORD $0x0F10A444           // SXTL V4.4S, V2.4H   (br int16 -> int32)
    WORD $0x0F10A465           // SXTL V5.4S, V3.4H   (bi int16 -> int32)
    WORD $0x0EA4C010           // SMULL V16.2D, V0.2S, V4.2S    (prr lanes 0,1)
    WORD $0x4EA4C011           // SMULL2 V17.2D, V0.4S, V4.4S   (prr lanes 2,3)
    WORD $0x0F318606           // SHRN V6.2S, V16.2D, #15   (prr low 32 of lanes 0,1)
    WORD $0x4F318626           // SHRN2 V6.4S, V17.2D, #15  (prr low 32 of lanes 2,3)
    WORD $0x0EA5C030           // SMULL V16.2D, V1.2S, V5.2S    (pii)
    WORD $0x4EA5C031           // SMULL2 V17.2D, V1.4S, V5.4S
    WORD $0x0F318607           // SHRN V7.2S, V16.2D, #15   (pii)
    WORD $0x4F318627           // SHRN2 V7.4S, V17.2D, #15
    WORD $0x0EA5C010           // SMULL V16.2D, V0.2S, V5.2S    (pri)
    WORD $0x4EA5C011           // SMULL2 V17.2D, V0.4S, V5.4S
    WORD $0x0F318608           // SHRN V8.2S, V16.2D, #15   (pri)
    WORD $0x4F318628           // SHRN2 V8.4S, V17.2D, #15
    WORD $0x0EA4C030           // SMULL V16.2D, V1.2S, V4.2S    (pir)
    WORD $0x4EA4C031           // SMULL2 V17.2D, V1.4S, V4.4S
    WORD $0x0F318609           // SHRN V9.2S, V16.2D, #15   (pir)
    WORD $0x4F318629           // SHRN2 V9.4S, V17.2D, #15
    VSUB V7.S4, V6.S4, V10.S4        // re = prr - pii
    VADD V9.S4, V8.S4, V11.S4        // im = pri + pir
    VST2.P [V10.S4, V11.S4], 32(R0)  // re-interleave -> dst
    SUB  $1, R4
    CBNZ R4, mul_neon_loop

mul_neon_tail:
    AND  $7, R3, R4            // leftover int32 (even)
    LSR  $1, R4, R4            // leftover complex count
    CBZ  R4, mul_neon_done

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
    SUB  $1, R4
    CBNZ R4, mul_neon_scalar

mul_neon_done:
    RET

// func mulConjNEON(dst, a []int32, tw []int16)
// Conjugated complex multiply: same four half-products as mulNEON, but the real
// combine adds (prr + pii) and the imaginary combine subtracts (pir - pri).
TEXT ·mulConjNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3     // n (int32 count, even)
    MOVD a_base+24(FP), R1
    MOVD tw_base+48(FP), R2

    LSR  $3, R3, R4            // R4 = n / 8 = 4-complex blocks
    CBZ  R4, mulconj_neon_tail

mulconj_neon_loop:
    VLD2.P 32(R1), [V0.S4, V1.S4]    // V0=ar, V1=ai
    VLD2.P 16(R2), [V2.H4, V3.H4]    // V2=br int16, V3=bi int16
    WORD $0x0F10A444           // SXTL V4.4S, V2.4H
    WORD $0x0F10A465           // SXTL V5.4S, V3.4H
    WORD $0x0EA4C010           // SMULL V16.2D, V0.2S, V4.2S    (prr)
    WORD $0x4EA4C011           // SMULL2 V17.2D, V0.4S, V4.4S
    WORD $0x0F318606           // SHRN V6.2S, V16.2D, #15   (prr)
    WORD $0x4F318626           // SHRN2 V6.4S, V17.2D, #15
    WORD $0x0EA5C030           // SMULL V16.2D, V1.2S, V5.2S    (pii)
    WORD $0x4EA5C031           // SMULL2 V17.2D, V1.4S, V5.4S
    WORD $0x0F318607           // SHRN V7.2S, V16.2D, #15   (pii)
    WORD $0x4F318627           // SHRN2 V7.4S, V17.2D, #15
    WORD $0x0EA5C010           // SMULL V16.2D, V0.2S, V5.2S    (pri)
    WORD $0x4EA5C011           // SMULL2 V17.2D, V0.4S, V5.4S
    WORD $0x0F318608           // SHRN V8.2S, V16.2D, #15   (pri)
    WORD $0x4F318628           // SHRN2 V8.4S, V17.2D, #15
    WORD $0x0EA4C030           // SMULL V16.2D, V1.2S, V4.2S    (pir)
    WORD $0x4EA4C031           // SMULL2 V17.2D, V1.4S, V4.4S
    WORD $0x0F318609           // SHRN V9.2S, V16.2D, #15   (pir)
    WORD $0x4F318629           // SHRN2 V9.4S, V17.2D, #15
    VADD V7.S4, V6.S4, V10.S4        // re = prr + pii
    VSUB V8.S4, V9.S4, V11.S4        // im = pir - pri
    VST2.P [V10.S4, V11.S4], 32(R0)  // re-interleave -> dst
    SUB  $1, R4
    CBNZ R4, mulconj_neon_loop

mulconj_neon_tail:
    AND  $7, R3, R4            // leftover int32 (even)
    LSR  $1, R4, R4            // leftover complex count
    CBZ  R4, mulconj_neon_done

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
    SUB  $1, R4
    CBNZ R4, mulconj_neon_scalar

mulconj_neon_done:
    RET

// FFT stages (NEON). Four complex values per pass, split into a register of real and one
// of imaginary parts by LD2 and joined again by ST2; the formulas are in butterfly.go
// and the preconditions at the declarations in cint_arm64.go. There is one pointer per
// run, moved on by the post-increment of the stores (x) and of the loads (tw). After a
// block the pointer of the last run of x is the start of the next block, and the pointers
// into tw are set back to their runs.
//
// S_MUL(x, c) is SQDMULH(x, c<<16): the doubled product 2*x*c<<16 has x*c >> 15 in its high
// half, truncated. The instruction saturates for x = MinInt32 and c = -32768 alone, where
// S_MUL wraps, so a table that holds -32768 must not get here. The constants of the stages
// themselves are all above -32768. SQDMULH, SHLL, SSHR, SMIN, SMINV and SMOV are WORDs:
// the assembler of Go 1.26 has no mnemonic for them.

// QMUL forms the four S_MUL products of the data V0 (re), V1 (im) and the twiddles
// loaded to V2.4H (re), V3.4H (im): V4 = rr, V5 = ii, V6 = ri, V7 = ir. Clobbers V2, V3.
#define QMUL \
    WORD $0x2E613842 \ // SHLL V2.4S, V2.4H, #16
    WORD $0x2E613863 \ // SHLL V3.4S, V3.4H, #16
    WORD $0x4EA2B404 \ // SQDMULH V4.4S, V0.4S, V2.4S
    WORD $0x4EA3B425 \ // SQDMULH V5.4S, V1.4S, V3.4S
    WORD $0x4EA3B406 \ // SQDMULH V6.4S, V0.4S, V3.4S
    WORD $0x4EA2B427 // SQDMULH V7.4S, V1.4S, V2.4S

#define RE(dst) VSUB V5.S4, V4.S4, dst.S4
#define IM(dst) VADD V7.S4, V6.S4, dst.S4

// CMUL4: re, im = 4 complex at src times the twiddles at twp, twp += 16.
#define CMUL4(src, twp, re, im) \
    VLD2 (src), [V0.S4, V1.S4]      \
    VLD2.P 16(twp), [V2.H4, V3.H4]  \
    QMUL                            \
    RE(re)                          \
    IM(im)

// func hasMinInt16NEON(tw []int16) bool
TEXT ·hasMinInt16NEON(SB), NOSPLIT, $0-25
    MOVD tw_base+0(FP), R0
    MOVD tw_len+8(FP), R1
    VLD1 (R0), [V0.H8]               // running minimum
    SUBS $32, R1
    BLT  min16_tail
min16_loop32:
    VLD1.P 64(R0), [V1.H8, V2.H8, V3.H8, V4.H8]
    WORD $0x4E626C21 // SMIN V1.8H, V1.8H, V2.8H
    WORD $0x4E646C63 // SMIN V3.8H, V3.8H, V4.8H
    WORD $0x4E616C00 // SMIN V0.8H, V0.8H, V1.8H
    WORD $0x4E636C00 // SMIN V0.8H, V0.8H, V3.8H
    SUBS $32, R1
    BGE  min16_loop32
min16_tail:
    ADDS $24, R1                     // elements left - 8
    BLT  min16_fold
min16_loop8:
    VLD1.P 16(R0), [V1.H8]
    WORD $0x4E616C00 // SMIN V0.8H, V0.8H, V1.8H
    SUBS $8, R1
    BGE  min16_loop8
min16_fold:
    WORD $0x4E71A800 // SMINV H0, V0.8H
    WORD $0x0E022C02 // SMOV W2, V0.H[0]
    CMNW $32768, R2
    CSET EQ, R2
    MOVB R2, ret+24(FP)
    RET

// func butterfly4x1NEON(x []int32)
// One block [a, b, c, d] per pass. With t = [a+c, b+d], u = [a-c, b-d] and v = -u, the
// table lookup gathers [b+d, -j*(b-d)] from t[2], t[3], u[3], v[2].
TEXT ·butterfly4x1NEON(SB), NOSPLIT, $0-24
    MOVD  x_base+0(FP), R0
    MOVD  x_len+8(FP), R1
    VMOVQ $0x0F0E0D0C0B0A0908, $0x2B2A29281F1E1D1C, V16
bf4x1_loop:
    VLD1 (R0), [V0.S4, V1.S4]        // [a, b], [c, d]
    VADD V1.S4, V0.S4, V2.S4         // t
    VSUB V1.S4, V0.S4, V3.S4         // u
    VSUB V0.S4, V1.S4, V4.S4         // v
    VZIP1 V3.D2, V2.D2, V5.D2        // [a+c, a-c]
    VTBL V16.B16, [V2.B16, V3.B16, V4.B16], V6.B16
    VADD V6.S4, V5.S4, V0.S4
    VSUB V6.S4, V5.S4, V1.S4
    VST1.P [V0.S4, V1.S4], 32(R0)
    SUBS $8, R1
    BNE  bf4x1_loop
    RET

// func butterfly2x4NEON(x []int32)
// One block per pass. r and i are the parts of its upper half, and V16 selects the odd
// columns, the ones that are scaled by sqrt(1/2).
TEXT ·butterfly2x4NEON(SB), NOSPLIT, $0-24
    MOVD x_base+0(FP), R0
    MOVD x_len+8(FP), R1
    ADD  R1<<2, R0, R1
    MOVD $0xFFFFFFFF00000000, R2
    VDUP R2, V16.D2
    MOVD $(23170<<16), R2
    VDUP R2, V17.S4
    VEOR V18.B16, V18.B16, V18.B16
bf2x4_loop:
    ADD  $32, R0, R2
    VLD2 (R0), [V0.S4, V1.S4]
    VLD2 (R2), [V2.S4, V3.S4]        // r, i of the upper four
    VADD V3.S4, V2.S4, V4.S4         // r + i
    VSUB V2.S4, V3.S4, V5.S4         // i - r
    VBIT V16.B16, V4.B16, V2.B16     // A = [r0, r1+i1, r2, r3+i3]
    VBIT V16.B16, V5.B16, V3.B16     // B = [i0, i1-r1, i2, i3-r3]
    VSUB V2.S4, V18.S4, V6.S4        // -A
    VMOV V3.D[1], V2.D[1]            // [r0, r1+i1, i2, i3-r3]
    VMOV V6.D[1], V3.D[1]            // [i0, i1-r1, -r2, -(r3+i3)]
    WORD $0x4EB1B444 // SQDMULH V4.4S, V2.4S, V17.4S
    WORD $0x4EB1B465 // SQDMULH V5.4S, V3.4S, V17.4S
    VBIT V16.B16, V4.B16, V2.B16     // t: only the odd columns are scaled
    VBIT V16.B16, V5.B16, V3.B16
    VSUB V2.S4, V0.S4, V6.S4
    VSUB V3.S4, V1.S4, V7.S4
    VADD V2.S4, V0.S4, V4.S4
    VADD V3.S4, V1.S4, V5.S4
    VST2.P [V4.S4, V5.S4], 32(R0)
    VST2.P [V6.S4, V7.S4], 32(R0)
    CMP  R1, R0
    BNE  bf2x4_loop
    RET

// func butterfly3NEON(x []int32, tw []int16, m int)
TEXT ·butterfly3NEON(SB), NOSPLIT, $0-56
    MOVD x_base+0(FP), R0
    MOVD x_len+8(FP), R1
    MOVD tw_base+24(FP), R2
    MOVD m+48(FP), R3
    ADD  R1<<2, R0, R1
    MOVD $(-28378<<16), R4
    VDUP R4, V16.S4
bf3_block:
    ADD  R3<<3, R0, R7
    ADD  R3<<3, R7, R8
    MOVD R2, R10
    ADD  R3<<2, R2, R11
    LSR  $2, R3, R13
bf3_loop:
    CMUL4(R7, R10, V18, V19)         // s1
    CMUL4(R8, R11, V20, V21)         // s2
    VLD2 (R0), [V0.S4, V1.S4]
    VADD V20.S4, V18.S4, V22.S4      // s3
    VADD V21.S4, V19.S4, V23.S4
    VSUB V20.S4, V18.S4, V4.S4       // s1 - s2
    VSUB V21.S4, V19.S4, V5.S4
    WORD $0x4EB0B484 // SQDMULH V4.4S, V4.4S, V16.4S
    WORD $0x4EB0B4A5 // SQDMULH V5.4S, V5.4S, V16.4S
    WORD $0x4F3F06C6 // SSHR V6.4S, V22.4S, #1
    WORD $0x4F3F06E7 // SSHR V7.4S, V23.4S, #1
    VSUB V6.S4, V0.S4, V6.S4         // h = f0 - s3/2
    VSUB V7.S4, V1.S4, V7.S4
    VADD V22.S4, V0.S4, V0.S4
    VADD V23.S4, V1.S4, V1.S4
    VSUB V5.S4, V6.S4, V2.S4
    VADD V4.S4, V7.S4, V3.S4
    VADD V5.S4, V6.S4, V18.S4
    VSUB V4.S4, V7.S4, V19.S4
    VST2.P [V0.S4, V1.S4], 32(R0)
    VST2.P [V2.S4, V3.S4], 32(R7)
    VST2.P [V18.S4, V19.S4], 32(R8)
    SUBS $1, R13
    BNE  bf3_loop
    MOVD R8, R0
    CMP  R1, R0
    BNE  bf3_block
    RET

// func butterfly4NEON(x []int32, tw []int16, m int)
TEXT ·butterfly4NEON(SB), NOSPLIT, $0-56
    MOVD x_base+0(FP), R0
    MOVD x_len+8(FP), R1
    MOVD tw_base+24(FP), R2
    MOVD m+48(FP), R3
    ADD  R1<<2, R0, R1
bf4_block:
    ADD  R3<<3, R0, R7
    ADD  R3<<3, R7, R8
    ADD  R3<<3, R8, R9
    MOVD R2, R10
    ADD  R3<<2, R10, R11
    ADD  R3<<2, R11, R12
    LSR  $2, R3, R13
bf4_loop:
    CMUL4(R7, R10, V18, V19)         // s1
    CMUL4(R8, R11, V20, V21)         // s2
    CMUL4(R9, R12, V22, V23)         // s3
    VLD2 (R0), [V0.S4, V1.S4]
    VADD V22.S4, V18.S4, V24.S4      // s1 + s3
    VADD V23.S4, V19.S4, V25.S4
    VSUB V22.S4, V18.S4, V26.S4      // s1 - s3
    VSUB V23.S4, V19.S4, V27.S4
    VSUB V20.S4, V0.S4, V22.S4       // f0 - s2
    VSUB V21.S4, V1.S4, V23.S4
    VADD V20.S4, V0.S4, V0.S4        // f0 + s2
    VADD V21.S4, V1.S4, V1.S4
    VSUB V24.S4, V0.S4, V20.S4       // f2
    VSUB V25.S4, V1.S4, V21.S4
    VADD V24.S4, V0.S4, V0.S4        // f0
    VADD V25.S4, V1.S4, V1.S4
    VADD V27.S4, V22.S4, V2.S4       // f1 = (f0 - s2) - j*(s1 - s3)
    VSUB V26.S4, V23.S4, V3.S4
    VSUB V27.S4, V22.S4, V4.S4       // f3 = (f0 - s2) + j*(s1 - s3)
    VADD V26.S4, V23.S4, V5.S4
    VST2.P [V0.S4, V1.S4], 32(R0)
    VST2.P [V2.S4, V3.S4], 32(R7)
    VST2.P [V20.S4, V21.S4], 32(R8)
    VST2.P [V4.S4, V5.S4], 32(R9)
    SUBS $1, R13
    BNE  bf4_loop
    MOVD R9, R0
    CMP  R1, R0
    BNE  bf4_block
    RET

// func butterfly5NEON(x []int32, tw []int16, m int)
// V16 = [ya.r, yb.r, ya.i, yb.i] << 16. s7, s8, s9 and s10 are the sums and differences of
// the outer runs, named as in kf_bfly5.
TEXT ·butterfly5NEON(SB), NOSPLIT, $0-56
    MOVD x_base+0(FP), R0
    MOVD x_len+8(FP), R1
    MOVD tw_base+24(FP), R2
    MOVD m+48(FP), R3
    ADD  R1<<2, R0, R1
    VMOVQ $0x98720000278E0000, $0xB4C3000086440000, V16
bf5_block:
    ADD  R3<<3, R0, R6
    ADD  R3<<3, R6, R7
    ADD  R3<<3, R7, R8
    ADD  R3<<3, R8, R9
    MOVD R2, R10
    ADD  R3<<2, R10, R11
    ADD  R3<<2, R11, R12
    ADD  R3<<2, R12, R13
    LSR  $2, R3, R4
bf5_loop:
    CMUL4(R6, R10, V18, V19)         // s1
    CMUL4(R7, R11, V20, V21)         // s2
    CMUL4(R8, R12, V22, V23)         // s3
    CMUL4(R9, R13, V24, V25)         // s4
    VLD2 (R0), [V0.S4, V1.S4]
    VADD V24.S4, V18.S4, V2.S4       // s7 = s1 + s4
    VADD V25.S4, V19.S4, V3.S4
    VSUB V24.S4, V18.S4, V4.S4       // s10 = s1 - s4
    VSUB V25.S4, V19.S4, V5.S4
    VADD V22.S4, V20.S4, V6.S4       // s8 = s2 + s3
    VADD V23.S4, V21.S4, V7.S4
    VSUB V22.S4, V20.S4, V18.S4      // s9 = s2 - s3
    VSUB V23.S4, V21.S4, V19.S4
    WORD $0x4F90C054 // SQDMULH V20.4S, V2.4S, V16.S[0]     s7 * ya.r
    WORD $0x4F90C075 // SQDMULH V21.4S, V3.4S, V16.S[0]
    WORD $0x4FB0C0D6 // SQDMULH V22.4S, V6.4S, V16.S[1]     s8 * yb.r
    WORD $0x4FB0C0F7 // SQDMULH V23.4S, V7.4S, V16.S[1]
    WORD $0x4FB0C058 // SQDMULH V24.4S, V2.4S, V16.S[1]     s7 * yb.r
    WORD $0x4FB0C079 // SQDMULH V25.4S, V3.4S, V16.S[1]
    WORD $0x4F90C0DA // SQDMULH V26.4S, V6.4S, V16.S[0]     s8 * ya.r
    WORD $0x4F90C0FB // SQDMULH V27.4S, V7.4S, V16.S[0]
    VADD V22.S4, V20.S4, V20.S4
    VADD V23.S4, V21.S4, V21.S4
    VADD V26.S4, V24.S4, V24.S4
    VADD V27.S4, V25.S4, V25.S4
    VADD V0.S4, V20.S4, V20.S4       // s5
    VADD V1.S4, V21.S4, V21.S4
    VADD V0.S4, V24.S4, V24.S4       // s11
    VADD V1.S4, V25.S4, V25.S4
    VADD V2.S4, V0.S4, V0.S4
    VADD V3.S4, V1.S4, V1.S4
    VADD V6.S4, V0.S4, V0.S4         // f0
    VADD V7.S4, V1.S4, V1.S4
    WORD $0x4F90C882 // SQDMULH V2.4S, V4.4S, V16.S[2]      s10 * ya.i
    WORD $0x4F90C8A3 // SQDMULH V3.4S, V5.4S, V16.S[2]
    WORD $0x4FB0CA46 // SQDMULH V6.4S, V18.4S, V16.S[3]     s9 * yb.i
    WORD $0x4FB0CA67 // SQDMULH V7.4S, V19.4S, V16.S[3]
    WORD $0x4FB0C884 // SQDMULH V4.4S, V4.4S, V16.S[3]      s10 * yb.i
    WORD $0x4FB0C8A5 // SQDMULH V5.4S, V5.4S, V16.S[3]
    WORD $0x4F90CA52 // SQDMULH V18.4S, V18.4S, V16.S[2]    s9 * ya.i
    WORD $0x4F90CA73 // SQDMULH V19.4S, V19.4S, V16.S[2]
    VADD V6.S4, V2.S4, V2.S4         // G = s10*ya.i + s9*yb.i
    VADD V7.S4, V3.S4, V3.S4
    VSUB V4.S4, V18.S4, V4.S4        // H = s9*ya.i - s10*yb.i
    VSUB V5.S4, V19.S4, V5.S4
    VSUB V3.S4, V20.S4, V6.S4        // f1 = s5 + j*G
    VADD V2.S4, V21.S4, V7.S4
    VADD V3.S4, V20.S4, V22.S4       // f4 = s5 - j*G
    VSUB V2.S4, V21.S4, V23.S4
    VADD V5.S4, V24.S4, V18.S4       // f2 = s11 - j*H
    VSUB V4.S4, V25.S4, V19.S4
    VSUB V5.S4, V24.S4, V20.S4       // f3 = s11 + j*H
    VADD V4.S4, V25.S4, V21.S4
    VST2.P [V0.S4, V1.S4], 32(R0)
    VST2.P [V6.S4, V7.S4], 32(R6)
    VST2.P [V18.S4, V19.S4], 32(R7)
    VST2.P [V20.S4, V21.S4], 32(R8)
    VST2.P [V22.S4, V23.S4], 32(R9)
    SUBS $1, R4
    BNE  bf5_loop
    MOVD R9, R0
    CMP  R1, R0
    BNE  bf5_block
    RET

// MDCT rotations (NEON). Four columns per pass; the formulas are in mdct.go and the
// preconditions at the declarations in cint_arm64.go. SSHL, ABS and UMAXV are WORDs, as
// the assembler of Go 1.26 has no mnemonic for them.

// SCATTER4 stores the four complex values in V0 (re) and V1 (im) to R0 + 8*index, with the
// next four indices at R3. When one of them is not below R4, it leaves through bad before
// it stores anything or moves R3, and done follows from R3. Each CCMP compares only while
// the indices before it were in range, and sets the carry otherwise. The stores are in the
// order of the columns, so that the last one wins when an index repeats.
#define SCATTER4(bad) \
    MOVH  0(R3), R6                 \ // sign-extended: unsigned, a negative index is above R4 too
    MOVH  2(R3), R7                 \
    MOVH  4(R3), R8                 \
    MOVH  6(R3), R9                 \
    CMP   R4, R6                    \
    CCMP  LO, R7, R4, $2            \
    CCMP  LO, R8, R4, $2            \
    CCMP  LO, R9, R4, $2            \
    BHS   bad                       \
    ADD   $8, R3                    \
    VZIP1 V1.S4, V0.S4, V2.S4       \
    VZIP2 V1.S4, V0.S4, V3.S4       \
    ADD   R7<<3, R0, R7             \
    ADD   R9<<3, R0, R9             \
    FMOVD F2, (R0)(R6<<3)           \
    VST1  V2.D[1], (R7)             \
    FMOVD F3, (R0)(R8<<3)           \
    VST1  V3.D[1], (R9)

// REV4 reverses the four lanes of src into dst.
#define REV4(src, dst) \
    VREV64 src.S4, dst.S4 \
    VEXT $8, dst.B16, dst.B16, dst.B16

// func mdctPreRotateNEON(dst, a []int32, tw, perm []int16, scale int16) (done int, peak int32)
// SQDMULH by scale<<15 is the product by the scale shifted right by 16. It cannot
// saturate, since scale<<15 is at least -2^30.
TEXT ·mdctPreRotateNEON(SB), NOSPLIT, $0-116
    MOVD dst_base+0(FP), R0
    MOVD a_base+24(FP), R1
    MOVD tw_base+48(FP), R2
    MOVD perm_base+72(FP), R3
    MOVD perm_len+80(FP), R4
    MOVH scale+96(FP), R5
    LSLW $15, R5, R5
    VDUP R5, V30.S4
    VEOR V31.B16, V31.B16, V31.B16
    LSR  $2, R4, R10
mdctpre_loop:
    VLD2.P 32(R1), [V0.S4, V1.S4]
    VLD2.P 16(R2), [V2.H4, V3.H4]
    QMUL
    RE(V0)
    IM(V1)
    WORD $0x4EBEB400 // SQDMULH V0.4S, V0.4S, V30.4S
    WORD $0x4EBEB421 // SQDMULH V1.4S, V1.4S, V30.4S
    SCATTER4(mdctpre_done)
    WORD $0x4EA0B804 // ABS V4.4S, V0.4S
    WORD $0x4EA0B825 // ABS V5.4S, V1.4S
    VUMAX V4.S4, V31.S4, V31.S4
    VUMAX V5.S4, V31.S4, V31.S4
    SUBS $1, R10
    BNE  mdctpre_loop
mdctpre_done:
    MOVD perm_base+72(FP), R5
    SUB  R5, R3
    LSR  $1, R3
    MOVD R3, done+104(FP)
    WORD $0x6EB0ABFF // UMAXV S31, V31.4S
    FMOVS F31, peak+112(FP)
    RET

// func imdctPreRotateNEON(dst, a []int32, tw, perm []int16, shift int) (done int)
TEXT ·imdctPreRotateNEON(SB), NOSPLIT, $0-112
    MOVD dst_base+0(FP), R0
    MOVD a_base+24(FP), R1
    MOVD tw_base+48(FP), R2
    MOVD perm_base+72(FP), R3
    MOVD perm_len+80(FP), R4
    MOVD shift+96(FP), R5
    VDUP R5, V30.S4
    ADD  R4<<3, R1, R11
    SUB  $32, R11                    // the last eight int32 of a
    LSR  $2, R4, R10
imdctpre_loop:
    VLD2.P 32(R1), [V0.S4, V1.S4]    // V0 = a[2k], a[2k+2], ..
    VLD2 (R11), [V4.S4, V5.S4]       // V5 = .., a[n-3-2k], a[n-1-2k]
    SUB  $32, R11
    REV4(V5, V1)
    WORD $0x4EBE4400 // SSHL V0.4S, V0.4S, V30.4S
    WORD $0x4EBE4421 // SSHL V1.4S, V1.4S, V30.4S
    VLD2.P 16(R2), [V2.H4, V3.H4]
    QMUL
    RE(V0)
    IM(V1)
    SCATTER4(imdctpre_done)
    SUBS $1, R10
    BNE  imdctpre_loop
imdctpre_done:
    MOVD perm_base+72(FP), R5
    SUB  R5, R3
    LSR  $1, R3
    MOVD R3, done+104(FP)
    RET

// POSTROT4 starts the post-rotation of the product w that QMUL left in V4 to V7: it puts
// bias - re w into mre and bias + im w into im, which are V0 and V1 in either order. V0 is
// the result for the even positions of dst and V1 that for the odd ones, shifted already.
// The bias is in V30 and -shift in V31.
#define POSTROT4(mre, im) \
    VSUB V4.S4, V5.S4, mre.S4         \
    VADD V7.S4, V6.S4, im.S4          \
    VADD V30.S4, V0.S4, V0.S4         \
    VADD V30.S4, V1.S4, V1.S4         \
    WORD $0x4EBF4421 // SSHL V1.4S, V1.4S, V31.4S

// POSTLOOP runs one direction of the post-rotation. A pass takes four columns from each
// end. Odd positions are mirrored, so the odd results of the front columns go to the back
// of dst (V20, V21), reversed, and those of the back columns to the front (V18, V19).
#define POSTLOOP(mre, im, loop, mid) \
    SUBS $16, R3                      \
    BLT  mid                          \
loop: \
    VLD2.P 32(R1), [V0.S4, V1.S4]     \
    VLD2.P 16(R2), [V2.H4, V3.H4]     \
    QMUL                              \
    POSTROT4(mre, im)                 \
    WORD $0x4EBF4412                  \ // SSHL V18.4S, V0.4S, V31.4S
    REV4(V1, V21)                     \
    VLD2 (R9), [V0.S4, V1.S4]         \
    VLD2 (R10), [V2.H4, V3.H4]        \
    SUB  $32, R9                      \
    SUB  $16, R10                     \
    QMUL                              \
    POSTROT4(mre, im)                 \
    WORD $0x4EBF4414                  \ // SSHL V20.4S, V0.4S, V31.4S
    REV4(V1, V19)                     \
    VST2.P [V18.S4, V19.S4], 32(R0)   \
    VST2 [V20.S4, V21.S4], (R8)       \
    SUB  $32, R8                      \
    SUBS $16, R3                      \
    BGE  loop                         \
mid: \
    TBZ  $3, R3, post_done            \ // four columns left in the middle
    VLD2 (R1), [V0.S4, V1.S4]         \
    VLD2 (R2), [V2.H4, V3.H4]         \
    QMUL                              \
    POSTROT4(mre, im)                 \
    WORD $0x4EBF4412                  \ // SSHL V18.4S, V0.4S, V31.4S
    REV4(V1, V19)                     \
    VST2 [V18.S4, V19.S4], (R0)       \
    B    post_done

// func postRotateNEON(dst, a []int32, tw []int16, shift int, inverse bool)
TEXT ·postRotateNEON(SB), NOSPLIT, $0-81
    MOVD  dst_base+0(FP), R0
    MOVD  a_base+24(FP), R1
    MOVD  tw_base+48(FP), R2
    MOVD  tw_len+56(FP), R3
    MOVD  shift+72(FP), R5
    MOVBU inverse+80(FP), R11
    NEG   R5, R6
    VDUP  R6, V31.S4
    MOVD  $1, R7
    LSLW  R5, R7, R7
    ASRW  $1, R7, R7                 // int32(1) << shift >> 1, negative for shift 31
    VDUP  R7, V30.S4
    ADD   R3<<2, R0, R8
    SUB   $32, R8                    // back of dst
    ADD   R3<<2, R1, R9
    SUB   $32, R9                    // back of a
    ADD   R3<<1, R2, R10
    SUB   $16, R10                   // back of tw
    CBNZ  R11, post_inverse
    POSTLOOP(V0, V1, post_fwd_loop, post_fwd_mid)
post_inverse:
    POSTLOOP(V1, V0, post_inv_loop, post_inv_mid)
post_done:
    RET
