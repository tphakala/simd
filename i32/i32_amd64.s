//go:build amd64

#include "textflag.h"

// int32 (de)interleave on AMD64.
//
// Interleaving is pure 32-bit-lane data movement: no arithmetic happens, so the
// bit pattern of each lane is irrelevant and the AVX1 floating-point shuffles
// (VUNPCKLPS / VUNPCKHPS / VPERM2F128 / VSHUFPS / VUNPCKLPD / VUNPCKHPD) move
// int32 lanes exactly as they move float32 lanes. The chain is load -> shuffle
// -> store with no integer ALU op in between, so there is no FP/integer
// domain-crossing penalty. The scalar tails use the integer MOVL instead of the
// f32 VMOVSS. These kernels are the int32 counterparts of interleave2AVX /
// deinterleave2AVX in ../f32/f32_amd64.s and require only AVX (not AVX2).

// func interleave2AVX(dst, a, b []int32)
// Interleaves two slices: dst[0]=a[0], dst[1]=b[0], dst[2]=a[1], dst[3]=b[1], ...
TEXT ·interleave2AVX(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX    // dst pointer
    MOVQ a_base+24(FP), SI     // a pointer
    MOVQ a_len+32(FP), CX      // n = len(a)
    MOVQ b_base+48(FP), DI     // b pointer

    // Process 8 pairs at a time (16 output elements)
    MOVQ CX, AX
    SHRQ $3, AX                // AX = n / 8
    JZ   interleave2_avx_remainder

interleave2_avx_loop8:
    VMOVUPS (SI), Y0           // Y0 = [a0..a7]
    VMOVUPS (DI), Y1           // Y1 = [b0..b7]

    // Unpack within 128-bit lanes
    VUNPCKLPS Y1, Y0, Y2       // [a0,b0,a1,b1 | a4,b4,a5,b5]
    VUNPCKHPS Y1, Y0, Y3       // [a2,b2,a3,b3 | a6,b6,a7,b7]

    // Permute to get final order
    VPERM2F128 $0x20, Y3, Y2, Y4  // [a0,b0,a1,b1,a2,b2,a3,b3]
    VPERM2F128 $0x31, Y3, Y2, Y5  // [a4,b4,a5,b5,a6,b6,a7,b7]

    VMOVUPS Y4, (DX)
    VMOVUPS Y5, 32(DX)

    ADDQ $32, SI               // a += 8 * 4
    ADDQ $32, DI               // b += 8 * 4
    ADDQ $64, DX               // dst += 16 * 4
    DECQ AX
    JNZ  interleave2_avx_loop8

interleave2_avx_remainder:
    ANDQ $7, CX
    JZ   interleave2_avx_done

interleave2_avx_scalar:
    MOVL (SI), AX
    MOVL (DI), BX
    MOVL AX, (DX)
    MOVL BX, 4(DX)
    ADDQ $4, SI
    ADDQ $4, DI
    ADDQ $8, DX
    DECQ CX
    JNZ  interleave2_avx_scalar

interleave2_avx_done:
    VZEROUPPER
    RET

// func deinterleave2AVX(a, b, src []int32)
// Deinterleaves: a[0]=src[0], b[0]=src[1], a[1]=src[2], b[1]=src[3], ...
// 1. VSHUFPS $0x88 gathers the evens (a's), $0xDD gathers the odds (b's)
// 2. VPERM2F128 + VUNPCKLPD/VUNPCKHPD reorder the 64-bit chunks across lanes
TEXT ·deinterleave2AVX(SB), NOSPLIT, $0-72
    MOVQ a_base+0(FP), DX      // a pointer
    MOVQ a_len+8(FP), CX       // n = len(a)
    MOVQ b_base+24(FP), R8     // b pointer
    MOVQ src_base+48(FP), SI   // src pointer

    // Process 8 pairs at a time
    MOVQ CX, AX
    SHRQ $3, AX
    JZ   deinterleave2_avx_remainder

deinterleave2_avx_loop8:
    VMOVUPS (SI), Y0           // [a0,b0,a1,b1 | a2,b2,a3,b3]
    VMOVUPS 32(SI), Y1         // [a4,b4,a5,b5 | a6,b6,a7,b7]

    // Gather evens / odds within each 128-bit lane
    VSHUFPS $0x88, Y1, Y0, Y2  // [a0,a1,a4,a5 | a2,a3,a6,a7]
    VSHUFPS $0xDD, Y1, Y0, Y3  // [b0,b1,b4,b5 | b2,b3,b6,b7]

    // Reorder Y2 -> [a0,a1,a2,a3 | a4,a5,a6,a7]
    VPERM2F128 $0x01, Y2, Y2, Y4  // [a2,a3,a6,a7 | a0,a1,a4,a5]
    VUNPCKLPD Y4, Y2, Y5
    VUNPCKHPD Y4, Y2, Y6
    VPERM2F128 $0x20, Y6, Y5, Y7  // a's in order

    // Reorder Y3 -> [b0,b1,b2,b3 | b4,b5,b6,b7]
    VPERM2F128 $0x01, Y3, Y3, Y4
    VUNPCKLPD Y4, Y3, Y5
    VUNPCKHPD Y4, Y3, Y6
    VPERM2F128 $0x20, Y6, Y5, Y4  // b's in order

    VMOVUPS Y7, (DX)           // store a
    VMOVUPS Y4, (R8)           // store b

    ADDQ $64, SI               // src += 16 * 4
    ADDQ $32, DX               // a += 8 * 4
    ADDQ $32, R8               // b += 8 * 4
    DECQ AX
    JNZ  deinterleave2_avx_loop8

deinterleave2_avx_remainder:
    ANDQ $7, CX
    JZ   deinterleave2_avx_done

deinterleave2_avx_scalar:
    MOVL (SI), AX
    MOVL 4(SI), BX
    MOVL AX, (DX)
    MOVL BX, (R8)
    ADDQ $8, SI
    ADDQ $4, DX
    ADDQ $4, R8
    DECQ CX
    JNZ  deinterleave2_avx_scalar

deinterleave2_avx_done:
    VZEROUPPER
    RET

// Arithmetic, decorrelation and fixed-predictor kernels.
//
// Unlike the (de)interleave kernels above (pure 32-bit-lane data movement on
// AVX1 float shuffles), these do integer ALU work on 256-bit lanes, which
// requires AVX2 (VPADDD/VPSUBD/VPSRAD/VPSLLD/VPAND/VPOR). They are dispatched
// from i32_amd64.go gated on the AVX2 CPU feature, with the pure-Go reference as
// the fallback. Each processes 8 int32 (one YMM) per iteration with a scalar
// tail. The Go assembler's 3-operand order is dst-last: VPSUBD a, b, c is
// c = b - a.

// func addAVX2(dst, a, b []int32)
TEXT ·addAVX2(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVQ b_base+48(FP), DI

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   add_remainder

add_loop8:
    VMOVDQU (SI), Y0
    VMOVDQU (DI), Y1
    VPADDD  Y1, Y0, Y2         // Y2 = a + b
    VMOVDQU Y2, (DX)
    ADDQ $32, SI
    ADDQ $32, DI
    ADDQ $32, DX
    DECQ AX
    JNZ  add_loop8

add_remainder:
    ANDQ $7, CX
    JZ   add_done

add_scalar:
    MOVL (SI), AX
    ADDL (DI), AX
    MOVL AX, (DX)
    ADDQ $4, SI
    ADDQ $4, DI
    ADDQ $4, DX
    DECQ CX
    JNZ  add_scalar

add_done:
    VZEROUPPER
    RET

// func subAVX2(dst, a, b []int32)
TEXT ·subAVX2(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVQ b_base+48(FP), DI

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   sub_remainder

sub_loop8:
    VMOVDQU (SI), Y0
    VMOVDQU (DI), Y1
    VPSUBD  Y1, Y0, Y2         // Y2 = a - b
    VMOVDQU Y2, (DX)
    ADDQ $32, SI
    ADDQ $32, DI
    ADDQ $32, DX
    DECQ AX
    JNZ  sub_loop8

sub_remainder:
    ANDQ $7, CX
    JZ   sub_done

sub_scalar:
    MOVL (SI), AX
    SUBL (DI), AX
    MOVL AX, (DX)
    ADDQ $4, SI
    ADDQ $4, DI
    ADDQ $4, DX
    DECQ CX
    JNZ  sub_scalar

sub_done:
    VZEROUPPER
    RET

// func minMaxAVX2(res []int32) (minVal, maxVal int32)
// Signed int32 min and max over res in one pass. The dispatch gates len(res) >=
// 8, so at least one full 8-element block exists: the min and max accumulators
// start from block 0 and fold the remaining full blocks with VPMINSD/VPMAXSD,
// the last 8 elements are one more block when n is not a multiple of 8 (an element
// may count twice), and a horizontal reduce collapses the 8 lanes to a scalar. Every
// compare is signed, so the int32 sign bit is honored exactly like minMaxGo.
TEXT ·minMaxAVX2(SB), NOSPLIT, $0-32
    MOVQ res_base+0(FP), R8
    MOVQ res_len+8(FP), CX           // n (>=8)
    VMOVDQU (R8), Y0                 // min acc = block 0
    VMOVDQU (R8), Y1                 // max acc = block 0
    MOVQ CX, AX
    SHRQ $3, AX                      // AX = full 8-element blocks (>=1)
    DECQ AX                          // blocks remaining after block 0
    JZ   mm_overlap                  // single block: accumulators already hold it
    LEAQ 32(R8), SI                  // working res ptr at block 1
mm_loop:
    VMOVDQU (SI), Y2
    VPMINSD Y2, Y0, Y0               // Y0 = lanewise min(Y2, Y0)
    VPMAXSD Y2, Y1, Y1               // Y1 = lanewise max(Y2, Y1)
    ADDQ $32, SI
    DECQ AX
    JNZ  mm_loop

mm_overlap:
    TESTQ $7, CX
    JZ   mm_reduce
    VMOVDQU -32(R8)(CX*4), Y2        // the last 8, some of them a second time
    VPMINSD Y2, Y0, Y0
    VPMAXSD Y2, Y1, Y1

mm_reduce:
    // horizontal min of Y0 -> AX (low 32 bits), max of Y1 -> DX (low 32 bits)
    VEXTRACTI128 $1, Y0, X3
    VPMINSD X3, X0, X0               // fold lanes 4..7 into 0..3
    VPSHUFD $0x4E, X0, X3           // swap 64-bit halves
    VPMINSD X3, X0, X0
    VPSHUFD $0xB1, X0, X3           // swap 32-bit within pairs
    VPMINSD X3, X0, X0              // lane0 = min over all 8 lanes
    VMOVQ X0, AX                     // EAX = running min

    VEXTRACTI128 $1, Y1, X3
    VPMAXSD X3, X1, X1
    VPSHUFD $0x4E, X1, X3
    VPMAXSD X3, X1, X1
    VPSHUFD $0xB1, X1, X3
    VPMAXSD X3, X1, X1
    VMOVQ X1, DX                     // EDX = running max

    MOVL AX, minVal+24(FP)
    MOVL DX, maxVal+28(FP)
    VZEROUPPER
    RET

// Tier-3 reduction and element-wise kernels (AVX2).
//
// Both receive pre-clamped slices from the public API, so a_len (or dst_len)
// is the trusted element count and no in-assembly clamp exists.

// func sumAVX2(a []int32) int32
// Wrapping int32 sum: VPADDD folds 8-lane blocks into a vector accumulator, a
// horizontal add reduces it, and a 32-bit scalar tail adds the (n mod 8)
// remainder. Every add wraps in a 32-bit lane, and wrapping addition is
// associative, so the lane split and reduction order are bit-identical to
// sumGo for every input, including forced overflow.
TEXT ·sumAVX2(SB), NOSPLIT, $0-28
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX

    VPXOR Y0, Y0, Y0           // int32 accumulator = 0

    MOVQ CX, AX
    SHRQ $3, AX                // AX = n / 8
    JZ   sum_avx2_reduce

sum_avx2_loop8:
    VMOVDQU (SI), Y1
    VPADDD Y1, Y0, Y0          // accumulate (wrapping)
    ADDQ $32, SI
    DECQ AX
    JNZ  sum_avx2_loop8

sum_avx2_reduce:
    VEXTRACTI128 $1, Y0, X1
    VPADDD X1, X0, X0          // fold 8 -> 4 int32
    VPSHUFD $0x4E, X0, X1      // swap 64-bit halves
    VPADDD X1, X0, X0
    VPSHUFD $0xB1, X0, X1      // swap 32-bit within pairs
    VPADDD X1, X0, X0
    VMOVQ X0, AX               // low int32 = vector total (in EAX)

    ANDQ $7, CX
    JZ   sum_avx2_done

sum_avx2_scalar:
    MOVL (SI), BX
    ADDL BX, AX                // 32-bit add: wraps like sumGo
    ADDQ $4, SI
    DECQ CX
    JNZ  sum_avx2_scalar

sum_avx2_done:
    MOVL AX, ret+24(FP)
    VZEROUPPER
    RET

// func absAVX2(dst, a []int32)
// Wrapping absolute value, 8 lanes per iteration: VPABSD wraps at the type
// minimum (abs(MinInt32) = MinInt32 in a 32-bit lane), which is absGo's
// contract. The last 4 elements are one XMM block, which may overlap the ones before
// it. It is loaded first and stored last, because dst may be a. That needs len(dst) >= 4.
TEXT ·absAVX2(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI

    VPABSD -16(SI)(CX*4), X1   // the last 4, loaded before the first store
    LEAQ -16(DX)(CX*4), R8
    TESTQ $4, CX               // n % 8 >= 4?
    JZ   abs_avx2_blocks8
    VPABSD (SI), X0
    VMOVDQU X0, (DX)
    ADDQ $16, SI
    ADDQ $16, DX

abs_avx2_blocks8:
    SHRQ $3, CX                // CX = n / 8
    JZ   abs_avx2_last

abs_avx2_loop8:
    VPABSD (SI), Y0
    VMOVDQU Y0, (DX)
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ CX
    JNZ  abs_avx2_loop8

abs_avx2_last:
    VMOVDQU X1, (R8)
    VZEROUPPER
    RET

// func negWhereNegAVX2(dst, mag []int32, sign []float32)
// Branchless conditional negate, 8 lanes per iteration. VPSRAD $31 on the raw
// float32 sign lanes broadcasts each sign bit to a full-width int32 mask m
// (all-ones iff the sign bit is set, so -0.0/-Inf/-NaN negate); VPXOR then
// VPSUBD apply (mag ^ m) - m, which is -mag when m = -1 (MinInt32 wraps to
// itself) and mag when m = 0. Bit-identical to negWhereNegGo. The scalar tail
// does the same on 32-bit GPRs with SARL/XORL/SUBL, where NEGL-equivalent wrap
// of MinInt32 stays MinInt32. Frame is 3 slice headers: dst+0, mag+24, sign+48.
TEXT ·negWhereNegAVX2(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ mag_base+24(FP), SI
    MOVQ sign_base+48(FP), DI

    MOVQ CX, AX
    SHRQ $3, AX                // AX = n / 8
    JZ   negwhereneg_avx2_tail

negwhereneg_avx2_loop8:
    VMOVDQU (DI), Y1           // sign lanes (raw float32 bits)
    VPSRAD  $31, Y1, Y1        // Y1 = sign >> 31 = mask m
    VMOVDQU (SI), Y0           // mag
    VPXOR   Y1, Y0, Y0         // mag ^ m
    VPSUBD  Y1, Y0, Y0         // (mag ^ m) - m
    VMOVDQU Y0, (DX)
    ADDQ $32, SI
    ADDQ $32, DI
    ADDQ $32, DX
    DECQ AX
    JNZ  negwhereneg_avx2_loop8

negwhereneg_avx2_tail:
    ANDQ $7, CX
    JZ   negwhereneg_avx2_done

negwhereneg_avx2_scalar:
    MOVL (DI), BX              // sign bits
    SARL $31, BX               // BX = mask m
    MOVL (SI), AX              // mag
    XORL BX, AX                // mag ^ m
    SUBL BX, AX                // (mag ^ m) - m
    MOVL AX, (DX)
    ADDQ $4, SI
    ADDQ $4, DI
    ADDQ $4, DX
    DECQ CX
    JNZ  negwhereneg_avx2_scalar

negwhereneg_avx2_done:
    VZEROUPPER
    RET

// Fixed-point scale-by-scalar kernels (AVX2).
//
// AVX2 has VPMULDQ (signed 32x32 -> 64) but no 64-bit ARITHMETIC shift (VPSRAQ is
// AVX-512). The kernels lean on one fact: for a 64-bit product p with |p| <= 2^62
// and result = int32(p >> s), the LOW 32 bits of a LOGICAL shift (VPSRLQ $s) equal
// the low 32 bits of the arithmetic shift. Result bit i (0..31) reads p bit (i+s),
// and i+s <= 31+31 = 62 <= 63 is always a real bit of p for both shift kinds; the
// two differ only in bits >= 32 (sign-fill vs zero-fill), which the int32() cast
// discards. So VPSRLQ then keep the low 32 bits is exact, including the
// a=k=MinInt32 wrap (2^62 >> 31 = 2^31 -> MinInt32). No EVEX is emitted: VPMULDQ,
// VPSRLQ, VPSLLQ and VPBLENDD are all AVX2, and k reaches the vector via VMOVD to
// an xmm then the AVX2 xmm->ymm VPBROADCASTD (VEX). The GP-register-source
// VPBROADCASTD is AVX-512-only and would SIGILL on an AVX2-only core, so it is
// avoided; k is sign-extended to int32 first (int32 for Q31, int16 for Q15) since
// VPMULDQ is a signed 32x32 multiply.
//
// Per 8 int32: VPMULDQ folds the even 32-bit lanes (0,2,4,6) into 4 int64
// products; VPSRLQ $32 slides the odd lanes (1,3,5,7) into even positions for a
// second VPMULDQ; each product set is VPSRLQ $s so its low 32 bits hold the
// result lane; VPSLLQ $32 lifts the odd results to positions 1,3,5,7; and
// VPBLENDD $0xAA merges even (mask bit 0 -> second source) with odd (mask bit 1 ->
// first source). The Go operand order is VPBLENDD $imm, YfromMask1, YfromMask0,
// Ydst, so the shifted-odd register is listed FIRST. The scalar tail does the same
// in 64-bit GPRs (MOVLQSX, IMULQ, SARQ $s, MOVL store). dst may alias a exactly:
// each block/lane reads a before it stores dst. Frame is two slice headers plus
// the scalar k: dst+0, a+24, k+48.

// func scaleQ31AVX2(dst, a []int32, k int32)
TEXT ·scaleQ31AVX2(SB), NOSPLIT, $0-52
    MOVQ    dst_base+0(FP), DX
    MOVQ    dst_len+8(FP), CX
    MOVQ    a_base+24(FP), SI
    MOVLQSX k+48(FP), BX          // BX = int64(k) for the scalar tail
    VMOVD   BX, X3                // low 32 bits = int32(k)
    VPBROADCASTD X3, Y3           // AVX2 xmm->ymm broadcast: k in all 8 int32 lanes

    MOVQ CX, AX
    SHRQ $3, AX                   // AX = n / 8
    JZ   scaleq31_avx2_tail

scaleq31_avx2_loop8:
    VMOVDQU  (SI), Y0             // a[i..i+7]
    VPMULDQ  Y3, Y0, Y4           // even-lane products a0,a2,a4,a6 * k (4x int64)
    VPSRLQ   $32, Y0, Y1          // slide odd lanes a1,a3,a5,a7 into even positions
    VPMULDQ  Y3, Y1, Y5           // odd-lane products a1,a3,a5,a7 * k (4x int64)
    VPSRLQ   $31, Y4, Y4          // low 32 of each int64 = even result lanes
    VPSRLQ   $31, Y5, Y5          // low 32 of each int64 = odd result lanes
    VPSLLQ   $32, Y5, Y5          // lift odd results to 32-bit positions 1,3,5,7
    VPBLENDD $0xAA, Y5, Y4, Y2    // lanes 1,3,5,7 <- Y5 (odd), 0,2,4,6 <- Y4 (even)
    VMOVDQU  Y2, (DX)
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ AX
    JNZ  scaleq31_avx2_loop8

scaleq31_avx2_tail:
    ANDQ $7, CX
    JZ   scaleq31_avx2_done

scaleq31_avx2_scalar:
    MOVLQSX (SI), AX              // int64(a[i])
    IMULQ   BX, AX                // a[i] * k (64-bit, no overflow: |p| <= 2^62)
    SARQ    $31, AX               // arithmetic shift right 31
    MOVL    AX, (DX)              // low 32 bits: wraps like int32()
    ADDQ $4, SI
    ADDQ $4, DX
    DECQ CX
    JNZ  scaleq31_avx2_scalar

scaleq31_avx2_done:
    VZEROUPPER
    RET

// func scaleQ15AVX2(dst, a []int32, k int16)
// Identical recombine to scaleQ31AVX2 with a shift of 15. k is a signed int16, so
// it is sign-extended to int32 before the broadcast (VPMULDQ is signed 32x32) and
// to int64 for the tail; |k * a[i]| <= 2^46, well inside the int64 product.
TEXT ·scaleQ15AVX2(SB), NOSPLIT, $0-50
    MOVQ    dst_base+0(FP), DX
    MOVQ    dst_len+8(FP), CX
    MOVQ    a_base+24(FP), SI
    MOVWQSX k+48(FP), BX          // BX = int64(k), sign-extended int16 (also tail k)
    VMOVD   BX, X3                // low 32 bits = int32(k)
    VPBROADCASTD X3, Y3           // AVX2 xmm->ymm broadcast of int32(k)

    MOVQ CX, AX
    SHRQ $3, AX                   // AX = n / 8
    JZ   scaleq15_avx2_tail

scaleq15_avx2_loop8:
    VMOVDQU  (SI), Y0             // a[i..i+7]
    VPMULDQ  Y3, Y0, Y4           // even-lane products a0,a2,a4,a6 * k (4x int64)
    VPSRLQ   $32, Y0, Y1          // slide odd lanes a1,a3,a5,a7 into even positions
    VPMULDQ  Y3, Y1, Y5           // odd-lane products a1,a3,a5,a7 * k (4x int64)
    VPSRLQ   $15, Y4, Y4          // low 32 of each int64 = even result lanes
    VPSRLQ   $15, Y5, Y5          // low 32 of each int64 = odd result lanes
    VPSLLQ   $32, Y5, Y5          // lift odd results to 32-bit positions 1,3,5,7
    VPBLENDD $0xAA, Y5, Y4, Y2    // lanes 1,3,5,7 <- Y5 (odd), 0,2,4,6 <- Y4 (even)
    VMOVDQU  Y2, (DX)
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ AX
    JNZ  scaleq15_avx2_loop8

scaleq15_avx2_tail:
    ANDQ $7, CX
    JZ   scaleq15_avx2_done

scaleq15_avx2_scalar:
    MOVLQSX (SI), AX              // int64(a[i])
    IMULQ   BX, AX                // k * a[i] (64-bit, |p| <= 2^46)
    SARQ    $15, AX               // arithmetic shift right 15
    MOVL    AX, (DX)              // low 32 bits: wraps like int32()
    ADDQ $4, SI
    ADDQ $4, DX
    DECQ CX
    JNZ  scaleq15_avx2_scalar

scaleq15_avx2_done:
    VZEROUPPER
    RET

// func gainQ31AVX2(dst, a []int32, gain int32, preShift, postShift int)
// Fused Q31 gain: dst[i] = PSHR32(MULT32_32_Q31(SHL32(a[i], preShift), gain), postShift).
// The MULT32_32_Q31 core is scaleQ31AVX2 verbatim (VPMULDQ even/odd, VPSRLQ $31,
// VPBLENDD recombine); this kernel wraps it in a pre-shift and a rounding post-shift:
//   - VPSLLD by the runtime preShift count (an XMM operand) applies SHL32 to the
//     8 int32 lanes BEFORE the widen, so the shifted value stays in int32 range and
//     |x*gain| <= 2^62. The VPSRLQ $31 low-32 trick therefore still holds exactly as
//     in scaleQ31AVX2 (bit i+31 <= 62 is a real product bit), and the odd-lane
//     VPSRLQ $32 slide reads the already-shifted Y0.
//   - VPADDD adds the broadcast rounding bias (int32(1)<<postShift)>>1, wrapping in
//     int32 lanes exactly like libopus PSHR32; bias is 0 when postShift == 0.
//   - VPSRAD by the runtime postShift count (an XMM operand) is the arithmetic
//     (sign-preserving, truncating) right shift; the bias already gave round-half-up.
// bias is formed in a 32-bit GPR (SHLL then arithmetic SARL $1) so postShift == 31
// sign-extends to 0xC0000000, matching (int32(1)<<31)>>1. The scalar tail SHLL/
// MOVLQSX (sign-extend AFTER the wrapping shift), IMULQ, SARQ $31, ADDL bias,
// SARL to close out lengths that are not a multiple of 8. Registers: DX/SI/DI the
// slices, BX=int64(gain), R8=preShift, R9=postShift, R10=bias, CX stages the CL
// shift counts, Y3=gain, Y5=bias, X6/X7 the vector shift counts (loaded by VEX VMOVD,
// not legacy MOVQ, so the upper YMM state the gain broadcast dirtied costs no AVX-SSE
// transition assist, see #268); no R14/R15/BP.
// preShift and postShift must be in [0, 31]. Frame: dst+0, a+24, gain+48, preShift+56,
// postShift+64.
TEXT ·gainQ31AVX2(SB), NOSPLIT, $0-72
    MOVQ    dst_base+0(FP), DX
    MOVQ    a_base+24(FP), SI
    MOVLQSX gain+48(FP), BX          // BX = int64(gain) for the scalar tail
    MOVQ    preShift+56(FP), R8
    MOVQ    postShift+64(FP), R9

    MOVL    $1, R10                  // bias = (int32(1)<<postShift)>>1, in a 32-bit GPR
    MOVQ    R9, CX
    SHLL    CX, R10                  // 1 << postShift (wraps to 0x80000000 at 31)
    SARL    $1, R10                  // arithmetic >>1: 0xC0000000 at 31, else 1<<(postShift-1)

    VMOVD   BX, X3
    VPBROADCASTD X3, Y3              // gain in all 8 int32 lanes
    VMOVD   R8, X6                   // preShift count for VPSLLD (reads the low 64 bits). VEX
                                     // VMOVD, not legacy MOVQ, so the upper YMM state the
                                     // VPBROADCASTD above dirtied costs no AVX-SSE transition
                                     // assist (#268). VMOVD zero-extends the 32-bit count, so
                                     // the low 64 is identical to MOVQ for shifts in [0,31].
    VMOVD   R9, X7                   // postShift count for VPSRAD (same VEX rationale)
    VMOVD   R10, X5
    VPBROADCASTD X5, Y5              // bias in all 8 int32 lanes

    MOVQ    dst_len+8(FP), CX
    MOVQ    CX, DI                   // DI = n (for the tail)
    SHRQ    $3, CX                   // CX = n / 8
    JZ      gainq31_avx2_tail

gainq31_avx2_loop8:
    VMOVDQU  (SI), Y0                // a[i..i+7]
    VPSLLD   X6, Y0, Y0             // SHL32: int32 lanes << preShift (wrapping)
    VPMULDQ  Y3, Y0, Y4            // even-lane products x0,x2,x4,x6 * gain (4x int64)
    VPSRLQ   $32, Y0, Y1           // slide shifted odd lanes into even positions
    VPMULDQ  Y3, Y1, Y2           // odd-lane products x1,x3,x5,x7 * gain (4x int64)
    VPSRLQ   $31, Y4, Y4          // low 32 = even MULT32_32_Q31 lanes
    VPSRLQ   $31, Y2, Y2          // low 32 = odd MULT32_32_Q31 lanes
    VPSLLQ   $32, Y2, Y2          // lift odd results to positions 1,3,5,7
    VPBLENDD $0xAA, Y2, Y4, Y4    // recombine even/odd int32 lanes
    VPADDD   Y5, Y4, Y4           // + bias (wrapping int32 lanes)
    VPSRAD   X7, Y4, Y4           // arithmetic >> postShift per int32 lane
    VMOVDQU  Y4, (DX)
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ CX
    JNZ  gainq31_avx2_loop8

gainq31_avx2_tail:
    ANDQ $7, DI
    JZ   gainq31_avx2_done

gainq31_avx2_scalar:
    MOVL    (SI), AX                 // a[i]
    MOVQ    R8, CX
    SHLL    CX, AX                   // SHL32: wraps in 32 bits (count in CL)
    MOVLQSX AX, AX                   // sign-extend the WRAPPED x to int64
    IMULQ   BX, AX                   // x * gain (|p| <= 2^62)
    SARQ    $31, AX                  // MULT32_32_Q31
    ADDL    R10, AX                  // + bias, 32-bit wrapping add
    MOVQ    R9, CX
    SARL    CX, AX                   // arithmetic >> postShift in 32 bits
    MOVL    AX, (DX)
    ADDQ $4, SI
    ADDQ $4, DX
    DECQ DI
    JNZ  gainq31_avx2_scalar

gainq31_avx2_done:
    VZEROUPPER
    RET

// func butterflyAVX2(lo, hi []int32)
// In-place radix-2 butterfly, 8 int32 per iteration: each block loads lo and hi,
// forms the wrapping sum (VPADDD) and difference (VPSUBD) into fresh registers
// BEFORE storing either, then writes lo = lo+hi and hi = lo-hi. Reading the whole
// block of both inputs before either store is what makes the in-place update safe
// and is also why lo and hi must not overlap. The scalar tail does the same on
// 32-bit GPRs, computing the sum in R8 while AX still holds lo so SUBL forms the
// difference from the unmodified lo. Every add/sub wraps in a 32-bit lane, matching
// butterflyGo exactly. Frame is two slice headers: lo+0, hi+24.
TEXT ·butterflyAVX2(SB), NOSPLIT, $0-48
    MOVQ lo_base+0(FP), SI
    MOVQ lo_len+8(FP), CX
    MOVQ hi_base+24(FP), DI

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   butterfly_remainder

butterfly_loop8:
    VMOVDQU (SI), Y0          // lo block
    VMOVDQU (DI), Y1          // hi block
    VPADDD  Y1, Y0, Y2        // Y2 = lo + hi
    VPSUBD  Y1, Y0, Y3        // Y3 = lo - hi
    VMOVDQU Y2, (SI)          // lo = lo + hi
    VMOVDQU Y3, (DI)          // hi = lo - hi
    ADDQ $32, SI
    ADDQ $32, DI
    DECQ AX
    JNZ  butterfly_loop8

butterfly_remainder:
    ANDQ $7, CX
    JZ   butterfly_done

butterfly_scalar:
    MOVL (SI), AX             // lo
    MOVL (DI), BX             // hi
    MOVL AX, R8
    ADDL BX, R8              // R8 = lo + hi (wraps in 32-bit)
    SUBL BX, AX              // AX = lo - hi (AX still holds lo)
    MOVL R8, (SI)            // lo = lo + hi
    MOVL AX, (DI)            // hi = lo - hi
    ADDQ $4, SI
    ADDQ $4, DI
    DECQ CX
    JNZ  butterfly_scalar

butterfly_done:
    VZEROUPPER
    RET

// func maxAbsAVX2(a []int32) int32
// Peak magnitude with celtMaxabs32 semantics: the same signed int32 min/max
// reduction as minMaxAVX2 (VMOVDQU block 0 into both accumulators, VPMINSD/
// VPMAXSD fold, an overlapping last block, horizontal reduce to a scalar min in AX
// and max in DX), then a combine to max(maxVal, -minVal). NEGL forms -minVal with
// the two's-complement wrap (-MinInt32 == MinInt32), and the signed CMPL/JGE
// picks the larger of maxVal and -minVal. The dispatch gates len(a) >= 8, so at
// least one full 8-element block exists; every compare is signed, matching
// maxAbsGo exactly. Frame is one slice header plus the int32 return: a+0, ret+24.
TEXT ·maxAbsAVX2(SB), NOSPLIT, $0-28
    MOVQ a_base+0(FP), R8
    MOVQ a_len+8(FP), CX             // n (>=8)
    VMOVDQU (R8), Y0                 // min acc = block 0
    VMOVDQU (R8), Y1                 // max acc = block 0
    MOVQ CX, AX
    SHRQ $3, AX                      // AX = full 8-element blocks (>=1)
    DECQ AX                          // blocks remaining after block 0
    JZ   maxabs_overlap              // single block: accumulators already hold it
    LEAQ 32(R8), SI                  // working ptr at block 1
maxabs_loop:
    VMOVDQU (SI), Y2
    VPMINSD Y2, Y0, Y0               // Y0 = lanewise min(Y2, Y0)
    VPMAXSD Y2, Y1, Y1               // Y1 = lanewise max(Y2, Y1)
    ADDQ $32, SI
    DECQ AX
    JNZ  maxabs_loop

maxabs_overlap:
    TESTQ $7, CX
    JZ   maxabs_reduce
    VMOVDQU -32(R8)(CX*4), Y2        // the last 8, some of them a second time
    VPMINSD Y2, Y0, Y0
    VPMAXSD Y2, Y1, Y1

maxabs_reduce:
    // horizontal min of Y0 -> AX (low 32 bits), max of Y1 -> DX (low 32 bits)
    VEXTRACTI128 $1, Y0, X3
    VPMINSD X3, X0, X0               // fold lanes 4..7 into 0..3
    VPSHUFD $0x4E, X0, X3            // swap 64-bit halves
    VPMINSD X3, X0, X0
    VPSHUFD $0xB1, X0, X3            // swap 32-bit within pairs
    VPMINSD X3, X0, X0               // lane0 = min over all 8 lanes
    VMOVQ X0, AX                     // EAX = running min

    VEXTRACTI128 $1, Y1, X3
    VPMAXSD X3, X1, X1
    VPSHUFD $0x4E, X1, X3
    VPMAXSD X3, X1, X1
    VPSHUFD $0xB1, X1, X3
    VPMAXSD X3, X1, X1
    VMOVQ X1, DX                     // EDX = running max

    NEGL AX                          // AX = -min (wrapping; -MinInt32 == MinInt32)
    CMPL DX, AX                      // signed max vs -min
    JGE  maxabs_ret_max              // max >= -min: result = max (DX)
    MOVL AX, DX                      // else result = -min
maxabs_ret_max:
    MOVL DX, ret+24(FP)
    VZEROUPPER
    RET

// func sumSqShiftedQ31AVX2(a []int32, shift int) int32
// Wrapping int32 sum of pre-shifted Q31 squares, 8 int32 per iteration. Each block
// left-shifts the eight int32 lanes by the runtime shift count (VPSLLD with an XMM
// count applies SHL32 in 32-bit lanes, so the value stays in int32 range BEFORE the
// widen), then squares them with the scaleQ31AVX2 recombine: VPMULDQ gives the four
// even-lane squares x0,x2,x4,x6 as int64, VPSRLQ $32 slides the already-shifted odd
// lanes down for a second VPMULDQ, each product is shifted right 31 (VPSRLQ $31 --
// the square is non-negative so bit 63 is clear and the logical shift equals the
// arithmetic one, low 32 = the MULT32_32_Q31 term). Because this is a reduction the
// terms are never reassembled into lane order: each >>31 result is <= 2^31 so the odd
// int32 half of every int64 lane is zero, and two VPADDD (32-bit lanes, deliberately not
// VPADDQ, so no carry crosses into those zero halves) accumulate the even (Y4) and odd
// (Y5) term vectors straight into the 8-lane int32 accumulator (wrapping); lanes 1,3,5,7
// stay zero. After the loop the accumulator folds to a single int32
// exactly like sumAVX2 (VEXTRACTI128 + VPADDD + two VPSHUFD folds), and the scalar
// tail closes out the (n mod 8) residuals: SHLL wraps x in 32 bits, MOVLQSX sign-
// extends it, IMULQ forms x*x (|x| <= 2^31 so |p| <= 2^62 fits int64), SARQ $31
// takes the term, and ADDL accumulates it wrapping. Because wrapping int32 addition
// is associative, the 8-lane split plus the fold is bit-identical to
// sumSqShiftedQ31Go for every input. The dispatch guarantees shift in [0,31], so
// VPSLLD (saturates to 0 past 31) and SHLL (masks the count to 5 bits) never
// disagree on an out-of-range count. Registers SI/DI/CX/AX/DX/R8 and
// X6/Y0/Y1/Y4/Y5/Y7 (Y2 no longer used since the reduction accumulates the term
// halves directly); no R14/R15/BP. Frame: a+0, shift+24, ret+32.
TEXT ·sumSqShiftedQ31AVX2(SB), NOSPLIT, $0-36
    MOVQ a_base+0(FP), SI
    MOVQ shift+24(FP), R8
    VMOVD R8, X6                  // VPSLLD count = shift; VEX move (not legacy MOVQ) so a
                                  // caller with dirty upper YMM state pays no AVX-SSE assist
    VPXOR Y7, Y7, Y7              // wrapping int32 accumulator = 0

    MOVQ a_len+8(FP), DI          // DI = n (also the tail count)
    MOVQ DI, CX
    SHRQ $3, CX                   // CX = n / 8
    JZ   sumsq_avx2_reduce

sumsq_avx2_loop8:
    VMOVDQU  (SI), Y0             // a[i..i+7]
    VPSLLD   X6, Y0, Y0           // x = a << shift (wrapping in 32-bit lanes)
    VPMULDQ  Y0, Y0, Y4          // even lanes x0,x2,x4,x6 squared -> 4x int64
    VPSRLQ   $32, Y0, Y1          // slide shifted odd lanes into even positions
    VPMULDQ  Y1, Y1, Y5         // odd lanes x1,x3,x5,x7 squared -> 4x int64
    VPSRLQ   $31, Y4, Y4         // low 32 of each int64 = even Q31 terms
    VPSRLQ   $31, Y5, Y5         // low 32 of each int64 = odd Q31 terms
    VPADDD   Y4, Y7, Y7          // accumulate even terms (int32 lanes 0,2,4,6; 1,3,5,7 add 0)
    VPADDD   Y5, Y7, Y7          // accumulate odd terms into the same lanes (wrapping int32)
    ADDQ $32, SI
    DECQ CX
    JNZ  sumsq_avx2_loop8

sumsq_avx2_reduce:
    VEXTRACTI128 $1, Y7, X1
    VPADDD X1, X7, X7            // fold 8 -> 4 int32
    VPSHUFD $0x4E, X7, X1        // swap 64-bit halves
    VPADDD X1, X7, X7
    VPSHUFD $0xB1, X7, X1        // swap 32-bit within pairs
    VPADDD X1, X7, X7
    VMOVD X7, DX                 // EDX = vector total (low int32); VEX extract keeps the
                                 // whole kernel off the legacy-SSE path through VZEROUPPER

    ANDQ $7, DI
    JZ   sumsq_avx2_done

sumsq_avx2_scalar:
    MOVL    (SI), AX
    MOVQ    R8, CX
    SHLL    CX, AX              // x = a << shift (wraps in 32 bits, count in CL)
    MOVLQSX AX, AX              // sign-extend the WRAPPED x to int64
    IMULQ   AX, AX              // x * x (|x| <= 2^31 so |p| <= 2^62)
    SARQ    $31, AX             // MULT32_32_Q31 (square >= 0, arithmetic == logical)
    ADDL    AX, DX              // + term, wrapping int32 add
    ADDQ $4, SI
    DECQ DI
    JNZ  sumsq_avx2_scalar

sumsq_avx2_done:
    MOVL DX, ret+32(FP)
    VZEROUPPER
    RET

// func firValidQ15AVX2(dst, x []int32, taps []int16)
// int32 valid convolution in correlation orientation with int16 Q15 taps,
// vectorized over the OUTPUT index: 8 outputs per iteration. For output block i
// the accumulator Y2 starts at zero and, for each tap j, loads the sliding window
// x[i+j .. i+j+7] (one unaligned VMOVDQU that supplies the tap-j contribution for
// all 8 outputs at once, since output i+k reads lane k of the window), broadcasts
// taps[j] sign-extended to int32, forms the 8 Q15-TRUNCATED products with the
// exact scaleQ15AVX2 recombine (VPMULDQ even + VPSRLQ $32 slide + VPMULDQ odd,
// each VPSRLQ $15 to keep the low 32 = arithmetic-shift result, VPSLLQ $32 +
// VPBLENDD $0xAA to reassemble), and VPADDD-accumulates them (wrapping int32). The
// window pointer BX slides by 4 bytes per tap; the taps pointer R10 by 2. After
// all taps the 8 outputs are stored. 2 to 7 remaining outputs step back and take one
// more block, which ends with the last output. 4 to 7 outputs in all take one block
// whose lanes are the first 4 and the last 4 outputs. One remaining output runs the
// inner tap loop in scalar code (MOVLQSX/MOVWQSX, IMULQ, SARQ $15, ADDL). Each product
// is truncated before it is added, so the result is bit-exact with firValidQ15Go. The
// dispatch gates n = len(dst) >= 4, which the kernel needs, and it reads x only up to
// index n-1+len(taps)-1 <= len(x)-1, so there is no over-read. dst must not overlap x. Frame is dst+x+taps slice headers: dst+0, x+24, taps+48.
TEXT ·firValidQ15AVX2(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX        // n = number of outputs
    MOVQ x_base+24(FP), SI        // x base = window base for output block 0
    MOVQ taps_base+48(FP), DI     // taps base (constant)
    MOVQ taps_len+56(FP), R8      // number of taps (>=1)

    MOVQ CX, R9
    SHRQ $3, R9                   // R9 = n / 8 = full 8-output blocks
    JZ   fir_avx2_halves

fir_avx2_block:
    VPXOR Y2, Y2, Y2             // acc = 0
    MOVQ  SI, BX                 // BX = window pointer = block base
    MOVQ  DI, R10                // R10 = taps pointer
    MOVQ  R8, R11                // R11 = tap counter
fir_avx2_tap:
    MOVWQSX (R10), AX           // AX = int64(taps[j]), sign-extended int16
    VMOVD   AX, X3
    VPBROADCASTD X3, Y3          // taps[j] in all 8 int32 lanes
    VMOVDQU  (BX), Y0            // window x[i+j .. i+j+7]
    VPMULDQ  Y3, Y0, Y4          // even-lane products (4x int64)
    VPSRLQ   $32, Y0, Y1         // slide odd lanes into even positions
    VPMULDQ  Y3, Y1, Y5          // odd-lane products (4x int64)
    VPSRLQ   $15, Y4, Y4         // low 32 of each = even result lanes
    VPSRLQ   $15, Y5, Y5         // low 32 of each = odd result lanes
    VPSLLQ   $32, Y5, Y5         // lift odd results to positions 1,3,5,7
    VPBLENDD $0xAA, Y5, Y4, Y6   // merge: 1,3,5,7 <- Y5 (odd), 0,2,4,6 <- Y4 (even)
    VPADDD   Y6, Y2, Y2          // acc += 8 Q15-truncated products (wrapping)
    ADDQ  $4, BX                 // slide window by 1 int32
    ADDQ  $2, R10                // next tap (int16)
    DECQ  R11
    JNZ   fir_avx2_tap
    VMOVDQU Y2, (DX)             // store 8 outputs
    ADDQ  $32, SI                // next block window base
    ADDQ  $32, DX                // next dst block
    DECQ  R9
    JNZ   fir_avx2_block

fir_avx2_tail:
    ANDQ $7, CX                  // n % 8 outputs are left
    JZ   fir_avx2_done
    CMPQ CX, $1                  // one alone costs less than another block
    JEQ  fir_avx2_tail_out
    SUBQ $8, CX                  // step back: one more block, which ends with the last output
    LEAQ (SI)(CX*4), SI
    LEAQ (DX)(CX*4), DX
    MOVL $1, R9
    XORL CX, CX
    JMP  fir_avx2_block

fir_avx2_halves:
    // 4 to 7 outputs: one block whose halves are the first 4 and the last 4.
    LEAQ -16(SI)(CX*4), R12      // window of the last 4
    VPXOR Y2, Y2, Y2
fir_avx2_halves_tap:
    MOVWQSX (DI), AX
    VMOVD   AX, X3
    VPBROADCASTD X3, Y3
    VMOVDQU (SI), X0
    VINSERTI128 $1, (R12), Y0, Y0
    VPMULDQ  Y3, Y0, Y4
    VPSRLQ   $32, Y0, Y1
    VPMULDQ  Y3, Y1, Y5
    VPSRLQ   $15, Y4, Y4
    VPSRLQ   $15, Y5, Y5
    VPSLLQ   $32, Y5, Y5
    VPBLENDD $0xAA, Y5, Y4, Y6
    VPADDD   Y6, Y2, Y2
    ADDQ  $4, SI
    ADDQ  $4, R12
    ADDQ  $2, DI
    DECQ  R8
    JNZ   fir_avx2_halves_tap
    VMOVDQU X2, (DX)
    VEXTRACTI128 $1, Y2, -16(DX)(CX*4)
    VZEROUPPER
    RET

fir_avx2_tail_out:
    XORL R11, R11               // acc32 = 0
    MOVQ SI, BX                 // BX = window pointer for this output
    MOVQ DI, R10                // R10 = taps pointer
    MOVQ R8, R12                // R12 = tap counter
fir_avx2_tail_tap:
    MOVWQSX (R10), AX          // int64(taps[j])
    MOVLQSX (BX), R13          // int64(x[i+j])
    IMULQ   R13, AX            // taps[j] * x[i+j] (|p| <= 2^46)
    SARQ    $15, AX            // Q15 truncating arithmetic shift
    ADDL    AX, R11            // acc32 += low 32 (wrapping)
    ADDQ    $4, BX             // slide window by 1 int32
    ADDQ    $2, R10            // next tap
    DECQ    R12
    JNZ     fir_avx2_tail_tap
    MOVL    R11, (DX)          // store output

fir_avx2_done:
    VZEROUPPER
    RET

// func firSymValidQ15AVX2(dst, x []int32, center int16, pairs []int16)
// int32 valid convolution in correlation orientation with a SYMMETRIC Q15 tap set
// (one center tap plus K = len(pairs) mirror pairs, window length 2K+1),
// vectorized over the OUTPUT index: 8 outputs per iteration. For output block i
// the center sample sits at c = i+K. The accumulator Y2 starts at the center
// contribution: load the center window x[c .. c+7] (VMOVDQU), broadcast center,
// form the 8 Q15-TRUNCATED products with the exact scaleQ15AVX2 recombine (VPMULDQ
// even + VPSRLQ $32 slide + VPMULDQ odd, VPSRLQ $15 each, VPSLLQ $32 + VPBLENDD
// $0xAA to reassemble), then add. For each pair k in [1,K] it loads the LEFT
// window x[c-k .. c-k+7] and the RIGHT window x[c+k .. c+k+7], adds them with
// VPADDD (wrapping int32) BEFORE the multiply, the single-truncation-per-pair
// contract that makes this bit-exact with libopus comb_filter_const_c, then
// broadcasts pairs[k-1], forms the 8 truncated products with the same recombine,
// and VPADDD-accumulates. The center base R10 slides +32 per block; the left
// pointer BX slides -4 per pair, the right pointer R13 +4, the coeff pointer R11
// +2. After all pairs the 8 outputs are stored. Remaining outputs are handled as in
// firValidQ15AVX2. The scalar code for one of them adds each mirror pair as a wrapping
// int32 sum (MOVL/ADDL) then sign-extends to int64 for the multiply
// (MOVLQSX/IMULQ/SARQ $15/ADDL), so the per-pair fold-then-truncate is preserved
// and the result is bit-exact with firSymValidQ15Go. The dispatch gates n =
// len(dst) >= 4, which the kernel needs, and it reads x only up to index (n-1)+2K <= len(x)-1 (and
// down to x[0] at i=0,k=K), so there is no over-read. dst must not overlap x.
// Frame is dst+x+center+pairs: dst+0, x+24, center+48, pairs+56 (bytes 50-55 are
// alignment padding before the 8-byte-aligned pairs slice header).
TEXT ·firSymValidQ15AVX2(SB), NOSPLIT, $0-80
    MOVQ    dst_base+0(FP), DX
    MOVQ    dst_len+8(FP), CX       // n = number of outputs
    MOVQ    x_base+24(FP), SI       // x base
    MOVWQSX center+48(FP), AX       // center tap, sign-extended int16
    VMOVD   AX, X7
    VPBROADCASTD X7, Y7             // center in all 8 int32 lanes (constant)
    MOVQ    pairs_base+56(FP), DI   // pairs base (constant)
    MOVQ    pairs_len+64(FP), R8    // K = number of mirror pairs (>=0)

    MOVQ    R8, R10
    SHLQ    $2, R10                 // K*4 bytes
    ADDQ    SI, R10                 // R10 = &x[K] = center window base for block 0

    MOVQ    CX, R9
    SHRQ    $3, R9                  // R9 = n / 8 = full 8-output blocks
    JZ      sym_avx2_halves

sym_avx2_block:
    // center contribution -> acc
    VMOVDQU  (R10), Y0              // center window x[c .. c+7]
    VPMULDQ  Y7, Y0, Y4            // even-lane products
    VPSRLQ   $32, Y0, Y1           // slide odd lanes into even positions
    VPMULDQ  Y7, Y1, Y5           // odd-lane products
    VPSRLQ   $15, Y4, Y4          // low 32 of each = even result lanes
    VPSRLQ   $15, Y5, Y5          // low 32 of each = odd result lanes
    VPSLLQ   $32, Y5, Y5          // lift odd results to positions 1,3,5,7
    VPBLENDD $0xAA, Y5, Y4, Y6    // merge even/odd
    VPXOR    Y2, Y2, Y2           // acc = 0
    VPADDD   Y6, Y2, Y2           // acc = center products (wrapping)

    MOVQ  R8, R12                  // R12 = pair counter = K
    TESTQ R12, R12
    JZ    sym_avx2_store           // K == 0: center only
    MOVQ  R10, BX                  // BX = left window pointer
    SUBQ  $4, BX                   // pair k=1 left = center - 1 int32
    MOVQ  R10, R13                 // R13 = right window pointer
    ADDQ  $4, R13                  // pair k=1 right = center + 1 int32
    MOVQ  DI, R11                  // R11 = pairs coeff pointer
sym_avx2_pair:
    MOVWQSX (R11), AX             // pairs[k-1], sign-extended int16
    VMOVD   AX, X3
    VPBROADCASTD X3, Y3           // coeff in all 8 lanes
    VMOVDQU (BX), Y0             // left window x[c-k .. c-k+7]
    VMOVDQU (R13), Y1            // right window x[c+k .. c+k+7]
    VPADDD  Y1, Y0, Y0          // left+right, wrapping int32, BEFORE the multiply
    VPMULDQ  Y3, Y0, Y4
    VPSRLQ   $32, Y0, Y1
    VPMULDQ  Y3, Y1, Y5
    VPSRLQ   $15, Y4, Y4
    VPSRLQ   $15, Y5, Y5
    VPSLLQ   $32, Y5, Y5
    VPBLENDD $0xAA, Y5, Y4, Y6
    VPADDD   Y6, Y2, Y2          // acc += 8 Q15-truncated folded products (wrapping)
    SUBQ  $4, BX                  // next pair: left moves down
    ADDQ  $4, R13                 // right moves up
    ADDQ  $2, R11                 // next coeff
    DECQ  R12
    JNZ   sym_avx2_pair
sym_avx2_store:
    VMOVDQU Y2, (DX)              // store 8 outputs
    ADDQ  $32, R10                // next block center base
    ADDQ  $32, DX                 // next dst block
    DECQ  R9
    JNZ   sym_avx2_block

sym_avx2_tail:
    ANDQ $7, CX                   // n % 8 outputs are left
    JZ   sym_avx2_done
    CMPQ CX, $1                   // one alone costs less than another block
    JEQ  sym_avx2_tail_out
    SUBQ $8, CX                   // step back: one more block, which ends with the last output
    LEAQ (R10)(CX*4), R10
    LEAQ (DX)(CX*4), DX
    MOVL $1, R9
    XORL CX, CX
    JMP  sym_avx2_block

sym_avx2_halves:
    // 4 to 7 outputs: one block whose halves are the first 4 and the last 4. R12 is the
    // distance between them.
    LEAQ -16(CX*4), R12
    VMOVDQU (R10), X0
    VINSERTI128 $1, (R10)(R12*1), Y0, Y0
    VPMULDQ  Y7, Y0, Y4
    VPSRLQ   $32, Y0, Y1
    VPMULDQ  Y7, Y1, Y5
    VPSRLQ   $15, Y4, Y4
    VPSRLQ   $15, Y5, Y5
    VPSLLQ   $32, Y5, Y5
    VPBLENDD $0xAA, Y5, Y4, Y2
    LEAQ 4(R10), R13              // right window of pair 1
    SUBQ $4, R10                  // left window of pair 1
    TESTQ R8, R8
    JZ    sym_avx2_halves_store
sym_avx2_halves_pair:
    MOVWQSX (DI), AX
    VMOVD   AX, X3
    VPBROADCASTD X3, Y3
    VMOVDQU (R10), X0
    VINSERTI128 $1, (R10)(R12*1), Y0, Y0
    VMOVDQU (R13), X1
    VINSERTI128 $1, (R13)(R12*1), Y1, Y1
    VPADDD  Y1, Y0, Y0            // the fold, wrapping, before the multiply
    VPMULDQ  Y3, Y0, Y4
    VPSRLQ   $32, Y0, Y1
    VPMULDQ  Y3, Y1, Y5
    VPSRLQ   $15, Y4, Y4
    VPSRLQ   $15, Y5, Y5
    VPSLLQ   $32, Y5, Y5
    VPBLENDD $0xAA, Y5, Y4, Y6
    VPADDD   Y6, Y2, Y2
    SUBQ  $4, R10
    ADDQ  $4, R13
    ADDQ  $2, DI
    DECQ  R8
    JNZ   sym_avx2_halves_pair
sym_avx2_halves_store:
    VMOVDQU X2, (DX)
    VEXTRACTI128 $1, Y2, (DX)(R12*1)
    VZEROUPPER
    RET

sym_avx2_tail_out:
    // center contribution
    MOVWQSX center+48(FP), AX    // center, sign-extended int64
    MOVLQSX (R10), R13           // int64(x[c])
    IMULQ   R13, AX              // center * x[c] (|p| <= 2^46)
    SARQ    $15, AX              // Q15 truncating arithmetic shift
    MOVL    AX, R9               // acc32 = center product (low 32)

    MOVQ  R8, R12                 // R12 = pair counter = K
    TESTQ R12, R12
    JZ    sym_avx2_tail_store     // K == 0
    MOVQ  R10, BX                 // left pointer = center
    SUBQ  $4, BX
    MOVQ  R10, R13                // right pointer = center
    ADDQ  $4, R13
    MOVQ  DI, R11                 // coeff pointer
sym_avx2_tail_pair:
    MOVWQSX (R11), AX            // int64(pairs[k-1])
    MOVL    (BX), SI            // left (low 32)
    ADDL    (R13), SI           // SI = left + right, wrapping int32, BEFORE truncation
    MOVLQSX SI, SI              // sign-extend the int32 sum to int64
    IMULQ   SI, AX              // coeff * sum (|p| <= 2^46)
    SARQ    $15, AX             // Q15 truncating arithmetic shift
    ADDL    AX, R9              // acc32 += low 32 (wrapping)
    SUBQ    $4, BX              // next pair
    ADDQ    $4, R13
    ADDQ    $2, R11
    DECQ    R12
    JNZ     sym_avx2_tail_pair
sym_avx2_tail_store:
    MOVL R9, (DX)                // store output

sym_avx2_done:
    VZEROUPPER
    RET

// func dotAVX2(a, b []int32) int64
// Sums int64(a[i])*int64(b[i]) in wrapping int64 lanes over len(a) elements; b must be
// at least as long. VPMULDQ multiplies the even lanes, so the odd ones are moved down
// for a second multiply.
TEXT ·dotAVX2(SB), NOSPLIT, $0-56
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX
    MOVQ b_base+24(FP), DI
    VPXOR Y0, Y0, Y0
    VPXOR Y1, Y1, Y1
    SUBQ $8, CX
    JLT  dot_avx2_block4

dot_avx2_loop8:
    VMOVDQU (SI), Y2
    VMOVDQU (DI), Y3
    VPMULDQ Y3, Y2, Y4               // products of lanes 0, 2, 4, 6
    VPSRLQ  $32, Y2, Y2
    VPSRLQ  $32, Y3, Y3
    VPMULDQ Y3, Y2, Y2               // products of lanes 1, 3, 5, 7
    VPADDQ  Y4, Y0, Y0
    VPADDQ  Y2, Y1, Y1
    ADDQ $32, SI
    ADDQ $32, DI
    SUBQ $8, CX
    JGE  dot_avx2_loop8

dot_avx2_block4:
    TESTQ $4, CX                     // CX = n % 8 - 8, whose low three bits are n % 8
    JZ   dot_avx2_fold
    VPMOVSXDQ (SI), Y2
    VPMOVSXDQ (DI), Y3
    VPMULDQ Y3, Y2, Y2
    VPADDQ  Y2, Y0, Y0
    ADDQ $16, SI
    ADDQ $16, DI

dot_avx2_fold:
    VPADDQ Y1, Y0, Y0
    VEXTRACTI128 $1, Y0, X1
    VPADDQ X1, X0, X0
    VPSHUFD $0x4E, X0, X1
    VPADDQ X1, X0, X0
    VMOVQ X0, AX
    ANDQ $3, CX
    JZ   dot_avx2_done

dot_avx2_scalar:
    MOVLQSX (SI), R8
    MOVLQSX (DI), R9
    IMULQ R9, R8
    ADDQ R8, AX
    ADDQ $4, SI
    ADDQ $4, DI
    DECQ CX
    JNZ  dot_avx2_scalar

dot_avx2_done:
    MOVQ AX, ret+48(FP)
    VZEROUPPER
    RET

// func shiftRightAVX2(dst, a []int32, bias int32, shift int)
// dst[i] = (a[i] + bias) >> shift for len(dst) elements, the addition wrapping; a must
// be at least as long. The bias and the count go through VEX moves, see gainQ31AVX2.
TEXT ·shiftRightAVX2(SB), NOSPLIT, $0-64
    MOVQ dst_base+0(FP), DI
    MOVQ dst_len+8(FP), DX
    MOVQ a_base+24(FP), SI
    MOVL bias+48(FP), AX
    MOVQ shift+56(FP), CX            // CL = shift for the scalar tail
    VMOVD AX, X1
    VPBROADCASTD X1, Y1
    VMOVQ CX, X2
    SUBQ $8, DX
    JLT  shift_avx2_tail

shift_avx2_loop8:
    VPADDD (SI), Y1, Y0
    VPSRAD X2, Y0, Y0
    VMOVDQU Y0, (DI)
    ADDQ $32, SI
    ADDQ $32, DI
    SUBQ $8, DX
    JGE  shift_avx2_loop8

shift_avx2_tail:
    TESTQ $4, DX                     // DX = n % 8 - 8, whose low three bits are n % 8
    JZ   shift_avx2_tail4
    VPADDD (SI), X1, X0
    VPSRAD X2, X0, X0
    VMOVDQU X0, (DI)
    ADDQ $16, SI
    ADDQ $16, DI

shift_avx2_tail4:
    ANDQ $3, DX
    JZ   shift_avx2_done

shift_avx2_scalar:
    MOVL (SI), R8
    ADDL AX, R8
    SARL CX, R8
    MOVL R8, (DI)
    ADDQ $4, SI
    ADDQ $4, DI
    DECQ DX
    JNZ  shift_avx2_scalar

shift_avx2_done:
    VZEROUPPER
    RET

// func sumAbsShiftedAVX2(a []int32, shift int) int32
// Wrapping sum of |a[i] >> shift|. VPABSD leaves MinInt32 as it is, which is its magnitude
// modulo 2^32.
TEXT ·sumAbsShiftedAVX2(SB), NOSPLIT, $0-36
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), DX
    VMOVQ shift+24(FP), X2
    VPXOR Y3, Y3, Y3
    SUBQ $16, DX
    JLT  sumabs_avx2_block8

sumabs_avx2_loop16:
    VMOVDQU (SI), Y0
    VMOVDQU 32(SI), Y1
    VPSRAD X2, Y0, Y0
    VPSRAD X2, Y1, Y1
    VPABSD Y0, Y0
    VPABSD Y1, Y1
    VPADDD Y1, Y0, Y0
    VPADDD Y0, Y3, Y3
    ADDQ $64, SI
    SUBQ $16, DX
    JGE  sumabs_avx2_loop16

sumabs_avx2_block8:
    TESTQ $8, DX                     // DX = n % 16 - 16, whose low four bits are n % 16
    JZ   sumabs_avx2_block4
    VMOVDQU (SI), Y0
    VPSRAD X2, Y0, Y0
    VPABSD Y0, Y0
    VPADDD Y0, Y3, Y3
    ADDQ $32, SI

sumabs_avx2_block4:
    VEXTRACTI128 $1, Y3, X0
    VPADDD X0, X3, X3                // fold 8 -> 4 sums
    TESTQ $7, DX
    JZ   sumabs_avx2_reduce
    TESTQ $4, DX
    JZ   sumabs_avx2_block2
    VMOVDQU (SI), X0
    VPSRAD X2, X0, X0
    VPABSD X0, X0
    VPADDD X0, X3, X3
    ADDQ $16, SI

sumabs_avx2_block2:
    TESTQ $2, DX
    JZ   sumabs_avx2_block1
    VMOVQ (SI), X0                   // the other lanes are 0
    VPSRAD X2, X0, X0
    VPABSD X0, X0
    VPADDD X0, X3, X3
    ADDQ $8, SI

sumabs_avx2_block1:
    TESTQ $1, DX
    JZ   sumabs_avx2_reduce
    VMOVD (SI), X0
    VPSRAD X2, X0, X0
    VPABSD X0, X0
    VPADDD X0, X3, X3

sumabs_avx2_reduce:
    VPSHUFD $0x4E, X3, X0            // swap 64-bit halves
    VPADDD X0, X3, X3
    VPSHUFD $0xB1, X3, X0            // swap 32-bit within pairs
    VPADDD X0, X3, X3
    VMOVD X3, AX
    MOVL AX, ret+32(FP)
    VZEROUPPER
    RET

// func clampAVX2(dst, a []int32, minVal, maxVal int32)
// dst[i] = min(max(a[i], minVal), maxVal) for len(dst) elements; a must be at least as long. The
// maximum comes first, so a minVal above maxVal gives maxVal. The last block ends at the last
// element and overlaps the one before it when the length is not a multiple of 8. It is loaded before
// the first store: in place, a load across two fresh stores takes 6 ns longer on an i5-7260U. A
// kernel called with fewer than 8 elements returns without a load or a store.
TEXT ·clampAVX2(SB), NOSPLIT, $0-56
    MOVQ dst_base+0(FP), DI
    MOVQ dst_len+8(FP), DX
    MOVQ a_base+24(FP), SI
    VBROADCASTSS minVal+48(FP), Y1
    VBROADCASTSS maxVal+52(FP), Y2
    SUBQ $8, DX                      // DX = n - 8, where the last block starts
    JLT  clamp_avx2_done
    VPMAXSD (SI)(DX*4), Y1, Y3
    VPMINSD Y2, Y3, Y3
    LEAQ (DI)(DX*4), CX
    SUBQ $8, DX
    JLE  clamp_avx2_block8
    PCALIGN $32

clamp_avx2_loop16:
    VPMAXSD (SI), Y1, Y0
    VPMAXSD 32(SI), Y1, Y4
    VPMINSD Y2, Y0, Y0
    VPMINSD Y2, Y4, Y4
    VMOVDQU Y0, (DI)
    VMOVDQU Y4, 32(DI)
    ADDQ $64, SI
    ADDQ $64, DI
    SUBQ $16, DX
    JGT  clamp_avx2_loop16

clamp_avx2_block8:
    CMPQ DX, $-8                     // DX + 8 elements are left before the last block
    JLE  clamp_avx2_last
    VPMAXSD (SI), Y1, Y0
    VPMINSD Y2, Y0, Y0
    VMOVDQU Y0, (DI)

clamp_avx2_last:
    VMOVDQU Y3, (CX)

clamp_avx2_done:
    VZEROUPPER
    RET

// int32 samples to and from little-endian PCM bytes, one channel or two (AVX2). This holds for
// all kernels with Int16LE or Int24LE in their name.
//
// They work in blocks of 8 frames, a frame being one sample of each channel. The last block
// ends at the last frame and overlaps the one before it when the length is not a multiple of
// 8, so there is no scalar tail. 4 to 7 frames are two blocks of 4, the second of which ends at
// the last frame. A kernel called with fewer than 4 returns without a load or a store. The first []int32 argument gives the number of frames. b has to
// hold as many samples, and dst or src the bytes of all frames.

// func interleave2Int16LEAVX2(dst []byte, a, b []int32)
// Writes the low 16 bits of a[i] and of b[i] to dst[4*i:]: b moves to the upper half of each
// dword and a fills the lower one. b is loaded first, because VPSLLD by an immediate assembles
// to EVEX when its source is memory.
TEXT ·interleave2Int16LEAVX2(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DI
    MOVQ a_base+24(FP), SI
    MOVQ a_len+32(FP), CX
    MOVQ b_base+48(FP), DX
    CMPQ CX, $8
    JLT  int16le_avx2_halves
    SUBQ $16, CX
    JLT  int16le_avx2_block8

int16le_avx2_loop16:
    VMOVDQU (DX), Y0
    VMOVDQU 32(DX), Y1
    VPSLLD $16, Y0, Y0
    VPSLLD $16, Y1, Y1
    VPBLENDW $0x55, (SI), Y0, Y0     // words: a0 b0 a1 b1 ...
    VPBLENDW $0x55, 32(SI), Y1, Y1
    VMOVDQU Y0, (DI)
    VMOVDQU Y1, 32(DI)
    ADDQ $64, SI
    ADDQ $64, DX
    ADDQ $64, DI
    SUBQ $16, CX
    JGE  int16le_avx2_loop16

int16le_avx2_block8:
    TESTQ $8, CX                     // CX = n % 16 - 16, whose low four bits are n % 16
    JZ   int16le_avx2_last8
    VMOVDQU (DX), Y0
    VPSLLD $16, Y0, Y0
    VPBLENDW $0x55, (SI), Y0, Y0
    VMOVDQU Y0, (DI)
    ADDQ $32, SI
    ADDQ $32, DX
    ADDQ $32, DI

int16le_avx2_last8:
    ANDQ $7, CX
    JZ   int16le_avx2_done
    VMOVDQU -32(DX)(CX*4), Y0
    VPSLLD $16, Y0, Y0
    VPBLENDW $0x55, -32(SI)(CX*4), Y0, Y0
    VMOVDQU Y0, -32(DI)(CX*4)

int16le_avx2_done:
    VZEROUPPER

int16le_avx2_ret:
    RET

int16le_avx2_halves:
    CMPQ CX, $4
    JLT  int16le_avx2_ret
    VMOVDQU (DX), X0                 // 4 to 7 frames: the first 4 and the last 4
    VMOVDQU -16(DX)(CX*4), X1
    VPSLLD $16, X0, X0
    VPSLLD $16, X1, X1
    VPBLENDW $0x55, (SI), X0, X0
    VPBLENDW $0x55, -16(SI)(CX*4), X1, X1
    VMOVDQU X0, (DI)
    VMOVDQU X1, -16(DI)(CX*4)
    RET

// Byte shuffles for interleave2Int24LEAVX2. A block of 8 frames is 48 bytes, or three XMM
// stores: the first takes its bytes from samples 0 to 2, the second from 2 to 5 and the third
// from 5 to 7. An index of 0x80 gives a zero byte, which the other channel fills.
//
// Low lane: samples 0 to 3 to the first store. High lane: samples 4 to 7 to the third.
DATA int24le_ends_a<>+0(SB)/8, $0x0504808080020100
DATA int24le_ends_a<>+8(SB)/8, $0x800a090880808006
DATA int24le_ends_a<>+16(SB)/8, $0x800a090880808006
DATA int24le_ends_a<>+24(SB)/8, $0x8080800e0d0c8080
GLOBL int24le_ends_a<>(SB), RODATA|NOPTR, $32
DATA int24le_ends_b<>+0(SB)/8, $0x8080020100808080
DATA int24le_ends_b<>+8(SB)/8, $0x0880808006050480
DATA int24le_ends_b<>+16(SB)/8, $0x0880808006050480
DATA int24le_ends_b<>+24(SB)/8, $0x0e0d0c8080800a09
GLOBL int24le_ends_b<>(SB), RODATA|NOPTR, $32
// Samples 2 to 5 to the second store.
DATA int24le_mid_a<>+0(SB)/8, $0x8080800605048080
DATA int24le_mid_a<>+8(SB)/8, $0x0d0c8080800a0908
GLOBL int24le_mid_a<>(SB), RODATA|NOPTR, $16
DATA int24le_mid_b<>+0(SB)/8, $0x0605048080800201
DATA int24le_mid_b<>+8(SB)/8, $0x80800a0908808080
GLOBL int24le_mid_b<>(SB), RODATA|NOPTR, $16

// func interleave2Int24LEAVX2(dst []byte, a, b []int32)
// Writes the low 24 bits of a[i] and of b[i] to dst[6*i:]. The three stores of a block touch
// neither each other nor anything past the block.
TEXT ·interleave2Int24LEAVX2(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DI
    MOVQ a_base+24(FP), SI
    MOVQ a_len+32(FP), CX
    MOVQ b_base+48(FP), DX
    SUBQ $8, CX
    JLT  int24le_avx2_halves
    VMOVDQU int24le_ends_a<>(SB), Y4
    VMOVDQU int24le_ends_b<>(SB), Y5
    VMOVDQU int24le_mid_a<>(SB), X6
    VMOVDQU int24le_mid_b<>(SB), X7

int24le_avx2_loop8:
    VMOVDQU (SI), Y0
    VMOVDQU (DX), Y1
    VMOVDQU 8(SI), X2                // a[2:6]
    VMOVDQU 8(DX), X3                // b[2:6]
    VPSHUFB Y4, Y0, Y0
    VPSHUFB Y5, Y1, Y1
    VPSHUFB X6, X2, X2
    VPSHUFB X7, X3, X3
    VPOR Y1, Y0, Y0
    VPOR X3, X2, X2
    VMOVDQU X0, (DI)
    VMOVDQU X2, 16(DI)
    VEXTRACTI128 $1, Y0, 32(DI)
    ADDQ $32, SI
    ADDQ $32, DX
    ADDQ $48, DI
    SUBQ $8, CX
    JGE  int24le_avx2_loop8

    CMPQ CX, $-8                     // CX = n % 8 - 8
    JE   int24le_avx2_done
    LEAQ (SI)(CX*4), SI              // step back to the last 8 frames
    LEAQ (DX)(CX*4), DX
    LEAQ (DI)(CX*4), DI
    LEAQ (DI)(CX*2), DI
    XORL CX, CX
    JMP  int24le_avx2_loop8

int24le_avx2_done:
    VZEROUPPER

int24le_avx2_ret:
    RET

int24le_avx2_halves:
    CMPQ CX, $-4
    JLT  int24le_avx2_ret
    // 4 to 7 frames: the first 4 and the last 4, 24 bytes each. The low lane of the shuffles for
    // the ends gives bytes 0 to 15 of them, and the high lane bytes 8 to 23.
    VMOVDQU int24le_ends_a<>(SB), X4
    VMOVDQU int24le_ends_b<>(SB), X5
    VMOVDQU int24le_ends_a<>+16(SB), X6
    VMOVDQU int24le_ends_b<>+16(SB), X7
    VMOVDQU (SI), X0
    VMOVDQU (DX), X1
    VPSHUFB X6, X0, X2               // bytes 8 to 23
    VPSHUFB X7, X1, X3
    VPSHUFB X4, X0, X0
    VPSHUFB X5, X1, X1
    VPOR X1, X0, X0
    VPOR X3, X2, X2
    LEAQ 32(CX*4), AX                // 4*n
    VMOVDQU -16(SI)(AX*1), X1
    VMOVDQU -16(DX)(AX*1), X3
    VPSHUFB X4, X1, X4
    VPSHUFB X5, X3, X5
    VPSHUFB X6, X1, X1
    VPSHUFB X7, X3, X3
    VPOR X5, X4, X4
    VPOR X3, X1, X1
    LEAQ (DI)(AX*1), R8
    SHRQ $1, AX
    ADDQ AX, R8                      // the end of dst
    VMOVDQU X0, (DI)
    VMOVDQU X2, 8(DI)
    VMOVDQU X4, -24(R8)
    VMOVDQU X1, -16(R8)
    RET

// func shiftLeftAVX2(dst, a []int32, shift int)
// dst[i] = a[i] << shift for len(dst) elements; a must be at least as long.
TEXT ·shiftLeftAVX2(SB), NOSPLIT, $0-56
    MOVQ dst_base+0(FP), DI
    MOVQ dst_len+8(FP), DX
    MOVQ a_base+24(FP), SI
    MOVQ shift+48(FP), CX            // CL = shift for the scalar tail
    VMOVQ CX, X2
    SUBQ $16, DX
    JLT  left_avx2_tail

left_avx2_loop16:
    VMOVDQU (SI), Y0
    VMOVDQU 32(SI), Y1
    VPSLLD X2, Y0, Y0
    VPSLLD X2, Y1, Y1
    VMOVDQU Y0, (DI)
    VMOVDQU Y1, 32(DI)
    ADDQ $64, SI
    ADDQ $64, DI
    SUBQ $16, DX
    JGE  left_avx2_loop16

left_avx2_tail:
    TESTQ $8, DX                     // DX = n % 16 - 16, whose low four bits are n % 16
    JZ   left_avx2_tail8
    VMOVDQU (SI), Y0
    VPSLLD X2, Y0, Y0
    VMOVDQU Y0, (DI)
    ADDQ $32, SI
    ADDQ $32, DI

left_avx2_tail8:
    TESTQ $4, DX
    JZ   left_avx2_tail4
    VMOVDQU (SI), X0
    VPSLLD X2, X0, X0
    VMOVDQU X0, (DI)
    ADDQ $16, SI
    ADDQ $16, DI

left_avx2_tail4:
    ANDQ $3, DX
    JZ   left_avx2_done

left_avx2_scalar:
    MOVL (SI), AX
    SHLL CX, AX
    MOVL AX, (DI)
    ADDQ $4, SI
    ADDQ $4, DI
    DECQ DX
    JNZ  left_avx2_scalar

left_avx2_done:
    VZEROUPPER
    RET

// func packInt16LEAVX2(dst []byte, a []int32)
// Writes the low 16 bits of a[i] to dst[2*i:]. The mask leaves values of 0 to 65535, which
// VPACKUSDW narrows without saturating.
TEXT ·packInt16LEAVX2(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DI
    MOVQ a_base+24(FP), SI
    MOVQ a_len+32(FP), CX
    CMPQ CX, $8
    JLT  pack16_avx2_halves
    VPCMPEQD Y7, Y7, Y7
    VPSRLD $16, Y7, Y7               // 0x0000FFFF in every lane
    SUBQ $16, CX
    JLT  pack16_avx2_block8

pack16_avx2_loop16:
    VPAND (SI), Y7, Y0
    VPAND 32(SI), Y7, Y1
    VPACKUSDW Y1, Y0, Y0             // qwords: a[0:4] a[8:12] a[4:8] a[12:16]
    VPERMQ $0xD8, Y0, Y0
    VMOVDQU Y0, (DI)
    ADDQ $64, SI
    ADDQ $32, DI
    SUBQ $16, CX
    JGE  pack16_avx2_loop16

pack16_avx2_block8:
    TESTQ $8, CX                     // CX = n % 16 - 16, whose low four bits are n % 16
    JZ   pack16_avx2_last8
    VPAND (SI), X7, X0
    VPAND 16(SI), X7, X1
    VPACKUSDW X1, X0, X0
    VMOVDQU X0, (DI)
    ADDQ $32, SI
    ADDQ $16, DI

pack16_avx2_last8:
    ANDQ $7, CX
    JZ   pack16_avx2_done
    VPAND -32(SI)(CX*4), X7, X0
    VPAND -16(SI)(CX*4), X7, X1
    VPACKUSDW X1, X0, X0
    VMOVDQU X0, -16(DI)(CX*2)

pack16_avx2_done:
    VZEROUPPER

pack16_avx2_ret:
    RET

pack16_avx2_halves:
    CMPQ CX, $4
    JLT  pack16_avx2_ret
    VPCMPEQD X7, X7, X7              // 4 to 7 samples: the first 4 and the last 4
    VPSRLD $16, X7, X7
    VPAND (SI), X7, X0
    VPAND -16(SI)(CX*4), X7, X1
    VPACKUSDW X1, X0, X0
    VMOVQ X0, (DI)
    VPEXTRQ $1, X0, -8(DI)(CX*2)
    RET

// The bytes of four packed samples, then 4 unused ones, then the first bytes again. A load at
// offset 0, 4, 8 or 12 gives a shuffle that rotates the 12 bytes to where the first, second,
// third or fourth group of four samples has them in 48 bytes of output.
DATA pack24_shuf<>+0(SB)/8, $0x0908060504020100
DATA pack24_shuf<>+8(SB)/8, $0x808080800e0d0c0a
DATA pack24_shuf<>+16(SB)/8, $0x0908060504020100
DATA pack24_shuf<>+24(SB)/8, $0x808080800e0d0c0a
GLOBL pack24_shuf<>(SB), RODATA|NOPTR, $32

// func packInt24LEAVX2(dst []byte, a []int32)
// Writes the low 24 bits of a[i] to dst[3*i:]. The low lanes hold a[0:16] and the high lanes
// a[16:32], so each lane builds 48 bytes from four shuffles, and nothing crosses a lane.
TEXT ·packInt24LEAVX2(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DI
    MOVQ a_base+24(FP), SI
    MOVQ a_len+32(FP), CX
    CMPQ CX, $8
    JLT  pack24_avx2_halves
    VBROADCASTI128 pack24_shuf<>+0(SB), Y4
    VBROADCASTI128 pack24_shuf<>+4(SB), Y5
    SUBQ $32, CX
    JLT  pack24_avx2_tail
    VBROADCASTI128 pack24_shuf<>+8(SB), Y6
    VBROADCASTI128 pack24_shuf<>+12(SB), Y7

pack24_avx2_loop32:
    VMOVDQU (SI), X0
    VMOVDQU 16(SI), X1
    VMOVDQU 32(SI), X2
    VMOVDQU 48(SI), X3
    VINSERTI128 $1, 64(SI), Y0, Y0
    VINSERTI128 $1, 80(SI), Y1, Y1
    VINSERTI128 $1, 96(SI), Y2, Y2
    VINSERTI128 $1, 112(SI), Y3, Y3
    VPSHUFB Y4, Y0, Y0
    VPSHUFB Y5, Y1, Y1
    VPSHUFB Y6, Y2, Y2
    VPSHUFB Y7, Y3, Y3
    VPBLENDD $0x88, Y1, Y0, Y0       // 12 bytes of the first group, 4 of the second
    VPBLENDD $0xCC, Y2, Y1, Y1       // 8 and 8
    VPBLENDD $0xEE, Y3, Y2, Y2       // 4 and 12
    VMOVDQU X0, (DI)
    VMOVDQU X1, 16(DI)
    VMOVDQU X2, 32(DI)
    VEXTRACTI128 $1, Y0, 48(DI)
    VEXTRACTI128 $1, Y1, 64(DI)
    VEXTRACTI128 $1, Y2, 80(DI)
    ADDQ $128, SI
    ADDQ $96, DI
    SUBQ $32, CX
    JGE  pack24_avx2_loop32

pack24_avx2_tail:
    ADDQ $24, CX                     // n % 32 - 8
    JLT  pack24_avx2_last8

pack24_avx2_loop8:
    VMOVDQU (SI), X0
    VMOVDQU 16(SI), X1
    VPSHUFB X4, X0, X0
    VPSHUFB X5, X1, X1
    VPBLENDD $0x8, X1, X0, X0
    VMOVDQU X0, (DI)
    VMOVQ X1, 16(DI)
    ADDQ $32, SI
    ADDQ $24, DI
    SUBQ $8, CX
    JGE  pack24_avx2_loop8

pack24_avx2_last8:
    CMPQ CX, $-8                     // CX = n % 8 - 8
    JE   pack24_avx2_done
    LEAQ (SI)(CX*4), SI              // step back to the last 8 samples
    LEAQ (DI)(CX*2), DI
    ADDQ CX, DI
    XORL CX, CX
    JMP  pack24_avx2_loop8

pack24_avx2_done:
    VZEROUPPER

pack24_avx2_ret:
    RET

pack24_avx2_halves:
    CMPQ CX, $4
    JLT  pack24_avx2_ret
    VMOVDQU pack24_shuf<>(SB), X4    // 4 to 7 samples: the first 4 and the last 4, 12 bytes each
    VMOVDQU (SI), X0
    VMOVDQU -16(SI)(CX*4), X1
    VPSHUFB X4, X0, X0
    VPSHUFB X4, X1, X1
    LEAQ (CX)(CX*2), CX
    VMOVQ X0, (DI)
    VPEXTRD $2, X0, 8(DI)
    VMOVQ X1, -12(DI)(CX*1)
    VPEXTRD $2, X1, -4(DI)(CX*1)
    RET

// func unpackInt16LEAVX2(dst []int32, src []byte)
// Sets dst[i] to the int16 at src[2*i:].
TEXT ·unpackInt16LEAVX2(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DI
    MOVQ dst_len+8(FP), CX
    MOVQ src_base+24(FP), SI
    CMPQ CX, $8
    JLT  unpack16_avx2_halves
    SUBQ $16, CX
    JLT  unpack16_avx2_block8

unpack16_avx2_loop16:
    VPMOVSXWD (SI), Y0
    VPMOVSXWD 16(SI), Y1
    VMOVDQU Y0, (DI)
    VMOVDQU Y1, 32(DI)
    ADDQ $32, SI
    ADDQ $64, DI
    SUBQ $16, CX
    JGE  unpack16_avx2_loop16

unpack16_avx2_block8:
    TESTQ $8, CX                     // CX = n % 16 - 16, whose low four bits are n % 16
    JZ   unpack16_avx2_last8
    VPMOVSXWD (SI), Y0
    VMOVDQU Y0, (DI)
    ADDQ $16, SI
    ADDQ $32, DI

unpack16_avx2_last8:
    ANDQ $7, CX
    JZ   unpack16_avx2_done
    VPMOVSXWD -16(SI)(CX*2), Y0
    VMOVDQU Y0, -32(DI)(CX*4)

unpack16_avx2_done:
    VZEROUPPER

unpack16_avx2_ret:
    RET

unpack16_avx2_halves:
    CMPQ CX, $4
    JLT  unpack16_avx2_ret
    VPMOVSXWD (SI), X0               // 4 to 7 samples: the first 4 and the last 4
    VPMOVSXWD -8(SI)(CX*2), X1
    VMOVDQU X0, (DI)
    VMOVDQU X1, -16(DI)(CX*4)
    RET

// Each sample goes to the top three bytes of its lane, and an arithmetic shift by 8 brings it
// down with its sign. The low lane has its four samples in the first 12 bytes. The high lane
// is loaded from 4 bytes before its samples, which keeps the load inside the block.
DATA unpack24_shuf<>+0(SB)/8, $0x0504038002010080
DATA unpack24_shuf<>+8(SB)/8, $0x0b0a098008070680
DATA unpack24_shuf<>+16(SB)/8, $0x0908078006050480
DATA unpack24_shuf<>+24(SB)/8, $0x0f0e0d800c0b0a80
GLOBL unpack24_shuf<>(SB), RODATA|NOPTR, $32

// func unpackInt24LEAVX2(dst []int32, src []byte)
// Sets dst[i] to the 24-bit integer at src[3*i:].
TEXT ·unpackInt24LEAVX2(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DI
    MOVQ dst_len+8(FP), CX
    MOVQ src_base+24(FP), SI
    CMPQ CX, $8
    JLT  unpack24_avx2_halves
    VMOVDQU unpack24_shuf<>(SB), Y7
    SUBQ $16, CX
    JLT  unpack24_avx2_block8

unpack24_avx2_loop16:
    VMOVDQU (SI), X0
    VMOVDQU 24(SI), X1
    VINSERTI128 $1, 8(SI), Y0, Y0
    VINSERTI128 $1, 32(SI), Y1, Y1
    VPSHUFB Y7, Y0, Y0
    VPSHUFB Y7, Y1, Y1
    VPSRAD $8, Y0, Y0
    VPSRAD $8, Y1, Y1
    VMOVDQU Y0, (DI)
    VMOVDQU Y1, 32(DI)
    ADDQ $48, SI
    ADDQ $64, DI
    SUBQ $16, CX
    JGE  unpack24_avx2_loop16

unpack24_avx2_block8:
    TESTQ $8, CX                     // CX = n % 16 - 16, whose low four bits are n % 16
    JZ   unpack24_avx2_last8
    VMOVDQU (SI), X0
    VINSERTI128 $1, 8(SI), Y0, Y0
    VPSHUFB Y7, Y0, Y0
    VPSRAD $8, Y0, Y0
    VMOVDQU Y0, (DI)
    ADDQ $24, SI
    ADDQ $32, DI

unpack24_avx2_last8:
    ANDQ $7, CX
    JZ   unpack24_avx2_done
    LEAQ (CX)(CX*2), DX              // 3 bytes per sample
    VMOVDQU -24(SI)(DX*1), X0
    VINSERTI128 $1, -16(SI)(DX*1), Y0, Y0
    VPSHUFB Y7, Y0, Y0
    VPSRAD $8, Y0, Y0
    VMOVDQU Y0, -32(DI)(CX*4)

unpack24_avx2_done:
    VZEROUPPER

unpack24_avx2_ret:
    RET

unpack24_avx2_halves:
    CMPQ CX, $4
    JLT  unpack24_avx2_ret
    LEAQ (CX)(CX*2), DX              // 4 to 7 samples: the first 4 and the last 4, 12 bytes each
    VMOVQ (SI), X0
    VPINSRD $2, 8(SI), X0, X0
    VMOVQ -12(SI)(DX*1), X1
    VPINSRD $2, -4(SI)(DX*1), X1, X1
    VMOVDQU unpack24_shuf<>(SB), X7
    VPSHUFB X7, X0, X0
    VPSHUFB X7, X1, X1
    VPSRAD $8, X0, X0
    VPSRAD $8, X1, X1
    VMOVDQU X0, (DI)
    VMOVDQU X1, -16(DI)(CX*4)
    RET

// func deinterleave2Int16LEAVX2(a, b []int32, src []byte)
// Sets a[i] and b[i] to the two int16 values at src[4*i:], the halves of a dword.
TEXT ·deinterleave2Int16LEAVX2(SB), NOSPLIT, $0-72
    MOVQ a_base+0(FP), DI
    MOVQ a_len+8(FP), CX
    MOVQ b_base+24(FP), DX
    MOVQ src_base+48(FP), SI
    CMPQ CX, $8
    JLT  deint16_avx2_halves
    SUBQ $16, CX
    JLT  deint16_avx2_block8

deint16_avx2_loop16:
    VMOVDQU (SI), Y0
    VMOVDQU 32(SI), Y1
    VPSRAD $16, Y0, Y2
    VPSRAD $16, Y1, Y3
    VPSLLD $16, Y0, Y0
    VPSLLD $16, Y1, Y1
    VPSRAD $16, Y0, Y0
    VPSRAD $16, Y1, Y1
    VMOVDQU Y0, (DI)
    VMOVDQU Y1, 32(DI)
    VMOVDQU Y2, (DX)
    VMOVDQU Y3, 32(DX)
    ADDQ $64, SI
    ADDQ $64, DI
    ADDQ $64, DX
    SUBQ $16, CX
    JGE  deint16_avx2_loop16

deint16_avx2_block8:
    TESTQ $8, CX                     // CX = n % 16 - 16, whose low four bits are n % 16
    JZ   deint16_avx2_last8
    VMOVDQU (SI), Y0
    VPSRAD $16, Y0, Y2
    VPSLLD $16, Y0, Y0
    VPSRAD $16, Y0, Y0
    VMOVDQU Y0, (DI)
    VMOVDQU Y2, (DX)
    ADDQ $32, SI
    ADDQ $32, DI
    ADDQ $32, DX

deint16_avx2_last8:
    ANDQ $7, CX
    JZ   deint16_avx2_done
    VMOVDQU -32(SI)(CX*4), Y0
    VPSRAD $16, Y0, Y2
    VPSLLD $16, Y0, Y0
    VPSRAD $16, Y0, Y0
    VMOVDQU Y0, -32(DI)(CX*4)
    VMOVDQU Y2, -32(DX)(CX*4)

deint16_avx2_done:
    VZEROUPPER

deint16_avx2_ret:
    RET

deint16_avx2_halves:
    CMPQ CX, $4
    JLT  deint16_avx2_ret
    VMOVDQU (SI), X0                 // 4 to 7 frames: the first 4 and the last 4
    VINSERTI128 $1, -16(SI)(CX*4), Y0, Y0
    VPSRAD $16, Y0, Y2
    VPSLLD $16, Y0, Y0
    VPSRAD $16, Y0, Y0
    VMOVDQU X0, (DI)
    VEXTRACTI128 $1, Y0, -16(DI)(CX*4)
    VMOVDQU X2, (DX)
    VEXTRACTI128 $1, Y2, -16(DX)(CX*4)
    VZEROUPPER
    RET

// func deinterleave2Int24LEAVX2(a, b []int32, src []byte)
// Sets a[i] and b[i] to the two 24-bit integers at src[6*i:]. The samples are unpacked as in
// unpackInt24LEAVX2, which gives a b a b in every lane, and then the two channels are split.
TEXT ·deinterleave2Int24LEAVX2(SB), NOSPLIT, $0-72
    MOVQ a_base+0(FP), DI
    MOVQ a_len+8(FP), CX
    MOVQ b_base+24(FP), DX
    MOVQ src_base+48(FP), SI
    SUBQ $8, CX
    JLT  deint24_avx2_halves
    VBROADCASTI128 unpack24_shuf<>+0(SB), Y6
    VBROADCASTI128 unpack24_shuf<>+16(SB), Y7

deint24_avx2_loop8:
    VMOVDQU (SI), X0                 // frames 0 1 and 4 5
    VMOVDQU 8(SI), X1                // frames 2 3 and 6 7, from 4 bytes before them
    VINSERTI128 $1, 24(SI), Y0, Y0
    VINSERTI128 $1, 32(SI), Y1, Y1
    VPSHUFB Y6, Y0, Y0
    VPSHUFB Y7, Y1, Y1
    VPSRAD $8, Y0, Y0
    VPSRAD $8, Y1, Y1
    VSHUFPS $0x88, Y1, Y0, Y2        // all of a
    VSHUFPS $0xDD, Y1, Y0, Y3        // all of b
    VMOVDQU Y2, (DI)
    VMOVDQU Y3, (DX)
    ADDQ $48, SI
    ADDQ $32, DI
    ADDQ $32, DX
    SUBQ $8, CX
    JGE  deint24_avx2_loop8

    CMPQ CX, $-8                     // CX = n % 8 - 8
    JE   deint24_avx2_done
    LEAQ (DI)(CX*4), DI              // step back to the last 8 frames
    LEAQ (DX)(CX*4), DX
    LEAQ (SI)(CX*4), SI
    LEAQ (SI)(CX*2), SI
    XORL CX, CX
    JMP  deint24_avx2_loop8

deint24_avx2_done:
    VZEROUPPER

deint24_avx2_ret:
    RET

deint24_avx2_halves:
    CMPQ CX, $-4
    JLT  deint24_avx2_ret
    ADDQ $8, CX                      // 4 to 7 frames: the first 4 and the last 4, 24 bytes each
    LEAQ (CX)(CX*2), R8
    LEAQ (SI)(R8*2), R8              // the end of src
    VBROADCASTI128 unpack24_shuf<>+0(SB), Y6
    VBROADCASTI128 unpack24_shuf<>+16(SB), Y7
    VMOVDQU (SI), X0
    VMOVDQU 8(SI), X1
    VINSERTI128 $1, -24(R8), Y0, Y0
    VINSERTI128 $1, -16(R8), Y1, Y1
    VPSHUFB Y6, Y0, Y0
    VPSHUFB Y7, Y1, Y1
    VPSRAD $8, Y0, Y0
    VPSRAD $8, Y1, Y1
    VSHUFPS $0x88, Y1, Y0, Y2
    VSHUFPS $0xDD, Y1, Y0, Y3
    VMOVDQU X2, (DI)
    VEXTRACTI128 $1, Y2, -16(DI)(CX*4)
    VMOVDQU X3, (DX)
    VEXTRACTI128 $1, Y3, -16(DX)(CX*4)
    VZEROUPPER
    RET

// The next two kernels round without a sum that can overflow: with t = x >> (shift-1),
// t - t>>1 is t/2 rounded up. A shift of 0 has nothing to round, so t is x and the mask in
// Y7 drops the second term.

// SATROUND16 replaces the samples in v by their quotients. Y6 has max(shift-1, 0) in every lane.
#define SATROUND16(v, tmp) \
    VPSRAVD Y6, v, v \
    VPSRAD $1, v, tmp \
    VPAND Y7, tmp, tmp \
    VPSUBD tmp, v, v

// func packInt16LESaturateAVX2(dst []byte, a []int32, shift int)
// Writes a[i] / 2^shift, rounded and limited to the int16 range, to dst[2*i:].
TEXT ·packInt16LESaturateAVX2(SB), NOSPLIT, $0-56
    MOVQ dst_base+0(FP), DI
    MOVQ a_base+24(FP), SI
    MOVQ a_len+32(FP), CX
    MOVQ shift+48(FP), AX
    SUBL $1, AX                      // borrows at a shift of 0
    SBBL BX, BX                      // -1 at a shift of 0, or else 0
    SUBL BX, AX                      // max(shift-1, 0)
    NOTL BX
    VMOVD AX, X6
    VPBROADCASTD X6, Y6
    VMOVD BX, X7
    VPBROADCASTD X7, Y7
    SUBQ $8, CX
    JLT  satpack16_avx2_halves
    XORL AX, AX                      // the number of samples done
    SUBQ $8, CX
    JLT  satpack16_avx2_tail

satpack16_avx2_loop16:
    VMOVDQU (SI)(AX*4), Y0
    VMOVDQU 32(SI)(AX*4), Y1
    SATROUND16(Y0, Y2)
    SATROUND16(Y1, Y3)
    VPACKSSDW Y1, Y0, Y0             // qwords: a[0:4] a[8:12] a[4:8] a[12:16]
    VPERMQ $0xD8, Y0, Y0
    VMOVDQU Y0, (DI)(AX*2)
    ADDQ $16, AX
    CMPQ AX, CX                      // CX = n - 16
    JLE  satpack16_avx2_loop16

satpack16_avx2_tail:
    ADDQ $8, CX                      // CX = n - 8, where the last block starts
    CMPQ AX, CX
    JGT  satpack16_avx2_last

satpack16_avx2_block8:
    VMOVDQU (SI)(AX*4), Y0
    SATROUND16(Y0, Y2)
    VEXTRACTI128 $1, Y0, X1
    VPACKSSDW X1, X0, X0
    VMOVDQU X0, (DI)(AX*2)
    ADDQ $8, AX
    CMPQ AX, CX
    JLE  satpack16_avx2_block8

satpack16_avx2_last:
    SUBQ $8, AX
    CMPQ AX, CX                      // equal when all n samples are done
    JEQ  satpack16_avx2_done
    MOVQ CX, AX
    JMP  satpack16_avx2_block8

satpack16_avx2_done:
    VZEROUPPER

    RET

satpack16_avx2_halves:
    CMPQ CX, $-4
    JLT  satpack16_avx2_done
    VMOVDQU (SI), X0                 // 4 to 7 samples: the first 4 and the last 4
    VINSERTI128 $1, 16(SI)(CX*4), Y0, Y0
    SATROUND16(Y0, Y2)
    VEXTRACTI128 $1, Y0, X1
    VPACKSSDW X1, X0, X0
    VMOVQ X0, (DI)
    VPEXTRQ $1, X0, 8(DI)(CX*2)
    VZEROUPPER
    RET

// The words of the lower and of the upper qword in turn, in both halves.
DATA satint16_shuf<>+0(SB)/8, $0x0b0a030209080100
DATA satint16_shuf<>+8(SB)/8, $0x0f0e07060d0c0504
DATA satint16_shuf<>+16(SB)/8, $0x0b0a030209080100
DATA satint16_shuf<>+24(SB)/8, $0x0f0e07060d0c0504
GLOBL satint16_shuf<>(SB), RODATA|NOPTR, $32

// func interleave2Int16LESaturateAVX2(dst []byte, a, b []int32, shift int)
// Writes a[i] and b[i], each one as packInt16LESaturateAVX2 does it, to dst[4*i:].
TEXT ·interleave2Int16LESaturateAVX2(SB), NOSPLIT, $0-80
    MOVQ dst_base+0(FP), DI
    MOVQ a_base+24(FP), SI
    MOVQ a_len+32(FP), CX
    MOVQ b_base+48(FP), DX
    MOVQ shift+72(FP), AX
    SUBL $1, AX                      // borrows at a shift of 0
    SBBL BX, BX                      // -1 at a shift of 0, or else 0
    SUBL BX, AX                      // max(shift-1, 0)
    NOTL BX
    VMOVD AX, X6
    VPBROADCASTD X6, Y6
    VMOVD BX, X7
    VPBROADCASTD X7, Y7
    VMOVDQU satint16_shuf<>(SB), Y5
    SUBQ $8, CX                      // where the last block starts
    JLT  satint16_avx2_halves
    XORL AX, AX                      // the number of frames done

satint16_avx2_loop8:
    VMOVDQU (SI)(AX*4), Y0
    VMOVDQU (DX)(AX*4), Y1
    SATROUND16(Y0, Y2)
    SATROUND16(Y1, Y3)
    VPACKSSDW Y1, Y0, Y0             // qwords: a[0:4] b[0:4] a[4:8] b[4:8]
    VPSHUFB Y5, Y0, Y0
    VMOVDQU Y0, (DI)(AX*4)
    ADDQ $8, AX
    CMPQ AX, CX
    JLE  satint16_avx2_loop8

    SUBQ $8, AX
    CMPQ AX, CX                      // equal when all n frames are done
    JEQ  satint16_avx2_done
    MOVQ CX, AX
    JMP  satint16_avx2_loop8

satint16_avx2_done:
    VZEROUPPER

    RET

satint16_avx2_halves:
    CMPQ CX, $-4
    JLT  satint16_avx2_done
    VMOVDQU (SI), X0                 // 4 to 7 frames: the first 4 and the last 4
    VINSERTI128 $1, 16(SI)(CX*4), Y0, Y0
    VMOVDQU (DX), X1
    VINSERTI128 $1, 16(DX)(CX*4), Y1, Y1
    SATROUND16(Y0, Y2)
    SATROUND16(Y1, Y3)
    VPACKSSDW Y1, Y0, Y0
    VPSHUFB Y5, Y0, Y0
    VMOVDQU X0, (DI)
    VEXTRACTI128 $1, Y0, 16(DI)(CX*4)
    VZEROUPPER
    RET

// func windowOverlapAddQ31AVX2(dst, a, b, w []int32)
// For i in [0, n) and j = 2*n-1-i, n = len(a):
//     dst[i] = r(a[i]*w[j] - b[n-1-i]*w[i])
//     dst[j] = r(a[i]*w[i] + b[n-1-i]*w[j])
// with r(p) = int32((p + 1<<30) >> 31), the bits 31 to 62 of p + 1<<30.
//
// VPMULDQ takes the even lanes, so each input is there twice, once with its odd lanes moved down.
// VPERMQ reverses b and the upper half of w by pairs, which leaves the two lanes of a pair swapped.
//
// When n is not a multiple of 8, the loop runs once more for the last 8 values of i. That writes
// some elements of dst again, with the same values. A kernel called with n < 8 returns without a
// load or a store.
TEXT ·windowOverlapAddQ31AVX2(SB), NOSPLIT, $0-96
    MOVQ dst_base+0(FP), DI
    MOVQ a_base+24(FP), SI
    MOVQ a_len+32(FP), CX
    MOVQ b_base+48(FP), DX
    MOVQ w_base+72(FP), R8
    SUBQ $8, CX                      // CX = n - 8 - i, the index into b, w[n:] and dst[n:]
    JLT  window_avx2_ret
    LEAQ 32(DI)(CX*4), R9            // dst[n:]
    LEAQ 32(R8)(CX*4), R10           // w[n:]
    XORL AX, AX                      // AX = i
    VPCMPEQD Y15, Y15, Y15
    VPSRLQ $63, Y15, Y15
    VPSLLQ $30, Y15, Y15             // 1<<30 in every qword

window_avx2_loop8:
    VMOVDQU (SI)(AX*4), Y0           // a[i], even lanes
    VMOVSHDUP (SI)(AX*4), Y1         // odd lanes
    VMOVDQU (R8)(AX*4), Y2           // w[i], even lanes
    VMOVSHDUP (R8)(AX*4), Y3         // odd lanes
    VPERMQ $0x1B, (DX)(CX*4), Y4     // b[n-1-i], odd lanes
    VPERMQ $0x1B, (R10)(CX*4), Y6    // w[j], odd lanes
    VPSRLQ $32, Y4, Y5               // b[n-1-i], even lanes
    VPSRLQ $32, Y6, Y7               // w[j], even lanes

    VPMULDQ Y7, Y0, Y8               // dst[i], even lanes
    VPMULDQ Y2, Y5, Y9
    VPSUBQ Y9, Y8, Y8
    VPMULDQ Y6, Y1, Y10              // odd lanes
    VPMULDQ Y3, Y4, Y11
    VPSUBQ Y11, Y10, Y10
    VPMULDQ Y2, Y0, Y0               // dst[j], even lanes
    VPMULDQ Y7, Y5, Y5
    VPADDQ Y5, Y0, Y0
    VPMULDQ Y3, Y1, Y1               // odd lanes
    VPMULDQ Y6, Y4, Y4
    VPADDQ Y4, Y1, Y1

    VPADDQ Y15, Y8, Y8
    VPADDQ Y15, Y10, Y10
    VPADDQ Y15, Y0, Y0
    VPADDQ Y15, Y1, Y1
    VPSRLQ $31, Y8, Y8               // the result in the lower dword
    VPADDQ Y10, Y10, Y10             // the result in the upper dword
    VPBLENDD $0xAA, Y10, Y8, Y8
    VPSRLQ $31, Y1, Y1               // the pairs swapped, as VPERMQ needs them
    VPADDQ Y0, Y0, Y0
    VPBLENDD $0xAA, Y0, Y1, Y1
    VPERMQ $0x1B, Y1, Y1
    VMOVDQU Y8, (DI)(AX*4)
    VMOVDQU Y1, (R9)(CX*4)
    ADDQ $8, AX
    SUBQ $8, CX
    JGE  window_avx2_loop8

    CMPQ CX, $-8                     // CX + 8 values of i are left, 0 to 7
    JEQ  window_avx2_done
    ADDQ CX, AX                      // AX = n - 8
    XORL CX, CX
    JMP  window_avx2_loop8

window_avx2_done:
    VZEROUPPER

window_avx2_ret:
    RET
