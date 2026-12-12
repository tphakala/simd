//go:build amd64

#include "textflag.h"

// Fixed-point complex arithmetic kernels (AVX2).
//
// Add and Sub are flat wrapping int32 lane ops (VPADDD / VPSUBD), 8 int32 per
// iteration with a scalar tail. MulByScalar is the truncating Q15 scale-by-scalar
// (MULT16_32_Q15) applied in place over the flat lane view, reusing the i32
// ScaleQ15 recombine. Mul and MulConj are the C_MUL / conjugated complex multiply.
//
// The truncating Q15 product uses the same trick as the i32 ScaleQ15 kernel: AVX2
// has VPMULDQ (signed 32x32 -> 64 on the EVEN 32-bit lanes) but no 64-bit
// ARITHMETIC shift (VPSRAQ is AVX-512). For a product p with |p| <= 2^46 and
// result int32(p >> 15), the LOW 32 bits of the LOGICAL shift VPSRLQ $15 equal the
// low 32 bits of the arithmetic shift: result bit i reads p bit i+15, and
// i+15 <= 31+15 = 46 <= 63 is a real bit of p for both shift kinds; they differ
// only in bits >= 32 (sign-fill vs zero-fill), which the int32 store discards. So
// VPSRLQ $15 then keep the low 32 bits is exact, including the MinInt32 * MinInt16
// = 2^46 -> 2^31 -> MinInt32 wrap. No EVEX is emitted: VPMULDQ, VPSRLQ, VPSLLQ,
// VPBLENDD, VPADDD, VPSUBD, VPMOVSXWD and the VMOVD/VPBROADCASTD scalar splat are
// all AVX2 (the GP-register VPBROADCASTD is AVX-512 and is avoided).
//
// The complex multiply stays interleaved: for A = [ar0,ai0,ar1,ai1,...] and the
// sign-extended twiddle T = [br0,bi0,...], VPSRLQ $32 slides the imaginary lanes
// into the even positions so all four half-products ar*br, ai*bi, ar*bi, ai*br are
// EVEN-lane VPMULDQ products; each is VPSRLQ $15 truncated; the real combine lands
// in the even lanes and the imaginary combine (after VPSLLQ $32) in the odd lanes;
// and VPBLENDD $0xAA merges them back to interleaved [r0,i0,r1,i1,...]. The Go
// 3-operand order is dst-last: VPSUBD a, b, c is c = b - a. dst may alias a
// exactly: each block loads a and tw in full before it stores dst. Reserved
// registers (g in R14, GOT temp in R15) are untouched. Every kernel ends VZEROUPPER before RET.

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

// func mulByScalarAVX2(a []int32, s int16)
// In-place truncating Q15 scale, 8 int32 per iteration: identical recombine to the
// i32 scaleQ15AVX2 with the load and store sharing one pointer (dst aliases a). s
// is a signed int16, sign-extended to int32 before the broadcast (VPMULDQ is signed
// 32x32) and to int64 for the tail; |s * a[i]| <= 2^46. Frame is one slice header
// plus the int16 scalar: a+0, s+24.
TEXT ·mulByScalarAVX2(SB), NOSPLIT, $0-26
    MOVQ    a_base+0(FP), SI
    MOVQ    a_len+8(FP), CX
    MOVWQSX s+24(FP), BX          // BX = int64(s), sign-extended int16 (also tail s)
    VMOVD   BX, X3                // low 32 bits = int32(s)
    VPBROADCASTD X3, Y3           // AVX2 xmm->ymm broadcast of int32(s)

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   mulbyscalar_avx2_tail

mulbyscalar_avx2_loop8:
    VMOVDQU  (SI), Y0             // a[i..i+7]
    VPMULDQ  Y3, Y0, Y4           // even-lane products a0,a2,a4,a6 * s (4x int64)
    VPSRLQ   $32, Y0, Y1          // slide odd lanes a1,a3,a5,a7 into even positions
    VPMULDQ  Y3, Y1, Y5           // odd-lane products a1,a3,a5,a7 * s (4x int64)
    VPSRLQ   $15, Y4, Y4          // low 32 of each int64 = even result lanes
    VPSRLQ   $15, Y5, Y5          // low 32 of each int64 = odd result lanes
    VPSLLQ   $32, Y5, Y5          // lift odd results to 32-bit positions 1,3,5,7
    VPBLENDD $0xAA, Y5, Y4, Y2    // lanes 1,3,5,7 <- Y5 (odd), 0,2,4,6 <- Y4 (even)
    VMOVDQU  Y2, (SI)             // in place: store scaled block over a
    ADDQ $32, SI
    DECQ AX
    JNZ  mulbyscalar_avx2_loop8

mulbyscalar_avx2_tail:
    ANDQ $7, CX
    JZ   mulbyscalar_avx2_done

mulbyscalar_avx2_scalar:
    MOVLQSX (SI), AX              // int64(a[i])
    IMULQ   BX, AX                // s * a[i] (64-bit, |p| <= 2^46)
    SARQ    $15, AX               // arithmetic shift right 15
    MOVL    AX, (SI)              // low 32 bits: wraps like int32()
    ADDQ $4, SI
    DECQ CX
    JNZ  mulbyscalar_avx2_scalar

mulbyscalar_avx2_done:
    VZEROUPPER
    RET

// func mulAVX2(dst, a []int32, tw []int16)
// C_MUL complex multiply, 4 complex (8 int32) per iteration. dst+0, a+24, tw+48.
TEXT ·mulAVX2(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX        // n (int32 count, even)
    MOVQ a_base+24(FP), SI
    MOVQ tw_base+48(FP), DI

    MOVQ CX, AX
    SHRQ $3, AX                   // AX = n/8 = 4-complex blocks
    JZ   mul_avx2_tail

mul_avx2_loop8:
    VMOVDQU   (SI), Y0            // A = [ar0,ai0,ar1,ai1,ar2,ai2,ar3,ai3]
    VPMOVSXWD (DI), Y1            // T = [br0,bi0,...] sign-extended int16 -> int32
    VPSRLQ    $32, Y0, Y2         // As: even 32-lanes = ai0,ai1,ai2,ai3
    VPSRLQ    $32, Y1, Y3         // Ts: even 32-lanes = bi0,bi1,bi2,bi3
    VPMULDQ   Y1, Y0, Y4         // prr = ar*br (4x int64)
    VPMULDQ   Y3, Y2, Y5         // pii = ai*bi
    VPMULDQ   Y3, Y0, Y6         // pri = ar*bi
    VPMULDQ   Y1, Y2, Y7         // pir = ai*br
    VPSRLQ    $15, Y4, Y4         // Q15 truncate: low 32 of each int64 (even lanes)
    VPSRLQ    $15, Y5, Y5
    VPSRLQ    $15, Y6, Y6
    VPSRLQ    $15, Y7, Y7
    VPSUBD    Y5, Y4, Y8         // re = prr - pii (even 32-lanes valid; odd don't-care)
    VPADDD    Y7, Y6, Y9         // im = pri + pir (even 32-lanes valid)
    VPSLLQ    $32, Y9, Y9         // move imag results to ODD 32-lanes
    VPBLENDD  $0xAA, Y9, Y8, Y8   // even<-re (reals), odd<-im (imags): interleaved
    VMOVDQU   Y8, (DX)
    ADDQ $32, SI
    ADDQ $16, DI
    ADDQ $32, DX
    DECQ AX
    JNZ  mul_avx2_loop8

mul_avx2_tail:
    MOVQ CX, BX
    ANDQ $7, BX                   // leftover int32 (even: 0,2,4,6)
    SHRQ $1, BX                   // leftover complex count
    JZ   mul_avx2_done

mul_avx2_scalar:
    MOVLQSX (SI), AX              // ar = int64(a[2k])
    MOVLQSX 4(SI), R8             // ai = int64(a[2k+1])
    MOVWQSX (DI), R9             // br = int64(tw[2k])
    MOVWQSX 2(DI), R10            // bi = int64(tw[2k+1])
    MOVQ  AX, R11
    IMULQ R9, R11                 // ar*br
    SARQ  $15, R11                // prr
    MOVQ  R8, R12
    IMULQ R10, R12                // ai*bi
    SARQ  $15, R12                // pii
    SUBL  R12, R11                // re = prr - pii (int32 wrap on low 32)
    MOVL  R11, (DX)               // dst[2k] = re
    MOVQ  AX, R11
    IMULQ R10, R11                // ar*bi
    SARQ  $15, R11                // pri
    IMULQ R9, R8                  // ai*br
    SARQ  $15, R8                 // pir
    ADDL  R8, R11                 // im = pri + pir (int32 wrap on low 32)
    MOVL  R11, 4(DX)              // dst[2k+1] = im
    ADDQ $8, SI
    ADDQ $4, DI
    ADDQ $8, DX
    DECQ BX
    JNZ  mul_avx2_scalar

mul_avx2_done:
    VZEROUPPER
    RET

// func mulConjAVX2(dst, a []int32, tw []int16)
// Conjugated complex multiply: the same four half-products as mulAVX2, but the
// real combine adds (prr + pii) and the imaginary combine subtracts (pir - pri).
TEXT ·mulConjAVX2(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX        // n (int32 count, even)
    MOVQ a_base+24(FP), SI
    MOVQ tw_base+48(FP), DI

    MOVQ CX, AX
    SHRQ $3, AX                   // AX = n/8 = 4-complex blocks
    JZ   mulconj_avx2_tail

mulconj_avx2_loop8:
    VMOVDQU   (SI), Y0            // A = [ar0,ai0,ar1,ai1,ar2,ai2,ar3,ai3]
    VPMOVSXWD (DI), Y1            // T = [br0,bi0,...] sign-extended int16 -> int32
    VPSRLQ    $32, Y0, Y2         // As: even 32-lanes = ai0..ai3
    VPSRLQ    $32, Y1, Y3         // Ts: even 32-lanes = bi0..bi3
    VPMULDQ   Y1, Y0, Y4         // prr = ar*br
    VPMULDQ   Y3, Y2, Y5         // pii = ai*bi
    VPMULDQ   Y3, Y0, Y6         // pri = ar*bi
    VPMULDQ   Y1, Y2, Y7         // pir = ai*br
    VPSRLQ    $15, Y4, Y4         // Q15 truncate (even lanes)
    VPSRLQ    $15, Y5, Y5
    VPSRLQ    $15, Y6, Y6
    VPSRLQ    $15, Y7, Y7
    VPADDD    Y5, Y4, Y8         // re = prr + pii (even 32-lanes valid)
    VPSUBD    Y6, Y7, Y9         // im = pir - pri (Y7 - Y6, even 32-lanes valid)
    VPSLLQ    $32, Y9, Y9         // move imag results to ODD 32-lanes
    VPBLENDD  $0xAA, Y9, Y8, Y8   // even<-re, odd<-im: interleaved
    VMOVDQU   Y8, (DX)
    ADDQ $32, SI
    ADDQ $16, DI
    ADDQ $32, DX
    DECQ AX
    JNZ  mulconj_avx2_loop8

mulconj_avx2_tail:
    MOVQ CX, BX
    ANDQ $7, BX                   // leftover int32 (even)
    SHRQ $1, BX                   // leftover complex count
    JZ   mulconj_avx2_done

mulconj_avx2_scalar:
    MOVLQSX (SI), AX              // ar
    MOVLQSX 4(SI), R8             // ai
    MOVWQSX (DI), R9             // br
    MOVWQSX 2(DI), R10            // bi
    MOVQ  AX, R11
    IMULQ R9, R11                 // ar*br
    SARQ  $15, R11                // prr
    MOVQ  R8, R12
    IMULQ R10, R12                // ai*bi
    SARQ  $15, R12                // pii
    ADDL  R12, R11                // re = prr + pii (int32 wrap on low 32)
    MOVL  R11, (DX)               // dst[2k] = re
    MOVQ  AX, R11
    IMULQ R10, R11                // ar*bi
    SARQ  $15, R11                // pri
    IMULQ R9, R8                  // ai*br
    SARQ  $15, R8                 // pir
    SUBL  R11, R8                 // im = pir - pri (int32 wrap on low 32)
    MOVL  R8, 4(DX)               // dst[2k+1] = im
    ADDQ $8, SI
    ADDQ $4, DI
    ADDQ $8, DX
    DECQ BX
    JNZ  mulconj_avx2_scalar

mulconj_avx2_done:
    VZEROUPPER
    RET

// FFT stages (AVX2). Four complex values per pass in one register, still interleaved; the
// formulas are in butterfly.go and the preconditions at the declarations in cint_amd64.go.
// j*z swaps the two parts of z and flips one sign, so a +- j*z is one add and one subtract
// of the swapped value with the lanes blended ($0xAA picks the imaginary ones).
//
// The checks in the root package that tie a kernel to its CPU features do not expand
// macros. Every TEXT here has AVX2 instructions outside the macros; keep it that way.

// CMUL4 multiplies 4 interleaved complex values at src by the twiddles at twp into R.
// Clobbers Y0 to Y3.
//
// The products are formed in the even lanes: real data in Y0, imaginary in Y2, and the
// same for the twiddles in Y1 and Y3. rr and ii are shifted right by 15, which leaves S_MUL
// in the even lanes, and ri and ir left by 17, which leaves it in the odd ones: both shifts
// put bits 15 to 46 of the product in the lane. What is in the other lanes is blended away.
#define CMUL4(src, twp, R) \
    VMOVDQU   src, Y0         \
    VPMOVSXWD twp, Y1         \
    VPSHUFD   $0xF5, Y0, Y2   \
    VPSHUFD   $0xF5, Y1, Y3   \
    VPMULDQ   Y1, Y0, R       \ // rr
    VPMULDQ   Y3, Y0, Y0      \ // ri
    VPMULDQ   Y3, Y2, Y3      \ // ii
    VPMULDQ   Y1, Y2, Y2      \ // ir
    VPSRLQ    $15, R, R       \
    VPSRLQ    $15, Y3, Y3     \
    VPSLLQ    $17, Y0, Y0     \
    VPSLLQ    $17, Y2, Y2     \
    VPSUBD    Y3, R, R        \
    VPADDD    Y2, Y0, Y0      \
    VPBLENDD  $0xAA, Y0, R, R

// CROSS stores base - j*q to P and base + j*q to M, where q comes with its real and
// imaginary part swapped. Clobbers Y0 to Y3; base and q may be any of them but Y0, and q
// not Y1 either.
#define CROSS(base, q, P, M) \
    VPADDD   q, base, Y0         \
    VPSUBD   q, base, Y1         \
    VPBLENDD $0xAA, Y1, Y0, Y2   \
    VPBLENDD $0xAA, Y0, Y1, Y3   \
    VMOVDQU  Y2, P               \
    VMOVDQU  Y3, M

// func butterfly4x1AVX2(x []int32)
// Two blocks [a, b, c, d] per pass, one in each 128-bit half, and the same instructions on
// XMM for an odd last block.
TEXT ·butterfly4x1AVX2(SB), NOSPLIT, $0-24
    MOVQ x_base+0(FP), DI
    MOVQ x_len+8(FP), CX
    SUBQ $16, CX
    JLT  bf4x1_one

bf4x1_loop2:
    VMOVDQU    (DI), Y0             // [a, b | c, d]
    VMOVDQU    32(DI), Y1
    VPERM2I128 $0x20, Y1, Y0, Y2    // [a, b | a', b']
    VPERM2I128 $0x31, Y1, Y0, Y3    // [c, d | c', d']
    VPADDD     Y3, Y2, Y4           // [a+c, b+d]
    VPSUBD     Y3, Y2, Y5           // [a-c, b-d]
    VPUNPCKLQDQ Y5, Y4, Y0          // [a+c, a-c]
    VPUNPCKHQDQ Y5, Y4, Y1          // [b+d, b-d]
    VPSHUFD    $0xB4, Y1, Y1        // [b+d, swapped b-d]
    VPADDD     Y1, Y0, Y2
    VPSUBD     Y1, Y0, Y3
    VPBLENDD   $0x88, Y3, Y2, Y0    // [out0, out1]
    VPBLENDD   $0x88, Y2, Y3, Y1    // [out2, out3]
    VPERM2I128 $0x20, Y1, Y0, Y2
    VPERM2I128 $0x31, Y1, Y0, Y3
    VMOVDQU    Y2, (DI)
    VMOVDQU    Y3, 32(DI)
    ADDQ       $64, DI
    SUBQ       $16, CX
    JGE        bf4x1_loop2

bf4x1_one:
    TESTQ $8, CX
    JZ    bf4x1_done
    VMOVDQU    (DI), X2
    VMOVDQU    16(DI), X3
    VPADDD     X3, X2, X4
    VPSUBD     X3, X2, X5
    VPUNPCKLQDQ X5, X4, X0
    VPUNPCKHQDQ X5, X4, X1
    VPSHUFD    $0xB4, X1, X1
    VPADDD     X1, X0, X2
    VPSUBD     X1, X0, X3
    VPBLENDD   $0x8, X3, X2, X0
    VPBLENDD   $0x8, X2, X3, X1
    VMOVDQU    X0, (DI)
    VMOVDQU    X1, 16(DI)

bf4x1_done:
    VZEROUPPER
    RET

// func butterfly2x4AVX2(x []int32)
// One block per pass. v is the upper half of the block and t is v times the eighth roots.
TEXT ·butterfly2x4AVX2(SB), NOSPLIT, $0-24
    MOVQ x_base+0(FP), DI
    MOVQ x_len+8(FP), CX
    MOVL $23170, AX
    VMOVD AX, X14
    VPBROADCASTD X14, Y14         // sqrt(1/2)
    MOVQ $0xFFFFFFFF00000001, AX
    VMOVQ AX, X15
    VPBROADCASTQ X15, Y15

bf2x4_loop:
    VMOVDQU  (DI), Y0
    VMOVDQU  32(DI), Y1             // v
    VPSHUFD  $0xB1, Y1, Y2
    VPSIGND  Y15, Y2, Y2            // -j*v = [i, -r]
    VPADDD   Y1, Y2, Y3             // -j*v + v, column 1 before the scale
    VPSUBD   Y1, Y2, Y4             // -j*v - v, column 3
    VPBLENDD $0xF0, Y4, Y3, Y3
    VPBLENDD $0xF0, Y2, Y1, Y1      // [v0, . | -j*v2, .]
    VPSHUFD  $0xFA, Y3, Y3          // the upper complex of each half to the even lanes
    VPMULDQ  Y14, Y3, Y3
    VPSRLQ   $15, Y3, Y3
    VPSHUFD  $0x80, Y3, Y3
    VPBLENDD $0xCC, Y3, Y1, Y1      // t
    VPADDD   Y1, Y0, Y2
    VPSUBD   Y1, Y0, Y3
    VMOVDQU  Y2, (DI)
    VMOVDQU  Y3, 32(DI)
    ADDQ     $64, DI
    SUBQ     $16, CX
    JNE      bf2x4_loop
    VZEROUPPER
    RET

// func butterfly3AVX2(x []int32, tw []int16, m int)
// DI and SI run through run 0 of x and of tw. A run of x has 8m bytes and one of tw 4m, so
// with R8 = 4m the runs of x are R8*2 apart. The other two general stages do the same.
TEXT ·butterfly3AVX2(SB), NOSPLIT, $0-56
    MOVQ x_base+0(FP), DI
    MOVQ x_len+8(FP), DX
    MOVQ tw_base+24(FP), BX
    MOVQ m+48(FP), R8
    LEAQ (DI)(DX*4), DX             // end of x
    SHLQ $2, R8                     // bytes of one run of tw
    LEAQ (BX)(R8*1), R10            // end of the first run
    MOVL $-28378, AX
    VMOVD AX, X15
    VPBROADCASTD X15, Y15

bf3_block:
    MOVQ BX, SI

bf3_loop:
    CMUL4((DI)(R8*2), (SI), Y4)          // s1
    CMUL4((DI)(R8*4), (SI)(R8*1), Y5)    // s2
    VMOVDQU  (DI), Y0
    VPADDD   Y5, Y4, Y6                  // s3
    VPSUBD   Y5, Y4, Y7                  // s1 - s2
    VPSRAD   $1, Y6, Y1
    VPSUBD   Y1, Y0, Y1                  // h = f0 - s3/2
    VPADDD   Y6, Y0, Y0
    VMOVDQU  Y0, (DI)
    VPSHUFD  $0xF5, Y7, Y2
    VPMULDQ  Y15, Y7, Y7
    VPMULDQ  Y15, Y2, Y2
    VPSLLQ   $17, Y7, Y7
    VPSRLQ   $15, Y2, Y2
    VPBLENDD $0xAA, Y7, Y2, Y2           // d = S_MUL(s1 - s2, -28378), parts swapped
    CROSS(Y1, Y2, (DI)(R8*4), (DI)(R8*2))  // f2 = h - j*d, f1 = h + j*d
    ADDQ     $32, DI
    ADDQ     $16, SI
    CMPQ     SI, R10
    JNE      bf3_loop
    LEAQ     (DI)(R8*4), DI
    CMPQ     DI, DX
    JNE      bf3_block
    VZEROUPPER
    RET

// func butterfly4AVX2(x []int32, tw []int16, m int)
TEXT ·butterfly4AVX2(SB), NOSPLIT, $0-56
    MOVQ x_base+0(FP), DI
    MOVQ x_len+8(FP), DX
    MOVQ tw_base+24(FP), BX
    MOVQ m+48(FP), R8
    LEAQ (DI)(DX*4), DX
    SHLQ $2, R8
    LEAQ (BX)(R8*1), R10
    LEAQ (R8)(R8*2), R9                  // 3 runs of tw

bf4_block:
    MOVQ BX, SI

bf4_loop:
    CMUL4((DI)(R8*2), (SI), Y4)          // s1
    CMUL4((DI)(R8*4), (SI)(R8*1), Y5)    // s2
    CMUL4((DI)(R9*2), (SI)(R8*2), Y6)    // s3
    VMOVDQU  (DI), Y0
    VPSUBD   Y5, Y0, Y1                  // f0 - s2
    VPADDD   Y5, Y0, Y0                  // f0 + s2
    VPADDD   Y6, Y4, Y2                  // s1 + s3
    VPSUBD   Y6, Y4, Y3                  // s1 - s3
    VPSHUFD  $0xB1, Y3, Y3
    VPADDD   Y2, Y0, Y4                  // f0
    VPSUBD   Y2, Y0, Y5                  // f2
    VMOVDQU  Y4, (DI)
    VMOVDQU  Y5, (DI)(R8*4)
    CROSS(Y1, Y3, (DI)(R8*2), (DI)(R9*2))  // f1 and f3 = (f0 - s2) -+ j*(s1 - s3)
    ADDQ     $32, DI
    ADDQ     $16, SI
    CMPQ     SI, R10
    JNE      bf4_loop
    LEAQ     (DI)(R9*2), DI
    CMPQ     DI, DX
    JNE      bf4_block
    VZEROUPPER
    RET

// SCALE2 computes D = S_MUL(A, ka) OP S_MUL(B, kb) for every int32 lane. AH and BH hold
// the odd lanes of A and B moved to the even ones. With A, AH and B, BH exchanged the
// real and the imaginary part of the result trade places. Clobbers Y0..Y2.
#define SCALE2(OP, A, AH, ka, B, BH, kb, D) \
    VPMULDQ  ka, A, D       \
    VPMULDQ  kb, B, Y0      \
    VPMULDQ  ka, AH, Y1     \
    VPMULDQ  kb, BH, Y2     \
    VPSRLQ   $15, D, D      \
    VPSRLQ   $15, Y0, Y0    \
    VPSLLQ   $17, Y1, Y1    \
    VPSLLQ   $17, Y2, Y2    \
    OP       Y0, D, D       \
    OP       Y2, Y1, Y1     \
    VPBLENDD $0xAA, Y1, D, D

// SCALEHI does the same for a sum of two products and constants shifted left by 17, where
// the high half of a product is the S_MUL and no shift is needed. yb.r<<17 does not fit an
// int32, so its constant is 2^32 too large and the caller subtracts the value it scaled.
// Clobbers Y0 to Y2.
#define SCALEHI(A, AH, ka, B, BH, kb, D) \
    VPMULDQ  ka, A, D       \
    VPMULDQ  kb, B, Y0      \
    VPMULDQ  ka, AH, Y1     \
    VPMULDQ  kb, BH, Y2     \
    VPADDD   Y0, D, D       \
    VPADDD   Y2, Y1, Y1     \
    VPSRLQ   $32, D, D      \
    VPBLENDD $0xAA, Y1, D, D

// func butterfly5AVX2(x []int32, tw []int16, m int)
// Y12 to Y15 hold ya.r<<17, yb.r<<17, ya.i and yb.i. s7, s8, s9 and s10 are the sums and
// differences of the outer runs, named as in kf_bfly5.
TEXT ·butterfly5AVX2(SB), NOSPLIT, $0-56
    MOVQ x_base+0(FP), DI
    MOVQ x_len+8(FP), DX
    MOVQ tw_base+24(FP), BX
    MOVQ m+48(FP), R8
    LEAQ (DI)(DX*4), DX
    SHLQ $2, R8
    LEAQ (BX)(R8*1), R10
    LEAQ (R8)(R8*2), R9
    MOVL $0x4F1C0000, AX                 // ya.r<<17
    VMOVD AX, X12
    VPBROADCASTD X12, Y12
    MOVL $0x30E40000, AX                 // yb.r<<17 + 2^32
    VMOVD AX, X13
    VPBROADCASTD X13, Y13
    MOVL $-31164, AX
    VMOVD AX, X14
    VPBROADCASTD X14, Y14
    MOVL $-19261, AX
    VMOVD AX, X15
    VPBROADCASTD X15, Y15

bf5_block:
    MOVQ BX, SI

bf5_loop:
    CMUL4((DI)(R8*2), (SI), Y4)          // s1
    CMUL4((DI)(R8*4), (SI)(R8*1), Y5)    // s2
    CMUL4((DI)(R9*2), (SI)(R8*2), Y6)    // s3
    CMUL4((DI)(R8*8), (SI)(R9*1), Y7)    // s4
    VPADDD   Y7, Y4, Y8                  // s7 = s1 + s4
    VPSUBD   Y7, Y4, Y4                  // s10 = s1 - s4
    VPADDD   Y6, Y5, Y9                  // s8 = s2 + s3
    VPSUBD   Y6, Y5, Y5                  // s9 = s2 - s3
    VPSHUFD  $0xF5, Y8, Y10
    VPSHUFD  $0xF5, Y9, Y11
    VMOVDQU  (DI), Y3
    SCALEHI(Y8, Y10, Y12, Y9, Y11, Y13, Y6)
    VPSUBD   Y9, Y6, Y6                  // s7*ya.r + s8*yb.r
    SCALEHI(Y8, Y10, Y13, Y9, Y11, Y12, Y7)
    VPSUBD   Y8, Y7, Y7                  // s7*yb.r + s8*ya.r
    VPADDD   Y3, Y6, Y6                  // s5 = f0 + s7*ya.r + s8*yb.r
    VPADDD   Y3, Y7, Y7                  // s11 = f0 + s7*yb.r + s8*ya.r
    VPADDD   Y8, Y3, Y3
    VPADDD   Y9, Y3, Y3
    VMOVDQU  Y3, (DI)
    VPSHUFD  $0xF5, Y4, Y10
    VPSHUFD  $0xF5, Y5, Y11
    SCALE2(VPADDD, Y10, Y4, Y14, Y11, Y5, Y15, Y8)  // G = s10*ya.i + s9*yb.i, swapped
    SCALE2(VPSUBD, Y11, Y5, Y14, Y10, Y4, Y15, Y9)  // H = s9*ya.i - s10*yb.i, swapped
    CROSS(Y6, Y8, (DI)(R8*8), (DI)(R8*2))           // f4, f1
    CROSS(Y7, Y9, (DI)(R8*4), (DI)(R9*2))           // f2, f3
    ADDQ     $32, DI
    ADDQ     $16, SI
    CMPQ     SI, R10
    JNE      bf5_loop
    LEAQ     (DI)(R8*8), DI
    CMPQ     DI, DX
    JNE      bf5_block
    VZEROUPPER
    RET
