//go:build linux && arm.6

#include "textflag.h"

// func mulARMv6(dst, a []int32, tw []int16)
// C_MUL over len(dst)/2 complex pairs; a and tw must be at least as long as dst.
//
//	re = S_MUL(ar, br) - S_MUL(ai, bi)
//	im = S_MUL(ar, bi) + S_MUL(ai, br)
//
// MULL is the signed 32x32 -> 64 bit multiply (SMULL); for mulGo the compiler builds
// each product from three multiplies instead. Each S_MUL is bits 15 to 46 of its
// product, so it is truncated to int32 before the combine, as in mulGo. Both lanes of
// a are read before either dst lane is stored, so dst may alias a exactly.
TEXT ·mulARMv6(SB), NOSPLIT, $0-36
	MOVW  dst_base+0(FP), R0
	MOVW  dst_len+4(FP), R3
	MOVW  a_base+12(FP), R1
	MOVW  tw_base+24(FP), R2
	SUB.S $2, R3
	BLT   mul_done

mul_loop:
	MOVW.P 4(R1), R4          // ar
	MOVH.P 2(R2), R6          // br
	MOVW.P 4(R1), R5          // ai
	MOVH.P 2(R2), R7          // bi
	MULL   R4, R6, (R9, R8)   // R9:R8 = ar*br
	MOVW   R8>>15, R8
	ORR    R9<<17, R8
	MULL   R5, R7, (R12, R9)  // R12:R9 = ai*bi
	MOVW   R9>>15, R9
	ORR    R12<<17, R9
	SUB    R9, R8             // re
	MULL   R4, R7, (R12, R9)  // R12:R9 = ar*bi
	MULL   R5, R6, (R7, R4)   // R7:R4 = ai*br
	MOVW.P R8, 4(R0)
	MOVW   R9>>15, R9
	ORR    R12<<17, R9
	MOVW   R4>>15, R4
	ORR    R7<<17, R4
	ADD    R9, R4             // im
	MOVW.P R4, 4(R0)
	SUB.S  $2, R3
	BGE    mul_loop

mul_done:
	RET

// The FFT stages. Each takes whole blocks of x, at least one, and tw as whole runs of m;
// the formulas are in butterfly.go. They load and store with MOVW alone, which works on
// any address, where MOVM would fault on one that is not word aligned.
//
// The three stages with twiddles use R14 for data. They may, because their frames are not
// empty: the prologue saves the link register, and RET loads it from the stack. With a
// frame of $0 they would return to a data value.
//
// Where a stage multiplies by a constant k of its own, S_MUL(x, k) is the high word of
// x times k<<17. If k<<17 does not fit an int32, the code multiplies by k<<17 - 2^32 and
// adds x to the high word (k > 0), or multiplies by k<<17 + 2^32 and subtracts x (k < 0).
// The header of i32/i32_arm.s has the same identity for Q31.

// CMUL multiplies R4 (re), R5 (im) by the twiddle pair R6 = br | bi<<16. The product is
// in R7 (re) and R9 (im). Clobbers R4, R5, R8 and R12.
//
// S_MUL(x, c) is bits 15 to 46 of x*c. MULWB and MULWT (SMULWB, SMULWT) return bits 16 to
// 47, so one bit is missing at the bottom. That is bit 15 of the low half of x times c,
// which MULBB and SMULBT compute: a left shift by 17 moves it to the carry, and ADC
// doubles the high part and adds the carry. im adds its two high parts first, then takes
// both bits.
#define CMUL \
	MULWB  R6, R4, R7     \
	MULBB  R6, R4, R8     \
	MULWT  R6, R5, R12    \
	MULWT  R6, R4, R9     \
	MOVW.S R8<<17, R8     \
	ADC    R7, R7         \
	WORD $0xE16806C5      \ // SMULBT R8, R5, R6
	MULAWB R6, R5, R9, R9 \
	WORD $0xE16406C4      \ // SMULBT R4, R4, R6
	MOVW.S R8<<17, R8     \
	ADC    R12, R12       \
	MULBB  R6, R5, R5     \
	SUB    R12, R7        \
	MOVW.S R4<<17, R4     \
	ADC    R9, R9         \
	MOVW.S R5<<17, R5     \
	ADC    $0, R9

// func butterfly4x1ARMv6(x []int32)
// len(x) is a multiple of 8.
TEXT ·butterfly4x1ARMv6(SB), NOSPLIT, $0-12
	MOVW x_base+0(FP), R0
	MOVW x_len+4(FP), R1
bf4x1_loop:
	MOVW 0(R0), R2
	MOVW 16(R0), R4
	MOVW 8(R0), R3
	MOVW 24(R0), R5
	ADD  R4, R2, R6
	SUB  R4, R2, R2      // ar - cr
	ADD  R5, R3, R7
	SUB  R5, R3, R3      // br - dr
	ADD  R7, R6, R8
	SUB  R7, R6, R9
	MOVW R8, 0(R0)
	MOVW R9, 16(R0)
	MOVW 4(R0), R4
	MOVW 20(R0), R6
	MOVW 12(R0), R5
	MOVW 28(R0), R7
	ADD  R6, R4, R8
	SUB  R6, R4, R4      // ai - ci
	ADD  R7, R5, R9
	SUB  R7, R5, R5      // bi - di
	ADD  R9, R8, R6
	SUB  R9, R8, R7
	MOVW R6, 4(R0)
	MOVW R7, 20(R0)
	ADD  R5, R2, R6
	SUB  R3, R4, R7
	SUB  R5, R2, R8
	ADD  R3, R4, R9
	MOVW R6, 8(R0)
	MOVW R7, 12(R0)
	MOVW R8, 24(R0)
	MOVW R9, 28(R0)
	ADD  $32, R0
	SUB.S $8, R1
	BGT  bf4x1_loop
	RET

// func butterfly2x4ARMv6(x []int32)
// len(x) is a multiple of 16. The lower four values are a0 to a3, the upper four b0 to b3,
// and t is b times its eighth root.
TEXT ·butterfly2x4ARMv6(SB), NOSPLIT, $0-12
	MOVW x_base+0(FP), R0
	MOVW x_len+4(FP), R1
	MOVW $0xB5040000, R2    // 23170<<17 - 2^32
bf2x4_loop:
	MOVW 0(R0), R3
	MOVW 32(R0), R4
	MOVW 4(R0), R5
	MOVW 36(R0), R6
	ADD  R4, R3, R7
	SUB  R4, R3, R8
	ADD  R6, R5, R9
	SUB  R6, R5, R12
	MOVW R7, 0(R0)
	MOVW R8, 32(R0)
	MOVW 40(R0), R3         // b1r
	MOVW 44(R0), R4         // b1i
	MOVW R9, 4(R0)
	MOVW R12, 36(R0)
	ADD  R4, R3, R5
	SUB  R3, R4, R6
	MMULA R2, R5, R5, R5    // tr
	MOVW 8(R0), R3
	MMULA R2, R6, R6, R6    // ti
	MOVW 12(R0), R4
	ADD  R5, R3, R7
	SUB  R5, R3, R8
	MOVW 48(R0), R3         // b2r
	ADD  R6, R4, R9
	SUB  R6, R4, R12
	MOVW 52(R0), R4         // b2i
	MOVW R7, 8(R0)
	MOVW R8, 40(R0)
	MOVW 16(R0), R5
	MOVW 20(R0), R6
	MOVW R9, 12(R0)
	MOVW R12, 44(R0)
	ADD  R4, R5, R7
	SUB  R4, R5, R8
	SUB  R3, R6, R9
	ADD  R3, R6, R12
	MOVW 56(R0), R3         // b3r
	MOVW 60(R0), R4         // b3i
	MOVW R7, 16(R0)
	MOVW R8, 48(R0)
	SUB  R3, R4, R5
	ADD  R3, R4, R6
	MMULA R2, R5, R5, R5    // tr
	RSB  $0, R6, R6
	MMULA R2, R6, R6, R6    // ti
	MOVW 24(R0), R3
	MOVW 28(R0), R4
	MOVW R9, 20(R0)
	MOVW R12, 52(R0)
	ADD  R5, R3, R7
	SUB  R5, R3, R8
	ADD  R6, R4, R9
	SUB  R6, R4, R12
	MOVW R7, 24(R0)
	MOVW R9, 28(R0)
	MOVW R8, 56(R0)
	MOVW R12, 60(R0)
	ADD  $64, R0
	SUB.S $16, R1
	BGT  bf2x4_loop
	RET

// func butterfly4ARMv6(x []int32, tw []int16, m int)
// len(tw) is 6m and len(x) a multiple of 8m. s1, s2 and s3 are runs 1 to 3 after CMUL.
TEXT ·butterfly4ARMv6(SB), NOSPLIT, $16-28
	MOVW x_base+0(FP), R0
	MOVW x_len+4(FP), R3
	MOVW tw_base+12(FP), R2
	MOVW m+24(FP), R1
	ADD  R3<<2, R0, R3
	MOVW R3, xend-4(SP)
	ADD  R1<<2, R2, R4
	MOVW R4, twend-8(SP)
	MOVW R1<<3, R1          // bytes of one run of x
bf4_loop:
	MOVW.W R1<<0(R0), R4
	MOVW 0(R2), R6
	MOVW 4(R0), R5
	CMUL
	MOVW R7, R3             // s1
	MOVW R9, R14
	MOVW R1>>1(R2), R6
	MOVW.W R1<<0(R0), R4
	MOVW 4(R0), R5
	CMUL
	MOVW R7, s2r-12(SP)
	MOVW R9, s2i-16(SP)
	MOVW R1<<0(R2), R6
	MOVW.W R1<<0(R0), R4
	MOVW 4(R0), R5
	ADD  $4, R2
	CMUL
	SUB  R1<<1, R0, R8
	ADD  R7, R3, R6         // tr = s1r + s3r
	SUB  R7, R3, R7         // ur = s1r - s3r
	ADD  R9, R14, R12       // ti = s1i + s3i
	SUB  R9, R14, R9        // ui = s1i - s3i
	SUB  R1, R8             // &f0
	MOVW s2r-12(SP), R5
	MOVW 0(R8), R4
	MOVW s2i-16(SP), R3
	ADD  R5, R4, R14
	SUB  R5, R4, R4         // f0r - s2r
	MOVW 4(R8), R5
	ADD  R6, R14, R14
	MOVW R14, 0(R8)
	SUB  R6<<1, R14, R14
	MOVW R14, R1<<1(R8)     // f2r
	ADD  R3, R5, R14
	SUB  R3, R5, R5         // f0i - s2i
	ADD  R12, R14, R6
	SUB  R12, R14, R14      // f2i
	MOVW R6, 4(R8)
	ADD  R9, R4, R6         // f1r
	MOVW.W R6, R1<<0(R8)
	SUB  R9, R4, R4         // f3r
	SUB  R7, R5, R12        // f1i
	MOVW R12, 4(R8)
	ADD  R7, R5, R5         // f3i
	MOVW R4, 0(R0)
	MOVW R5, 4(R0)
	SUB  R1, R0
	MOVW R14, 4(R0)         // f2i
	MOVW twend-8(SP), R3
	SUB  R1, R8, R0
	ADD  $8, R0
	CMP  R3, R2
	BNE  bf4_loop
	// Set tw back to its first run; x goes on with the next block.
	MOVW xend-4(SP), R3
	SUB  R1>>1, R2
	ADD  R1<<1, R0
	ADD  R1, R0
	CMP  R3, R0
	BLO  bf4_loop
	RET

// func butterfly3ARMv6(x []int32, tw []int16, m int)
// len(tw) is 4m and len(x) a multiple of 6m. s1 and s2 are runs 1 and 2 after CMUL.
TEXT ·butterfly3ARMv6(SB), NOSPLIT, $8-28
	MOVW x_base+0(FP), R0
	MOVW x_len+4(FP), R3
	MOVW tw_base+12(FP), R2
	MOVW m+24(FP), R1
	ADD  R3<<2, R0, R3
	MOVW R3, xend-4(SP)
	ADD  R1<<2, R2, R4
	MOVW R4, twend-8(SP)
	MOVW R1<<3, R1          // bytes of one run of x
bf3_loop:
	MOVW.W R1<<0(R0), R4
	MOVW 0(R2), R6
	MOVW 4(R0), R5
	CMUL
	MOVW R7, R3             // s1
	MOVW R9, R14
	MOVW R1>>1(R2), R6
	MOVW.W R1<<0(R0), R4
	MOVW 4(R0), R5
	ADD  $4, R2
	CMUL
	SUB  R1<<1, R0, R8      // &f0
	ADD  R7, R3, R6         // s3r
	SUB  R7, R3, R7         // s0r = s1r - s2r
	MOVW $0x224C0000, R5    // -28378<<17 + 2^32
	ADD  R9, R14, R12       // s3i
	SUB  R9, R14, R9        // s0i
	MMUL R5, R7, R3
	MMUL R5, R9, R14
	MOVW 0(R8), R4          // f0r
	MOVW 4(R8), R5          // f0i
	SUB  R7, R3             // S_MUL(s0r, -28378)
	SUB  R9, R14            // S_MUL(s0i, -28378)
	ADD  R6, R4, R7         // f0r + s3r
	MOVW R7, 0(R8)
	SUB  R6->1, R4          // hr = f0r - s3r/2
	ADD  R12, R5, R9
	MOVW R9, 4(R8)
	SUB  R12->1, R5         // hi = f0i - s3i/2
	ADD  R14, R4, R7        // f2r
	SUB  R14, R4            // f1r
	MOVW R7, 0(R0)
	MOVW.W R4, R1<<0(R8)
	SUB  R3, R5, R9         // f2i
	ADD  R3, R5             // f1i
	MOVW R9, 4(R0)
	MOVW R5, 4(R8)
	MOVW twend-8(SP), R3
	SUB  R1, R8, R0
	ADD  $8, R0
	CMP  R3, R2
	BNE  bf3_loop
	// Set tw back to its first run; x goes on with the next block.
	MOVW xend-4(SP), R3
	SUB  R1>>1, R2
	ADD  R1<<1, R0
	CMP  R3, R0
	BLO  bf3_loop
	RET

// HALF5 computes the real or the imaginary half of the radix-5 outputs.
// In:  R4 = run 0, R5 = s7, R6 = s8 of this part; R7 = s10, R9 = s9 of the other part.
// Out: R4 = f0, and with ya = (10126, -31164), yb = (-26510, -19261)
//
//	R3  = run 0 + S_MUL(s7, ya.r) + S_MUL(s8, yb.r)
//	R14 = run 0 + S_MUL(s7, yb.r) + S_MUL(s8, ya.r)
//	R8  = S_MUL(s10, ya.i) + S_MUL(s9, yb.i)
//	R12 = S_MUL(s9, ya.i) - S_MUL(s10, yb.i)
//
// Clobbers R5 and R6.
#define HALF5 \
	MOVW  $0x4F1C0000, R8     \ // ya.r<<17, fits
	MOVW  $0x30E40000, R12    \ // yb.r<<17 + 2^32
	MMULA R8, R5, R4, R3      \
	MMULA R12, R5, R4, R14    \
	ADD   R5, R4              \
	ADD   R6, R4              \
	MMULA R12, R6, R3, R3     \
	MMULA R8, R6, R14, R14    \
	SUB   R6, R3              \
	SUB   R5, R14             \
	MOVW  $0x0C880000, R5     \ // ya.i<<17 + 2^32
	MOVW  $0x69860000, R6     \ // yb.i<<17 + 2^32
	MMUL  R5, R7, R8          \
	MMUL  R5, R9, R12         \
	MMUL  R6, R7, R5          \
	MMULA R6, R9, R8, R8      \
	SUB   R9, R12             \
	SUB   R7, R8              \
	SUB   R5, R12             \
	SUB   R9, R8              \
	ADD   R7, R12

// func butterfly5ARMv6(x []int32, tw []int16, m int)
// len(tw) is 8m and len(x) a multiple of 10m. s1 to s4 are runs 1 to 4 after CMUL.
// s7 = s1+s4, s10 = s1-s4, s8 = s2+s3 and s9 = s2-s3.
TEXT ·butterfly5ARMv6(SB), NOSPLIT, $24-28
	MOVW x_base+0(FP), R0
	MOVW x_len+4(FP), R3
	MOVW tw_base+12(FP), R2
	MOVW m+24(FP), R1
	ADD  R3<<2, R0, R3
	MOVW R3, xend-4(SP)
	ADD  R1<<2, R2, R4
	MOVW R4, twend-8(SP)
	MOVW R1<<3, R1          // bytes of one run of x
bf5_loop:
	MOVW.W R1<<0(R0), R4
	MOVW 0(R2), R6
	MOVW 4(R0), R5
	CMUL
	MOVW R7, s1r-12(SP)
	MOVW R9, s1i-16(SP)
	MOVW R1>>1(R2), R6
	MOVW.W R1<<0(R0), R4
	MOVW 4(R0), R5
	CMUL
	MOVW R7, s2r-20(SP)
	MOVW R9, s2i-24(SP)
	MOVW R1<<0(R2), R6
	MOVW.W R1<<0(R0), R4
	MOVW 4(R0), R5
	CMUL
	MOVW R7, R3
	MOVW R9, R14
	ADD  R1, R2, R6
	MOVW R1>>1(R6), R6
	MOVW.W R1<<0(R0), R4
	MOVW 4(R0), R5
	ADD  $4, R2
	CMUL
	// s4 is in R7 and R9, s3 in R3 and R14, and R0 = &f4.
	MOVW s1r-12(SP), R4
	MOVW s1i-16(SP), R6
	MOVW s2i-24(SP), R12
	ADD  R7, R4, R5         // s7r
	SUB  R7, R4, R8         // s10r
	ADD  R9, R6, R4         // s7i
	SUB  R9, R6, R7         // s10i
	MOVW R8, s1r-12(SP)     // s10r
	MOVW R4, s1i-16(SP)     // s7i
	MOVW s2r-20(SP), R4
	ADD  R14, R12, R8       // s8i
	SUB  R14, R12, R9       // s9i
	ADD  R3, R4, R6         // s8r
	SUB  R3, R4, R4         // s9r
	MOVW R8, s2i-24(SP)     // s8i
	MOVW R4, s2r-20(SP)     // s9r
	SUB  R1<<2, R0          // &f0
	MOVW 0(R0), R4
	HALF5
	MOVW R4, 0(R0)
	SUB  R8, R3, R4         // f1r
	ADD  R8, R3, R5         // f4r
	MOVW.W R4, R1<<0(R0)
	ADD  R12, R14, R6       // f2r
	SUB  R12, R14, R7       // f3r
	MOVW.W R6, R1<<0(R0)
	MOVW R5, R1<<1(R0)
	MOVW R7, R1<<0(R0)
	SUB  R1<<1, R0
	MOVW 4(R0), R4
	MOVW s1i-16(SP), R5     // s7i
	MOVW s2i-24(SP), R6     // s8i
	MOVW s1r-12(SP), R7     // s10r
	MOVW s2r-20(SP), R9     // s9r
	HALF5
	MOVW.W R4, 4(R0)
	ADD  R8, R3, R4         // f1i
	SUB  R8, R3, R5         // f4i
	MOVW.W R4, R1<<0(R0)
	SUB  R12, R14, R6       // f2i
	ADD  R12, R14, R7       // f3i
	MOVW.W R6, R1<<0(R0)
	MOVW R5, R1<<1(R0)
	MOVW R7, R1<<0(R0)
	SUB  R1<<1, R0
	MOVW twend-8(SP), R4
	ADD  $4, R0
	CMP  R4, R2
	BNE  bf5_loop
	// Set tw back to its first run; x goes on with the next block.
	MOVW xend-4(SP), R4
	SUB  R1>>1, R2
	ADD  R1<<2, R0
	CMP  R4, R0
	BLO  bf5_loop
	RET

// The MDCT rotations, one column per pass; the formulas are in mdct.go and the
// preconditions at the declarations in cint_arm.go. Like the stages they load and store
// with MOVW and MOVH alone, so any address will do, and have a frame, so that R14 is free.
// Indices are sign-extended and compared unsigned with the number of columns, which a
// negative one is above too. The pointer into perm is past the index it last read, so it
// goes back by one column for a bad index; the normal exit moves it on first.

// func mdctPreRotateARMv6(dst, a []int32, tw, perm []int16, scale int16) (done int, peak int32)
TEXT ·mdctPreRotateARMv6(SB), NOSPLIT, $4-60
	MOVW dst_base+0(FP), R0
	MOVW a_base+12(FP), R2
	MOVW tw_base+24(FP), R3
	MOVW tw_len+28(FP), R4
	MOVW perm_base+36(FP), R1
	ADD  R4, R1, R5
	MOVW R5, permend-4(SP)  // perm + 2*N bytes
	MOVW $0, R14             // peak
mdctpre_loop:
	MOVW.P 4(R2), R4
	MOVW.P 4(R3), R6
	MOVW.P 4(R2), R5
	CMUL
	MOVH  scale+48(FP), R4
	MOVH.P 2(R1), R8
	MOVW  perm_len+40(FP), R5
	MULWB R4, R7, R7         // re * scale >> 16
	MULWB R4, R9, R9
	CMP   R5, R8             // index against N
	BHS   mdctpre_bad
	ADD   R8<<3, R0, R8
	MOVW  R7, 0(R8)
	CMP   $0, R7
	RSB.LT $0, R7, R7
	MOVW  R9, 4(R8)
	CMP   $0, R9
	RSB.LT $0, R9, R9
	CMP   R14, R7
	MOVW.GT R7, R14
	MOVW  permend-4(SP), R4
	CMP   R14, R9
	MOVW.GT R9, R14
	CMP   R4, R1
	BNE   mdctpre_loop
	ADD   $2, R1
mdctpre_bad:
	MOVW  perm_base+36(FP), R4
	SUB   $2, R1
	SUB   R4, R1
	MOVW  R1>>1, R1
	MOVW  R1, done+52(FP)
	MOVW  R14, peak+56(FP)
	RET

// func imdctPreRotateARMv6(dst, p, q *int32, tw, perm []int16, step, shift int) (done int)
// z = (*p + j*(*q)) << shift, p += step, q -= step; dst[perm[k]] = z*tw[k]
TEXT ·imdctPreRotateARMv6(SB), NOSPLIT, $4-48
	MOVW dst+0(FP), R0
	MOVW p+4(FP), R2
	MOVW q+8(FP), R3
	MOVW tw_base+12(FP), R14
	MOVW tw_len+16(FP), R4
	MOVW perm_base+24(FP), R1
	ADD  R4, R1, R5
	MOVW R5, permend-4(SP)
imdctpre_loop:
	MOVW step+36(FP), R8
	MOVW shift+40(FP), R7
	MOVW 0(R2), R4
	ADD  R8, R2
	MOVW 0(R3), R5
	SUB  R8, R3
	MOVW R4<<R7, R4
	MOVW.P 4(R14), R6
	MOVW R5<<R7, R5
	CMUL
	MOVH.P 2(R1), R8
	MOVW perm_len+28(FP), R5
	MOVW permend-4(SP), R4
	CMP  R5, R8              // index against N
	BHS  imdctpre_bad
	ADD  R8<<3, R0, R8
	MOVW R7, 0(R8)
	MOVW R9, 4(R8)
	CMP  R4, R1
	BNE  imdctpre_loop
	ADD  $2, R1
imdctpre_bad:
	MOVW perm_base+24(FP), R4
	SUB  $2, R1
	SUB  R4, R1
	MOVW R1>>1, R1
	MOVW R1, done+44(FP)
	RET

// func postRotateARMv6(p, q, a *int32, tw []int16, step, shift int)
// w = a[k]*tw[k]; *p = (bias - re w) >> shift, p += step; *q = (bias + im w) >> shift, q -= step
TEXT ·postRotateARMv6(SB), NOSPLIT, $4-32
	MOVW p+0(FP), R0
	MOVW q+4(FP), R1
	MOVW a+8(FP), R2
	MOVW tw_base+12(FP), R3
	MOVW tw_len+16(FP), R4
	MOVW shift+28(FP), R5
	ADD  R4<<1, R3, R4
	MOVW R4, twend-4(SP)
	MOVW $1, R6
	MOVW R6<<R5, R14
	MOVW R14->1, R14        // bias = int32(1)<<shift>>1, negative at shift 31
post_loop:
	MOVW.P 4(R2), R4
	MOVW.P 4(R3), R6
	MOVW.P 4(R2), R5
	CMUL
	MOVW shift+28(FP), R4
	MOVW step+24(FP), R5
	SUB  R7, R14, R7
	ADD  R14, R9
	MOVW twend-4(SP), R6
	MOVW R7->R4, R7
	MOVW R9->R4, R9
	MOVW R7, 0(R0)
	ADD  R5, R0
	MOVW R9, 0(R1)
	SUB  R5, R1
	CMP  R6, R3
	BNE  post_loop
	RET
