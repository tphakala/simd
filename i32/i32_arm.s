//go:build linux && arm.6

#include "textflag.h"

// func scaleQ31ARMv6(dst, a []int32, k int32)
// dst[i] = int32(int64(a[i]) * int64(k) >> 31) for len(dst) elements; a must be at
// least as long. MULL is the signed 32x32 -> 64 bit multiply (SMULL); for the Go loop
// the compiler builds the product from three multiplies instead. The result is bits
// 31 to 62 of the product: the high word shifted left by one, with the top bit of the
// low word below it.
TEXT ·scaleQ31ARMv6(SB), NOSPLIT, $0-28
	MOVW  dst_base+0(FP), R0
	MOVW  dst_len+4(FP), R2
	MOVW  a_base+12(FP), R1
	MOVW  k+24(FP), R3
	SUB.S $2, R2
	BLT   q31_tail

q31_loop2:
	MOVW.P 4(R1), R4
	MOVW.P 4(R1), R5
	MULL   R4, R3, (R7, R6)   // R7:R6 = a[i] * k
	MULL   R5, R3, (R9, R8)
	MOVW   R6>>31, R6
	ORR    R7<<1, R6
	MOVW   R8>>31, R8
	ORR    R9<<1, R8
	MOVW.P R6, 4(R0)
	MOVW.P R8, 4(R0)
	SUB.S  $2, R2
	BGE    q31_loop2

q31_tail:
	ADD.S $2, R2
	BEQ   q31_done
	MOVW  0(R1), R4
	MULL  R4, R3, (R7, R6)
	MOVW  R6>>31, R6
	ORR   R7<<1, R6
	MOVW  R6, 0(R0)

q31_done:
	RET
