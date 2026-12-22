//go:build linux && arm.6

#include "textflag.h"

// GO_UNLESS_ARMV6 runs ref, the Go reference with the signature of the kernel, when
// SIMD_DISABLE cleared the flag. Every kernel starts with it, see AGENTS.md.
#define GO_UNLESS_ARMV6(ref) \
	MOVBU ·hasARMv6(SB), R12 \
	CMP   $0, R12            \
	BNE   2(PC)              \
	RET   ref

// func mulCint(dst, a []int32, tw []int16)
// C_MUL over len(dst)/2 complex pairs; a and tw must be at least as long as dst.
//
//	re = S_MUL(ar, br) - S_MUL(ai, bi)
//	im = S_MUL(ar, bi) + S_MUL(ai, br)
//
// MULL is the signed 32x32 -> 64 bit multiply (SMULL); for mulGo the compiler builds
// each product from three multiplies instead. Each S_MUL is bits 15 to 46 of its
// product, so it is truncated to int32 before the combine, as in mulGo. Both lanes of
// a are read before either dst lane is stored, so dst may alias a exactly.
TEXT ·mulCint(SB), NOSPLIT, $0-36
	GO_UNLESS_ARMV6(·mulGo(SB))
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
	WORD $0xE12FFF1E // BX LR
