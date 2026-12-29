//go:build arm64

#include "textflag.h"

// The block function of MD5 (RFC 1321) with the general-purpose registers.
//
// A step is a = b + ((a + f(b, c, d) + word + constant) <<< rot), and the next step has the d of this
// one as its a. The steps form one chain through b, so a CPU that issues more than one instruction
// per cycle waits for it. Each macro fills these gaps with work that does not depend on b: it adds the
// constant and the word of the next step to d, and it loads those of the step after that. The order of
// the instructions was measured on Cortex-A53, A72 and A76.
//
//	R1, R21   the block and the end of p
//	R3, R19   the next constant in sines, and the one loaded last
//	R4-R7     a, b, c and d, in turns
//	R8, R9    the words of this step and of the next one, in turns
//	R11, R12  temporaries
//	R14, R15, R22, R23  the state before the block
//
// w1 holds the word of the next step. The word for the step after that has the index i2 and goes to w2,
// which held the word of this step.

// F(b, c, d) = (b AND c) OR (NOT b AND d) = ((c XOR d) AND b) XOR d
#define STEP1(a, b, c, d, w1, i2, w2, rot) \
	EORW   c, d, R11; \
	ANDW   b, R11; \
	MOVWU  (4*i2)(R1), w2; \
	EORW   d, R11; \
	ADDW   R19, d; \
	ADDW   R11, a; \
	ADDW   w1, d; \
	RORW   $(32-rot), a; \
	MOVWU.P 4(R3), R19; \
	ADDW   b, a

// G(b, c, d) = (b AND d) OR (c AND NOT d). The two halves share no bit, so they are added one after
// the other. Only b AND d has to wait for b.
#define STEP2(a, b, c, d, w1, i2, w2, rot) \
	BICW   d, c, R11; \
	ANDW   b, d, R12; \
	ADDW   R11, a; \
	ADDW   R12, a; \
	MOVWU  (4*i2)(R1), w2; \
	RORW   $(32-rot), a; \
	ADDW   R19, d; \
	ADDW   b, a; \
	ADDW   w1, d; \
	MOVWU.P 4(R3), R19

// H(b, c, d) = b XOR c XOR d
#define STEP3(a, b, c, d, w1, i2, w2, rot) \
	EORW   c, d, R11; \
	EORW   b, R11; \
	MOVWU  (4*i2)(R1), w2; \
	ADDW   R11, a; \
	ADDW   R19, d; \
	RORW   $(32-rot), a; \
	ADDW   w1, d; \
	ADDW   b, a; \
	MOVWU.P 4(R3), R19

// I(b, c, d) = c XOR (b OR NOT d)
#define STEP4(a, b, c, d, w1, i2, w2, rot) \
	ORNW   d, b, R11; \
	MOVWU  (4*i2)(R1), w2; \
	EORW   c, R11; \
	ADDW   R19, d; \
	ADDW   R11, a; \
	ADDW   w1, d; \
	RORW   $(32-rot), a; \
	MOVWU.P 4(R3), R19; \
	ADDW   b, a

// Four steps, after which a, b, c and d are back in the same registers.
#define FOUR(STEP, i2, i3, i4, i5, rot0, rot1, rot2, rot3) \
	STEP(R4, R5, R6, R7, R9, i2, R8, rot0); \
	STEP(R7, R4, R5, R6, R8, i3, R9, rot1); \
	STEP(R6, R7, R4, R5, R9, i4, R8, rot2); \
	STEP(R5, R6, R7, R4, R8, i5, R9, rot3)

// func blocksAsm(state *[4]uint32, p []byte)
//
// The length of p must be a multiple of 64 and not 0.
TEXT ·blocksAsm(SB), NOSPLIT, $0-32
	MOVD state+0(FP), R0
	MOVD p_base+8(FP), R1
	MOVD p_len+16(FP), R2
	ADD  R1, R2, R21
	LDPW 0(R0), (R4, R5)
	LDPW 8(R0), (R6, R7)

loop:
	MOVD $·sines(SB), R3
	MOVW R4, R14
	MOVW R5, R15
	MOVW R6, R22
	MOVW R7, R23

	// The constants and words that the first two steps find ready.
	MOVWU.P 4(R3), R19
	MOVWU   0(R1), R8
	ADDW    R19, R4
	MOVWU   4(R1), R9
	ADDW    R8, R4
	MOVWU.P 4(R3), R19

	FOUR(STEP1, 2, 3, 4, 5, 7, 12, 17, 22)
	FOUR(STEP1, 6, 7, 8, 9, 7, 12, 17, 22)
	FOUR(STEP1, 10, 11, 12, 13, 7, 12, 17, 22)
	FOUR(STEP1, 14, 15, 1, 6, 7, 12, 17, 22)

	FOUR(STEP2, 11, 0, 5, 10, 5, 9, 14, 20)
	FOUR(STEP2, 15, 4, 9, 14, 5, 9, 14, 20)
	FOUR(STEP2, 3, 8, 13, 2, 5, 9, 14, 20)
	FOUR(STEP2, 7, 12, 5, 8, 5, 9, 14, 20)

	FOUR(STEP3, 11, 14, 1, 4, 4, 11, 16, 23)
	FOUR(STEP3, 7, 10, 13, 0, 4, 11, 16, 23)
	FOUR(STEP3, 3, 6, 9, 12, 4, 11, 16, 23)
	FOUR(STEP3, 15, 2, 0, 7, 4, 11, 16, 23)

	FOUR(STEP4, 14, 5, 12, 3, 6, 10, 15, 21)
	FOUR(STEP4, 10, 1, 8, 15, 6, 10, 15, 21)
	FOUR(STEP4, 6, 13, 4, 11, 6, 10, 15, 21)
	STEP4(R4, R5, R6, R7, R9, 2, R8, 6)
	STEP4(R7, R4, R5, R6, R8, 9, R9, 10)
	STEP4(R6, R7, R4, R5, R9, 0, R8, 15)

	// The last step prepares no other.
	ORNW R4, R6, R11
	EORW R7, R11
	ADDW R11, R5
	RORW $(32-21), R5
	ADDW R6, R5

	ADDW R14, R4
	ADDW R15, R5
	ADDW R22, R6
	ADDW R23, R7
	ADD  $64, R1
	CMP  R1, R21
	BNE  loop

	STPW (R4, R5), 0(R0)
	STPW (R6, R7), 8(R0)
	RET
