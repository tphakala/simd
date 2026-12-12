//go:build linux && arm.6

#include "textflag.h"

// ARMv6 kernels built on SMLAD, which multiplies two pairs of int16 and adds both
// products to an int32. The additions wrap (SMLAD only sets the sticky Q flag), so
// every result is bit-identical to the Go reference.
//
// Word loads fetch two int16 at once from addresses that are only 2-byte aligned.
// A single-word MOVW (LDR) works there on Linux. Do not replace a pair of them with
// MOVM or MOVD, which need word alignment.
//
// The Go assembler has no SMLAD mnemonic. The WORD comments name the instruction in
// GNU operand order: Rd, Rn, Rm, Ra for Rd = Rn.lo*Rm.lo + Rn.hi*Rm.hi + Ra.

// func dotARMv6(a, b []int16) int32
TEXT ·dotARMv6(SB), NOSPLIT, $0-28
	MOVW    a_base+0(FP), R0
	MOVW    a_len+4(FP), R2
	MOVW    b_base+12(FP), R1
	MOVW    b_len+16(FP), R3
	CMP     R3, R2
	MOVW.GT R3, R2            // R2 = n = min(len(a), len(b))
	MOVW    $0, R3            // R3 = sum
	SUB.S   $8, R2
	BLT     dot_tail

dot_loop8:
	MOVW.P 4(R0), R4
	MOVW.P 4(R1), R5
	MOVW.P 4(R0), R6
	MOVW.P 4(R1), R7
	WORD $0xE7033514 // SMLAD R3, R4, R5, R3
	MOVW.P 4(R0), R4
	MOVW.P 4(R1), R5
	WORD $0xE7033716 // SMLAD R3, R6, R7, R3
	MOVW.P 4(R0), R6
	MOVW.P 4(R1), R7
	WORD $0xE7033514 // SMLAD R3, R4, R5, R3
	SUB.S  $8, R2
	WORD $0xE7033716 // SMLAD R3, R6, R7, R3
	BGE    dot_loop8

dot_tail:
	ADD.S $8, R2              // R2 = n % 8
	BEQ   dot_done

dot_loop1:
	MOVH.P 2(R0), R4
	MOVH.P 2(R1), R5
	MULA   R4, R5, R3, R3
	SUB.S  $1, R2
	BGT    dot_loop1

dot_done:
	MOVW R3, ret+24(FP)
	RET

// func xcorr4ARMv6(dst []int32, x, y []int16)
// Evaluates four consecutive lags in one pass over x. y holds len(x)+3 elements, the
// window xcorrWindow returns; as in the other xcorr4 kernels, n is clamped to
// len(y)-3 so that a wrong window gives a wrong number, not an out-of-bounds read.
TEXT ·xcorr4ARMv6(SB), NOSPLIT, $0-36
	MOVW    x_base+12(FP), R0
	MOVW    x_len+16(FP), R2
	MOVW    y_base+24(FP), R1
	MOVW    y_len+28(FP), R3
	SUB     $3, R3
	CMP     R3, R2
	MOVW.GT R3, R2            // R2 = n = min(len(x), len(y)-3)
	MOVW    $0, R3            // R3..R6 = the sums of lags 0..3
	MOVW    $0, R4
	MOVW    $0, R5
	MOVW    $0, R6
	SUB.S   $2, R2
	BLT     xcorr4_tail
	MOVW    0(R1), R8         // y[0], y[1]
	MOVW    2(R1), R9         // y[1], y[2]

// Lags 2 and 3 of one pass use the y pairs that lags 0 and 1 need in the next, so
// R8 and R9 carry over and each pass loads two new pairs.
xcorr4_loop2:
	MOVW.P 4(R0), R7          // x[j], x[j+1]
	ADD    $4, R1
	SUB.S  $2, R2
	WORD $0xE7033817 // SMLAD R3, R7, R8, R3
	MOVW   0(R1), R8          // y[j+2], y[j+3]
	WORD $0xE7044917 // SMLAD R4, R7, R9, R4
	MOVW   2(R1), R9          // y[j+3], y[j+4]
	WORD $0xE7055817 // SMLAD R5, R7, R8, R5
	WORD $0xE7066917 // SMLAD R6, R7, R9, R6
	BGE    xcorr4_loop2

xcorr4_tail:
	ADD.S $2, R2              // 1 left for an odd n, 0 or less otherwise
	BLE   xcorr4_done
	MOVH  0(R0), R7
	MOVH  0(R1), R8
	MOVH  2(R1), R9
	MULA  R7, R8, R3, R3
	MULA  R7, R9, R4, R4
	MOVH  4(R1), R8
	MOVH  6(R1), R9
	MULA  R7, R8, R5, R5
	MULA  R7, R9, R6, R6

xcorr4_done:
	MOVW dst_base+0(FP), R0
	MOVW R3, 0(R0)
	MOVW R4, 4(R0)
	MOVW R5, 8(R0)
	MOVW R6, 12(R0)
	RET
