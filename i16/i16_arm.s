//go:build linux && arm.6

#include "textflag.h"

// ARMv6 kernels that work on two int16 at a time. dotARMv6 and xcorr4ARMv6 use SMLAD,
// which multiplies two pairs of int16 and adds both products to an int32. The additions
// wrap (SMLAD only sets the sticky Q flag), so every result is bit-identical to the Go
// reference. maxAbsARMv6 uses UADD16 and UQSUB16, which wrap and saturate per halfword.
//
// Word loads fetch two int16 at once from addresses that are only 2-byte aligned.
// A single-word MOVW (LDR) works there on Linux. Do not replace a pair of them with
// MOVM or MOVD, which need word alignment.
//
// The Go assembler has no mnemonic for any of the three. The WORD comments name the
// instruction in GNU operand order: Rd, Rn, Rm, and for SMLAD also Ra, where
// Rd = Rn.lo*Rm.lo + Rn.hi*Rm.hi + Ra.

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

// UPDATE_PEAK raises the peak in R2 to |R|.
#define UPDATE_PEAK(R) \
	CMP     $0, R    \
	RSB.LT  $0, R, R \
	CMP     R2, R    \
	MOVW.HI R, R2

// func maxAbsARMv6(a []int16) int
// The block loop of maxAbsBlockGo on two int16 at a time: UADD16 forms v+m in each
// halfword, and UQSUB16 leaves a nonzero halfword where that is above 2*m, which means
// that v lies outside [-m, m]. 2*m fits a halfword for m up to 32767. At 32768, the
// largest magnitude there is, the scan is over.
TEXT ·maxAbsARMv6(SB), NOSPLIT, $0-16
	MOVW  a_base+0(FP), R0
	MOVW  a_len+4(FP), R1
	MOVW  $0, R2              // m
	MOVW  $0, R3              // m in both halfwords
	MOVW  $0, R9              // 2*m in both halfwords
	SUB.S $8, R1
	BLT   max_tail

max_loop8:
	MOVW.P 4(R0), R4
	MOVW.P 4(R0), R5
	MOVW.P 4(R0), R6
	MOVW.P 4(R0), R7
	WORD $0xE6544F13 // UADD16 R4, R4, R3
	WORD $0xE6555F13 // UADD16 R5, R5, R3
	WORD $0xE6566F13 // UADD16 R6, R6, R3
	WORD $0xE6577F13 // UADD16 R7, R7, R3
	WORD $0xE6644F79 // UQSUB16 R4, R4, R9
	WORD $0xE6655F79 // UQSUB16 R5, R5, R9
	WORD $0xE6666F79 // UQSUB16 R6, R6, R9
	WORD $0xE6677F79 // UQSUB16 R7, R7, R9
	ORR    R5, R4
	ORR    R7, R6
	ORR.S  R6, R4
	BNE    max_update

max_next:
	SUB.S $8, R1
	BGE   max_loop8

max_tail:
	ADD.S $8, R1              // R1 = n % 8
	BEQ   max_done

max_loop1:
	MOVH.P 2(R0), R4
	UPDATE_PEAK(R4)
	SUB.S  $1, R1
	BGT    max_loop1

max_done:
	MOVW R2, ret+12(FP)
	RET

max_update:
	SUB  $16, R0              // rescan the block
	MOVW $8, R8

max_update1:
	MOVH.P 2(R0), R4
	UPDATE_PEAK(R4)
	SUB.S  $1, R8
	BGT    max_update1
	CMP    $32768, R2
	BEQ    max_done
	ORR    R2<<16, R2, R3
	ADD    R3, R3, R9
	B      max_next
