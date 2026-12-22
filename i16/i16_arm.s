//go:build linux && arm.6

#include "textflag.h"

// ARMv6 kernels that work on two int16 at a time. dotI16 and xcorr4ARMv6 use SMLAD,
// which multiplies two pairs of int16 and adds both products to an int32. The additions
// wrap (SMLAD only sets the sticky Q flag), so every result is bit-identical to the Go
// reference. dotShiftedI16 needs every product on its own, so it uses SMULBB and SMULTT,
// which multiply the lower and the upper halfwords. maxAbsI16 uses SSUB16 and SEL.
//
// Word loads fetch two int16 at once from addresses that are only 2-byte aligned.
// A single-word MOVW (LDR) works there on Linux. Do not replace a pair of them with
// MOVM or MOVD, which need word alignment.
//
// The Go assembler has no mnemonic for SMLAD, SMULTT, SSUB16 and SEL; SMULBB is MULBB.
// The WORD comments name the instruction in GNU operand order: Rd, Rn, Rm, and for SMLAD
// also Ra, where Rd = Rn.lo*Rm.lo + Rn.hi*Rm.hi + Ra.

// GO_UNLESS_ARMV6 runs ref, the Go reference with the signature of the kernel, when
// SIMD_DISABLE cleared the flag. Every kernel starts with it, see AGENTS.md.
#define GO_UNLESS_ARMV6(ref) \
	MOVBU ·hasARMv6(SB), R12 \
	CMP   $0, R12            \
	BNE   2(PC)              \
	RET   ref

// func dotI16(a, b []int16) int32
TEXT ·dotI16(SB), NOSPLIT, $0-28
	GO_UNLESS_ARMV6(·dotGo(SB))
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
	WORD $0xE12FFF1E // BX LR

// func dotShiftedI16(a, b []int16, shift int) int32
// Sums (a[i]*b[i]) >> shift over len(a) elements; b must be at least as long. The shift
// is part of each ADD.
TEXT ·dotShiftedI16(SB), NOSPLIT, $0-32
	GO_UNLESS_ARMV6(·dotShiftedGo(SB))
	MOVW  a_base+0(FP), R0
	MOVW  a_len+4(FP), R2
	MOVW  b_base+12(FP), R1
	MOVW  shift+24(FP), R12
	MOVW  $0, R3              // R3 = sum
	SUB.S $4, R2
	BLT   dotshifted_tail

dotshifted_loop4:
	MOVW.P 4(R0), R4
	MOVW.P 4(R1), R5
	MOVW.P 4(R0), R6
	MOVW.P 4(R1), R7
	MULBB  R4, R5, R8
	WORD $0xE16405E4 // SMULTT R4, R4, R5
	MULBB  R6, R7, R9
	WORD $0xE16607E6 // SMULTT R6, R6, R7
	ADD    R8->R12, R3
	ADD    R4->R12, R3
	ADD    R9->R12, R3
	ADD    R6->R12, R3
	SUB.S  $4, R2
	BGE    dotshifted_loop4

dotshifted_tail:
	ADD.S $4, R2              // R2 = n % 4
	BEQ   dotshifted_done

dotshifted_loop1:
	MOVH.P 2(R0), R4
	MOVH.P 2(R1), R5
	MULBB  R4, R5, R4
	SUB.S  $1, R2
	ADD    R4->R12, R3
	BGT    dotshifted_loop1

dotshifted_done:
	MOVW R3, ret+28(FP)
	WORD $0xE12FFF1E // BX LR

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
	WORD $0xE12FFF1E // BX LR

// func maxAbsI16(a []int16) int
// Keeps the maximum and the minimum of each halfword: SSUB16 compares both halfwords,
// and SEL then picks each one by the outcome. Both start at 0, which cannot change the
// result, max(max, -min).
TEXT ·maxAbsI16(SB), NOSPLIT, $0-16
	GO_UNLESS_ARMV6(·maxAbsGo(SB))
	MOVW  a_base+0(FP), R0
	MOVW  a_len+4(FP), R1
	MOVW  $0, R2              // the two maxima
	MOVW  $0, R3              // the two minima
	SUB.S $8, R1
	BLT   max_pairs

max_loop8:
	MOVW.P 4(R0), R4
	MOVW.P 4(R0), R5
	MOVW.P 4(R0), R6
	MOVW.P 4(R0), R7
	WORD $0xE6148F72 // SSUB16 R8, R4, R2
	WORD $0xE6842FB2 // SEL R2, R4, R2
	WORD $0xE6148F73 // SSUB16 R8, R4, R3
	WORD $0xE6833FB4 // SEL R3, R3, R4
	WORD $0xE6158F72 // SSUB16 R8, R5, R2
	WORD $0xE6852FB2 // SEL R2, R5, R2
	WORD $0xE6158F73 // SSUB16 R8, R5, R3
	WORD $0xE6833FB5 // SEL R3, R3, R5
	WORD $0xE6168F72 // SSUB16 R8, R6, R2
	WORD $0xE6862FB2 // SEL R2, R6, R2
	WORD $0xE6168F73 // SSUB16 R8, R6, R3
	WORD $0xE6833FB6 // SEL R3, R3, R6
	WORD $0xE6178F72 // SSUB16 R8, R7, R2
	WORD $0xE6872FB2 // SEL R2, R7, R2
	WORD $0xE6178F73 // SSUB16 R8, R7, R3
	WORD $0xE6833FB7 // SEL R3, R3, R7
	SUB.S  $8, R1
	BGE    max_loop8

max_pairs:
	ADD.S $6, R1              // R1 = n % 8 - 2
	BLT   max_fold

max_loop2:
	MOVW.P 4(R0), R4
	WORD $0xE6148F72 // SSUB16 R8, R4, R2
	WORD $0xE6842FB2 // SEL R2, R4, R2
	WORD $0xE6148F73 // SSUB16 R8, R4, R3
	WORD $0xE6833FB4 // SEL R3, R3, R4
	SUB.S  $2, R1
	BGE    max_loop2

// Fold each pair: shift the lower halfword up and compare it with the whole word. The
// bits below the upper halfword can only decide a tie, and the last shift drops them.
max_fold:
	MOVW    R2<<16, R4
	CMP     R2, R4
	MOVW.GT R4, R2
	MOVW    R2->16, R2        // max
	MOVW    R3<<16, R4
	CMP     R3, R4
	MOVW.LT R4, R3
	MOVW    R3->16, R3        // min
	ADD.S   $2, R1            // 1 for an odd n, 0 otherwise
	BEQ     max_done
	MOVH    0(R0), R4
	CMP     R2, R4
	MOVW.GT R4, R2
	CMP     R3, R4
	MOVW.LT R4, R3

max_done:
	RSB     $0, R3, R3
	CMP     R2, R3
	MOVW.GT R3, R2
	MOVW    R2, ret+12(FP)
	WORD $0xE12FFF1E // BX LR
