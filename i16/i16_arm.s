//go:build linux && arm.6

#include "go_asm.h"
#include "textflag.h"

// ARMv6 kernels that work on two int16 at a time: dotI16 and xcorrI16 with SMLAD,
// dotShiftedI16 with SMLAWB and SMLAWT, maxAbsI16 with SSUB16 and SEL. The additions wrap
// (the instructions only set the sticky Q flag), so every result is bit-identical to the Go
// reference.
//
// Word loads fetch two int16 at once from addresses that are only 2-byte aligned.
// A single-word MOVW (LDR) works there on Linux. MOVM needs word alignment, so only a
// pointer that was tested for it may go through one.
//
// The Go assembler has no mnemonic for the instructions spelled as WORD. Their comments name
// them in GNU operand order: Rd, Rn, Rm, and for a multiply that accumulates also Ra. SMLAD
// is Rd = Rn.lo*Rm.lo + Rn.hi*Rm.hi + Ra.
//
// dot_loop16, dotshifted_loop4 and xcorr_loop10 are ordered for ARM1176, whose latencies are
// in AGENTS.md.

// GO_UNLESS_ARMV6 runs ref, the Go reference with the signature of the kernel, when
// SIMD_DISABLE cleared the flag. Every kernel starts with it, see AGENTS.md.
#define GO_UNLESS_ARMV6(ref) \
	MOVBU ·hasARMv6(SB), R12 \
	CMP   $0, R12            \
	BNE   2(PC)              \
	RET   ref

// func dotI16(a, b []int16) int32
// Loads a in pairs of words with MOVM, which takes one cycle where two MOVW take two, so a
// has to be word aligned. b need not be.
TEXT ·dotI16(SB), NOSPLIT, $0-28
	GO_UNLESS_ARMV6(·dotGo(SB))
	MOVW    a_base+0(FP), R0
	MOVW    a_len+4(FP), R2
	MOVW    b_base+12(FP), R1
	MOVW    b_len+16(FP), R4
	MOVW    $0, R3            // R3 and R12 = the two halves of the sum
	MOVW    $0, R12
	CMP     R4, R2
	MOVW.GT R4, R2            // R2 = n = min(len(a), len(b))
	TST     $3, R0
	BNE     dot_align

dot_aligned:
	SUB.S     $20, R2
	BLT       dot_tail
	MOVM.IA.W (R0), [R4,R5]
	MOVW.P    4(R1), R8
	MOVW.P    4(R1), R9

// Each pass multiplies 16 elements and loads ahead the four that the next one starts with. To
// load those only if another pass follows is slower on Cortex-A53.
dot_loop16:
	MOVM.IA.W (R0), [R6,R7]
	WORD $0xE7033814 // SMLAD R3, R4, R8, R3
	MOVW.P    4(R1), R8
	WORD $0xE70CC915 // SMLAD IP, R5, R9, IP
	MOVW.P    4(R1), R9
	MOVM.IA.W (R0), [R4,R5]
	WORD $0xE7033816 // SMLAD R3, R6, R8, R3
	MOVW.P    4(R1), R8
	WORD $0xE70CC917 // SMLAD IP, R7, R9, IP
	MOVW.P    4(R1), R9
	MOVM.IA.W (R0), [R6,R7]
	WORD $0xE7033814 // SMLAD R3, R4, R8, R3
	MOVW.P    4(R1), R8
	WORD $0xE70CC915 // SMLAD IP, R5, R9, IP
	MOVW.P    4(R1), R9
	SUB.S     $16, R2
	MOVM.IA.W (R0), [R4,R5]
	WORD $0xE7033816 // SMLAD R3, R6, R8, R3
	MOVW.P    4(R1), R8
	WORD $0xE70CC917 // SMLAD IP, R7, R9, IP
	MOVW.P    4(R1), R9
	BGE       dot_loop16
	WORD $0xE7033814 // SMLAD R3, R4, R8, R3
	WORD $0xE70CC915 // SMLAD IP, R5, R9, IP
	SUB       $4, R2

dot_tail:
	ADD.S $16, R2             // R2 = the elements left - 4
	BLT   dot_tail3

dot_loop4:
	MOVM.IA.W (R0), [R4,R5]
	MOVW.P    4(R1), R8
	MOVW.P    4(R1), R9
	SUB.S     $4, R2
	WORD $0xE7033814 // SMLAD R3, R4, R8, R3
	WORD $0xE70CC915 // SMLAD IP, R5, R9, IP
	BGE       dot_loop4

dot_tail3:
	TST    $2, R2             // the low two bits of R2 are still those of the elements left
	BEQ    dot_tail1
	MOVW.P 4(R0), R4
	MOVW.P 4(R1), R5
	WORD $0xE7033514 // SMLAD R3, R4, R5, R3

dot_tail1:
	TST    $1, R2
	BEQ    dot_done
	MOVH   0(R0), R4
	MOVH   0(R1), R5
	MULABB R4, R5, R3, R3

dot_done:
	ADD  R12, R3
	MOVW R3, ret+24(FP)
	WORD $0xE12FFF1E // BX LR

// If only b is word aligned, the operands change places. If neither is, one element aligns an
// a that starts in the middle of a word. An a that starts on an odd byte, which only unsafe
// can make, never gets aligned, so all of it is done here.
dot_align:
	TST     $3, R1
	MOVW.EQ b_base+12(FP), R0
	MOVW.EQ a_base+0(FP), R1
	BEQ     dot_aligned

dot_peel:
	SUB.S  $1, R2
	BLT    dot_done
	MOVH.P 2(R0), R4
	MOVH.P 2(R1), R5
	MULABB R4, R5, R3, R3
	TST    $3, R0
	BNE    dot_peel
	B      dot_aligned

// func dotShiftedI16(a, b []int16, shift int) int32
// Sums (a[i]*b[i]) >> shift over len(a) elements; b must be at least as long, and shift in
// [1, 31].
//
// For a shift of 2 to 16, m = 1<<(16-shift) fits an int16. a[i]*m is exact in an int32, and
// SMLAW keeps bits 16 to 47 of (a[i]*m)*b[i], which is (a[i]*b[i]) >> shift. That takes two
// one-cycle instructions per element. Any other shift is part of an ADD.
TEXT ·dotShiftedI16(SB), NOSPLIT, $0-32
	GO_UNLESS_ARMV6(·dotShiftedGo(SB))
	MOVW  shift+24(FP), R9
	MOVW  a_base+0(FP), R0
	MOVW  a_len+4(FP), R2
	MOVW  b_base+12(FP), R1
	MOVW  $0, R3
	SUB.S $4, R2
	SUB   $2, R9, R4
	BLT   dotshifted_tail
	CMP   $14, R4
	BHI   dotshifted_any
	MOVW  $65536, R4
	MOVW  R4>>R9, R9          // R9 = m
	MOVW  $0, R12
	MOVW  $0, R5              // the first pass adds the products of a word that is 0
	MOVW  $0, R8

// The two products of a word of a are formed one step before SMLAW adds them.
dotshifted_loop4:
	MOVW.P 4(R0), R4
	MOVW.P 4(R1), R6
	MULAWB R7, R8, R3, R3
	MULAWT R7, R5, R12, R12
	MULBB  R9, R4, R8
	WORD $0xE16409A4 // SMULTB R4, R4, R9
	MOVW.P 4(R0), R5
	MOVW.P 4(R1), R7
	MULAWB R6, R8, R3, R3
	MULAWT R6, R4, R12, R12
	SUB.S  $4, R2
	MULBB  R9, R5, R8
	WORD $0xE16509A5 // SMULTB R5, R5, R9
	BGE    dotshifted_loop4
	MULAWB R7, R8, R3, R3
	MULAWT R7, R5, R12, R12
	MOVW   shift+24(FP), R9
	ADD    R12, R3

dotshifted_tail:
	ADD.S $4, R2              // R2 = n % 4
	BEQ   dotshifted_done

dotshifted_loop1:
	MOVH.P 2(R0), R4
	MOVH.P 2(R1), R5
	SUB.S  $1, R2
	MULBB  R4, R5, R4
	ADD    R4->R9, R3
	BGT    dotshifted_loop1

dotshifted_done:
	MOVW R3, ret+28(FP)
	WORD $0xE12FFF1E // BX LR

dotshifted_any:
	MOVW.P 4(R0), R4
	MOVW.P 4(R1), R5
	MOVW.P 4(R0), R6
	MOVW.P 4(R1), R7
	MULBB  R4, R5, R8
	WORD $0xE16405E4 // SMULTT R4, R4, R5
	MULBB  R6, R7, R12
	WORD $0xE16607E6 // SMULTT R6, R6, R7
	ADD    R8->R9, R3
	ADD    R4->R9, R3
	ADD    R12->R9, R3
	ADD    R6->R9, R3
	SUB.S  $4, R2
	BGE    dotshifted_any
	B      dotshifted_tail

// func xcorrI16(dst []int32, x, y []int16)
// Writes the lags that XCorr defines, a block of four per pass over x. x must not be empty,
// which XCorr checks. y is read as two streams of words, one that starts at y[0] and one that
// starts at y[1], so lags 0 and 2 use words of the first and lags 1 and 3 words of the
// second, whatever the alignment of y is. Every word of y serves lag 2 or 3 of one word of x
// and then lag 0 or 1 of the next.
//
// The first one to three lags may not fill a block, and xcorrRest in Go computes those from
// the arguments. A call for more than xcorrMaxProducts products, one block of lags aside, goes to
// xcorrLong in Go, which splits it.
TEXT ·xcorrI16(SB), NOSPLIT, $4-36
	GO_UNLESS_ARMV6(·xcorrGo(SB))
	MOVW   y_len+28(FP), R8
	MOVW   x_len+16(FP), R2
	MOVW   dst_len+4(FP), R7
	SUB    R2, R8
	CMP    R8, R7
	ADD.GT $1, R8, R7         // R7 = the lags to write, min(len(dst), len(y)-len(x)+1)
	SUB.S  $4, R7
	BLT    xcorr_rest
	MULLU  R2, R7, (R9, R8)
	CMP    $0, R9
	CMP.EQ $const_xcorrMaxProducts, R8
	BHI    xcorr_long

// The blocks run from the last one down, so the first lag of a block, R7, also ends the loop.
xcorr_block:
	MOVW  R7, lag-4(SP)
	MOVW  y_base+24(FP), R1
	MOVW  x_base+12(FP), R0
	MOVW  x_len+16(FP), R2
	ADD   R7<<1, R1
	MOVW  $0, R3              // R3 to R6 = the sums of the four lags
	MOVW  $0, R4
	MOVW  $0, R5
	MOVW  $0, R6
	SUB.S $10, R2
	BLT   xcorr_tail
	MOVW.P 4(R0), R7          // x[0:2]
	MOVW   2(R1), R9          // y[1:3]
	MOVW.P 4(R1), R8          // y[0:2]
	MOVW   2(R1), R14         // y[3:5]
	MOVW.P 4(R1), R12         // y[2:4]

// Ten elements of x per pass. Five words of x bring the registers back to the roles they
// started with. Each step loads the next word of x and of both streams of y into the
// registers it has finished with. The last step loads only if another pass follows, so
// nothing is read past the end of x or y.
xcorr_loop10:
	WORD $0xE7033817 // SMLAD R3, R7, R8, R3
	MOVW.P 4(R0), R8
	WORD $0xE7044917 // SMLAD R4, R7, R9, R4
	MOVW.P 4(R1), R9
	WORD $0xE7055C17 // SMLAD R5, R7, IP, R5
	WORD $0xE7066E17 // SMLAD R6, R7, LR, R6
	MOVW   -2(R1), R7

	WORD $0xE7033C18 // SMLAD R3, R8, IP, R3
	MOVW.P 4(R0), R12
	WORD $0xE7044E18 // SMLAD R4, R8, LR, R4
	MOVW.P 4(R1), R14
	WORD $0xE7055918 // SMLAD R5, R8, R9, R5
	WORD $0xE7066718 // SMLAD R6, R8, R7, R6
	MOVW   -2(R1), R8

	WORD $0xE703391C // SMLAD R3, IP, R9, R3
	MOVW.P 4(R0), R9
	WORD $0xE704471C // SMLAD R4, IP, R7, R4
	MOVW.P 4(R1), R7
	WORD $0xE7055E1C // SMLAD R5, IP, LR, R5
	WORD $0xE706681C // SMLAD R6, IP, R8, R6
	MOVW   -2(R1), R12

	WORD $0xE7033E19 // SMLAD R3, R9, LR, R3
	MOVW.P 4(R0), R14
	WORD $0xE7044819 // SMLAD R4, R9, R8, R4
	MOVW.P 4(R1), R8
	WORD $0xE7055719 // SMLAD R5, R9, R7, R5
	WORD $0xE7066C19 // SMLAD R6, R9, IP, R6
	MOVW   -2(R1), R9

	SUB.S     $10, R2
	WORD $0xE703371E // SMLAD R3, LR, R7, R3
	MOVW.GE.P 4(R0), R7
	WORD $0xE7044C1E // SMLAD R4, LR, IP, R4
	MOVW.GE.P 4(R1), R12
	WORD $0xE705581E // SMLAD R5, LR, R8, R5
	WORD $0xE706691E // SMLAD R6, LR, R9, R6
	MOVW.GE   -2(R1), R14
	BGE       xcorr_loop10
	SUB       $4, R1          // back to y for the next word of x

xcorr_tail:
	ADD.S $8, R2              // R2 = the elements of x left - 2
	BLT   xcorr_tail1

xcorr_loop2:
	MOVW.P 4(R0), R7
	MOVW   2(R1), R9
	MOVW.P 4(R1), R8
	MOVW   2(R1), R14
	MOVW   0(R1), R12
	WORD $0xE7033817 // SMLAD R3, R7, R8, R3
	WORD $0xE7044917 // SMLAD R4, R7, R9, R4
	SUB.S  $2, R2
	WORD $0xE7055C17 // SMLAD R5, R7, IP, R5
	WORD $0xE7066E17 // SMLAD R6, R7, LR, R6
	BGE    xcorr_loop2

xcorr_tail1:
	TST    $1, R2
	BEQ    xcorr_store
	MOVH   0(R0), R7
	MOVW   0(R1), R8
	MOVW   4(R1), R12
	MULABB R7, R8, R3, R3
	WORD $0xE10448C7 // SMLABT R4, R7, R8, R4
	MULABB R7, R12, R5, R5
	WORD $0xE1066CC7 // SMLABT R6, R7, IP, R6

xcorr_store:
	MOVW  lag-4(SP), R7
	MOVW  dst_base+0(FP), R0
	ADD   R7<<2, R0
	MOVW  R3, 0(R0)
	MOVW  R4, 4(R0)
	MOVW  R5, 8(R0)
	MOVW  R6, 12(R0)
	SUB.S $4, R7
	BGE   xcorr_block

xcorr_rest:
	TST $3, R7
	BNE xcorr_leftover
	RET

xcorr_leftover:
	RET ·xcorrRest(SB)

xcorr_long:
	RET ·xcorrLong(SB)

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
