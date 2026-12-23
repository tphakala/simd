//go:build linux && arm.6

#include "textflag.h"

// scaleQ31I32 and gainQ31I32 are built on SMMUL and SMMLA, which keep the high word
// of a signed 32x32 -> 64 bit product; SMMLA adds a register to it. Go's assembler calls
// them MMUL and MMULA.
//
// The Q31 product int32(x*k >> 31) is the high word of x*2k, so with c = int32(2*k):
//
//	-2^30 <= k < 2^30   c is 2*k            SMMUL(x, c)
//	k >= 2^30           c is 2*k - 2^32     SMMUL(x, c) + x
//	k < -2^30           c is 2*k + 2^32     SMMUL(x, c) - x
//
// This is exact for every x and k, and all additions wrap as they do in Go. ADDS
// computes c and tells the ranges apart: V is set when 2*k does not fit an int32, and
// then N is set for a positive k.
//
// The block loops use MOVM, which faults on an address that is not word aligned. A
// []int32 made from bytes with unsafe can have one, so such a slice runs the tail
// loops from the start: MOVW works there on Linux. Every loop reads a block or an
// element of a before it stores over it, so dst may alias a exactly.

// GO_UNLESS_ARMV6 runs ref, the Go reference with the signature of the kernel, when
// SIMD_DISABLE cleared the flag. Every kernel starts with it, see AGENTS.md.
#define GO_UNLESS_ARMV6(ref) \
	MOVBU ·hasARMv6(SB), R12 \
	CMP   $0, R12            \
	BNE   2(PC)              \
	RET   ref

// func scaleQ31I32(dst, a []int32, k int32)
// dst[i] = int32(int64(a[i]) * int64(k) >> 31) for len(dst) elements; a must be at
// least as long.
TEXT ·scaleQ31I32(SB), NOSPLIT, $0-28
	GO_UNLESS_ARMV6(·scaleQ31Go(SB))
	MOVW  dst_base+0(FP), R0
	MOVW  dst_len+4(FP), R2
	MOVW  a_base+12(FP), R1
	MOVW  k+24(FP), R3
	ORR   R0, R1, R8          // low two bits are 0 when dst and a are word aligned
	ADD.S R3, R3              // R3 = c
	BVC   q31_mid
	BPL   q31_low

	// k >= 2^30
	SUB.S $4, R2
	BLT   q31_high_tail
	TST   $3, R8
	BNE   q31_high_tail

q31_high_loop4:
	MOVM.IA.W (R1), [R4-R7]
	MMULA     R3, R4, R4, R4  // R4 = SMMUL(R4, c) + R4
	MMULA     R3, R5, R5, R5
	MMULA     R3, R6, R6, R6
	MMULA     R3, R7, R7, R7
	SUB.S     $4, R2
	MOVM.IA.W [R4-R7], (R0)
	BGE       q31_high_loop4

q31_high_tail:
	ADD.S $4, R2              // the elements left: n % 4, or n if not aligned
	BEQ   q31_done

q31_high_loop1:
	MOVW.P 4(R1), R4
	SUB.S  $1, R2
	MMULA  R3, R4, R4, R4
	MOVW.P R4, 4(R0)
	BGT    q31_high_loop1
	WORD $0xE12FFF1E // BX LR

q31_mid:
	SUB.S $4, R2
	BLT   q31_mid_tail
	TST   $3, R8
	BNE   q31_mid_tail

q31_mid_loop4:
	MOVM.IA.W (R1), [R4-R7]
	MMUL      R3, R4, R4
	MMUL      R3, R5, R5
	MMUL      R3, R6, R6
	MMUL      R3, R7, R7
	SUB.S     $4, R2
	MOVM.IA.W [R4-R7], (R0)
	BGE       q31_mid_loop4

q31_mid_tail:
	ADD.S $4, R2
	BEQ   q31_done

q31_mid_loop1:
	MOVW.P 4(R1), R4
	SUB.S  $1, R2
	MMUL   R3, R4, R4
	MOVW.P R4, 4(R0)
	BGT    q31_mid_loop1
	WORD $0xE12FFF1E // BX LR

q31_low:
	SUB.S $4, R2
	BLT   q31_low_tail
	TST   $3, R8
	BNE   q31_low_tail

q31_low_loop4:
	MOVM.IA.W (R1), [R4-R7]
	MMUL      R3, R4, R8
	MMUL      R3, R5, R9
	MMUL      R3, R6, R12
	SUB       R4, R8, R4      // R4 = SMMUL(R4, c) - R4
	MMUL      R3, R7, R8
	SUB       R5, R9, R5
	SUB       R6, R12, R6
	SUB.S     $4, R2
	SUB       R7, R8, R7
	MOVM.IA.W [R4-R7], (R0)
	BGE       q31_low_loop4

q31_low_tail:
	ADD.S $4, R2
	BEQ   q31_done

q31_low_loop1:
	MOVW.P 4(R1), R4
	SUB.S  $1, R2
	MMUL   R3, R4, R5
	SUB    R4, R5
	MOVW.P R5, 4(R0)
	BGT    q31_low_loop1

q31_done:
	WORD $0xE12FFF1E // BX LR

// func gainQ31I32(dst, a []int32, gain int32, preShift, postShift int)
// gainQ31Go for len(dst) elements; a must be at least as long and both shifts in
// [0, 31]. Where the product needs no correction by x, SMMLA adds the rounding bias.
TEXT ·gainQ31I32(SB), NOSPLIT, $0-36
	GO_UNLESS_ARMV6(·gainQ31Go(SB))
	MOVW  dst_base+0(FP), R0
	MOVW  dst_len+4(FP), R2
	MOVW  a_base+12(FP), R1
	MOVW  gain+24(FP), R3
	MOVW  preShift+28(FP), R8
	MOVW  postShift+32(FP), R9
	MOVW  $1, R12
	MOVW  R12<<R9, R12
	MOVW  R12->1, R12         // R12 = bias = (1 << postShift) >> 1, -2^30 at 31
	ORR   R0, R1, R7          // low two bits are 0 when dst and a are word aligned
	ADD.S R3, R3              // R3 = c
	BVC   gain_mid
	BPL   gain_low

	// gain >= 2^30
	SUB.S $4, R2
	BLT   gain_high_tail
	TST   $3, R7
	BNE   gain_high_tail

gain_high_loop4:
	MOVM.IA.W (R1), [R4-R7]
	MOVW      R4<<R8, R4
	MOVW      R5<<R8, R5
	MOVW      R6<<R8, R6
	MOVW      R7<<R8, R7
	MMULA     R3, R4, R4, R4  // R4 = SMMUL(R4, c) + R4
	MMULA     R3, R5, R5, R5
	MMULA     R3, R6, R6, R6
	MMULA     R3, R7, R7, R7
	ADD       R12, R4
	ADD       R12, R5
	ADD       R12, R6
	ADD       R12, R7
	SUB.S     $4, R2
	MOVW      R4->R9, R4
	MOVW      R5->R9, R5
	MOVW      R6->R9, R6
	MOVW      R7->R9, R7
	MOVM.IA.W [R4-R7], (R0)
	BGE       gain_high_loop4

gain_high_tail:
	ADD.S $4, R2              // the elements left: n % 4, or n if not aligned
	BEQ   gain_done

gain_high_loop1:
	MOVW.P 4(R1), R4
	SUB.S  $1, R2
	MOVW   R4<<R8, R4
	MMULA  R3, R4, R4, R4
	ADD    R12, R4
	MOVW   R4->R9, R4
	MOVW.P R4, 4(R0)
	BGT    gain_high_loop1
	WORD $0xE12FFF1E // BX LR

gain_mid:
	SUB.S $4, R2
	BLT   gain_mid_tail
	TST   $3, R7
	BNE   gain_mid_tail

gain_mid_loop4:
	MOVM.IA.W (R1), [R4-R7]
	MOVW      R4<<R8, R4
	MOVW      R5<<R8, R5
	MOVW      R6<<R8, R6
	MOVW      R7<<R8, R7
	MMULA     R3, R4, R12, R4 // R4 = SMMUL(R4, c) + bias
	MMULA     R3, R5, R12, R5
	MMULA     R3, R6, R12, R6
	MMULA     R3, R7, R12, R7
	SUB.S     $4, R2
	MOVW      R4->R9, R4
	MOVW      R5->R9, R5
	MOVW      R6->R9, R6
	MOVW      R7->R9, R7
	MOVM.IA.W [R4-R7], (R0)
	BGE       gain_mid_loop4

gain_mid_tail:
	ADD.S $4, R2
	BEQ   gain_done

gain_mid_loop1:
	MOVW.P 4(R1), R4
	SUB.S  $1, R2
	MOVW   R4<<R8, R4
	MMULA  R3, R4, R12, R4
	MOVW   R4->R9, R4
	MOVW.P R4, 4(R0)
	BGT    gain_mid_loop1
	WORD $0xE12FFF1E // BX LR

// gain < -2^30. One element at a time: gains below -0.5 are rare.
gain_low:
	CMP $0, R2
	BEQ gain_done

gain_low_loop1:
	MOVW.P 4(R1), R4
	SUB.S  $1, R2
	MOVW   R4<<R8, R4
	MMULA  R3, R4, R12, R5
	SUB    R4, R5
	MOVW   R5->R9, R5
	MOVW.P R5, 4(R0)
	BGT    gain_low_loop1

gain_done:
	WORD $0xE12FFF1E // BX LR

// UPDATE_PEAK raises the unsigned peak in R2 to |R|. |MinInt32| is 2^31.
#define UPDATE_PEAK(R) \
	CMP     $0, R    \
	RSB.LT  $0, R, R \
	CMP     R2, R    \
	MOVW.HI R, R2

// func maxAbsI32(a []int32) int32
// The block loop of maxAbsBlockGo: v lies outside [-m, m] when v+m is above 2*m as an
// unsigned number, and m is updated only for a block that holds such a v. MinInt32
// lies outside for every m below 2^31 and raises m to 2^31, which no later element
// exceeds; the result is then the signed maximum of a.
TEXT ·maxAbsI32(SB), NOSPLIT, $0-16
	GO_UNLESS_ARMV6(·maxAbsGo(SB))
	MOVW  a_base+0(FP), R0
	MOVW  a_len+4(FP), R1
	MOVW  $0, R2              // m
	MOVW  $0, R3              // 2*m
	SUB.S $4, R1
	BLT   max_tail
	TST   $3, R0
	BNE   max_tail

max_loop4:
	MOVM.IA.W (R0), [R4-R7]
	ADD       R2, R4
	ADD       R2, R5
	ADD       R2, R6
	CMP       R3, R4
	CMP.LS    R3, R5
	ADD       R2, R7
	CMP.LS    R3, R6
	CMP.LS    R3, R7
	BHI       max_update

max_next:
	SUB.S $4, R1
	BGE   max_loop4

max_tail:
	ADD.S $4, R1              // the elements left: n % 4, or n if not aligned
	BEQ   max_done

max_loop1:
	MOVW.P 4(R0), R4
	UPDATE_PEAK(R4)
	SUB.S  $1, R1
	BGT    max_loop1

max_done:
	CMP  $0, R2
	BLT  max_signed
	MOVW R2, ret+12(FP)
	WORD $0xE12FFF1E // BX LR

max_update:
	SUB   R2, R4
	SUB   R2, R5
	SUB   R2, R6
	SUB   R2, R7
	UPDATE_PEAK(R4)
	UPDATE_PEAK(R5)
	UPDATE_PEAK(R6)
	UPDATE_PEAK(R7)
	ADD.S R2, R2, R3
	BCC   max_next            // carry is set when m is 2^31

// a holds MinInt32, the value R2 has here as an int32.
max_signed:
	MOVW a_base+0(FP), R0
	MOVW a_len+4(FP), R1

max_signed_loop:
	MOVW.P  4(R0), R4
	CMP     R2, R4
	MOVW.GT R4, R2
	SUB.S   $1, R1
	BGT     max_signed_loop
	MOVW    R2, ret+12(FP)
	WORD $0xE12FFF1E // BX LR

// func dotI32(a, b []int32) int64
// Sums int64(a[i])*int64(b[i]) over len(a) elements; b must be at least as long. MULAL
// is SMLAL. Only a is loaded with MOVM, so b may have any alignment.
TEXT ·dotI32(SB), NOSPLIT, $0-32
	GO_UNLESS_ARMV6(·dotGo(SB))
	MOVW  a_base+0(FP), R0
	MOVW  a_len+4(FP), R2
	MOVW  b_base+12(FP), R1
	MOVW  $0, R3              // R12:R3 = sum
	MOVW  $0, R12
	SUB.S $4, R2
	BLT   dot_tail
	TST   $3, R0
	BNE   dot_tail

dot_loop4:
	MOVM.IA.W (R0), [R4-R7]
	MOVW.P    4(R1), R8
	MOVW.P    4(R1), R9
	MULAL     R4, R8, (R12, R3)
	MOVW.P    4(R1), R8
	MULAL     R5, R9, (R12, R3)
	MOVW.P    4(R1), R9
	MULAL     R6, R8, (R12, R3)
	SUB.S     $4, R2
	MULAL     R7, R9, (R12, R3)
	BGE       dot_loop4

dot_tail:
	ADD.S $4, R2              // the elements left: n % 4, or n if not aligned
	BEQ   dot_done

dot_loop1:
	MOVW.P 4(R0), R4
	MOVW.P 4(R1), R8
	SUB.S  $1, R2
	MULAL  R4, R8, (R12, R3)
	BGT    dot_loop1

dot_done:
	MOVW R3, ret_lo+24(FP)
	MOVW R12, ret_hi+28(FP)
	WORD $0xE12FFF1E // BX LR

// func shiftRightI32(dst, a []int32, bias int32, shift int)
// dst[i] = (a[i] + bias) >> shift for len(dst) elements; a must be at least as long.
TEXT ·shiftRightI32(SB), NOSPLIT, $0-32
	GO_UNLESS_ARMV6(·shiftRightGo(SB))
	MOVW  dst_base+0(FP), R0
	MOVW  dst_len+4(FP), R2
	MOVW  a_base+12(FP), R1
	MOVW  bias+24(FP), R8
	MOVW  shift+28(FP), R9
	ORR   R0, R1, R3          // low two bits are 0 when dst and a are word aligned
	SUB.S $4, R2
	BLT   shift_tail
	TST   $3, R3
	BNE   shift_tail

shift_loop4:
	MOVM.IA.W (R1), [R4-R7]
	ADD       R8, R4
	ADD       R8, R5
	ADD       R8, R6
	ADD       R8, R7
	MOVW      R4->R9, R4
	MOVW      R5->R9, R5
	MOVW      R6->R9, R6
	MOVW      R7->R9, R7
	SUB.S     $4, R2
	MOVM.IA.W [R4-R7], (R0)
	BGE       shift_loop4

shift_tail:
	ADD.S $4, R2              // the elements left: n % 4, or n if not aligned
	BEQ   shift_done

shift_loop1:
	MOVW.P 4(R1), R4
	ADD    R8, R4
	MOVW   R4->R9, R4
	SUB.S  $1, R2
	MOVW.P R4, 4(R0)
	BGT    shift_loop1

shift_done:
	WORD $0xE12FFF1E // BX LR

// func shiftLeftI32(dst, a []int32, shift int)
// dst[i] = a[i] << shift for len(dst) elements; a must be at least as long.
TEXT ·shiftLeftI32(SB), NOSPLIT, $0-28
	GO_UNLESS_ARMV6(·shiftLeftGo(SB))
	MOVW  dst_base+0(FP), R0
	MOVW  dst_len+4(FP), R2
	MOVW  a_base+12(FP), R1
	MOVW  shift+24(FP), R8
	ORR   R0, R1, R3          // low two bits are 0 when dst and a are word aligned
	SUB.S $4, R2
	BLT   left_tail
	TST   $3, R3
	BNE   left_tail

left_loop4:
	MOVM.IA.W (R1), [R4-R7]
	SUB.S     $4, R2
	MOVW      R4<<R8, R4
	MOVW      R5<<R8, R5
	MOVW      R6<<R8, R6
	MOVW      R7<<R8, R7
	MOVM.IA.W [R4-R7], (R0)
	BGE       left_loop4

left_tail:
	ADD.S $4, R2              // the elements left: n % 4, or n if not aligned
	BEQ   left_done

left_loop1:
	MOVW.P 4(R1), R4
	SUB.S  $1, R2
	MOVW   R4<<R8, R4
	MOVW.P R4, 4(R0)
	BGT    left_loop1

left_done:
	WORD $0xE12FFF1E // BX LR
