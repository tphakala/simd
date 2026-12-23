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
// loops from the start: MOVW works there on Linux. Every elementwise loop reads a block or
// an element of a before it stores over it, so dst may alias a exactly.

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
// is SMLAL. dot_loop4 is ordered for ARM1176, whose latencies are in AGENTS.md.
TEXT ·dotI32(SB), NOSPLIT, $0-32
	GO_UNLESS_ARMV6(·dotGo(SB))
	MOVW  a_base+0(FP), R0
	MOVW  a_len+4(FP), R2
	MOVW  b_base+12(FP), R1
	MOVW  $0, R3              // R12:R3 = sum
	MOVW  $0, R12
	ORR   R0, R1, R4          // low two bits are 0 when a and b are word aligned
	SUB.S $4, R2
	BLT   dot_tail
	TST   $3, R4
	BNE   dot_tail

dot_loop4:
	MOVM.IA.W (R0), [R4,R5]
	MOVM.IA.W (R1), [R6,R7]
	MOVM.IA.W (R0), [R8,R9]
	SUB.S     $4, R2
	MULAL     R4, R6, (R12, R3)
	MOVM.IA.W (R1), [R4,R6]
	MULAL     R5, R7, (R12, R3)
	MULAL     R8, R4, (R12, R3)
	MULAL     R9, R6, (R12, R3)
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

// func sumAbsShiftedI32(a []int32, shift int) int32
// |v >> s| is ((v ^ m) >> s) - m with m = v >> 31, for every shift. EORS with ASR #32 forms
// v ^ m and leaves -m, the sign of v, in the carry, so ADC adds both parts at once.
TEXT ·sumAbsShiftedI32(SB), NOSPLIT, $0-20
	GO_UNLESS_ARMV6(·sumAbsShiftedGo(SB))
	MOVW  a_base+0(FP), R0
	MOVW  a_len+4(FP), R1
	MOVW  shift+12(FP), R2
	MOVW  $0, R3
	SUB.S $4, R1
	BLT   sumabs_tail
	TST   $3, R0
	BNE   sumabs_tail

sumabs_loop4:
	MOVM.IA.W (R0), [R4-R7]
	WORD $0xE0344044 // EORS R4, R4, R4, ASR #32
	ADC       R4->R2, R3
	WORD $0xE0355045 // EORS R5, R5, R5, ASR #32
	ADC       R5->R2, R3
	WORD $0xE0366046 // EORS R6, R6, R6, ASR #32
	ADC       R6->R2, R3
	WORD $0xE0377047 // EORS R7, R7, R7, ASR #32
	ADC       R7->R2, R3
	SUB.S     $4, R1
	BGE       sumabs_loop4

sumabs_tail:
	ADD.S $4, R1              // the elements left: n % 4, or n if not aligned
	BEQ   sumabs_done

sumabs_loop1:
	MOVW.P 4(R0), R4
	WORD $0xE0344044 // EORS R4, R4, R4, ASR #32
	ADC    R4->R2, R3
	SUB.S  $1, R1
	BGT    sumabs_loop1

sumabs_done:
	MOVW R3, ret+16(FP)
	WORD $0xE12FFF1E // BX LR

// func sumSqShiftedQ31I32(a []int32, shift int) int32
// Sums int32(t*t >> 31) with t = a[i]<<shift. Bits 31 to 62 of the product are twice its
// high word plus the top bit of its low word: ADD.S moves that bit into the carry.
TEXT ·sumSqShiftedQ31I32(SB), NOSPLIT, $0-20
	GO_UNLESS_ARMV6(·sumSqShiftedQ31Go(SB))
	MOVW  a_base+0(FP), R0
	MOVW  a_len+4(FP), R1
	MOVW  shift+12(FP), R2
	MOVW  $0, R3
	SUB.S $4, R1
	BLT   sumsq_tail
	TST   $3, R0
	BNE   sumsq_tail

sumsq_loop4:
	MOVM.IA.W (R0), [R4-R7]
	MOVW      R4<<R2, R4
	MOVW      R5<<R2, R5
	MULL      R4, R4, (R9, R8)
	MOVW      R6<<R2, R6
	MULL      R5, R5, (R12, R4)
	ADD.S     R8, R8
	ADC       R9<<1, R3
	MOVW      R7<<R2, R7
	ADD.S     R4, R4
	ADC       R12<<1, R3
	MULL      R6, R6, (R9, R8)
	MULL      R7, R7, (R12, R4)
	ADD.S     R8, R8
	ADC       R9<<1, R3
	ADD.S     R4, R4
	ADC       R12<<1, R3
	SUB.S     $4, R1
	BGE       sumsq_loop4

sumsq_tail:
	ADD.S $4, R1              // the elements left: n % 4, or n if not aligned
	BEQ   sumsq_done

sumsq_loop1:
	MOVW.P 4(R0), R4
	MOVW   R4<<R2, R4
	MULL   R4, R4, (R9, R8)
	ADD.S  R8, R8
	ADC    R9<<1, R3
	SUB.S  $1, R1
	BGT    sumsq_loop1

sumsq_done:
	MOVW R3, ret+16(FP)
	WORD $0xE12FFF1E // BX LR

// func firSymValidQ15I32(dst, x []int32, center int16, pairs []int16)
// dst must not be empty and x has to hold the window of every output, which FIRSymValidQ15
// checks. firsym_loop1 runs two pairs in [-2^14, 2^14) over a word aligned x, and firsym_any
// everything else.
//
// int32(v*c >> 15) is bits 16 to 47 of v*2c, which SMULWB and SMLAWT give for a 2c that fits an
// int16. The center may be any int16: 2c = j*2^16 + h, with h an int16 and j in {-1, 0, 1}, so
// its term is j*v plus bits 16 to 47 of v*h. The frame is there to save R14.
TEXT ·firSymValidQ15I32(SB), NOSPLIT, $4-40
	GO_UNLESS_ARMV6(·firSymValidQ15Go(SB))
	MOVW    dst_base+0(FP), R0
	MOVW    dst_len+4(FP), R7    // the outputs left
	MOVW    x_base+12(FP), R1
	MOVH    center+24(FP), R12
	MOVW    pairs_base+28(FP), R14
	MOVW    pairs_len+32(FP), R3
	CMP     $2, R3
	TST.EQ  $3, R1               // MOVM needs word alignment
	BNE     firsym_any
	MOVW    (R14), R4            // both pairs
	WORD $0xE6249F14 // QADD16 R9, R4, R4
	WORD $0xE6144F14 // SADD16 R4, R4, R4
	CMP     R4, R9               // R9 = both doubled, if neither saturated
	BNE     firsym_any
	ADD     R12, R12             // the low halfword of R12 = h
	ADD     $0x8000, R12, R14
	MOVW    R14->16, R14         // R14 = j
	SUB     $1, R7
	ADD     R7<<2, R0, R7        // R7 = the address of the last output
	MOVM.IA (R1), [R2-R6]        // the window x[i:i+5]

firsym_loop1:
	MULWB      R12, R4, R8
	MULA       R14, R4, R8, R8
	ADD        R3, R5
	ADD        R6, R2
	MULAWB     R9, R5, R8, R8
	CMP        R7, R0
	MULAWT     R9, R2, R8, R8
	MOVM.IB.NE (R1), [R2-R6]     // the next window, x[i+1:i+6]
	ADD        $4, R1
	MOVW.P     R8, 4(R0)
	BNE        firsym_loop1
	RET

// Any number of pairs, zero included. A term is bits 15 to 46 of what SMULL gives.
firsym_any:
	ADD    R3<<2, R1             // R1 = the center sample of the window
	ADD    R3, R3
	SUB    $2, R14               // R14 + 2*k = the coefficient of pair k, counted from 1

firsym_any_out:
	MOVW   (R1), R4
	MULL   R4, R12, (R6, R5)
	MOVW   R5>>15, R8
	ADD    R6<<17, R8
	MOVW.S R3, R2                // R2 = 2*k
	BEQ    firsym_any_store

firsym_any_pair:
	MOVW.U R2<<1(R1), R4         // x[c-k]
	MOVW   R2<<1(R1), R5         // x[c+k]
	MOVH   R2<<0(R14), R9
	SUB.S  $2, R2
	ADD    R5, R4
	MULL   R4, R9, (R6, R5)
	ADD    R5>>15, R8
	ADD    R6<<17, R8
	BNE    firsym_any_pair

firsym_any_store:
	MOVW.P R8, 4(R0)
	ADD    $4, R1
	SUB.S  $1, R7
	BNE    firsym_any_out
	RET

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
