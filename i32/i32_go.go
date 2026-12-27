package i32

import (
	"encoding/binary"
	"math"
	"math/bits"
)

// is32Bit gates the loop form that pays only where int is 32 bits wide (arm, 386);
// on 64-bit targets it is slower up to about 200 elements. It is a constant, so each
// target compiles only its own form.
const is32Bit = bits.UintSize == 32

// float32SignBitPos is the IEEE-754 float32 sign bit position. An arithmetic
// right shift of the raw bits by this amount broadcasts the sign bit across a
// full int32 lane (all-ones when set, zero otherwise).
const float32SignBitPos = 31

// low24Bits masks the bits of an int32 that a 24-bit sample keeps.
const low24Bits = 1<<24 - 1

// Pure-Go reference implementations.
//
// These are the source of truth for behavior: every SIMD kernel is validated
// for bit-exact parity against the functions here. They are compiled on every
// architecture and used directly as the fallback when no SIMD path applies.

func interleave2Go(dst, a, b []int32) {
	for i := range a {
		dst[i*2] = a[i]
		dst[i*2+1] = b[i]
	}
}

func deinterleave2Go(a, b, src []int32) {
	for i := range a {
		a[i] = src[i*2]
		b[i] = src[i*2+1]
	}
}

// interleave2Int16LEGo stores through encoding/binary, so the bytes are little-endian on
// big-endian targets as well.
func interleave2Int16LEGo(dst []byte, a, b []int32) {
	b = b[:len(a)]
	for i, x := range a {
		frame := dst[frameInt16LE*i : frameInt16LE*i+frameInt16LE]
		binary.LittleEndian.PutUint32(frame, uint32(uint16(x))|uint32(b[i])<<16)
	}
}

// interleave2Int24LEGo puts a[i] and the low byte of b[i] into a 32-bit store and the other two
// bytes of b[i] into a 16-bit one.
func interleave2Int24LEGo(dst []byte, a, b []int32) {
	b = b[:len(a)]
	for i, x := range a {
		y := uint32(b[i])
		frame := dst[frameInt24LE*i : frameInt24LE*i+frameInt24LE]
		binary.LittleEndian.PutUint32(frame, uint32(x)&low24Bits|y<<24)
		y >>= 8
		binary.LittleEndian.PutUint16(frame[4:], uint16(y))
	}
}

func addGo(dst, a, b []int32) {
	for i := range dst {
		dst[i] = a[i] + b[i]
	}
}

func subGo(dst, a, b []int32) {
	for i := range dst {
		dst[i] = a[i] - b[i]
	}
}

// sumGo accumulates a into int32 with two's-complement wraparound. Wrapping
// addition is associative and commutative modulo 2^32, so the SIMD lane split
// and horizontal reduction are bit-identical to this sequential loop for every
// input; it is the source of truth the Sum kernels are validated against.
func sumGo(a []int32) int32 {
	var s int32
	for _, v := range a {
		s += v
	}
	return s
}

// absGo writes the wrapping absolute value: int32 negation wraps in Go, so
// abs(MinInt32) stays MinInt32, exactly what a 32-bit ABS/VPABSD lane
// computes.
func absGo(dst, a []int32) {
	for i := range dst {
		if a[i] < 0 {
			dst[i] = -a[i]
		} else {
			dst[i] = a[i]
		}
	}
}

// minMaxGo returns the smallest and largest int32 in res via a single signed
// scan. res must be non-empty (the public MinMax guards the empty case); it is
// the bit-exact source of truth the SIMD MinMax kernels are validated against.
func minMaxGo(res []int32) (minVal, maxVal int32) {
	lo, hi := res[0], res[0]
	for _, r := range res[1:] {
		if r < lo {
			lo = r
		}
		if r > hi {
			hi = r
		}
	}
	return lo, hi
}

// maxAbsGo is MaxAbs's source of truth: the peak magnitude with celtMaxabs32
// semantics. It runs the signed min/max scan, then returns max(hi, -lo), where
// -lo is a WRAPPING int32 negate (-MinInt32 == MinInt32). This is NOT per-lane
// abs-then-max: for a = [MinInt32, -3] it returns max(-3, MinInt32) = -3, not 3.
// minMaxGo requires a non-empty a, so the public MaxAbs guards the len==0 case
// before dispatch. 32-bit targets run maxAbsBlockGo, which returns the same value.
func maxAbsGo(a []int32) int32 {
	if is32Bit {
		return maxAbsBlockGo(a)
	}
	lo, hi := minMaxGo(a) // reuse the signed min/max scan
	neg := -lo            // wrapping: -MinInt32 == MinInt32
	if hi > neg {
		return hi
	}
	return neg
}

// maxAbsBlockGo is maxAbsGo for 32-bit targets. The compiler has no conditional
// move there, so the min/max scan takes two branches per element. Here one unsigned
// compare per element asks whether v lies outside [-m, m], and a block of four
// updates m only when one of them does, which a signal does rarely once its peak
// has been seen. At 240 elements it is 1.6x faster on ARM1176 and 2x on Cortex-A72.
//
// MinInt32 has no magnitude to track. It lies outside [-m, m] for every m an int32
// can hold, so it always reaches an update, and the result is then the signed
// maximum of a, which is what the wrapping negate in maxAbsGo comes to.
func maxAbsBlockGo(a []int32) int32 {
	var m, span uint32 // the running peak magnitude and 2*m
	b := a
	for len(b) >= 4 {
		if uint32(b[0])+m > span || uint32(b[1])+m > span || uint32(b[2])+m > span || uint32(b[3])+m > span {
			lo, hi := minMaxGo(b[:4])
			if lo == math.MinInt32 {
				_, hi = minMaxGo(a)
				return hi
			}
			m = uint32(max(hi, -lo))
			span = m + m
		}
		b = b[4:]
	}
	if len(b) > 0 {
		lo, hi := minMaxGo(b)
		if lo == math.MinInt32 {
			_, hi = minMaxGo(a)
			return hi
		}
		m = max(m, uint32(max(hi, -lo)))
	}
	return int32(m)
}

// negWhereNegGo writes the branchless conditional negate that is NegWhereNeg's
// source of truth. For each lane it broadcasts sign[i]'s IEEE-754 sign bit into
// a full-width int32 mask m via an arithmetic right shift (m = -1 when the sign
// bit is set, including -0.0, -Inf and -NaN; m = 0 otherwise) and computes
// (mag[i] ^ m) - m: that is -mag[i] when m = -1 and mag[i] when m = 0, with the
// two's-complement wrap of int32 negation so a MinInt32 magnitude maps back to
// MinInt32 (matching Abs). mag and sign are indexed in lockstep with dst, so
// dst may alias mag. dst may be empty; the len-0 guard below protects the
// len(dst)-1 BCE hints.
func negWhereNegGo(dst, mag []int32, sign []float32) {
	if len(dst) == 0 {
		return
	}
	_ = mag[len(dst)-1]  // BCE hint: mag is indexed [0, len(dst))
	_ = sign[len(dst)-1] // BCE hint: sign is indexed [0, len(dst))
	for i := range dst {
		m := int32(math.Float32bits(sign[i])) >> float32SignBitPos
		dst[i] = (mag[i] ^ m) - m
	}
}

// butterflyGo writes the in-place radix-2 butterfly that is Butterfly's source
// of truth: lo[i], hi[i] = lo[i]+hi[i], lo[i]-hi[i]. Both operations wrap in
// int32 (addition and subtraction modulo 2^32), matching the VPADDD/VPSUBD and
// ADD/SUB .4S lanes exactly. Each lane forms the sum and difference into
// temporaries before writing either output, so lo[i] is read for the difference
// before its own store overwrites it and the in-place update is well defined.
// lo and hi must not overlap each other. lo may be empty; the len-0 guard
// protects the len(lo)-1 BCE hint.
func butterflyGo(lo, hi []int32) {
	if len(lo) == 0 {
		return
	}
	_ = hi[len(lo)-1] // BCE hint: hi is indexed [0, len(lo))
	for i := range lo {
		s := lo[i] + hi[i] // wrapping int32 sum
		d := lo[i] - hi[i] // wrapping int32 difference
		lo[i] = s
		hi[i] = d
	}
}

// scaleQ31Shift is the fixed-point position of the Q31 result: the full 64-bit
// product int64(a)*int64(k) is arithmetically shifted right by 31 to land the
// Q31 fractional scale back in int32 range.
const scaleQ31Shift = 31

// scaleQ15Shift is the Q15 counterpart: MULT16_32_Q15 multiplies a full int32 by
// an int16 Q15 coefficient and arithmetically shifts right by 15.
const scaleQ15Shift = 15

// scaleQ31Go writes the wrapping truncating Q31 scale that is ScaleQ31's source
// of truth: dst[i] = int32(int64(a[i]) * int64(k) >> 31). The product is formed
// in int64 (|a|,|k| <= 2^31 so |product| <= 2^62, never overflowing int64), the
// shift is an arithmetic (sign-preserving) right shift that truncates toward
// -inf, and the int32() cast wraps rather than saturates: a[i]=k=MinInt32 gives
// 2^62 >> 31 = 2^31, which wraps to MinInt32. dst may alias a exactly (each lane
// reads a[i] before its own dst[i] store). dst may be empty; the len-0 guard
// protects the len(dst)-1 BCE hint.
func scaleQ31Go(dst, a []int32, k int32) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1] // BCE hint: a is indexed [0, len(dst))
	for i := range dst {
		dst[i] = int32(int64(a[i]) * int64(k) >> scaleQ31Shift)
	}
}

// scaleQ15Go writes the wrapping truncating Q15 scale that is ScaleQ15's source
// of truth: dst[i] = int32(int64(k) * int64(a[i]) >> 15). k is a signed int16
// coefficient and a[i] a full int32 sample, so |product| <= 2^15 * 2^31 = 2^46,
// far inside int64; the arithmetic shift truncates toward -inf and the int32()
// cast wraps. dst may alias a exactly. dst may be empty; the len-0 guard protects
// the len(dst)-1 BCE hint.
func scaleQ15Go(dst, a []int32, k int16) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1] // BCE hint: a is indexed [0, len(dst))
	for i := range dst {
		dst[i] = int32(int64(k) * int64(a[i]) >> scaleQ15Shift)
	}
}

// gainShiftMax is the largest shift count of a 32-bit lane. The exported operations reject any
// count outside [0, gainShiftMax]; their Go references reuse it as the low-5-bit mask
// (31 == 2^5-1) so the compiler can prove the per-element variable shifts take a count
// in [0,31] and drop the runtime.panicshift and range-clamp guards from the hot loop.
const gainShiftMax = 31

// gainQ31Go writes the fused Q31 gain that is GainQ31's source of truth:
// dst[i] = PSHR32(MULT32_32_Q31(SHL32(a[i], preShift), gain), postShift), the
// gain-application inner loop of a fixed-point audio decoder in a single pass.
// Each stage wraps in int32 exactly as the SIMD lanes do:
//
//   - SHL32:  x = int32(uint32(a[i]) << preShift), a wrapping left shift. It runs
//     on the int32 sample before the widen, so |x| <= 2^31 and the product below
//     never overflows int64, just like scaleQ31Go.
//   - MULT32_32_Q31: p = int32(int64(x) * int64(gain) >> 31), the ScaleQ31 core:
//     an arithmetic shift that truncates toward -inf, the int32 cast wrapping.
//   - PSHR32: (p + bias) >> postShift with bias = (int32(1)<<postShift)>>1, a
//     round-half-up arithmetic right shift. bias is 0 when postShift == 0 (no
//     rounding), and the p+bias addition is int32 and is meant to wrap, exactly as
//     libopus PSHR32 does.
//
// preShift and postShift must be in [0, 31]. dst may alias a exactly (each lane
// reads a[i] before its own dst[i] store). dst may be empty; the len-0 guard
// protects the len(dst)-1 BCE hint.
func gainQ31Go(dst, a []int32, gain int32, preShift, postShift int) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1] // BCE hint: a is indexed [0, len(dst))
	// Mask the shift counts into [0,31] once. Within the documented precondition
	// this is a no-op, but it lets the compiler prove the per-element variable
	// shifts cannot take a negative count, lifting runtime.panicshift and the gain
	// spill out of the hot loop (~1.6x). Out-of-range counts are unspecified either
	// way (the SIMD kernels do not fault on them either).
	ps := uint(preShift) & gainShiftMax
	qs := uint(postShift) & gainShiftMax
	bias := (int32(1) << qs) >> 1
	for i := range dst {
		x := int32(uint32(a[i]) << ps)
		p := int32(int64(x) * int64(gain) >> scaleQ31Shift)
		dst[i] = (p + bias) >> qs
	}
}

// dotGo is DotProduct's source of truth. b must be at least as long as a.
func dotGo(a, b []int32) int64 {
	b = b[:len(a)]
	var sum int64
	for i, v := range a {
		sum += int64(v) * int64(b[i])
	}
	return sum
}

// shiftRightGo is the source of truth of ShiftRight, which passes a bias of 0, and of
// ShiftRightRound. The addition wraps. a must be at least as long as dst and may be the
// same slice. The mask on shift serves the purpose it has in gainQ31Go.
func shiftRightGo(dst, a []int32, bias int32, shift int) {
	s := uint(shift) & gainShiftMax
	a = a[:len(dst)]
	for i := range dst {
		dst[i] = (a[i] + bias) >> s
	}
}

// clampGo is Clamp's source of truth. a must be at least as long as dst and may be the same
// slice. The order of min and max decides what a minVal above maxVal gives.
func clampGo(dst, a []int32, minVal, maxVal int32) {
	a = a[:len(dst)]
	for i := range dst {
		dst[i] = min(max(a[i], minVal), maxVal)
	}
}

// sumSqShiftedQ31Go is SumSqShiftedQ31's source of truth: the wrapping int32 sum
// over a of MULT32_32_Q31(a[i]<<shift, a[i]<<shift). Each term applies SHL32 (a
// wrapping int32 left shift) to the sample BEFORE the widen, so the square is of
// the already-truncated int32 value; the 64-bit square is at most (2^31)^2 = 2^62
// and never overflows its int64 intermediate, and only the final int32() cast
// wraps (a shifted value of MinInt32 gives 2^62 >> 31 = 2^31, wrapping to
// MinInt32). The square is non-negative, so the arithmetic shift here is a plain
// truncating >> 31.
//
// The accumulator wraps in int32: two's-complement addition is associative and
// commutative modulo 2^32, so the SIMD lane grouping and horizontal reduction are
// bit-identical to this sequential loop for every input, including forced
// overflow. That reproducibility is the contract that lets the kernels vectorize.
//
// shift is masked into [0,31] once (a no-op within the documented precondition,
// which public SumSqShiftedQ31 enforces) so the compiler can prove the per-element
// shift count is in range and drop runtime.panicshift from the hot loop, exactly
// as gainQ31Go does.
func sumSqShiftedQ31Go(a []int32, shift int) int32 {
	s := uint(shift) & gainShiftMax
	var sum int32
	for _, v := range a {
		x := int32(uint32(v) << s)
		sum += int32(int64(x) * int64(x) >> scaleQ31Shift)
	}
	return sum
}

// sumAbsShiftedGo is SumAbsShifted's source of truth. The absolute value takes no branch: the
// signs of a signal are hard to predict, and for a conditional negate the compiler emits one on
// 32-bit ARM.
func sumAbsShiftedGo(a []int32, shift int) int32 {
	s := uint(shift) & gainShiftMax
	var sum int32
	for _, v := range a {
		v >>= s
		sign := v >> gainShiftMax // all ones for a negative v
		sum += (v ^ sign) - sign
	}
	return sum
}

// firValidQ15Shift is the Q15 fixed-point position of each tap product: the
// 64-bit int64(taps[j])*int64(x[i+j]) is arithmetically shifted right by 15 to
// land the Q15 fractional scale back in int32 range, per product, before it is
// accumulated (MULT16_32_Q15, a truncating shift with no rounding constant). It
// is tied to scaleQ15Shift so the two Q15 kernels cannot drift out of lockstep.
const firValidQ15Shift = scaleQ15Shift

// firValidQ15Go writes the int32 valid convolution in correlation orientation
// that is FIRValidQ15's source of truth:
//
//	dst[i] = sum_j int32(int64(taps[j]) * int64(x[i+j]) >> 15)
//
// for i in [0, n), n = min(len(dst), len(x)-len(taps)+1). Each tap product is
// Q15-truncated (an arithmetic right shift, no rounding) BEFORE it is added, and
// the accumulator is two's-complement wrapping int32, matching MULT16_32_Q15 and
// a wrapping accumulate exactly. The product |taps[j] * x[i+j]| <= 2^15 * 2^31 =
// 2^46 stays inside int64; only the per-product int32() cast and the running add
// wrap. The public FIRValidQ15 applies the empty-taps / short-x guard and clamps
// dst, but this function is self-guarding (it recomputes the safe output count),
// so a direct fallback call cannot read x out of range. dst must not overlap x.
func firValidQ15Go(dst, x []int32, taps []int16) {
	if len(taps) == 0 || len(x) < len(taps) {
		return
	}
	outLen := len(x) - len(taps) + 1
	n := min(len(dst), outLen)
	if n == 0 {
		return
	}
	kl := len(taps)
	for i := range n {
		// One slice bound per output instead of a per-element x[i+j] check:
		// i+kl <= (n-1)+kl <= len(x) because n <= len(x)-kl+1, so w has length kl
		// and w[j] is provably in range for every j in [0, kl).
		w := x[i : i+kl]
		var acc int32 // wrapping int32 accumulator
		for j := range taps {
			p := int32(int64(taps[j]) * int64(w[j]) >> firValidQ15Shift)
			acc += p // two's-complement wrapping add
		}
		dst[i] = acc
	}
}

// mirrorSamplesPerPair is the number of samples a symmetric mirror pair spans
// away from the center: one on the left and one on the right. A symmetric window
// with K = len(pairs) pairs therefore holds mirrorSamplesPerPair*K + 1 samples (K
// each side plus the center tap), and the valid-output count of a length-len(x)
// input is len(x) - mirrorSamplesPerPair*K.
const mirrorSamplesPerPair = 2

// firSymValidQ15Go writes the int32 valid convolution of a SYMMETRIC Q15 tap set
// that is FIRSymValidQ15's source of truth: a center tap plus K = len(pairs)
// mirror pairs, window length 2K+1, in correlation orientation. For output i,
// with the center sample at c = i+K:
//
//	dst[i] = int32(int64(center) * int64(x[c]) >> 15)
//	       + sum over k in [1,K] of int32(int64(pairs[k-1]) * int64(x[c-k]+x[c+k]) >> 15)
//
// for i in [0, n), n = min(len(dst), len(x)-2K). The load-bearing difference from
// firValidQ15Go is the mirror fold: the two mirror samples x[c-k] and x[c+k] are
// summed with a two's-complement WRAPPING int32 add BEFORE the single Q15
// truncation, so each pair contributes exactly ONE truncation, not two. This
// matches libopus comb_filter_const_c (FIXED_POINT), which pre-adds each mirror
// pair with ADD32 and then does one MULT16_32_Q15; because trunc((p+q)>>15) !=
// trunc(p>>15)+trunc(q>>15) in general, a per-product FIR (FIRValidQ15 over a
// folded tap set) is NOT bit-identical to the codec. The addends stay int32 (Go
// wraps the +) and only widen to int64 for the multiply, so the pre-truncation
// wrap is preserved; the running accumulator is likewise wrapping int32. The
// product |pairs[k-1] * (x[c-k]+x[c+k])| <= 2^15 * 2^31 = 2^46 stays inside int64.
//
// When K == 0 (no pairs) this degenerates to a pure center scale over the whole
// window (window length 1, n = min(len(dst), len(x))), matching ScaleQ15. The
// public FIRSymValidQ15 applies the short-x guard and clamps dst, but this
// function is self-guarding (it recomputes the safe output count), so a direct
// fallback call cannot read x out of range. dst must not overlap x.
func firSymValidQ15Go(dst, x []int32, center int16, pairs []int16) {
	k := len(pairs)
	if len(x) < mirrorSamplesPerPair*k+1 {
		return
	}
	outLen := len(x) - mirrorSamplesPerPair*k
	n := min(len(dst), outLen)
	if n == 0 {
		return
	}
	for i := range n {
		// One slice bound per output hoists the x[c-k .. c+k] checks: the window
		// w = x[i : i+2k+1] has length 2k+1 and w[k] is the center, w[k-p] and
		// w[k+p] the mirror samples for pair p. i+2k+1 <= (n-1)+2k+1 <= len(x)
		// because n <= len(x)-2k, so every index below is provably in range.
		w := x[i : i+mirrorSamplesPerPair*k+1]
		acc := int32(int64(center) * int64(w[k]) >> firValidQ15Shift) // wrapping int32
		for p := 1; p <= k; p++ {
			sum := w[k-p] + w[k+p]                                           // wrapping int32 add BEFORE truncation
			acc += int32(int64(pairs[p-1]) * int64(sum) >> firValidQ15Shift) // wrapping accumulate
		}
		dst[i] = acc
	}
}

// shiftLeftGo is ShiftLeft's source of truth. a and shift are as in shiftRightGo.
func shiftLeftGo(dst, a []int32, shift int) {
	s := uint(shift) & gainShiftMax
	a = a[:len(dst)]
	for i := range dst {
		dst[i] = a[i] << s
	}
}

// halfShift is the distance between the two halves of 32 bits.
const halfShift = 16

func packInt16LEGo(dst []byte, a []int32) {
	for i, x := range a {
		binary.LittleEndian.PutUint16(dst[sampleInt16LE*i:sampleInt16LE*i+sampleInt16LE], uint16(x))
	}
}

// packInt24LEGo packs four samples with three 32-bit stores. For long slices, PackInt24LE with
// only the loop at the end takes 3.1 to 3.4 ns per sample on 386 (i5-7260U) instead of 1.0, but
// up to 10% less time on 32-bit ARM, where Go splits a wide store into bytes.
func packInt24LEGo(dst []byte, a []int32) {
	i := 0
	for ; i < len(a)-3; i += 4 {
		s := dst[sampleInt24LE*i:][:4*sampleInt24LE]
		x, y := uint32(a[i+1]), uint32(a[i+2])
		binary.LittleEndian.PutUint32(s, uint32(a[i])&low24Bits|x<<24)
		binary.LittleEndian.PutUint32(s[4:], x>>8&math.MaxUint16|y<<halfShift)
		binary.LittleEndian.PutUint32(s[8:], y>>halfShift&math.MaxUint8|uint32(a[i+3])<<8)
	}
	for ; i < len(a); i++ {
		s := dst[sampleInt24LE*i : sampleInt24LE*i+sampleInt24LE]
		binary.LittleEndian.PutUint16(s, uint16(a[i]))
		s[2] = byte(a[i] >> halfShift)
	}
}

func unpackInt16LEGo(dst []int32, src []byte) {
	for i := range dst {
		dst[i] = int32(int16(binary.LittleEndian.Uint16(src[sampleInt16LE*i : sampleInt16LE*i+sampleInt16LE])))
	}
}

// int24LE returns the little-endian 24-bit integer at the start of s, sign-extended.
func int24LE(s []byte) int32 {
	return int32(int8(s[2]))<<halfShift | int32(binary.LittleEndian.Uint16(s))
}

func unpackInt24LEGo(dst []int32, src []byte) {
	for i := range dst {
		dst[i] = int24LE(src[sampleInt24LE*i : sampleInt24LE*i+sampleInt24LE])
	}
}

func deinterleave2Int16LEGo(a, b []int32, src []byte) {
	b = b[:len(a)]
	for i := range a {
		frame := binary.LittleEndian.Uint32(src[frameInt16LE*i : frameInt16LE*i+frameInt16LE])
		a[i] = int32(int16(frame))
		b[i] = int32(frame) >> halfShift
	}
}

func deinterleave2Int24LEGo(a, b []int32, src []byte) {
	b = b[:len(a)]
	for i := range a {
		frame := src[frameInt24LE*i : frameInt24LE*i+frameInt24LE]
		a[i], b[i] = int24LE(frame), int24LE(frame[sampleInt24LE:])
	}
}

// shiftRoundSat16 is the source of truth for the functions that round and saturate to int16:
// x / 2^shift rounded, ties up, and limited to the int16 range, for a shift in [0, 31]. The second
// term is the highest bit that x >> shift drops, and 0 at a shift of 0. The sum cannot overflow.
func shiftRoundSat16(x int32, shift uint) uint16 {
	q := x>>shift + int32(uint32(x)<<1<<(gainShiftMax-shift)>>gainShiftMax)
	return uint16(max(min(q, math.MaxInt16), math.MinInt16))
}

func packInt16LESaturateGo(dst []byte, a []int32, shift int) {
	s := uint(shift) & gainShiftMax
	for i, x := range a {
		sample := dst[sampleInt16LE*i : sampleInt16LE*i+sampleInt16LE]
		binary.LittleEndian.PutUint16(sample, shiftRoundSat16(x, s))
	}
}

func interleave2Int16LESaturateGo(dst []byte, a, b []int32, shift int) {
	s := uint(shift) & gainShiftMax
	b = b[:len(a)]
	for i, x := range a {
		frame := dst[frameInt16LE*i : frameInt16LE*i+frameInt16LE]
		binary.LittleEndian.PutUint32(frame, uint32(shiftRoundSat16(x, s))|uint32(shiftRoundSat16(b[i], s))<<16)
	}
}

// windowOverlapAddQ31Go is WindowOverlapAddQ31's source of truth, with n = len(a). b must hold n
// elements, and dst and w twice as many.
func windowOverlapAddQ31Go(dst, a, b, w []int32) {
	const bias = 1 << (scaleQ31Shift - 1)
	n := len(a)
	b = b[:n]
	front, back := dst[:n], dst[n:][:n]
	wFront, wBack := w[:n], w[n:][:n]
	for i := range a {
		j := n - 1 - i
		x, y, wi, wj := int64(a[i]), int64(b[j]), int64(wFront[i]), int64(wBack[j])
		front[i] = int32((x*wj - y*wi + bias) >> scaleQ31Shift)
		back[j] = int32((x*wi + y*wj + bias) >> scaleQ31Shift)
	}
}
