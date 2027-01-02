//go:build arm64

package i32

import "github.com/tphakala/simd/cpu"

// NEON processes 4 int32 pairs (one .4S register) per iteration.
const minNEONElements = 4

var hasNEON = cpu.ARM64.NEON

func interleave2I32(dst, a, b []int32) {
	if hasNEON && len(a) >= minNEONElements {
		interleave2NEON(dst, a, b)
		return
	}
	interleave2Go(dst, a, b)
}

func deinterleave2I32(a, b, src []int32) {
	if hasNEON && len(a) >= minNEONElements {
		deinterleave2NEON(a, b, src)
		return
	}
	deinterleave2Go(a, b, src)
}

//go:noescape
func interleave2NEON(dst, a, b []int32)

//go:noescape
func deinterleave2NEON(a, b, src []int32)

func addI32(dst, a, b []int32) {
	if hasNEON && len(dst) >= minNEONElements {
		addNEON(dst, a, b)
		return
	}
	addGo(dst, a, b)
}

func subI32(dst, a, b []int32) {
	if hasNEON && len(dst) >= minNEONElements {
		subNEON(dst, a, b)
		return
	}
	subGo(dst, a, b)
}

//go:noescape
func addNEON(dst, a, b []int32)

//go:noescape
func subNEON(dst, a, b []int32)

// Tier-3 thresholds: one 4-wide (.4S) vector block each, independent literals
// rather than aliases of minNEONElements, which they happen to equal, so
// retuning the interleave kernels cannot silently move these. Both kernels are
// correct at any length (each falls through to a scalar tail), so these are
// performance cuts only, never a safety requirement.
const (
	minNEONSum = 4
	minNEONAbs = 4
)

func sumI32(a []int32) int32 {
	if hasNEON && len(a) >= minNEONSum {
		return sumNEON(a)
	}
	return sumGo(a)
}

func absI32(dst, a []int32) {
	if hasNEON && len(dst) >= minNEONAbs {
		absNEON(dst, a)
		return
	}
	absGo(dst, a)
}

//go:noescape
func sumNEON(a []int32) int32

//go:noescape
func absNEON(dst, a []int32)

// minNEONNegWhereNeg is one 4-wide (.4S) block, an independent literal like the
// tier-3 thresholds above. The kernel is correct at any length (it falls through
// to a scalar tail), so this is a performance cut only, never a safety
// requirement.
const minNEONNegWhereNeg = 4

func negWhereNegI32(dst, mag []int32, sign []float32) {
	if hasNEON && len(dst) >= minNEONNegWhereNeg {
		negWhereNegNEON(dst, mag, sign)
		return
	}
	negWhereNegGo(dst, mag, sign)
}

//go:noescape
func negWhereNegNEON(dst, mag []int32, sign []float32)

// minNEONScaleQ31 and minNEONScaleQ15 are one 4-wide (.4S) block each, the smallest
// of kernels whose main loop has 8 lanes, and independent literals like the tier-3
// thresholds above. Both kernels are correct at any length (each falls through to a
// scalar tail), so these are performance cuts only, never a safety requirement.
const (
	minNEONScaleQ31 = 4
	minNEONScaleQ15 = 4
)

func scaleQ31I32(dst, a []int32, k int32) {
	if hasNEON && len(dst) >= minNEONScaleQ31 {
		scaleQ31NEON(dst, a, k)
		return
	}
	scaleQ31Go(dst, a, k)
}

func scaleQ15I32(dst, a []int32, k int16) {
	if hasNEON && len(dst) >= minNEONScaleQ15 {
		scaleQ15NEON(dst, a, k)
		return
	}
	scaleQ15Go(dst, a, k)
}

//go:noescape
func scaleQ31NEON(dst, a []int32, k int32)

//go:noescape
func scaleQ15NEON(dst, a []int32, k int16)

// minNEONGainQ31 is one 4-wide (.4S) block, an independent literal like the scale
// thresholds above. The kernel is correct at any length (it falls through to a
// scalar tail), so this is a performance cut only, never a safety requirement.
//
// This stays at one block: MEASURED on a Raspberry Pi 5, the NEON GainQ31 kernel
// scales cleanly with n and already beats gainQ31Go from the smallest sizes (n=4:
// ~8.7 vs 9.4 ns; n=8: ~9.9 vs 15.1; n=16: ~11.7 vs 27.1), with no large fixed per-call
// cost. NEON never had the AVX-SSE transition assist that once pushed the amd64 gain
// crossover out to 160 (removed in #268), so one block has always been the right
// threshold here. See #251.
const minNEONGainQ31 = 4

func gainQ31I32(dst, a []int32, gain int32, preShift, postShift int) {
	if hasNEON && len(dst) >= minNEONGainQ31 {
		gainQ31NEON(dst, a, gain, preShift, postShift)
		return
	}
	gainQ31Go(dst, a, gain, preShift, postShift)
}

//go:noescape
func gainQ31NEON(dst, a []int32, gain int32, preShift, postShift int)

// minNEONButterfly is one 4-wide (.4S) block, an independent literal like the
// tier-3 thresholds above. The kernel is correct at any length (it falls through
// to a scalar tail), so this is a performance cut only, never a safety
// requirement.
const minNEONButterfly = 4

func butterflyI32(lo, hi []int32) {
	if hasNEON && len(lo) >= minNEONButterfly {
		butterflyNEON(lo, hi)
		return
	}
	butterflyGo(lo, hi)
}

//go:noescape
func butterflyNEON(lo, hi []int32)

// minNEONMinMax is one 4-wide (.4S) block. Unlike the shared minNEONElements it is
// an independent literal AND a correctness floor, not just a performance cut: the
// minMaxNEON kernel folds an overlapping final .4S block that reloads res[n-4] in
// place of a scalar tail, so it must never run on fewer than 4 elements. Keeping it
// separate means a future retune of the shared minNEONElements (add/sub/interleave)
// cannot silently move this safety floor. The i16 minNEONMinMax carries the same
// guard for the same reason.
const minNEONMinMax = 4

// minMaxI32 dispatches the signed int32 min/max reduction. The NEON kernel does the
// reduction in 4-wide SMIN/SMAX lanes (a 2-block unroll with dual min/max
// accumulator pairs), folds an overlapping final .4S block in place of a scalar
// tail, then reduces with a single-instruction SMINV/SMAXV across-vector fold, so
// the n >= minNEONMinMax gate is a correctness floor (the overlap block reloads
// res[n-4]), not just a performance cut; shorter slices use the pure-Go reference.
// res is non-empty (the public MinMax guards the empty case).
func minMaxI32(res []int32) (minVal, maxVal int32) {
	if hasNEON && len(res) >= minNEONMinMax {
		return minMaxNEON(res)
	}
	return minMaxGo(res)
}

//go:noescape
func minMaxNEON(res []int32) (minVal, maxVal int32)

// minNEONMaxAbs is one 4-wide (.4S) block. Like minNEONMinMax it is an independent
// literal AND a correctness floor, not just a performance cut: the maxAbsNEON kernel
// does the signed min/max reduction in 4-wide SMIN/SMAX lanes, folds an overlapping
// final .4S block that reloads a[n-4] in place of a scalar tail, reduces with
// SMINV/SMAXV, then combines to max(maxVal, -minVal), so it must never run on fewer
// than 4 elements. Keeping it separate from the shared minNEONElements means a future
// retune of that cannot silently move this safety floor; shorter slices use the
// pure-Go reference. a is non-empty (the public MaxAbs guards the empty case).
const minNEONMaxAbs = 4

func maxAbsI32(a []int32) int32 {
	if hasNEON && len(a) >= minNEONMaxAbs {
		return maxAbsNEON(a)
	}
	return maxAbsGo(a)
}

//go:noescape
func maxAbsNEON(a []int32) int32

// minNEONSumSqShiftedQ31 is one 4-wide (.4S) block, an independent literal like
// the tier-3 thresholds above. The kernel does the widen-square-accumulate in
// 4-wide lanes with a VADDV across-vector fold and a scalar tail, so it gates on
// NEON and at least one full 4-element block; shorter slices use the pure-Go
// reference. The kernel is correct at any length via the scalar tail, so this is a
// performance cut only, never a safety requirement.
//
// This stays at one block: there is no fixed per-call cost to amortise here. MEASURED
// on Apple Silicon (arm64, -benchtime pinned): the kernel is on par with
// sumSqShiftedQ31Go at one block (n=4, ~2.0 ns either way) and pulls ahead from n=8
// (2.3 vs 3.2 ns, 1.4x), the same shape as the other NEON reductions, so one block is
// the right cut.
const minNEONSumSqShiftedQ31 = 4

func sumSqShiftedQ31I32(a []int32, shift int) int32 {
	if hasNEON && len(a) >= minNEONSumSqShiftedQ31 {
		return sumSqShiftedQ31NEON(a, shift)
	}
	return sumSqShiftedQ31Go(a, shift)
}

//go:noescape
func sumSqShiftedQ31NEON(a []int32, shift int) int32

// minNEONFIR is one 4-wide (.4S) output block, the smallest of FIRValidQ15's NEON
// kernel: it takes 8 outputs per pass, then 4, and 2 or 3 that are left over take a block of
// 4 that ends with the last output. Shorter outputs use the pure-Go reference. This is a
// correctness floor: with fewer outputs that block would start in front of dst. len(dst)
// here is the number of valid outputs, or of one part of them in a long call: the
// public FIRValidQ15 sees to that.
const minNEONFIR = 4

func firValidQ15I32(dst, x []int32, taps []int16) {
	if hasNEON && len(dst) >= minNEONFIR {
		firValidQ15NEON(dst, x, taps)
		return
	}
	firValidQ15Go(dst, x, taps)
}

// firValidQ15NEON needs at least one tap. A tap of -32768 sends the whole call to the
// scalar-output tail.
//
//go:noescape
func firValidQ15NEON(dst, x []int32, taps []int16)

// minNEONSymFIR is one 4-wide (.4S) output block, the smallest of FIRSymValidQ15's NEON
// kernel: it takes 8 outputs per pass, then 4, and 2 or 3 that are left over take a block of
// 4 that ends with the last output. Shorter outputs use the pure-Go reference. This is a
// correctness floor: with fewer outputs that block would start in front of dst. len(dst)
// here is the number of valid outputs, or of one part of them in a long call: the
// public FIRSymValidQ15 sees to that.
const minNEONSymFIR = 4

func firSymValidQ15I32(dst, x []int32, center int16, pairs []int16) {
	if hasNEON && len(dst) >= minNEONSymFIR {
		firSymValidQ15NEON(dst, x, center, pairs)
		return
	}
	firSymValidQ15Go(dst, x, center, pairs)
}

// firSymValidQ15NEON takes zero pairs as well. A center or a pair of -32768 sends the whole
// call to the scalar-output tail.
//
//go:noescape
func firSymValidQ15NEON(dst, x []int32, center int16, pairs []int16)

// minNEONDot and minNEONShiftRight are the 8-wide main loop of each kernel. Both kernels
// are correct at any length, so these are performance cuts only. A call on a Cortex-A76
// is ahead of the same call with the kernels turned off at every length from 8 up.
// DotProduct takes 11.3 vs 14.2 ns at 8, 13.9 vs 16.7 at 11 and 35 vs 108 at 120, and
// ShiftRightRound 11.8 vs 15.4 at 8 and 164 vs 988 at 960.
const (
	minNEONDot        = 8
	minNEONShiftRight = 8
)

func dotI32(a, b []int32) int64 {
	if hasNEON && len(a) >= minNEONDot {
		return dotNEON(a, b)
	}
	return dotGo(a, b)
}

func shiftRightI32(dst, a []int32, bias int32, shift int) {
	if hasNEON && len(dst) >= minNEONShiftRight {
		shiftRightNEON(dst, a, bias, shift)
		return
	}
	shiftRightGo(dst, a, bias, shift)
}

//go:noescape
func dotNEON(a, b []int32) int64

//go:noescape
func shiftRightNEON(dst, a []int32, bias int32, shift int)

// minNEONSumAbsShifted is one 4-wide (.4S) block. The kernel is correct at any length, so this
// is a performance cut only.
const minNEONSumAbsShifted = 4

func sumAbsShiftedI32(a []int32, shift int) int32 {
	if hasNEON && len(a) >= minNEONSumAbsShifted {
		return sumAbsShiftedNEON(a, shift)
	}
	return sumAbsShiftedGo(a, shift)
}

//go:noescape
func sumAbsShiftedNEON(a []int32, shift int) int32

// minNEONClamp is the 4-wide (.4S) block that the kernel runs after its 8-wide loop. The kernel
// is correct at any length, so this is a performance cut only. A Cortex-A76 takes 8.1 ns for 4
// elements, against 10.0 ns with the kernels turned off.
const minNEONClamp = 4

func clampI32(dst, a []int32, minVal, maxVal int32) {
	if hasNEON && len(dst) >= minNEONClamp {
		clampNEON(dst, a, minVal, maxVal)
		return
	}
	clampGo(dst, a, minVal, maxVal)
}

//go:noescape
func clampNEON(dst, a []int32, minVal, maxVal int32)

// minNEONPCM is the 8-frame block of the kernels for PCM bytes, which take 8.8 to 15.3 ns for 8
// frames on a Cortex-A76, against 14.6 to 49.1 ns with the kernels turned off. The kernels for one
// channel and the saturating ones take 4 to 7 frames as two blocks of 4, so they start at
// minNEONPCMHalf. In the others that made 4 frames up to 14% slower than Go on a Cortex-A72. No
// kernel stores anything for fewer frames than its limit, so neither can go lower.
const (
	minNEONPCM     = 8
	minNEONPCMHalf = 4
)

func interleave2Int16LEI32(dst []byte, a, b []int32) {
	if hasNEON && len(a) >= minNEONPCM {
		interleave2Int16LENEON(dst, a, b)
		return
	}
	interleave2Int16LEGo(dst, a, b)
}

func interleave2Int24LEI32(dst []byte, a, b []int32) {
	if hasNEON && len(a) >= minNEONPCM {
		interleave2Int24LENEON(dst, a, b)
		return
	}
	interleave2Int24LEGo(dst, a, b)
}

//go:noescape
func interleave2Int16LENEON(dst []byte, a, b []int32)

//go:noescape
func interleave2Int24LENEON(dst []byte, a, b []int32)

// minNEONShiftLeft is the 4-wide step of the kernel. The kernel is correct at any length, so
// this is a performance cut only. A Cortex-A76 shifts 4 elements in 7.8 ns, 8 in 8.4 and 24 in
// 11.9, against 10.0, 13.4 and 26.7 ns with the kernels turned off.
const minNEONShiftLeft = 4

func shiftLeftI32(dst, a []int32, shift int) {
	if hasNEON && len(dst) >= minNEONShiftLeft {
		shiftLeftNEON(dst, a, shift)
		return
	}
	shiftLeftGo(dst, a, shift)
}

//go:noescape
func shiftLeftNEON(dst, a []int32, shift int)

func packInt16LEI32(dst []byte, a []int32) {
	if hasNEON && len(a) >= minNEONPCMHalf {
		packInt16LENEON(dst, a)
		return
	}
	packInt16LEGo(dst, a)
}

func packInt24LEI32(dst []byte, a []int32) {
	if hasNEON && len(a) >= minNEONPCMHalf {
		packInt24LENEON(dst, a)
		return
	}
	packInt24LEGo(dst, a)
}

func unpackInt16LEI32(dst []int32, src []byte) {
	if hasNEON && len(dst) >= minNEONPCMHalf {
		unpackInt16LENEON(dst, src)
		return
	}
	unpackInt16LEGo(dst, src)
}

func unpackInt24LEI32(dst []int32, src []byte) {
	if hasNEON && len(dst) >= minNEONPCMHalf {
		unpackInt24LENEON(dst, src)
		return
	}
	unpackInt24LEGo(dst, src)
}

func deinterleave2Int16LEI32(a, b []int32, src []byte) {
	if hasNEON && len(a) >= minNEONPCM {
		deinterleave2Int16LENEON(a, b, src)
		return
	}
	deinterleave2Int16LEGo(a, b, src)
}

func deinterleave2Int24LEI32(a, b []int32, src []byte) {
	if hasNEON && len(a) >= minNEONPCM {
		deinterleave2Int24LENEON(a, b, src)
		return
	}
	deinterleave2Int24LEGo(a, b, src)
}

//go:noescape
func packInt16LENEON(dst []byte, a []int32)

//go:noescape
func packInt24LENEON(dst []byte, a []int32)

//go:noescape
func unpackInt16LENEON(dst []int32, src []byte)

//go:noescape
func unpackInt24LENEON(dst []int32, src []byte)

//go:noescape
func deinterleave2Int16LENEON(a, b []int32, src []byte)

//go:noescape
func deinterleave2Int24LENEON(a, b []int32, src []byte)

func packInt16LESaturateI32(dst []byte, a []int32, shift int) {
	if hasNEON && len(a) >= minNEONPCMHalf {
		packInt16LESaturateNEON(dst, a, shift)
		return
	}
	packInt16LESaturateGo(dst, a, shift)
}

func interleave2Int16LESaturateI32(dst []byte, a, b []int32, shift int) {
	if hasNEON && len(a) >= minNEONPCMHalf {
		interleave2Int16LESaturateNEON(dst, a, b, shift)
		return
	}
	interleave2Int16LESaturateGo(dst, a, b, shift)
}

//go:noescape
func packInt16LESaturateNEON(dst []byte, a []int32, shift int)

//go:noescape
func interleave2Int16LESaturateNEON(dst []byte, a, b []int32, shift int)

// minNEONWindow is the 4-wide block of the kernel, which writes nothing for fewer samples, so it
// cannot go below 4. A Cortex-A76 takes 16.9 ns for 4 samples, against 26 ns with the kernels
// turned off.
const minNEONWindow = 4

func windowOverlapAddQ31I32(dst, a, b, w []int32) {
	if hasNEON && len(a) >= minNEONWindow {
		windowOverlapAddQ31NEON(dst, a, b, w)
		return
	}
	windowOverlapAddQ31Go(dst, a, b, w)
}

//go:noescape
func windowOverlapAddQ31NEON(dst, a, b, w []int32)
