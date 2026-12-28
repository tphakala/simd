//go:build amd64

package i32

import "github.com/tphakala/simd/cpu"

// Minimum number of int32 pairs before the AVX kernel beats the scalar loop.
// AVX processes 8 pairs (8 int32 per 256-bit register) per iteration.
const minAVXElements = 8

// The element-wise arithmetic and min/max reductions operate on 256-bit integer
// lanes (VPADDD / VPSUBD / VPMINSD / VPMAXSD), which require AVX2 rather than the
// AVX1 that suffices for the float-shuffle interleave kernels below. They gate on
// AVX2 explicitly and fall back to the pure-Go reference otherwise.
var hasAVX2 = cpu.X86.AVX2

// hasAVX gates interleave2AVX and deinterleave2AVX. They use only AVX1
// instructions (VUNPCKLPS / VPERM2F128 / VSHUFPS), so AVX without AVX2 is
// sufficient. This checks the CPU feature explicitly rather than relying on
// length alone, so the package is safe on the (now rare) AVX-less amd64
// baseline.
var hasAVX = cpu.X86.AVX

func interleave2I32(dst, a, b []int32) {
	if hasAVX && len(a) >= minAVXElements {
		interleave2AVX(dst, a, b)
		return
	}
	interleave2Go(dst, a, b)
}

func deinterleave2I32(a, b, src []int32) {
	if hasAVX && len(a) >= minAVXElements {
		deinterleave2AVX(a, b, src)
		return
	}
	deinterleave2Go(a, b, src)
}

//go:noescape
func interleave2AVX(dst, a, b []int32)

//go:noescape
func deinterleave2AVX(a, b, src []int32)

func addI32(dst, a, b []int32) {
	if hasAVX2 && len(dst) >= minAVXElements {
		addAVX2(dst, a, b)
		return
	}
	addGo(dst, a, b)
}

func subI32(dst, a, b []int32) {
	if hasAVX2 && len(dst) >= minAVXElements {
		subAVX2(dst, a, b)
		return
	}
	subGo(dst, a, b)
}

//go:noescape
func addAVX2(dst, a, b []int32)

//go:noescape
func subAVX2(dst, a, b []int32)

// Tier-3 thresholds: one 8-wide (256-bit) vector block each, independent
// literals rather than aliases of minAVXElements, which they happen to equal,
// so retuning the interleave kernels cannot silently move these. Both kernels
// gate on AVX2 (VPADDD/VPABSD are 256-bit integer ops) and are correct at any
// length (each falls through to a scalar tail), so these are performance cuts
// only, never a safety requirement.
const (
	minAVX2Sum = 8
	minAVX2Abs = 8
)

func sumI32(a []int32) int32 {
	if hasAVX2 && len(a) >= minAVX2Sum {
		return sumAVX2(a)
	}
	return sumGo(a)
}

func absI32(dst, a []int32) {
	if hasAVX2 && len(dst) >= minAVX2Abs {
		absAVX2(dst, a)
		return
	}
	absGo(dst, a)
}

//go:noescape
func sumAVX2(a []int32) int32

//go:noescape
func absAVX2(dst, a []int32)

// minAVX2NegWhereNeg is one 8-wide (256-bit) block, an independent literal like
// the tier-3 thresholds above. The kernel is correct at any length (it falls
// through to a scalar tail), so this is a performance cut only, never a safety
// requirement. It gates on AVX2 because VPSRAD/VPXOR/VPSUBD are 256-bit integer
// ops.
const minAVX2NegWhereNeg = 8

func negWhereNegI32(dst, mag []int32, sign []float32) {
	if hasAVX2 && len(dst) >= minAVX2NegWhereNeg {
		negWhereNegAVX2(dst, mag, sign)
		return
	}
	negWhereNegGo(dst, mag, sign)
}

//go:noescape
func negWhereNegAVX2(dst, mag []int32, sign []float32)

// minAVX2ScaleQ31 and minAVX2ScaleQ15 are one 8-wide (256-bit) block each,
// independent literals like the tier-3 thresholds above. Both kernels are correct
// at any length (each falls through to a scalar tail), so these are performance
// cuts only, never a safety requirement. They gate on AVX2 because VPMULDQ/VPSRLQ/
// VPSLLQ/VPBLENDD are 256-bit integer ops.
const (
	minAVX2ScaleQ31 = 8
	minAVX2ScaleQ15 = 8
)

func scaleQ31I32(dst, a []int32, k int32) {
	if hasAVX2 && len(dst) >= minAVX2ScaleQ31 {
		scaleQ31AVX2(dst, a, k)
		return
	}
	scaleQ31Go(dst, a, k)
}

func scaleQ15I32(dst, a []int32, k int16) {
	if hasAVX2 && len(dst) >= minAVX2ScaleQ15 {
		scaleQ15AVX2(dst, a, k)
		return
	}
	scaleQ15Go(dst, a, k)
}

//go:noescape
func scaleQ31AVX2(dst, a []int32, k int32)

//go:noescape
func scaleQ15AVX2(dst, a []int32, k int16)

// minAVX2GainQ31 is one 8-wide (256-bit) block. The kernel is correct at any length
// (it falls through to a scalar tail), so this is a performance cut only, never a
// safety requirement. It gates on AVX2 because the VPMULDQ Q31 core plus the
// VPSLLD/VPADDD/VPSRAD pre- and post-shift stages are all 256-bit integer ops.
//
// This sat at 160 until #268. The kernel loaded its two runtime shift counts into XMM
// with legacy MOVQ after the VEX gain broadcast had already dirtied the upper YMM
// state, so every call paid two AVX-SSE transition assists, MEASURED as ~80-90 ns flat
// across n = 8..128 (the earlier note blaming a post-VZEROUPPER warmup was wrong: every
// AVX2 kernel here ends in VZEROUPPER and only this one carried the cost). Loading the
// counts with VEX VMOVD instead (#268) removes both assists, and the kernel now wins
// from the first 8-wide block like sumSqShiftedQ31AVX2. MEASURED on the i7-1260P (AVX2,
// taskset P-core, 20 process rounds, benchstat medians): the AVX2 kernel beats
// gainQ31Go at every size from n=8 up (n=8: 3.5 vs 6.4 ns, 1.8x; n=16: 4.0 vs 11.3;
// n=64: 8.4 vs 46.6, 5.6x; direct before/after: n=64 fell from 98.9 to 8.4 ns), so the
// cut drops to one block, like the scale kernels and minAVX2SumSqShiftedQ31 = 8. The
// arm64 NEON path stays at minNEONGainQ31 = 4. See #268 and #251.
const minAVX2GainQ31 = 8

func gainQ31I32(dst, a []int32, gain int32, preShift, postShift int) {
	if hasAVX2 && len(dst) >= minAVX2GainQ31 {
		gainQ31AVX2(dst, a, gain, preShift, postShift)
		return
	}
	gainQ31Go(dst, a, gain, preShift, postShift)
}

//go:noescape
func gainQ31AVX2(dst, a []int32, gain int32, preShift, postShift int)

// minAVX2Butterfly is one 8-wide (256-bit) block, an independent literal like
// the tier-3 thresholds above. The kernel is correct at any length (it falls
// through to a scalar tail), so this is a performance cut only, never a safety
// requirement. It gates on AVX2 because VPADDD/VPSUBD are 256-bit integer ops.
const minAVX2Butterfly = 8

func butterflyI32(lo, hi []int32) {
	if hasAVX2 && len(lo) >= minAVX2Butterfly {
		butterflyAVX2(lo, hi)
		return
	}
	butterflyGo(lo, hi)
}

//go:noescape
func butterflyAVX2(lo, hi []int32)

// minMaxI32 dispatches the signed int32 min/max reduction. The AVX2 kernel does
// the reduction in 8-wide VPMINSD/VPMAXSD lanes with a scalar tail, so it gates
// on AVX2 and at least one full 8-element block; shorter slices use the pure-Go
// reference. res is non-empty (the public MinMax guards the empty case).
func minMaxI32(res []int32) (minVal, maxVal int32) {
	if hasAVX2 && len(res) >= minAVXElements {
		return minMaxAVX2(res)
	}
	return minMaxGo(res)
}

//go:noescape
func minMaxAVX2(res []int32) (minVal, maxVal int32)

// minAVX2MaxAbs is one 8-wide (256-bit) block, an independent literal like the
// tier-3 thresholds above. The kernel does the signed min/max reduction in
// 8-wide VPMINSD/VPMAXSD lanes with a scalar tail before combining to
// max(maxVal, -minVal), so it gates on AVX2 and at least one full 8-element
// block; shorter slices use the pure-Go reference. a is non-empty (the public
// MaxAbs guards the empty case).
const minAVX2MaxAbs = 8

func maxAbsI32(a []int32) int32 {
	if hasAVX2 && len(a) >= minAVX2MaxAbs {
		return maxAbsAVX2(a)
	}
	return maxAbsGo(a)
}

//go:noescape
func maxAbsAVX2(a []int32) int32

// minAVX2SumSqShiftedQ31 is one 8-wide (256-bit) block. The kernel is correct at
// any length (it falls through to a scalar tail), so this is a performance cut
// only, never a safety requirement. It gates on AVX2 because the VPSLLD pre-shift,
// the VPMULDQ Q31 square and the VPADDD accumulate are all 256-bit integer ops.
//
// This kernel is MEASURED to win from the first 8-wide block, so the cut stays at one
// block, matching Sum and MaxAbs. On the amd64 A/B host (i7-1260P, AVX2, taskset
// P-core) it beats sumSqShiftedQ31Go at every size from n=8 up (n=8: 2.4 vs 4.3 ns,
// 1.8x; n=16: 2.8 vs 7.7; n=64: 6.8 vs 34.6, 5x), with the Go side scaling ~4x
// steeper, so there is no small-n regime where SIMD loses. Like gainQ31AVX2 since
// #268, it loads its runtime shift count with VEX VMOVD (not legacy MOVQ), so it pays
// no AVX-SSE transition assist and has no fixed per-call cost. The arm64 NEON path
// likewise stays at minNEONSumSqShiftedQ31 = 4.
const minAVX2SumSqShiftedQ31 = 8

func sumSqShiftedQ31I32(a []int32, shift int) int32 {
	if hasAVX2 && len(a) >= minAVX2SumSqShiftedQ31 {
		return sumSqShiftedQ31AVX2(a, shift)
	}
	return sumSqShiftedQ31Go(a, shift)
}

//go:noescape
func sumSqShiftedQ31AVX2(a []int32, shift int) int32

// minAVX2FIR is one 8-wide (256-bit) output block: FIRValidQ15's AVX2 kernel
// vectorizes over 8 outputs per iteration with a scalar-output tail, so it gates
// on AVX2 and at least one full 8-output block; shorter outputs use the pure-Go
// reference. The kernel is correct at any output length via the scalar-output
// tail, so this is a performance cut only, never a safety requirement. It gates
// on AVX2 because VPMULDQ/VPSRLQ/VPSLLQ/VPBLENDD/VPADDD are 256-bit integer ops.
// len(dst) here is the number of valid outputs, or of one part of them in a long call:
// the public FIRValidQ15 sees to that.
const minAVX2FIR = 8

func firValidQ15I32(dst, x []int32, taps []int16) {
	if hasAVX2 && len(dst) >= minAVX2FIR {
		firValidQ15AVX2(dst, x, taps)
		return
	}
	firValidQ15Go(dst, x, taps)
}

//go:noescape
func firValidQ15AVX2(dst, x []int32, taps []int16)

// minAVX2SymFIR is one 8-wide (256-bit) output block: FIRSymValidQ15's AVX2
// kernel vectorizes over 8 outputs per iteration with a scalar-output tail, so it
// gates on AVX2 and at least one full 8-output block; shorter outputs use the
// pure-Go reference. The kernel is correct at any output length via the
// scalar-output tail, so this is a performance cut only, never a safety
// requirement. It gates on AVX2 because VPMULDQ/VPSRLQ/VPSLLQ/VPBLENDD/VPADDD are
// 256-bit integer ops. len(dst) here is the number of valid outputs, or of one part
// of them in a long call: the public FIRSymValidQ15 sees to that.
const minAVX2SymFIR = 8

func firSymValidQ15I32(dst, x []int32, center int16, pairs []int16) {
	if hasAVX2 && len(dst) >= minAVX2SymFIR {
		firSymValidQ15AVX2(dst, x, center, pairs)
		return
	}
	firSymValidQ15Go(dst, x, center, pairs)
}

//go:noescape
func firSymValidQ15AVX2(dst, x []int32, center int16, pairs []int16)

// minAVX2Dot and minAVX2ShiftRight are one 8-wide (256-bit) block each. Both kernels are
// correct at any length, so these are performance cuts only. A call on an i7-1260P is
// ahead of the same call with the kernels turned off at every length from 8 up.
// DotProduct takes 3.4 vs 5.4 ns at 8, 4.0 vs 5.9 at 11 and 11 vs 44 at 120, and
// ShiftRightRound 4.1 vs 7.1 at 8, 4.8 vs 6.1 at 11 and 53 vs 323 at 960.
const (
	minAVX2Dot        = 8
	minAVX2ShiftRight = 8
)

func dotI32(a, b []int32) int64 {
	if hasAVX2 && len(a) >= minAVX2Dot {
		return dotAVX2(a, b)
	}
	return dotGo(a, b)
}

func shiftRightI32(dst, a []int32, bias int32, shift int) {
	if hasAVX2 && len(dst) >= minAVX2ShiftRight {
		shiftRightAVX2(dst, a, bias, shift)
		return
	}
	shiftRightGo(dst, a, bias, shift)
}

//go:noescape
func dotAVX2(a, b []int32) int64

//go:noescape
func shiftRightAVX2(dst, a []int32, bias int32, shift int)

// minAVX2SumAbsShifted is the 4-wide block of the tail. The kernel is correct at any length, so
// this is a performance cut only.
const minAVX2SumAbsShifted = 4

func sumAbsShiftedI32(a []int32, shift int) int32 {
	if hasAVX2 && len(a) >= minAVX2SumAbsShifted {
		return sumAbsShiftedAVX2(a, shift)
	}
	return sumAbsShiftedGo(a, shift)
}

//go:noescape
func sumAbsShiftedAVX2(a []int32, shift int) int32

// minAVX2Clamp is the 8-wide block of the kernel, which writes nothing for fewer elements.
const minAVX2Clamp = 8

func clampI32(dst, a []int32, minVal, maxVal int32) {
	if hasAVX2 && len(dst) >= minAVX2Clamp {
		clampAVX2(dst, a, minVal, maxVal)
		return
	}
	clampGo(dst, a, minVal, maxVal)
}

//go:noescape
func clampAVX2(dst, a []int32, minVal, maxVal int32)

// minAVX2PCM is the 8-frame block of the kernels for PCM bytes. They store nothing for fewer
// frames, so it cannot go below 8. They take 7.1 to 12.3 ns for 8 frames on an i5-7260U, against
// 9.8 to 39.8 ns with the kernels turned off.
const minAVX2PCM = 8

func interleave2Int16LEI32(dst []byte, a, b []int32) {
	if hasAVX2 && len(a) >= minAVX2PCM {
		interleave2Int16LEAVX2(dst, a, b)
		return
	}
	interleave2Int16LEGo(dst, a, b)
}

func interleave2Int24LEI32(dst []byte, a, b []int32) {
	if hasAVX2 && len(a) >= minAVX2PCM {
		interleave2Int24LEAVX2(dst, a, b)
		return
	}
	interleave2Int24LEGo(dst, a, b)
}

//go:noescape
func interleave2Int16LEAVX2(dst []byte, a, b []int32)

//go:noescape
func interleave2Int24LEAVX2(dst []byte, a, b []int32)

// minAVX2ShiftLeft is the 4-wide step of the kernel. The kernel is correct at any length, so
// this is a performance cut only. An i5-7260U shifts 4 elements in 7.1 ns, 8 in 6.8 and 24 in
// 8.0, against 7.6, 9.6 and 20.2 ns with the kernels turned off.
const minAVX2ShiftLeft = 4

func shiftLeftI32(dst, a []int32, shift int) {
	if hasAVX2 && len(dst) >= minAVX2ShiftLeft {
		shiftLeftAVX2(dst, a, shift)
		return
	}
	shiftLeftGo(dst, a, shift)
}

//go:noescape
func shiftLeftAVX2(dst, a []int32, shift int)

func packInt16LEI32(dst []byte, a []int32) {
	if hasAVX2 && len(a) >= minAVX2PCM {
		packInt16LEAVX2(dst, a)
		return
	}
	packInt16LEGo(dst, a)
}

func packInt24LEI32(dst []byte, a []int32) {
	if hasAVX2 && len(a) >= minAVX2PCM {
		packInt24LEAVX2(dst, a)
		return
	}
	packInt24LEGo(dst, a)
}

func unpackInt16LEI32(dst []int32, src []byte) {
	if hasAVX2 && len(dst) >= minAVX2PCM {
		unpackInt16LEAVX2(dst, src)
		return
	}
	unpackInt16LEGo(dst, src)
}

func unpackInt24LEI32(dst []int32, src []byte) {
	if hasAVX2 && len(dst) >= minAVX2PCM {
		unpackInt24LEAVX2(dst, src)
		return
	}
	unpackInt24LEGo(dst, src)
}

func deinterleave2Int16LEI32(a, b []int32, src []byte) {
	if hasAVX2 && len(a) >= minAVX2PCM {
		deinterleave2Int16LEAVX2(a, b, src)
		return
	}
	deinterleave2Int16LEGo(a, b, src)
}

func deinterleave2Int24LEI32(a, b []int32, src []byte) {
	if hasAVX2 && len(a) >= minAVX2PCM {
		deinterleave2Int24LEAVX2(a, b, src)
		return
	}
	deinterleave2Int24LEGo(a, b, src)
}

//go:noescape
func packInt16LEAVX2(dst []byte, a []int32)

//go:noescape
func packInt24LEAVX2(dst []byte, a []int32)

//go:noescape
func unpackInt16LEAVX2(dst []int32, src []byte)

//go:noescape
func unpackInt24LEAVX2(dst []int32, src []byte)

//go:noescape
func deinterleave2Int16LEAVX2(a, b []int32, src []byte)

//go:noescape
func deinterleave2Int24LEAVX2(a, b []int32, src []byte)

func packInt16LESaturateI32(dst []byte, a []int32, shift int) {
	if hasAVX2 && len(a) >= minAVX2PCM {
		packInt16LESaturateAVX2(dst, a, shift)
		return
	}
	packInt16LESaturateGo(dst, a, shift)
}

func interleave2Int16LESaturateI32(dst []byte, a, b []int32, shift int) {
	if hasAVX2 && len(a) >= minAVX2PCM {
		interleave2Int16LESaturateAVX2(dst, a, b, shift)
		return
	}
	interleave2Int16LESaturateGo(dst, a, b, shift)
}

//go:noescape
func packInt16LESaturateAVX2(dst []byte, a []int32, shift int)

//go:noescape
func interleave2Int16LESaturateAVX2(dst []byte, a, b []int32, shift int)

// minAVX2Window is the 8-wide block of the kernel, which writes nothing for fewer samples, so it
// cannot go below 8. An i5-7260U takes 12.9 ns for 8 samples, against 29 ns with the kernels
// turned off.
const minAVX2Window = 8

func windowOverlapAddQ31I32(dst, a, b, w []int32) {
	if hasAVX2 && len(a) >= minAVX2Window {
		windowOverlapAddQ31AVX2(dst, a, b, w)
		return
	}
	windowOverlapAddQ31Go(dst, a, b, w)
}

//go:noescape
func windowOverlapAddQ31AVX2(dst, a, b, w []int32)
