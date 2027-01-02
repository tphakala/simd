//go:build arm64

package i16

import "github.com/tphakala/simd/cpu"

// NEON processes 8 int16 pairs (one .8H register) per iteration, and 4 to 7 pairs as
// two blocks of 4. This is a correctness floor: with fewer pairs the second block would
// start in front of the slices.
const minNEONElements = 4

// The dot kernel has an 8-wide block before its scalar tail, so it shares the
// 8-element threshold. Eight is where the kernel stops losing and starts
// winning, which is also where the short CELT bands this primitive exists for
// land.
//
// Measured kernel against Go reference, both called through the same indirect
// pointer so neither gets a call-depth advantage (that is the comparison the
// dispatch decision turns on, since dotI16 calls both directly). Below 8 the
// reference wins on both microarchitectures tested: at n=4, 1.8 vs 2.5 ns on
// Apple M and 8.3 vs 10.7 ns on Cortex-A76. At n=8 the kernel is 1.3x ahead on
// Cortex-A76 and level on Apple M. From n=10 up it wins on both, reaching 1.8x
// (Apple M) and 2.0x (Cortex-A76) by n=16.
//
// Retuning note: the committed benchmarks compare the public DotProduct against
// dotGo called directly, so they charge dispatch overhead to the SIMD side only
// and understate the kernel at small n. They measure what a caller sees, not
// what this constant should be; reproduce the numbers above before moving it.
//
// This is an independent literal rather than an alias of minNEONElements, so
// retuning the interleave kernels cannot silently move the dot threshold.
const minNEONDot = 8 // the kernel's 8-wide block, below its 16-wide body

var hasNEON = cpu.ARM64.NEON

func interleave2I16(dst, a, b []int16) {
	if hasNEON && len(a) >= minNEONElements {
		interleave2NEON(dst, a, b)
		return
	}
	interleave2Go(dst, a, b)
}

func deinterleave2I16(a, b, src []int16) {
	if hasNEON && len(a) >= minNEONElements {
		deinterleave2NEON(a, b, src)
		return
	}
	deinterleave2Go(a, b, src)
}

// XCorr vectorizes once x is long enough for the vector width to pay for the
// kernel call. Below that the Go path runs, which reuses each x load across four
// lags just as the kernel does.
//
// At x=4, the kernel's narrowest block, and 8 lags, the public XCorr takes 29 ns on
// Cortex-A76, against 43 in Go. The committed benchmarks start at x=25 and do not
// cover this. It is a correctness floor too: for fewer samples the kernel gives zeros.
const minNEONXCorr = 4

// The block loop is inlined here rather than shared with amd64 through a driver
// taking the kernel as a parameter: an indirect call defeats escape analysis
// and forces every caller of XCorr to heap-allocate. See xcorrWindow in
// i16_go.go. TestXCorr_AllocFree catches it if that refactor returns.
func xcorrI16(dst []int32, x, y []int16) {
	// With fewer lags than a block and fewer samples than minNEONDot no kernel would run, and
	// xcorrGo gets to dotGo faster.
	if !hasNEON || len(x) < minNEONXCorr || len(x) < minNEONDot && len(dst) < xcorrLagBlock {
		xcorrGo(dst, x, y)
		return
	}
	m := xcorrLags(dst, x, y)
	if (m-xcorrLagBlock)*len(x) > xcorrMaxProducts {
		xcorrLong(dst, x, y)
		return
	}
	k := 0
	for ; k+xcorrLagBlock <= m; k += xcorrLagBlock {
		xcorr4NEON(dst[k:k+xcorrLagBlock], x, xcorrWindow(x, y, k))
	}
	// Remainder lags, as dotI16 computes them, but without a call in between.
	for ; k < m; k++ {
		if len(x) >= minNEONDot {
			dst[k] = dotNEON(x, y[k:k+len(x)])
		} else {
			dst[k] = dotGo(x, y[k:k+len(x)])
		}
	}
}

func dotI16(a, b []int16) int32 {
	if hasNEON && min(len(a), len(b)) >= minNEONDot {
		return dotNEON(a, b)
	}
	return dotGo(a, b)
}

// Tier-3 thresholds. Like minNEONDot they are independent literals rather than
// aliases of minNEONElements, so retuning one op can never silently move another's
// cut. sumNEON is correct at any length, so minNEONSum is a performance cut only.
// The others are correctness floors: the last block of a kernel ends with the last
// element, so with fewer elements it would read or write in front of the slice.
// That block has 4 elements in mulQ15NEON, absNEON and maxAbsNEON, and 8 in
// minMaxNEON.
const (
	minNEONMulQ15 = 4
	minNEONAbs    = 4
	minNEONMaxAbs = 4
	minNEONSum    = 8
	minNEONMinMax = 8
)

func mulQ15I16(dst, a, b []int16) {
	if hasNEON && len(dst) >= minNEONMulQ15 {
		mulQ15NEON(dst, a, b)
		return
	}
	mulQ15Go(dst, a, b)
}

func absI16(dst, a []int16) {
	if hasNEON && len(dst) >= minNEONAbs {
		absNEON(dst, a)
		return
	}
	absGo(dst, a)
}

func maxAbsI16(a []int16) int {
	if hasNEON && len(a) >= minNEONMaxAbs {
		return maxAbsNEON(a)
	}
	return maxAbsGo(a)
}

func sumI16(a []int16) int32 {
	if hasNEON && len(a) >= minNEONSum {
		return sumNEON(a)
	}
	return sumGo(a)
}

func minMaxI16(a []int16) (minVal, maxVal int16) {
	if hasNEON && len(a) >= minNEONMinMax {
		return minMaxNEON(a)
	}
	return minMaxGo(a)
}

//go:noescape
func sumNEON(a []int16) int32

//go:noescape
func minMaxNEON(a []int16) (minVal, maxVal int16)

//go:noescape
func mulQ15NEON(dst, a, b []int16)

//go:noescape
func absNEON(dst, a []int16)

//go:noescape
func maxAbsNEON(a []int16) int

//go:noescape
func dotNEON(a, b []int16) int32

//go:noescape
func xcorr4NEON(dst []int32, x, y []int16)

//go:noescape
func interleave2NEON(dst, a, b []int16)

//go:noescape
func deinterleave2NEON(a, b, src []int16)

// minNEONDotShifted is the kernel's 8-wide block, between its 16-wide body and a 4-wide
// block. The kernel is correct at any length, so this is a performance cut only. A
// DotProductShifted call on a Cortex-A76 is ahead of the same call with the kernels
// turned off at every length from 8 up: 14.6 vs 19.2 ns at 8, 15.1 vs 24.6 at 12 and 104 vs 790 at 480.
const minNEONDotShifted = 8

func dotShiftedI16(a, b []int16, shift int) int32 {
	if hasNEON && len(a) >= minNEONDotShifted {
		return dotShiftedNEON(a, b, shift)
	}
	return dotShiftedGo(a, b, shift)
}

//go:noescape
func dotShiftedNEON(a, b []int16, shift int) int32
