//go:build amd64

package f64

import (
	"math"
	"unsafe"

	"github.com/tphakala/simd/cpu"
)

// Minimum number of float64 elements required for SIMD operations.
// AVX processes 4 float64 values per 256-bit register.
// AVX-512 processes 8 float64 values per 512-bit register.
const (
	minAVXElements    = 4
	minAVX512Elements = 8
)

// minSIMDElements is set at init time based on which SIMD implementation is selected.
// Used by min64/max64 to determine when to fall back to scalar code.
var minSIMDElements = minAVXElements

// hasAVX2 gates the real-FFT unpack and power kernels, which need VPERMPD (AVX2). They
// use a direct dispatch rather than the init-time function pointers below.
var hasAVX2 = cpu.X86.AVX2

// Function pointer types for SIMD operations
type (
	dotProductFunc          func(a, b []float64) float64
	binaryOpFunc            func(dst, a, b []float64)
	scaleFunc               func(dst, a []float64, s float64)
	unaryOpFunc             func(dst, a []float64)
	reduceFunc              func(a []float64) float64
	fmaFunc                 func(dst, a, b, c []float64)
	clampFunc               func(dst, a []float64, minVal, maxVal float64)
	affineFunc              func(dst, a []float64, alpha, beta float64)
	varianceFunc            func(a []float64, mean float64) float64
	euclideanDistanceFunc   func(a, b []float64) float64
	interleave2Func         func(dst, a, b []float64)
	deinterleave2Func       func(a, b, src []float64)
	addScaledFunc           func(dst []float64, alpha float64, s []float64)
	convolveDecimateFunc    func(dst, signal, kernel []float64, factor, phase int)
	convolveValidMaxAbsFunc func(signal, kernel []float64) float64
)

// Function pointers - assigned at init time based on CPU features
var (
	dotProductImpl          dotProductFunc
	addImpl                 binaryOpFunc
	subImpl                 binaryOpFunc
	mulImpl                 binaryOpFunc
	divImpl                 binaryOpFunc
	scaleImpl               scaleFunc
	addScalarImpl           scaleFunc
	sumImpl                 reduceFunc
	minImpl                 reduceFunc
	maxImpl                 reduceFunc
	maxAbsImpl              reduceFunc
	absImpl                 unaryOpFunc
	negImpl                 unaryOpFunc
	sqrtImpl                unaryOpFunc
	reciprocalImpl          unaryOpFunc
	roundImpl               unaryOpFunc
	fmaImpl                 fmaFunc
	clampImpl               clampFunc
	affineImpl              affineFunc
	varianceImpl            varianceFunc
	euclideanDistanceImpl   euclideanDistanceFunc
	interleave2Impl         interleave2Func
	deinterleave2Impl       deinterleave2Func
	addScaledImpl           addScaledFunc
	convolveDecimateImpl    convolveDecimateFunc
	convolveValidMaxAbsImpl convolveValidMaxAbsFunc
)

func init() {
	bindHostTier()
}

// bindHostTier assigns the dispatch tier the host's CPU features select. init
// calls it, and a test that calls a tier function directly registers
// t.Cleanup(bindHostTier) to put the host's tier back (aliastest.ForTiers
// registers its own rebind). It reads cpu.X86 when called, so a test that also
// changes a cpu flag must register t.Cleanup(bindHostTier) before the cleanup
// that restores the flag: cleanups run last in, first out.
func bindHostTier() {
	// Select optimal implementation based on CPU features.
	// Priority: AVX-512 > AVX+FMA > AVX (no FMA) > SSE2 > Go
	switch {
	case cpu.X86.AVX512F && cpu.X86.AVX512VL:
		initAVX512()
	case cpu.X86.AVX && cpu.X86.FMA:
		initAVX()
	case cpu.X86.AVX:
		initAVXNoFMA()
	case cpu.X86.SSE2:
		initSSE2()
	default:
		initGo()
	}
}

func initAVX512() {
	butterflyStageTier = stageTierAVX
	minSIMDElements = minAVX512Elements
	dotProductImpl = dotProductAVX512
	addImpl = addAVX512
	subImpl = subAVX512
	mulImpl = mulAVX512
	divImpl = divAVX512
	scaleImpl = scaleAVX512
	addScalarImpl = addScalarAVX512
	sumImpl = sumAVX512
	minImpl = minAVX512
	maxImpl = maxAVX512
	maxAbsImpl = maxAbsAVX
	absImpl = absAVX512
	negImpl = negAVX512
	sqrtImpl = sqrtAVX512
	reciprocalImpl = reciprocalAVX512
	roundImpl = roundAVX
	fmaImpl = fmaAVX512
	clampImpl = clampAVX512
	affineImpl = affineAVX512
	varianceImpl = varianceAVX512
	euclideanDistanceImpl = euclideanDistanceAVX512
	interleave2Impl = interleave2AVX
	deinterleave2Impl = deinterleave2AVX
	addScaledImpl = addScaledAVX512
	convolveDecimateImpl = convolveDecimateAVX512
	// AVX-512 keeps the Go-level fusion over the 8-wide dotProductAVX512: the fused
	// kernel is 4-wide (AVX2) and its dot summation order would diverge from
	// ConvolveValid here. A dedicated 8-wide fused kernel needs AVX-512 hardware to
	// validate (none available; see #138), so the AVX-512 tier forgoes the fused
	// speedup but stays bit-identical to ConvolveValid.
	convolveValidMaxAbsImpl = convolveValidMaxAbsGo
}

func initAVX() {
	butterflyStageTier = stageTierAVX
	minSIMDElements = minAVXElements
	dotProductImpl = dotProductAVX
	addImpl = addAVX
	subImpl = subAVX
	mulImpl = mulAVX
	divImpl = divAVX
	scaleImpl = scaleAVX
	addScalarImpl = addScalarAVX
	sumImpl = sumAVX
	minImpl = minAVX
	maxImpl = maxAVX
	maxAbsImpl = maxAbsAVX
	absImpl = absAVX
	negImpl = negAVX
	sqrtImpl = sqrtAVX
	reciprocalImpl = reciprocalAVX
	roundImpl = roundAVX
	fmaImpl = fmaAVX
	clampImpl = clampAVX
	affineImpl = affineAVX
	varianceImpl = varianceAVX
	euclideanDistanceImpl = euclideanDistanceAVX
	interleave2Impl = interleave2AVX
	deinterleave2Impl = deinterleave2AVX
	addScaledImpl = addScaledAVX
	convolveDecimateImpl = convolveDecimateAVX
	convolveValidMaxAbsImpl = convolveValidMaxAbsAVX
}

// initAVXNoFMA runs on AVX-capable CPUs that lack FMA (rare but possible:
// some early Sandy/Ivy Bridge generations, certain Atom/Pentium SKUs).
// AVX kernels that don't depend on FMA stay on AVX paths; FMA-dependent kernels
// fall back to SSE2 variants which use scalar/SSE multiply-add sequences.
func initAVXNoFMA() {
	butterflyStageTier = stageTierAVX
	minSIMDElements = minAVXElements
	dotProductImpl = dotProductSSE2
	addImpl = addAVX
	subImpl = subAVX
	mulImpl = mulAVX
	divImpl = divAVX
	scaleImpl = scaleAVX
	addScalarImpl = addScalarAVX
	sumImpl = sumAVX
	minImpl = minAVX
	maxImpl = maxAVX
	maxAbsImpl = maxAbsAVX
	absImpl = absAVX
	negImpl = negAVX
	sqrtImpl = sqrtAVX
	reciprocalImpl = reciprocalAVX
	roundImpl = roundAVX
	fmaImpl = fmaSSE2
	clampImpl = clampAVX
	affineImpl = affineAVX
	varianceImpl = varianceSSE2
	euclideanDistanceImpl = euclideanDistanceSSE2
	interleave2Impl = interleave2AVX
	deinterleave2Impl = deinterleave2AVX
	addScaledImpl = addScaledSSE2
	convolveDecimateImpl = convolveDecimateSSE2
	convolveValidMaxAbsImpl = convolveValidMaxAbsSSE2
}

func initSSE2() {
	butterflyStageTier = stageTierSSE2
	minSIMDElements = minAVXElements
	dotProductImpl = dotProductSSE2
	addImpl = addSSE2
	subImpl = subSSE2
	mulImpl = mulSSE2
	divImpl = divSSE2
	scaleImpl = scaleSSE2
	addScalarImpl = addScalarSSE2
	sumImpl = sumSSE2
	minImpl = minSSE2
	maxImpl = maxSSE2
	maxAbsImpl = maxAbsSSE2
	absImpl = absSSE2
	negImpl = negSSE2
	sqrtImpl = sqrtSSE2
	reciprocalImpl = reciprocalSSE2
	roundImpl = round64Go
	fmaImpl = fmaSSE2
	clampImpl = clampSSE2
	affineImpl = affineSSE2
	varianceImpl = varianceSSE2
	euclideanDistanceImpl = euclideanDistanceSSE2
	interleave2Impl = interleave2SSE2
	deinterleave2Impl = deinterleave2SSE2
	addScaledImpl = addScaledSSE2
	convolveDecimateImpl = convolveDecimateSSE2
	convolveValidMaxAbsImpl = convolveValidMaxAbsSSE2
}

func initGo() {
	butterflyStageTier = stageTierGo
	minSIMDElements = minAVXElements
	dotProductImpl = dotProductGo
	addImpl = addGo
	subImpl = subGo
	mulImpl = mulGo
	divImpl = divGo
	scaleImpl = scaleGo
	addScalarImpl = addScalarGo
	sumImpl = sumGo
	minImpl = minGo
	maxImpl = maxGo
	maxAbsImpl = maxAbsGo
	absImpl = absGo
	negImpl = negGo
	sqrtImpl = sqrt64Go
	reciprocalImpl = reciprocal64Go
	roundImpl = round64Go
	fmaImpl = fmaGo
	clampImpl = clampGo
	affineImpl = affineGo
	varianceImpl = variance64Go
	euclideanDistanceImpl = euclideanDistance64Go
	interleave2Impl = interleave2Go
	deinterleave2Impl = deinterleave2Go
	addScaledImpl = addScaledGo64
	convolveDecimateImpl = convolveDecimate64Go
	convolveValidMaxAbsImpl = convolveValidMaxAbsGo
}

// Dispatch functions - call function pointers (zero overhead after init)

func dotProduct(a, b []float64) float64 {
	return dotProductImpl(a, b)
}

func add(dst, a, b []float64) {
	addImpl(dst, a, b)
}

func sub(dst, a, b []float64) {
	subImpl(dst, a, b)
}

func mul(dst, a, b []float64) {
	mulImpl(dst, a, b)
}

func div(dst, a, b []float64) {
	divImpl(dst, a, b)
}

func scale(dst, a []float64, s float64) {
	scaleImpl(dst, a, s)
}

func addScalar(dst, a []float64, s float64) {
	addScalarImpl(dst, a, s)
}

func affine64(dst, a []float64, alpha, beta float64) {
	affineImpl(dst, a, alpha, beta)
}

//go:noescape
func affineAVX(dst, a []float64, alpha, beta float64)

//go:noescape
func affineAVX512(dst, a []float64, alpha, beta float64)

//go:noescape
func affineSSE2(dst, a []float64, alpha, beta float64)

func subFromScalar64(dst, a []float64, s float64) {
	// Compose using already-dispatched primitives: (s - a) == (-a) + s.
	// Each step is internally vectorized or falls back to Go via the global impl
	// pointers, so this works on every supported CPU without an extra guard.
	neg64(dst, a)
	addScalar(dst, dst, s)
}

func sum(a []float64) float64 {
	return sumImpl(a)
}

func min64(a []float64) float64 {
	// AVX/AVX-512 requires at least 4/8 elements for initial vector load
	// Fall back to Go for small slices to avoid reading beyond bounds
	if len(a) < minSIMDElements {
		return minGo(a)
	}
	return minImpl(a)
}

func max64(a []float64) float64 {
	// AVX/AVX-512 requires at least 4/8 elements for initial vector load
	// Fall back to Go for small slices to avoid reading beyond bounds
	if len(a) < minSIMDElements {
		return maxGo(a)
	}
	return maxImpl(a)
}

func maxAbs64(a []float64) float64 {
	// The SIMD kernels do a full-width initial vector load; fall back to Go for
	// small slices to avoid reading beyond bounds (mirrors min64/max64).
	if len(a) < minSIMDElements {
		return maxAbsGo(a)
	}
	return maxAbsImpl(a)
}

func abs64(dst, a []float64) {
	absImpl(dst, a)
}

func neg64(dst, a []float64) {
	negImpl(dst, a)
}

func fma64(dst, a, b, c []float64) {
	fmaImpl(dst, a, b, c)
}

func clamp64(dst, a []float64, minVal, maxVal float64) {
	clampImpl(dst, a, minVal, maxVal)
}

func round64(dst, src []float64) {
	roundImpl(dst, src)
}

func sqrt64(dst, a []float64) {
	sqrtImpl(dst, a)
}

func reciprocal64(dst, a []float64) {
	reciprocalImpl(dst, a)
}

func variance64(a []float64, mean float64) float64 {
	return varianceImpl(a, mean)
}

func euclideanDistance64(a, b []float64) float64 {
	return euclideanDistanceImpl(a, b)
}

func cumulativeSum64(dst, a []float64) {
	// CumulativeSum is inherently sequential
	cumulativeSum64Go(dst, a)
}

func dotProductBatch64(results []float64, rows [][]float64, vec []float64) {
	vecLen := len(vec)
	if vecLen == 0 {
		for i := range rows {
			results[i] = 0
		}
		return
	}
	switch {
	case cpu.X86.AVX512F && cpu.X86.AVX512VL && len(rows) >= 4 && vecLen >= minAVX512Elements:
		dotProductBatchKernel(true, results, rows, vec, vecLen)
	case cpu.X86.AVX && cpu.X86.FMA && len(rows) >= 4 && vecLen >= minAVXElements:
		dotProductBatchKernel(false, results, rows, vec, vecLen)
	default:
		for i, row := range rows {
			n := min(len(row), vecLen)
			if n == 0 {
				results[i] = 0
				continue
			}
			results[i] = dotProduct(row[:n], vec[:n])
		}
	}
}

// dotProductBatchKernel scores rows against vec in groups of four, keeping the
// query vector resident across each group via dotProduct4AVX/dotProduct4AVX512
// instead of reloading it per row. Rows shorter than vecLen (and any tail past
// the last full group of four) fall back to the per-row dotProduct, so results
// stay anchored to the scalar contract regardless of row shape.
func dotProductBatchKernel(useAVX512 bool, results []float64, rows [][]float64, vec []float64, vecLen int) {
	i := 0
	for i+3 < len(rows) {
		row0, row1, row2, row3 := rows[i], rows[i+1], rows[i+2], rows[i+3]
		if len(row0) >= vecLen && len(row1) >= vecLen && len(row2) >= vecLen && len(row3) >= vecLen {
			res := (*float64)(unsafe.Pointer(&results[i]))
			r0 := (*float64)(unsafe.Pointer(&row0[0]))
			r1 := (*float64)(unsafe.Pointer(&row1[0]))
			r2 := (*float64)(unsafe.Pointer(&row2[0]))
			r3 := (*float64)(unsafe.Pointer(&row3[0]))
			q := (*float64)(unsafe.Pointer(&vec[0]))
			if useAVX512 {
				dotProduct4AVX512(res, r0, r1, r2, r3, q, vecLen)
			} else {
				dotProduct4AVX(res, r0, r1, r2, r3, q, vecLen)
			}
			i += 4
			continue
		}
		for j := range 4 {
			row := rows[i+j]
			n := min(len(row), vecLen)
			if n == 0 {
				results[i+j] = 0
			} else {
				results[i+j] = dotProduct(row[:n], vec[:n])
			}
		}
		i += 4
	}
	for ; i < len(rows); i++ {
		row := rows[i]
		n := min(len(row), vecLen)
		if n == 0 {
			results[i] = 0
		} else {
			results[i] = dotProduct(row[:n], vec[:n])
		}
	}
}

const (
	// minAutocorrAVX is the shortest x for the Autocorrelate kernels: below it the Go
	// loops are faster.
	minAutocorrAVX = 8

	autocorrLags4  = 4  // lags in one autocorrStep4AVX pass
	autocorrLags16 = 16 // lags in one autocorrStep16AVX pass
)

func autocorrelate64(autoc, x []float64) {
	if cpu.X86.AVX && len(x) >= minAutocorrAVX {
		autocorrelateAVX(autoc, x)
		return
	}
	autocorrelateGo(autoc, x)
}

// autocorrelateAVX makes one pass over x per 16 lags, and a 4-lag pass if at most 4
// lags are left. A pass for the lags from base on is the correlation of y = x[base:]
// with x at lags 0..15. The four chains of additions in a 16-lag pass overlap, so it costs
// far less than four 4-lag passes. The 4-lag pass has the cheaper start.
func autocorrelateAVX(autoc, x []float64) {
	for base := 0; base < len(autoc); base += autocorrLags16 {
		out := autoc[base:]
		if base >= len(x) {
			clear(out) // empty sums
			return
		}
		y := x[base:]
		if len(out) <= autocorrLags4 && len(y) >= autocorrLags4 {
			autocorrPass4AVX(out, x, y)
			return
		}
		autocorrPass16AVX(out[:min(autocorrLags16, len(out))], x, y)
	}
}

// autocorrPass4AVX writes the first len(out) <= 4 lags of y against x. It needs
// len(y) >= 4.
func autocorrPass4AVX(out, x, y []float64) {
	const h = autocorrLags4 - 1
	acc := autocorrHead4(x, y)
	autocorrStep4AVX(&acc[0], &y[h], &x[0], len(y)-h)
	for lag := range out {
		out[lag] = acc[(h-lag)&h]
	}
}

// autocorrPass16AVX writes the first len(out) <= 16 lags of y against x. The first 15
// samples of y have no partner in x at the higher lags, so they run on a copy of x with
// 15 zeros in front: a product with a zero leaves the sum at +0.0. Only an infinity or a
// NaN times a zero does not. Every zero product of a sample also goes to lag 15, so that
// sum is then NaN, and the Go loop computes these 15 samples again.
func autocorrPass16AVX(out, x, y []float64) {
	const h = autocorrLags16 - 1
	var acc [autocorrLags16]float64 // acc[h-lag]
	var head [2 * h]float64
	copy(head[h:], x)
	n := min(len(y), h)
	autocorrStep16AVX(&acc[0], &y[0], &head[0], n)
	if acc[0] != 0 {
		autocorrHeadGo(acc[:], x, y[:n])
	}
	if len(y) > h {
		autocorrStep16AVX(&acc[0], &y[h], &x[0], len(y)-h)
	}
	for lag := range out {
		out[lag] = acc[(h-lag)&h]
	}
}

func convolveValid64(dst, signal, kernel []float64) {
	kLen := len(kernel)
	for i := range dst {
		dst[i] = dotProduct(signal[i:i+kLen], kernel)
	}
}

func convolveDecimate64(dst, signal, kernel []float64, factor, phase int) {
	convolveDecimateImpl(dst, signal, kernel, factor, phase)
}

func convolveValidMaxAbs64(signal, kernel []float64) float64 {
	return convolveValidMaxAbsImpl(signal, kernel)
}

func accumulateAdd64(dst, src []float64) {
	// AccumulateAdd is dst += src, which is the same as add(dst, dst, src)
	addImpl(dst, dst, src)
}

func interleave2_64(dst, a, b []float64) {
	// Need at least 2 pairs for SIMD to be worthwhile (AVX processes 4 at a time)
	if len(a) >= minAVXElements {
		interleave2Impl(dst, a, b)
		return
	}
	interleave2Go(dst, a, b)
}

func deinterleave2_64(a, b, src []float64) {
	// Need at least 2 pairs for SIMD to be worthwhile
	if len(a) >= minAVXElements {
		deinterleave2Impl(a, b, src)
		return
	}
	deinterleave2Go(a, b, src)
}

// interleaveN64 interleaves nc = len(srcs) planar streams into dst. N == 2
// reuses the existing Interleave2 SIMD; other small N use shuffle-based
// transposes (added incrementally); the rest fall back to the generic Go path.
// Stream counts with dedicated AMD64 SIMD interleave/deinterleave kernels (the
// 2-stream path reuses interleave2Channels). Every f64 YMM kernel (N=3, N=4,
// N=8) processes interleaveBlockFrames frames per block because a YMM holds 4
// float64; interleaveBlockMask aligns a frame count down to a whole block and
// the caller handles the tail.
const (
	interleave3Streams = 3
	interleave4Streams = 4
	interleave6Streams = 6
	interleave8Streams = 8

	interleaveBlockFrames = 4
	interleaveBlockMask   = interleaveBlockFrames - 1
)

func interleaveN64(dst []float64, srcs [][]float64, n int) {
	switch len(srcs) {
	case interleave2Channels:
		interleave2_64(dst[:n*interleave2Channels], srcs[0][:n], srcs[1][:n])
	case interleave3Streams:
		if cpu.X86.AVX2 && n >= interleaveBlockFrames {
			blk := n &^ interleaveBlockMask
			interleave3AVX(dst, srcs[0], srcs[1], srcs[2], blk)
			interleaveNTailGo(dst, srcs, blk, n)
			return
		}
		interleaveNGo(dst, srcs, n)
	case interleave4Streams:
		if cpu.X86.AVX && n >= interleaveBlockFrames {
			blk := n &^ interleaveBlockMask
			interleave4AVX(dst, srcs[0], srcs[1], srcs[2], srcs[3], blk)
			interleaveNTailGo(dst, srcs, blk, n)
			return
		}
		interleaveNGo(dst, srcs, n)
	case interleave6Streams:
		if cpu.X86.AVX2 && n >= interleaveBlockFrames {
			blk := n &^ interleaveBlockMask
			interleave6AVX(dst, srcs[0], srcs[1], srcs[2], srcs[3], srcs[4], srcs[5], blk)
			interleaveNTailGo(dst, srcs, blk, n)
			return
		}
		interleaveNGo(dst, srcs, n)
	case interleave8Streams:
		if cpu.X86.AVX && n >= interleaveBlockFrames {
			blk := n &^ interleaveBlockMask
			interleave8AVX(dst, srcs, blk)
			interleaveNTailGo(dst, srcs, blk, n)
			return
		}
		interleaveNGo(dst, srcs, n)
	default:
		interleaveNGo(dst, srcs, n)
	}
}

// interleaveNTailGo writes the trailing frames [from, n) of an N-stream
// interleave that an asm kernel left after processing whole SIMD blocks,
// allocation-free.
func interleaveNTailGo(dst []float64, srcs [][]float64, from, n int) {
	nc := len(srcs)
	for i := from; i < n; i++ {
		base := i * nc
		for c := range nc {
			dst[base+c] = srcs[c][i]
		}
	}
}

// deinterleaveNTailGo writes the trailing frames [from, n) of an N-stream
// deinterleave, allocation-free.
func deinterleaveNTailGo(dsts [][]float64, src []float64, from, n int) {
	nc := len(dsts)
	for i := from; i < n; i++ {
		base := i * nc
		for c := range nc {
			dsts[c][i] = src[base+c]
		}
	}
}

// deinterleaveN64 splits src into nc = len(dsts) planar streams. N == 2 reuses
// the existing Deinterleave2 SIMD; the rest fall back to the generic Go path.
func deinterleaveN64(dsts [][]float64, src []float64, n int) {
	switch len(dsts) {
	case interleave2Channels:
		deinterleave2_64(dsts[0][:n], dsts[1][:n], src[:n*interleave2Channels])
	case interleave3Streams:
		if cpu.X86.AVX2 && n >= interleaveBlockFrames {
			blk := n &^ interleaveBlockMask
			deinterleave3AVX(dsts[0], dsts[1], dsts[2], src, blk)
			deinterleaveNTailGo(dsts, src, blk, n)
			return
		}
		deinterleaveNGo(dsts, src, n)
	case interleave4Streams:
		if cpu.X86.AVX && n >= interleaveBlockFrames {
			blk := n &^ interleaveBlockMask
			deinterleave4AVX(dsts[0], dsts[1], dsts[2], dsts[3], src, blk)
			deinterleaveNTailGo(dsts, src, blk, n)
			return
		}
		deinterleaveNGo(dsts, src, n)
	case interleave6Streams:
		if cpu.X86.AVX2 && n >= interleaveBlockFrames {
			blk := n &^ interleaveBlockMask
			deinterleave6AVX(dsts[0], dsts[1], dsts[2], dsts[3], dsts[4], dsts[5], src, blk)
			deinterleaveNTailGo(dsts, src, blk, n)
			return
		}
		deinterleaveNGo(dsts, src, n)
	case interleave8Streams:
		if cpu.X86.AVX && n >= interleaveBlockFrames {
			blk := n &^ interleaveBlockMask
			deinterleave8AVX(dsts, src, blk)
			deinterleaveNTailGo(dsts, src, blk, n)
			return
		}
		deinterleaveNGo(dsts, src, n)
	default:
		deinterleaveNGo(dsts, src, n)
	}
}

func convolveValidMulti64(dsts [][]float64, signal []float64, kernels [][]float64, n, _ int) {
	// Kernel-major loop order: each kernel stays hot in cache for entire signal pass
	for k, kernel := range kernels {
		convolveValid64(dsts[k][:n], signal, kernel)
	}
}

func minIdx64(a []float64) int {
	return minIdxGo64(a)
}

func maxIdx64(a []float64) int {
	return maxIdxGo64(a)
}

func addScaled64(dst []float64, alpha float64, s []float64) {
	addScaledImpl(dst, alpha, s)
}

func cubicInterpDot64(hist, a, b, c, d []float64, x float64) float64 {
	// Use AVX+FMA if available and have enough elements
	if cpu.X86.AVX && cpu.X86.FMA && len(hist) >= minAVXElements {
		return cubicInterpDotAVX(hist, a, b, c, d, x)
	}
	return cubicInterpDotGo(hist, a, b, c, d, x)
}

func butterflyComplex64(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm []float64) {
	// Use AVX+FMA if available and have at least one full 4-wide vector.
	if cpu.X86.AVX && cpu.X86.FMA && len(upperRe) >= minAVXElements {
		butterflyComplexAVX(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm)
		return
	}
	butterflyComplex64Go(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm)
}

// Stage kernel tiers, selected by the init* tier functions through
// butterflyStageTier.
const (
	stageTierGo = iota
	stageTierSSE2
	stageTierAVX
)

// butterflyStageTier selects the radix-2 stage kernel. The init* tier functions
// set it, so forTiers can force a tier without a function pointer: a func value
// defeats //go:noescape, and every caller's local arrays would then escape to the
// heap (measured: 2 allocs per call with a caller-local [64]float64 pair).
var butterflyStageTier int

func butterflyComplexStage64(re, im []float64, span, blocks int, twRe, twIm []float64) {
	// Every path computes the same bits (see ButterflyComplexStage), so the
	// threshold below is about call overhead only, never about which result a
	// shape gets. A stage carrying fewer than minAVXElements butterflies goes to Go
	// regardless of its span; the kernels are correct below it too, and see #206
	// for relaxing it.
	//
	// The AVX kernel is correct for every span: across j when span fills a 4-wide
	// YMM, across blocks for span 1 and 2. span == 3 fills neither and runs through
	// the kernel's scalar tail, which still beats the Go fallback because the
	// kernel absorbs the whole block loop into one call. It needs AVX alone: it no
	// longer fuses, so there is no FMA conjunct, and no AVX2 anywhere. The
	// block-axis paths shuffle with VUNPCKLPD/VUNPCKHPD and VPERM2F128 and splat
	// their twiddles with the memory-source forms of VBROADCASTSD and VBROADCASTF128.
	// The register-source VBROADCASTSD would be AVX2, which is the trap #196/#197
	// swept for; see the realFFTUnpack64 comment below. CPUs without AVX take the
	// SSE2 kernel.
	//
	// These are direct calls on purpose, not a function pointer: a func value
	// defeats //go:noescape and makes callers' local arrays escape. The AVX case
	// tests cpu.X86.AVX itself, besides the tier, because the asmcheck AVX guard
	// analysis reads the dispatch condition and cannot see that only AVX tiers
	// set the tier variable.
	switch {
	case blocks*span < minAVXElements:
		butterflyComplexStage64Go(re, im, span, blocks, twRe, twIm)
	case cpu.X86.AVX && butterflyStageTier == stageTierAVX:
		butterflyComplexStageAVX(re, im, span, blocks, twRe, twIm)
	case butterflyStageTier >= stageTierSSE2:
		butterflyComplexStageSSE2(re, im, span, blocks, twRe, twIm)
	default:
		butterflyComplexStage64Go(re, im, span, blocks, twRe, twIm)
	}
}

func butterflyComplexStage4x64(re, im []float64, span, blocks int,
	tw1Re, tw1Im, tw2Re, tw2Im, tw3Re, tw3Im []float64) {
	// butterflyComplexStage4AVX handles every span: across j when span fills a
	// 4-wide YMM (spans 2 and 3 run its scalar tail), across blocks for span 1.
	//
	// AVX+FMA is the whole requirement, no AVX2: the span-1 block-axis path
	// transposes a 4x4 float64 tile with VUNPCKLPD/VUNPCKHPD and VPERM2F128 and
	// splats its twiddles with the memory-source form of VBROADCASTSD, and the
	// complex multiplies use VFMADD231PD. The register-source VBROADCASTSD would be
	// AVX2, the trap #196/#197 swept for.
	//
	// The guard is about total work, not span: a stage carrying fewer than
	// minAVXElements radix-4 groups goes to Go regardless of its span, matching the
	// radix-2 stage above.
	if cpu.X86.AVX && cpu.X86.FMA && blocks*span >= minAVXElements {
		butterflyComplexStage4AVX(re, im, span, blocks, tw1Re, tw1Im, tw2Re, tw2Im, tw3Re, tw3Im)
		return
	}
	butterflyComplexStage4x64Go(re, im, span, blocks, tw1Re, tw1Im, tw2Re, tw2Im, tw3Re, tw3Im)
}

func realFFTUnpack64(outRe, outIm, zRe, zIm, twRe, twIm []float64, n int) {
	// realFFTUnpackAVX needs AVX2, not just AVX+FMA: the reversed load uses VPERMPD
	// and the constants use register-source VBROADCASTSD plus VPCMPEQD/VPSLLQ on
	// YMM, all AVX2-only. Gating on plain AVX would let an AVX1+FMA part (e.g. AMD
	// Piledriver) reach it and SIGILL.
	// n > minAVXElements means n >= 5, so (n-1) >= 4 = one full 4-wide AVX pass.
	if hasAVX2 && cpu.X86.FMA && n > minAVXElements {
		realFFTUnpackAVX(outRe, outIm, zRe, zIm, twRe, twIm, n)
		return
	}
	realFFTUnpack64Go(outRe, outIm, zRe, zIm, twRe, twIm, n)
}

func realFFTPower64(dst, zRe, zIm, twRe, twIm []float64, n int) {
	// realFFTPowerAVX shares realFFTUnpackAVX's reversed mirror load (VPERMPD plus
	// register-source constants), so it needs AVX2, not just AVX+FMA, for the same
	// reason; see the realFFTUnpack64 comment above. It also uses VFMADD for both
	// the odd term and the fused magnitude-squared, so cpu.X86.FMA is required.
	// n > minAVXElements means n >= 5, so (n-1) >= 4 = one full 4-wide AVX pass.
	if hasAVX2 && cpu.X86.FMA && n > minAVXElements {
		realFFTPowerAVX(dst, zRe, zIm, twRe, twIm, n)
		return
	}
	realFFTPower64Go(dst, zRe, zIm, twRe, twIm, n)
}

func sigmoid64(dst, src []float64) {
	// Requires AVX2: sigmoidAVX reconstructs 2^k with 256-bit YMM integer ops
	// (VCVTTPD2DQ/VPMOVSXDQ/VPSLLQ/VPADDQ) that do not exist on AVX1-only CPUs.
	// Gating on plain AVX would let AVX1 parts reach an AVX2-only kernel and
	// fault with SIGILL (same fix class as the f32 sigmoid32/tanh32 gating).
	// FMA is not used here, so AVX2 alone is the correct guard; AVX1-only CPUs
	// fall back to the accurate Go path.
	if cpu.X86.AVX2 && len(dst) >= minAVXElements {
		sigmoidAVX(dst, src)
		return
	}
	sigmoid64Go(dst, src)
}

func relu64(dst, src []float64) {
	if cpu.X86.AVX && len(dst) >= minAVXElements {
		reluAVX(dst, src)
		return
	}
	relu64Go(dst, src)
}

//go:noescape
func reluAVX(dst, src []float64)

func clampScale64(dst, src []float64, minVal, maxVal, scale float64) {
	if cpu.X86.AVX && len(dst) >= minAVXElements && len(src) >= minAVXElements {
		clampScaleAVX(dst, src, minVal, maxVal, scale)
		return
	}
	clampScale64Go(dst, src, minVal, maxVal, scale)
}

func tanh64(dst, src []float64) {
	// Requires AVX2: tanhAVX reconstructs 2^k with 256-bit YMM integer ops
	// (VCVTTPD2DQ/VPMOVSXDQ/VPSLLQ/VPADDQ) that do not exist on AVX1-only CPUs.
	// FMA is not used here, so AVX2 alone is the correct guard; AVX1-only CPUs
	// fall back to the accurate Go path.
	if cpu.X86.AVX2 && len(dst) >= minAVXElements {
		tanhAVX(dst, src)
		return
	}
	tanh64Go(dst, src)
}

//go:noescape
func tanhAVX(dst, src []float64)

func exp64(dst, src []float64) {
	// Requires AVX2: expAVX reconstructs 2^k with 256-bit YMM integer ops
	// (VCVTTPD2DQ/VPMOVSXDQ/VPSLLQ/VPADDQ) that do not exist on AVX1-only CPUs.
	// FMA is not used here, so AVX2 alone is the correct guard; AVX1-only CPUs
	// fall back to the accurate Go path.
	if cpu.X86.AVX2 && len(dst) >= minAVXElements {
		expAVX(dst, src)
		return
	}
	exp64Go(dst, src)
}

// logSIMDOK reports whether the AVX log/pow kernels can run: they need AVX2
// (YMM integer ops for the exponent extraction) and FMA (polynomial
// evaluation). AVX1-only or FMA-less CPUs use the accurate Go path.
func logSIMDOK(n int) bool {
	return cpu.X86.AVX2 && cpu.X86.FMA && n >= minAVXElements
}

func log64(dst, src []float64) {
	if logSIMDOK(len(dst)) {
		logAVX(dst, src, logLn2Hi64, logLn2Lo64, 1.0)
		return
	}
	logGo(dst, src)
}

func log2_64(dst, src []float64) {
	// log2(x) = e + ln(m)*log2(e): the e term is exact, so no hi/lo split is
	// needed and exact powers of two come out exact.
	if logSIMDOK(len(dst)) {
		logAVX(dst, src, 1.0, 0.0, logLog2E64)
		return
	}
	log2Go(dst, src)
}

func log10_64(dst, src []float64) {
	if logSIMDOK(len(dst)) {
		logAVX(dst, src, logL102Hi64, logL102Lo64, logLog10E64)
		return
	}
	log10Go(dst, src)
}

func pow64(dst, src []float64, exp float64) {
	// A zero or non-finite exponent has whole-slice math.Pow semantics
	// (for example Pow(x, 0) = 1 even for NaN x); keep those exact.
	if logSIMDOK(len(dst)) && exp != 0 && !math.IsNaN(exp) && !math.IsInf(exp, 0) &&
		powSIMDOK64(src[:len(dst)]) {
		powAVX(dst, src, exp)
		return
	}
	powGo(dst, src, exp)
}

func powElem64(dst, base, exp []float64) {
	if logSIMDOK(len(dst)) && powSIMDOK64(base[:len(dst)]) && allFinite64(exp[:len(dst)]) {
		powElemAVX(dst, base, exp)
		return
	}
	powElemGo(dst, base, exp)
}

//go:noescape
func logAVX(dst, src []float64, k1hi, k1lo, k2 float64)

//go:noescape
func powAVX(dst, src []float64, exp float64)

//go:noescape
func powElemAVX(dst, base, exp []float64)

//go:noescape
func expAVX(dst, src []float64)

//go:noescape
func sigmoidAVX(dst, src []float64)

// AVX+FMA assembly function declarations (4x float64 per iteration)
//
//go:noescape
func dotProductAVX(a, b []float64) float64

//go:noescape
func dotProduct4AVX(results, row0, row1, row2, row3, vec *float64, n int)

// autocorrStep4AVX adds y[i]*win[i+j] to acc[j] for j in 0..3 and i in 0..n-1, in
// ascending i. It reads win[0:n+3] and needs n >= 1.
//
//go:noescape
func autocorrStep4AVX(acc, y, win *float64, n int)

// autocorrStep16AVX is autocorrStep4AVX for j in 0..15. It reads win[0:n+15].
//
//go:noescape
func autocorrStep16AVX(acc, y, win *float64, n int)

//go:noescape
func convolveDecimateAVX(dst, signal, kernel []float64, factor, phase int)

//go:noescape
func convolveDecimateAVX512(dst, signal, kernel []float64, factor, phase int)

//go:noescape
func convolveDecimateSSE2(dst, signal, kernel []float64, factor, phase int)

//go:noescape
func convolveValidMaxAbsAVX(signal, kernel []float64) float64

//go:noescape
func convolveValidMaxAbsSSE2(signal, kernel []float64) float64

//go:noescape
func addAVX(dst, a, b []float64)

//go:noescape
func subAVX(dst, a, b []float64)

//go:noescape
func mulAVX(dst, a, b []float64)

//go:noescape
func divAVX(dst, a, b []float64)

//go:noescape
func scaleAVX(dst, a []float64, s float64)

//go:noescape
func addScalarAVX(dst, a []float64, s float64)

//go:noescape
func sumAVX(a []float64) float64

//go:noescape
func minAVX(a []float64) float64

//go:noescape
func maxAVX(a []float64) float64

//go:noescape
func maxAbsAVX(a []float64) float64

//go:noescape
func absAVX(dst, a []float64)

//go:noescape
func negAVX(dst, a []float64)

//go:noescape
func roundAVX(dst, src []float64)

//go:noescape
func fmaAVX(dst, a, b, c []float64)

//go:noescape
func clampAVX(dst, a []float64, minVal, maxVal float64)

//go:noescape
func clampScaleAVX(dst, src []float64, minVal, maxVal, scale float64)

//go:noescape
func sqrtAVX(dst, a []float64)

//go:noescape
func reciprocalAVX(dst, a []float64)

//go:noescape
func varianceAVX(a []float64, mean float64) float64

//go:noescape
func euclideanDistanceAVX(a, b []float64) float64

//go:noescape
func addScaledAVX(dst []float64, alpha float64, s []float64)

// AVX-512 assembly function declarations (8x float64 per iteration)
//
//go:noescape
func dotProductAVX512(a, b []float64) float64

//go:noescape
func dotProduct4AVX512(results, row0, row1, row2, row3, vec *float64, n int)

//go:noescape
func addAVX512(dst, a, b []float64)

//go:noescape
func subAVX512(dst, a, b []float64)

//go:noescape
func mulAVX512(dst, a, b []float64)

//go:noescape
func divAVX512(dst, a, b []float64)

//go:noescape
func scaleAVX512(dst, a []float64, s float64)

//go:noescape
func addScalarAVX512(dst, a []float64, s float64)

//go:noescape
func sumAVX512(a []float64) float64

//go:noescape
func minAVX512(a []float64) float64

//go:noescape
func maxAVX512(a []float64) float64

//go:noescape
func absAVX512(dst, a []float64)

//go:noescape
func negAVX512(dst, a []float64)

//go:noescape
func fmaAVX512(dst, a, b, c []float64)

//go:noescape
func clampAVX512(dst, a []float64, minVal, maxVal float64)

//go:noescape
func sqrtAVX512(dst, a []float64)

//go:noescape
func reciprocalAVX512(dst, a []float64)

//go:noescape
func varianceAVX512(a []float64, mean float64) float64

//go:noescape
func euclideanDistanceAVX512(a, b []float64) float64

//go:noescape
func addScaledAVX512(dst []float64, alpha float64, s []float64)

// SSE2 assembly function declarations (2x float64 per iteration)
//
//go:noescape
func dotProductSSE2(a, b []float64) float64

//go:noescape
func addSSE2(dst, a, b []float64)

//go:noescape
func subSSE2(dst, a, b []float64)

//go:noescape
func mulSSE2(dst, a, b []float64)

//go:noescape
func divSSE2(dst, a, b []float64)

//go:noescape
func scaleSSE2(dst, a []float64, s float64)

//go:noescape
func addScalarSSE2(dst, a []float64, s float64)

//go:noescape
func sumSSE2(a []float64) float64

//go:noescape
func minSSE2(a []float64) float64

//go:noescape
func maxSSE2(a []float64) float64

//go:noescape
func maxAbsSSE2(a []float64) float64

//go:noescape
func absSSE2(dst, a []float64)

//go:noescape
func negSSE2(dst, a []float64)

//go:noescape
func fmaSSE2(dst, a, b, c []float64)

//go:noescape
func clampSSE2(dst, a []float64, minVal, maxVal float64)

//go:noescape
func sqrtSSE2(dst, a []float64)

//go:noescape
func reciprocalSSE2(dst, a []float64)

//go:noescape
func varianceSSE2(a []float64, mean float64) float64

//go:noescape
func euclideanDistanceSSE2(a, b []float64) float64

//go:noescape
func addScaledSSE2(dst []float64, alpha float64, s []float64)

// Interleave/Deinterleave assembly function declarations
//
//go:noescape
func interleave2AVX(dst, a, b []float64)

//go:noescape
func deinterleave2AVX(a, b, src []float64)

//go:noescape
func interleave3AVX(dst, s0, s1, s2 []float64, n int)

//go:noescape
func deinterleave3AVX(d0, d1, d2, src []float64, n int)

//go:noescape
func interleave4AVX(dst, s0, s1, s2, s3 []float64, n int)

//go:noescape
func deinterleave4AVX(d0, d1, d2, d3, src []float64, n int)

//go:noescape
func interleave6AVX(dst, s0, s1, s2, s3, s4, s5 []float64, n int)

//go:noescape
func deinterleave6AVX(d0, d1, d2, d3, d4, d5, src []float64, n int)

//go:noescape
func interleave8AVX(dst []float64, srcs [][]float64, n int)

//go:noescape
func deinterleave8AVX(dsts [][]float64, src []float64, n int)

//go:noescape
func interleave2SSE2(dst, a, b []float64)

//go:noescape
func deinterleave2SSE2(a, b, src []float64)

// CubicInterpDot assembly function declaration
//
//go:noescape
func cubicInterpDotAVX(hist, a, b, c, d []float64, x float64) float64

// ButterflyComplex assembly function declaration
//
//go:noescape
func butterflyComplexAVX(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm []float64)

// ButterflyComplexStage assembly function declaration.
//
// Callers MUST satisfy len(re) == len(im) == 2*span*blocks and
// len(twRe) == len(twIm) >= span, with span >= 1 and blocks >= 1. Every address
// the kernel forms is derived from span and blocks, never from the slice headers,
// so a violated precondition reads and writes out of bounds silently rather than
// panicking the way the Go fallback would. ButterflyComplexStage establishes it.
//
//go:noescape
func butterflyComplexStageAVX(re, im []float64, span, blocks int, twRe, twIm []float64)

// butterflyComplexStageSSE2 is the SSE2 form of butterflyComplexStageAVX, with
// the same preconditions.
//
//go:noescape
func butterflyComplexStageSSE2(re, im []float64, span, blocks int, twRe, twIm []float64)

// ButterflyComplexStage4 assembly function declaration.
//
// Callers MUST satisfy len(re) == len(im) == 4*span*blocks and
// len(tw1Re) == len(tw1Im) == len(tw2Re) == len(tw2Im) == len(tw3Re) ==
// len(tw3Im) >= span, with span >= 1 and blocks >= 1. Every address the kernel
// forms is derived from span and blocks, never from the slice headers, so a
// violated precondition reads and writes out of bounds silently rather than
// panicking the way the Go fallback would. ButterflyComplexStage4 establishes it.
//
//go:noescape
func butterflyComplexStage4AVX(re, im []float64, span, blocks int, tw1Re, tw1Im, tw2Re, tw2Im, tw3Re, tw3Im []float64)

// RealFFTUnpack assembly function declaration
//
//go:noescape
func realFFTUnpackAVX(outRe, outIm, zRe, zIm, twRe, twIm []float64, n int)

// RealFFTPower assembly function declaration
//
//go:noescape
func realFFTPowerAVX(dst, zRe, zIm, twRe, twIm []float64, n int)

// minInt32Mul is the shortest input for the Int32ToFloat64Mul kernels: below it a call that
// takes the Go loop is faster.
const minInt32Mul = 6

// int32ToFloat64Mul has no AVX2 tier: VCVTDQ2PD to a YMM register is AVX1.
func int32ToFloat64Mul(dst []float64, src []int32, b []float64) {
	if cpu.X86.AVX && len(dst) >= minInt32Mul {
		int32ToFloat64MulAVX(dst, src, b)
		return
	}
	if cpu.X86.SSE2 && len(dst) >= minInt32Mul {
		int32ToFloat64MulSSE2(dst, src, b)
		return
	}
	int32ToFloat64MulGo(dst, src, b)
}

//go:noescape
func int32ToFloat64MulAVX(dst []float64, src []int32, b []float64)

//go:noescape
func int32ToFloat64MulSSE2(dst []float64, src []int32, b []float64)

// VecMat block widths: columns per AVX kernel call.
const (
	vecMatBlock4  = 4
	vecMatBlock16 = 16
	vecMatBlock32 = 32
)

// vecMat takes the AVX kernels on every AVX tier (AVX-512, AVX+FMA, AVX without
// FMA): they use separate multiply and add, so one family serves them all. It
// dispatches directly instead of through an xxxImpl pointer so the callers'
// local arrays do not escape to the heap.
func vecMat(dst, x, m []float64, stride int) {
	if cpu.X86.AVX && len(dst) >= vecMatBlock4 {
		vecMatAVX(dst, x, m, stride)
		return
	}
	vecMatGo(dst, x, m, stride)
}

// vecMatAVX covers [0, len(dst)) with blocks of w columns, the last one starting
// at len(dst)-w so it overlaps its predecessor; exactly ceil(len(dst)/w) kernel
// calls. A column covered twice is recomputed to the same bits. It requires
// len(dst) >= vecMatBlock4 and len(x) >= 1.
func vecMatAVX(dst, x, m []float64, stride int) {
	w := vecMatBlock4
	switch c := len(dst); {
	case c >= vecMatBlock32:
		w = vecMatBlock32
	case c >= vecMatBlock16:
		w = vecMatBlock16
	}
	last := len(dst) - w
	for c0 := 0; ; c0 += w {
		c0 = min(c0, last)
		d, mm := dst[c0:c0+w], m[c0:]
		switch w {
		case vecMatBlock32:
			vecMatBlock32AVX(d, x, mm, stride)
		case vecMatBlock16:
			vecMatBlock16AVX(d, x, mm, stride)
		default:
			vecMatBlock4AVX(d, x, mm, stride)
		}
		if c0 == last {
			return
		}
	}
}

// vecMatBlock32AVX computes dst[0:32] of VecMat with eight YMM accumulators.
//
//go:noescape
func vecMatBlock32AVX(dst, x, m []float64, stride int)

// vecMatBlock16AVX computes dst[0:16] of VecMat with four YMM accumulators.
//
//go:noescape
func vecMatBlock16AVX(dst, x, m []float64, stride int)

// vecMatBlock4AVX computes dst[0:4] of VecMat with one YMM accumulator.
//
//go:noescape
func vecMatBlock4AVX(dst, x, m []float64, stride int)

// quantizePow34Bands calls the SSE2 kernel directly, as a //go:noescape call
// rather than through a function pointer (TestQuantizePow34Bands_AllocFree pins
// the zero allocations). SSE2 is the amd64 baseline, but the flag is still
// tested so SIMD_DISABLE=all reaches the Go path. There is no AVX tier: it
// measured slower than this kernel on sparse input (BenchmarkQuantizePow34Bands).
// The kernel derives every address from the band widths, so the wrapper
// guarantees sum(widths) <= min(len(dst), len(src)) before calling.
func quantizePow34Bands(dst []int32, src []float64, widths []int, scales []float64, rounding, limit, z float64) {
	if cpu.X86.SSE2 {
		quantizePow34BandsSSE2(dst, src, widths, scales, rounding, limit, z)
		return
	}
	quantizePow34BandsGo(dst, src, widths, scales, rounding, limit, z)
}

//go:noescape
func quantizePow34BandsSSE2(dst []int32, src []float64, widths []int, scales []float64, rounding, limit, z float64)
