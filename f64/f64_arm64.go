//go:build arm64

package f64

import (
	"math"
	"unsafe"

	"github.com/tphakala/simd/cpu"
)

var (
	hasNEON = cpu.ARM64.NEON
)

func dotProduct(a, b []float64) float64 {
	if hasNEON && len(a) >= 2 {
		return dotProductNEON(a, b)
	}
	return dotProductGo(a, b)
}

func add(dst, a, b []float64) {
	if hasNEON && len(dst) >= 2 {
		addNEON(dst, a, b)
		return
	}
	addGo(dst, a, b)
}

func sub(dst, a, b []float64) {
	if hasNEON && len(dst) >= 2 {
		subNEON(dst, a, b)
		return
	}
	subGo(dst, a, b)
}

func mul(dst, a, b []float64) {
	if hasNEON && len(dst) >= 2 {
		mulNEON(dst, a, b)
		return
	}
	mulGo(dst, a, b)
}

func div(dst, a, b []float64) {
	if hasNEON && len(dst) >= 2 {
		divNEON(dst, a, b)
		return
	}
	divGo(dst, a, b)
}

func scale(dst, a []float64, s float64) {
	if hasNEON && len(dst) >= 2 {
		scaleNEON(dst, a, s)
		return
	}
	scaleGo(dst, a, s)
}

func addScalar(dst, a []float64, s float64) {
	if hasNEON && len(dst) >= 2 {
		addScalarNEON(dst, a, s)
		return
	}
	addScalarGo(dst, a, s)
}

func subFromScalar64(dst, a []float64, s float64) {
	// Compose using already-dispatched primitives: (s - a) == (-a) + s.
	// neg64 and addScalar each gate on hasNEON internally and fall back to
	// pure Go when NEON is unavailable, so no extra guard is needed here.
	neg64(dst, a)
	addScalar(dst, dst, s)
}

func affine64(dst, a []float64, alpha, beta float64) {
	if hasNEON && len(dst) >= 2 {
		affineNEON(dst, a, alpha, beta)
		return
	}
	affineGo(dst, a, alpha, beta)
}

//go:noescape
func affineNEON(dst, a []float64, alpha, beta float64)

func sum(a []float64) float64 {
	if hasNEON && len(a) >= 2 {
		return sumNEON(a)
	}
	return sumGo(a)
}

func min64(a []float64) float64 {
	if hasNEON && len(a) >= 2 {
		return minNEON(a)
	}
	return minGo(a)
}

func max64(a []float64) float64 {
	if hasNEON && len(a) >= 2 {
		return maxNEON(a)
	}
	return maxGo(a)
}

func maxAbs64(a []float64) float64 {
	if hasNEON && len(a) >= 2 {
		return maxAbsNEON(a)
	}
	return maxAbsGo(a)
}

func abs64(dst, a []float64) {
	if hasNEON && len(dst) >= 2 {
		absNEON(dst, a)
		return
	}
	absGo(dst, a)
}

func neg64(dst, a []float64) {
	if hasNEON && len(dst) >= 2 {
		negNEON(dst, a)
		return
	}
	negGo(dst, a)
}

func fma64(dst, a, b, c []float64) {
	if hasNEON && len(dst) >= 2 {
		fmaNEON(dst, a, b, c)
		return
	}
	fmaGo(dst, a, b, c)
}

func clamp64(dst, a []float64, minVal, maxVal float64) {
	if hasNEON && len(dst) >= 2 {
		clampNEON(dst, a, minVal, maxVal)
		return
	}
	clampGo(dst, a, minVal, maxVal)
}

func sqrt64(dst, a []float64) {
	if hasNEON && len(dst) >= 2 {
		sqrtNEON(dst, a)
		return
	}
	sqrt64Go(dst, a)
}

func round64(dst, src []float64) {
	if hasNEON && len(dst) >= 2 {
		roundNEON(dst, src)
		return
	}
	round64Go(dst, src)
}

func reciprocal64(dst, a []float64) {
	if hasNEON && len(dst) >= 2 {
		reciprocalNEON(dst, a)
		return
	}
	reciprocal64Go(dst, a)
}

func variance64(a []float64, mean float64) float64 {
	if hasNEON && len(a) >= 2 {
		return varianceNEON(a, mean)
	}
	return variance64Go(a, mean)
}

func euclideanDistance64(a, b []float64) float64 {
	if hasNEON && len(a) >= 2 {
		return euclideanDistanceNEON(a, b)
	}
	return euclideanDistance64Go(a, b)
}

func cumulativeSum64(dst, a []float64) {
	// CumulativeSum is inherently sequential
	cumulativeSum64Go(dst, a)
}

// dotProductBatch64 scores rows against vec in groups of four, keeping the query
// vector resident across each group via dotProduct4NEON instead of reloading it
// per row. Rows shorter than vecLen (and any tail past the last full group of
// four) fall back to the per-row dotProduct, so results stay anchored to the
// scalar contract regardless of row shape. f64 packs half the lanes of f32, so
// the query-reuse win is smaller; benchmarks on the Raspberry Pi 5 justify
// keeping the kernel.
func dotProductBatch64(results []float64, rows [][]float64, vec []float64) {
	vecLen := len(vec)
	i := 0
	if hasNEON && vecLen > 0 {
		if (len(rows)-batchDotRows)*vecLen > dotProductBatchMaxProducts {
			dotProductBatchLong(results, rows, vec)
			return
		}
		for i+3 < len(rows) {
			row0, row1, row2, row3 := rows[i], rows[i+1], rows[i+2], rows[i+3]
			if len(row0) >= vecLen && len(row1) >= vecLen && len(row2) >= vecLen && len(row3) >= vecLen {
				res := (*float64)(unsafe.Pointer(&results[i]))
				r0 := (*float64)(unsafe.Pointer(&row0[0]))
				r1 := (*float64)(unsafe.Pointer(&row1[0]))
				r2 := (*float64)(unsafe.Pointer(&row2[0]))
				r3 := (*float64)(unsafe.Pointer(&row3[0]))
				q := (*float64)(unsafe.Pointer(&vec[0]))
				dotProduct4NEON(res, r0, r1, r2, r3, q, vecLen)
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
	}
	for ; i < len(rows); i++ {
		row := rows[i]
		n := min(len(row), vecLen)
		if n == 0 {
			results[i] = 0
			continue
		}
		results[i] = dotProduct(row[:n], vec[:n])
	}
}

const (
	// minAutocorrNEON is the shortest x for the Autocorrelate kernel: below it the Go
	// loops are faster.
	minAutocorrNEON = 9

	autocorrLanesNEON   = 2  // lags in one accumulator of autocorrStepNEON
	autocorrMaxLagsNEON = 14 // most lags in one autocorrStepNEON pass

	autocorrLags2NEON = 2 // lags in one autocorrPass2NEON pass
	autocorrLags4NEON = 4 // lags in one autocorrPass4NEON pass
)

func autocorrelate64(autoc, x []float64) {
	if hasNEON && len(x) >= minAutocorrNEON {
		if len(autoc) <= autocorrLags2NEON {
			autocorrPass2NEON(autoc, x, x) // one call less, a sixth of the time at n = 16
			return
		}
		autocorrelateNEON(autoc, x)
		return
	}
	autocorrelateGo(autoc, x)
}

// autocorrelateNEON makes one pass over x per 14 lags, and a narrower one for the lags
// that are left. A pass for the lags from base on is the correlation of y = x[base:]
// with x at lags 0, 1, 2 and so on.
func autocorrelateNEON(autoc, x []float64) {
	for base := 0; base < len(autoc); {
		out := autoc[base:]
		if base >= len(x) {
			clear(out) // empty sums
			return
		}
		y := x[base:]
		if len(out) <= autocorrLags2NEON {
			autocorrPass2NEON(out, x, y)
			return
		}
		if len(out) <= autocorrLags4NEON && len(y) >= autocorrLags4NEON {
			autocorrPass4NEON(out, x, y)
			return
		}
		regs := autocorrRegsNEON(len(out))
		lags := regs * autocorrLanesNEON
		autocorrPassNEON(out[:min(lags, len(out))], x, y, regs)
		base += lags
	}
}

// autocorrPass2NEON writes the first len(out) <= 2 lags of y against x.
func autocorrPass2NEON(out, x, y []float64) {
	acc := [autocorrLags2NEON]float64{0, 0 + float64(y[0]*x[0])}
	if len(y) > 1 {
		autocorrStepNEON(&acc[0], &y[1], &x[0], len(y)-1, 1)
	}
	out[0] = acc[1]
	if len(out) > 1 {
		out[1] = acc[0]
	}
}

// autocorrPass4NEON writes the first len(out) <= 4 lags of y against x. It needs
// len(y) >= 4.
func autocorrPass4NEON(out, x, y []float64) {
	const h = autocorrLags4NEON - 1
	acc := autocorrHead4(x, y)
	autocorrStepNEON(&acc[0], &y[h], &x[0], len(y)-h, autocorrLags4NEON/autocorrLanesNEON)
	for lag := range out {
		out[lag] = acc[(h-lag)&h]
	}
}

// autocorrRegsNEON returns the number of two-lane accumulators for a wide pass with this
// many lags to go: the smallest one autocorrStepNEON has a loop for, or its largest.
func autocorrRegsNEON(lags int) int {
	const narrow, middle, wide = 4, 5, autocorrMaxLagsNEON / autocorrLanesNEON
	switch {
	case lags <= narrow*autocorrLanesNEON:
		return narrow
	case lags <= middle*autocorrLanesNEON:
		return middle
	default:
		return wide
	}
}

// autocorrPassNEON writes the first len(out) <= 2*regs lags of y against x, for regs in
// {4, 5, 7}. The first h = 2*regs-1 samples of y have no partner in x at the higher lags,
// so they run on a copy of x with h zeros in front: a product with a zero leaves the sum
// at +0.0. Only an infinity or a NaN times a zero does not. Every zero product of a sample
// also goes to lag h, so that sum is then NaN, and the Go loop computes these h samples
// again.
func autocorrPassNEON(out, x, y []float64, regs int) {
	var acc [autocorrMaxLagsNEON]float64 // acc[h-lag]
	var head [2 * (autocorrMaxLagsNEON - 1)]float64
	h := regs*autocorrLanesNEON - 1
	copy(head[h:2*h], x)
	n := min(len(y), h)
	autocorrStepNEON(&acc[0], &y[0], &head[0], n, regs)
	if acc[0] != 0 {
		autocorrHeadGo(acc[:h+1], x, y[:n])
	}
	if len(y) > h {
		autocorrStepNEON(&acc[0], &y[h], &x[0], len(y)-h, regs)
	}
	for lag := range out {
		out[lag] = acc[h-lag]
	}
}

// autocorrStepNEON adds y[i]*win[i+j] to acc[j] for j in 0..2*regs-1 and i in 0..n-1, in
// ascending i. It reads win[0:n+2*regs-1] and needs n >= 1 and regs in {1, 2, 4, 5, 7}.
//
//go:noescape
func autocorrStepNEON(acc, y, win *float64, n, regs int)

const (
	// convolveBlock is the number of outputs that convolveValidNEON and convolveValidMaxAbsNEON compute at
	// a time.
	convolveBlock = 8

	// convolveSingles is the largest rest behind the blocks that is faster one output at a time than with
	// one more block. convolveValidMaxAbsNEON has the same limit.
	convolveSingles = 2
)

// convolveInBlocks returns how many of n outputs convolveValidNEON computes: all of them, or all but the last 1
// to 7.
func convolveInBlocks(n int) int {
	if n > convolveBlock && n%convolveBlock > convolveSingles {
		return n
	}
	return n &^ (convolveBlock - 1)
}

// convolveValid64 gives every output the bits of dotProduct of its window, however long dst is. Only the
// bits of a NaN can differ, for a filter of fewer than 2 taps: dotProduct computes that in Go, where the
// compiler chooses the factor whose NaN a product keeps. The caller guarantees that dst is not empty.
func convolveValid64(dst, signal, kernel []float64) {
	if !hasNEON {
		convolveValid64Go(dst, signal, kernel)
		return
	}
	if len(dst)*len(kernel) > convolveMaxProducts {
		convolveValidLong(dst, signal, kernel)
		return
	}
	n := convolveInBlocks(len(dst))
	if n == len(dst) {
		convolveValidNEON(dst, signal, kernel)
		return
	}
	if n > 0 {
		convolveValidNEON(dst[:n], signal, kernel)
	}
	// The outputs that are left. With factor 1 and phase 0 the decimating kernel is valid convolution, and
	// one call of it computes all of them.
	convolveDecimateNEON(dst[n:], signal[n:], kernel, 1, 0)
}

// convolveValidLong computes a call with more than convolveMaxProducts products: the blocks in parts, each
// through a function with a stack check, then the outputs that are left.
func convolveValidLong(dst, signal, kernel []float64) {
	part := max(convolveMaxProducts/(convolveBlock*len(kernel)), 1) * convolveBlock
	n := convolveInBlocks(len(dst))
	for i := 0; i < n; i += part {
		i = min(i, n-convolveBlock) // with fewer than 8 outputs, the last part starts in the one before it
		convolveValidPart(dst[i:min(i+part, n)], signal[i:], kernel)
	}
	convolveDecimateLong(dst[n:], signal[n:], kernel, 1, 0)
}

// convolveValidPart has a stack check, where the runtime can stop the goroutine. It calls the kernel
// and not convolveValid64: one block can have more than convolveMaxProducts products.
//
//go:noinline
func convolveValidPart(dst, signal, kernel []float64) {
	convolveValidNEON(dst, signal, kernel)
}

func convolveDecimate64(dst, signal, kernel []float64, factor, phase int) {
	if hasNEON {
		convolveDecimateNEON(dst, signal, kernel, factor, phase)
		return
	}
	convolveDecimate64Go(dst, signal, kernel, factor, phase)
}

func convolveValidMaxAbs64(signal, kernel []float64) float64 {
	if (len(signal)-len(kernel))*len(kernel) > convolveMaxProducts {
		if hasNEON {
			return convolveValidMaxAbsBlocks(signal, kernel)
		}
		return convolveValidMaxAbsLong(signal, kernel)
	}
	if hasNEON {
		return convolveValidMaxAbsNEON(signal, kernel)
	}
	return convolveValidMaxAbsGo(signal, kernel)
}

// convolveValidMaxAbsBlocks is convolveValidMaxAbsLong for the NEON kernel, which works in blocks of 8
// outputs. It treats a part that is NaN in the same way.
func convolveValidMaxAbsBlocks(signal, kernel []float64) float64 {
	outputs := len(signal) - len(kernel) + 1
	part := max(convolveMaxProducts/(convolveBlock*len(kernel)), 1) * convolveBlock
	single := max(convolveMaxProducts/len(kernel), 1)
	m := math.NaN() // any part replaces it
	for i := 0; i < outputs; {
		n := min(outputs-i, part)
		if n < convolveBlock {
			n = min(n, single) // the kernel passes over the filter once per output here, not once per block
		}
		pm := convolveValidMaxAbsBlocksPart(signal[i:i+n+len(kernel)-1], kernel)
		if pm > m || m != m { // m != m is true for NaN
			m = pm
		}
		i += n
	}
	return m
}

// convolveValidMaxAbsBlocksPart has a stack check, where the runtime can stop the goroutine. It calls the
// kernel and not convolveValidMaxAbs64: one block can have more than convolveMaxProducts products.
//
//go:noinline
func convolveValidMaxAbsBlocksPart(signal, kernel []float64) float64 {
	return convolveValidMaxAbsNEON(signal, kernel)
}

//go:noescape
func convolveValidNEON(dst, signal, kernel []float64)

//go:noescape
func convolveValidMaxAbsNEON(signal, kernel []float64) float64

//go:noescape
func convolveDecimateNEON(dst, signal, kernel []float64, factor, phase int)

func accumulateAdd64(dst, src []float64) {
	// AccumulateAdd is dst += src, use add with dst as both operands
	if hasNEON && len(dst) >= 2 {
		addNEON(dst, dst, src)
		return
	}
	accumulateAdd64Go(dst, src)
}

//go:noescape
func dotProductNEON(a, b []float64) float64

//go:noescape
func dotProduct4NEON(results, row0, row1, row2, row3, vec *float64, n int)

//go:noescape
func addNEON(dst, a, b []float64)

//go:noescape
func subNEON(dst, a, b []float64)

//go:noescape
func mulNEON(dst, a, b []float64)

//go:noescape
func divNEON(dst, a, b []float64)

//go:noescape
func scaleNEON(dst, a []float64, s float64)

//go:noescape
func addScalarNEON(dst, a []float64, s float64)

//go:noescape
func sumNEON(a []float64) float64

//go:noescape
func minNEON(a []float64) float64

//go:noescape
func maxNEON(a []float64) float64

//go:noescape
func maxAbsNEON(a []float64) float64

//go:noescape
func absNEON(dst, a []float64)

//go:noescape
func negNEON(dst, a []float64)

//go:noescape
func fmaNEON(dst, a, b, c []float64)

//go:noescape
func clampNEON(dst, a []float64, minVal, maxVal float64)

//go:noescape
func sqrtNEON(dst, a []float64)

//go:noescape
func reciprocalNEON(dst, a []float64)

//go:noescape
func roundNEON(dst, src []float64)

//go:noescape
func varianceNEON(a []float64, mean float64) float64

//go:noescape
func euclideanDistanceNEON(a, b []float64) float64

func interleave2_64(dst, a, b []float64) {
	if hasNEON && len(a) >= 2 {
		interleave2NEON(dst, a, b)
		return
	}
	interleave2Go(dst, a, b)
}

func deinterleave2_64(a, b, src []float64) {
	if hasNEON && len(a) >= 2 {
		deinterleave2NEON(a, b, src)
		return
	}
	deinterleave2Go(a, b, src)
}

// interleaveN64 interleaves nc = len(srcs) planar streams into dst. N == 2
// reuses the existing Interleave2 NEON; N in {3,4} use the NEON ST3/ST4
// structured stores (added incrementally); the rest fall back to generic Go.
// Stream counts with dedicated ARM64 NEON interleave/deinterleave kernels (the
// 2-stream path reuses interleave2Channels). neonInterleaveBlock is the NEON
// structured load/store block size in frames (2 float64 per .2D register).
const (
	interleave3Streams  = 3
	interleave4Streams  = 4
	neonInterleaveBlock = 2
)

func interleaveN64(dst []float64, srcs [][]float64, n int) {
	switch len(srcs) {
	case interleave2Channels:
		interleave2_64(dst[:n*interleave2Channels], srcs[0][:n], srcs[1][:n])
	case interleave3Streams:
		if hasNEON && n >= neonInterleaveBlock {
			interleave3NEON(dst, srcs[0], srcs[1], srcs[2], n)
			return
		}
		interleaveNGo(dst, srcs, n)
	case interleave4Streams:
		if hasNEON && n >= neonInterleaveBlock {
			interleave4NEON(dst, srcs[0], srcs[1], srcs[2], srcs[3], n)
			return
		}
		interleaveNGo(dst, srcs, n)
	default:
		interleaveNGo(dst, srcs, n)
	}
}

// deinterleaveN64 splits src into nc = len(dsts) planar streams. N == 2 reuses
// the existing Deinterleave2 NEON; N in {3,4} use the NEON LD3/LD4 structured
// loads (added incrementally); the rest fall back to generic Go.
func deinterleaveN64(dsts [][]float64, src []float64, n int) {
	switch len(dsts) {
	case interleave2Channels:
		deinterleave2_64(dsts[0][:n], dsts[1][:n], src[:n*interleave2Channels])
	case interleave3Streams:
		if hasNEON && n >= neonInterleaveBlock {
			deinterleave3NEON(dsts[0], dsts[1], dsts[2], src, n)
			return
		}
		deinterleaveNGo(dsts, src, n)
	case interleave4Streams:
		if hasNEON && n >= neonInterleaveBlock {
			deinterleave4NEON(dsts[0], dsts[1], dsts[2], dsts[3], src, n)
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

//go:noescape
func interleave2NEON(dst, a, b []float64)

//go:noescape
func deinterleave2NEON(a, b, src []float64)

//go:noescape
func interleave3NEON(dst, s0, s1, s2 []float64, n int)

//go:noescape
func deinterleave3NEON(d0, d1, d2, src []float64, n int)

//go:noescape
func interleave4NEON(dst, s0, s1, s2, s3 []float64, n int)

//go:noescape
func deinterleave4NEON(d0, d1, d2, d3, src []float64, n int)

func minIdx64(a []float64) int {
	return minIdxGo64(a)
}

func maxIdx64(a []float64) int {
	return maxIdxGo64(a)
}

func addScaled64(dst []float64, alpha float64, s []float64) {
	if hasNEON && len(dst) >= 2 {
		addScaledNEON(dst, alpha, s)
		return
	}
	addScaledGo64(dst, alpha, s)
}

//go:noescape
func addScaledNEON(dst []float64, alpha float64, s []float64)

func cubicInterpDot64(hist, a, b, c, d []float64, x float64) float64 {
	if hasNEON && len(hist) >= 2 {
		return cubicInterpDotNEON(hist, a, b, c, d, x)
	}
	return cubicInterpDotGo(hist, a, b, c, d, x)
}

//go:noescape
func cubicInterpDotNEON(hist, a, b, c, d []float64, x float64) float64

func butterflyComplex64(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm []float64) {
	// One NEON iteration needs 2 float64 lanes; anything shorter falls to Go.
	if hasNEON && len(upperRe) >= 2 {
		butterflyComplexNEON(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm)
		return
	}
	butterflyComplex64Go(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm)
}

//go:noescape
func butterflyComplexNEON(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm []float64)

func butterflyComplexStage64(re, im []float64, span, blocks int, twRe, twIm []float64) {
	// butterflyComplexStageNEON vectorizes across j for span >= 2 and across
	// blocks for span == 1, so every span has a vector path. One iteration needs
	// 2 float64 lanes, so anything below 2 total butterflies falls to Go. Both paths
	// compute the same bits (see ButterflyComplexStage), so the threshold is only
	// about call overhead.
	if hasNEON && blocks*span >= 2 {
		butterflyComplexStageNEON(re, im, span, blocks, twRe, twIm)
		return
	}
	butterflyComplexStage64Go(re, im, span, blocks, twRe, twIm)
}

// Callers MUST satisfy len(re) == len(im) == 2*span*blocks and
// len(twRe) == len(twIm) >= span, with span >= 1 and blocks >= 1. Every address
// the kernel forms is derived from span and blocks, never from the slice headers,
// so a violated precondition reads and writes out of bounds silently rather than
// panicking the way the Go fallback would. ButterflyComplexStage establishes it.
//
//go:noescape
func butterflyComplexStageNEON(re, im []float64, span, blocks int, twRe, twIm []float64)

func butterflyComplexStage4x64(re, im []float64, span, blocks int,
	tw1Re, tw1Im, tw2Re, tw2Im, tw3Re, tw3Im []float64) {
	// butterflyComplexStage4NEON vectorizes across j for span >= 2 and across
	// blocks for span == 1, so every span has a vector path. One iteration needs
	// 2 float64 lanes, so anything below 2 total radix-4 groups falls to Go.
	if hasNEON && blocks*span >= 2 {
		butterflyComplexStage4NEON(re, im, span, blocks, tw1Re, tw1Im, tw2Re, tw2Im, tw3Re, tw3Im)
		return
	}
	butterflyComplexStage4x64Go(re, im, span, blocks, tw1Re, tw1Im, tw2Re, tw2Im, tw3Re, tw3Im)
}

// ButterflyComplexStage4 assembly function declaration.
//
// Callers MUST satisfy len(re) == len(im) == 4*span*blocks and all six twiddle
// slices >= span, with span >= 1 and blocks >= 1. Every address the kernel forms
// is derived from span and blocks, never from the slice headers, so a violated
// precondition reads and writes out of bounds silently rather than panicking the
// way the Go fallback would. ButterflyComplexStage4 establishes it.
//
//go:noescape
func butterflyComplexStage4NEON(re, im []float64, span, blocks int, tw1Re, tw1Im, tw2Re, tw2Im, tw3Re, tw3Im []float64)

// realFFTBlock is the number of bins that a realFFTUnpackNEON or realFFTPowerNEON pass writes.
const realFFTBlock = 2

// realFFTUnpack64 writes bins 1 to len(outRe)-1 of the n-1 interior bins; n is the length
// of z, and outRe and outIm have the same length, at most n. The vector kernel writes whole
// blocks, so with n above realFFTBlock that length has to be at least realFFTBlock+1.
func realFFTUnpack64(outRe, outIm, zRe, zIm, twRe, twIm []float64, n int) {
	if hasNEON && n > realFFTBlock {
		realFFTUnpackNEON(outRe, outIm, zRe, zIm, twRe, twIm, n)
		return
	}
	realFFTUnpack64Go(outRe, outIm, zRe, zIm, twRe, twIm, n)
}

// realFFTPower64 is realFFTUnpack64 for the power: the same rules hold for dst.
func realFFTPower64(dst, zRe, zIm, twRe, twIm []float64, n int) {
	if hasNEON && n > realFFTBlock {
		realFFTPowerNEON(dst, zRe, zIm, twRe, twIm, n)
		return
	}
	realFFTPower64Go(dst, zRe, zIm, twRe, twIm, n)
}

//go:noescape
func realFFTUnpackNEON(outRe, outIm, zRe, zIm, twRe, twIm []float64, n int)

//go:noescape
func realFFTPowerNEON(dst, zRe, zIm, twRe, twIm []float64, n int)

func sigmoid64(dst, src []float64) {
	// Assumes len(src) >= len(dst); caller ensures this via public API
	if hasNEON {
		sigmoidNEON64(dst, src)
		return
	}
	sigmoid64Go(dst, src)
}

func relu64(dst, src []float64) {
	// Assumes len(src) >= len(dst); caller ensures this via public API
	if hasNEON && len(dst) >= 2 {
		reluNEON64(dst, src)
		return
	}
	relu64Go(dst, src)
}

func clampScale64(dst, src []float64, minVal, maxVal, scale float64) {
	// Assumes len(src) >= len(dst); caller ensures this via public API
	if hasNEON && len(dst) >= 2 {
		clampScaleNEON64(dst, src, minVal, maxVal, scale)
		return
	}
	clampScale64Go(dst, src, minVal, maxVal, scale)
}

//go:noescape
func clampScaleNEON64(dst, src []float64, minVal, maxVal, scale float64)

func tanh64(dst, src []float64) {
	// Assumes len(src) >= len(dst); caller ensures this via public API
	if hasNEON {
		tanhNEON64(dst, src)
		return
	}
	tanh64Go(dst, src)
}

func exp64(dst, src []float64) {
	// Assumes len(src) >= len(dst); caller ensures this via public API
	if hasNEON {
		expNEON64(dst, src)
		return
	}
	exp64Go(dst, src)
}

func log64(dst, src []float64) {
	// Assumes len(src) >= len(dst); caller ensures this via public API
	if hasNEON {
		logNEON64(dst, src, logLn2Hi64, logLn2Lo64, 1.0)
		return
	}
	logGo(dst, src)
}

func log2_64(dst, src []float64) {
	// log2(x) = e + ln(m)*log2(e): the e term is exact, so no hi/lo split is
	// needed and exact powers of two come out exact.
	if hasNEON {
		logNEON64(dst, src, 1.0, 0.0, logLog2E64)
		return
	}
	log2Go(dst, src)
}

func log10_64(dst, src []float64) {
	if hasNEON {
		logNEON64(dst, src, logL102Hi64, logL102Lo64, logLog10E64)
		return
	}
	log10Go(dst, src)
}

// logSIMDOK reports whether the pow kernels can run.
func logSIMDOK() bool {
	return hasNEON
}

// powScanMin is the number of elements that posFiniteNEON and allFiniteNEON need.
const powScanMin = 2

// The names of the kernels for the code in log_dispatch.go.
func powSIMD64(dst, src []float64, exp float64) { powNEON64(dst, src, exp) }
func powElemSIMD64(dst, base, exp []float64)    { powElemNEON64(dst, base, exp) }
func posFiniteSIMD64(a []float64) bool          { return posFiniteNEON(a) }
func allFiniteSIMD64(a []float64) bool          { return allFiniteNEON(a) }

//go:noescape
func logNEON64(dst, src []float64, k1hi, k1lo, k2 float64)

//go:noescape
func posFiniteNEON(a []float64) bool

//go:noescape
func allFiniteNEON(a []float64) bool

//go:noescape
func powNEON64(dst, src []float64, exp float64)

//go:noescape
func powElemNEON64(dst, base, exp []float64)

//go:noescape
func expNEON64(dst, src []float64)

//go:noescape
func sigmoidNEON64(dst, src []float64)

//go:noescape
func reluNEON64(dst, src []float64)

//go:noescape
func tanhNEON64(dst, src []float64)

// minInt32Mul is the shortest input for the Int32ToFloat64Mul kernel: below it a call that
// takes the Go loop is faster.
const minInt32Mul = 6

func int32ToFloat64Mul(dst []float64, src []int32, b []float64) {
	if hasNEON && len(dst) >= minInt32Mul {
		int32ToFloat64MulNEON(dst, src, b)
		return
	}
	int32ToFloat64MulGo(dst, src, b)
}

//go:noescape
func int32ToFloat64MulNEON(dst []float64, src []int32, b []float64)

// VecMat block widths: columns per NEON kernel call.
const (
	vecMatBlock2  = 2
	vecMatBlock4  = 4
	vecMatBlock8  = 8
	vecMatBlock16 = 16
)

// vecMatPairsFrom is the size of a matrix, in elements, from which vecMat takes row pairs. Every block goes
// down all rows again, which is slow once the matrix does not fit the cache. For 9 to 15 columns the row
// pairs overtake the blocks at about this size on a Cortex-A53 and A72, and at several times the size on an
// A76. On all three, blocks are the better choice at any size for 8 and 16 columns, which take one block,
// and about as good on average for up to 7 columns, which take at most two.
const vecMatPairsFrom = 3 << 15

func vecMat(dst, x, m []float64, stride int) {
	if hasNEON && len(dst) >= vecMatBlock2 {
		if len(dst) > vecMatBlock8 && len(dst) != vecMatBlock16 && len(dst)*len(x) >= vecMatPairsFrom {
			vecMatLong(dst, x, m, stride)
			return
		}
		vecMatNEON(dst, x, m, stride)
		return
	}
	vecMatGo(dst, x, m, stride)
}

// vecMatLong walks the rows of a long call in pairs. The blocks of vecMatNEON go down all rows for a few
// columns at a time, which takes up to five times as long if the matrix does not fit the cache. The first
// one or two rows go through vecMatPart, so every column starts at +0.0 and an even number of rows is left.
// They have at most vecMatMaxProducts products, so vecMat does not count them as long. It requires
// len(x) >= 1.
func vecMatLong(dst, x, m []float64, stride int) {
	const pair = 2 // rows
	first := pair - len(x)&1
	for len(dst) > 0 {
		c := min(len(dst), vecMatMaxProducts/pair)
		vecMatPart(dst[:c], x[:first], m, stride)
		for r := first; r < len(x); r += pair {
			vecMatRowPair(dst[:c], m[r*stride:], m[(r+1)*stride:], x[r], x[r+1])
		}
		dst, m = dst[c:], m[c:]
	}
}

// vecMatRowPair adds two rows to the sums in dst. It has a stack check, as vecMatPart has.
//
//go:noinline
func vecMatRowPair(dst, a, b []float64, xa, xb float64) {
	vecMatRowPairNEON(dst, a, b, xa, xb)
}

// vecMatRowPairNEON computes dst[j] = (dst[j] + xa*a[j]) + xb*b[j] for every element of dst. a and b
// have at least len(dst) elements.
//
//go:noescape
func vecMatRowPairNEON(dst, a, b []float64, xa, xb float64)

// vecMatNEON covers the columns with blocks of the widest kernel that fits, and those left over with one block
// of the narrowest kernel that holds them, of at least 4 columns unless len(dst) < 4. That block ends at the
// last column. Columns it shares with the block in front of it are recomputed to the same bits. The cases are
// written out because one loop for all widths is slower for few columns. For 16 columns and more the block at
// the end runs last, because running it first is slower on a Cortex-A76. It requires
// len(dst) >= vecMatBlock2 and len(x) >= 1.
func vecMatNEON(dst, x, m []float64, stride int) {
	c := len(dst)
	switch {
	case c >= vecMatBlock16:
		vecMatBlock16NEON(dst, x, m, stride)
		if c == vecMatBlock16 {
			return // a single block skips the tests below
		}
		for c0 := vecMatBlock16; c0+vecMatBlock16 <= c; c0 += vecMatBlock16 {
			vecMatBlock16NEON(dst[c0:], x, m[c0:], stride)
		}
		switch tail := c % vecMatBlock16; {
		case tail == 0:
		case tail <= vecMatBlock4:
			vecMatBlock4NEON(dst[c-vecMatBlock4:], x, m[c-vecMatBlock4:], stride)
		case tail <= vecMatBlock8:
			vecMatBlock8NEON(dst[c-vecMatBlock8:], x, m[c-vecMatBlock8:], stride)
		default:
			vecMatBlock16NEON(dst[c-vecMatBlock16:], x, m[c-vecMatBlock16:], stride)
		}
	case c >= vecMatBlock8:
		switch {
		case c > vecMatBlock8+vecMatBlock4:
			vecMatBlock8NEON(dst[c-vecMatBlock8:], x, m[c-vecMatBlock8:], stride)
		case c > vecMatBlock8:
			vecMatBlock4NEON(dst[c-vecMatBlock4:], x, m[c-vecMatBlock4:], stride)
		}
		vecMatBlock8NEON(dst, x, m, stride)
	case c >= vecMatBlock4:
		if c > vecMatBlock4 {
			vecMatBlock4NEON(dst[c-vecMatBlock4:], x, m[c-vecMatBlock4:], stride)
		}
		vecMatBlock4NEON(dst, x, m, stride)
	default:
		if c > vecMatBlock2 {
			vecMatBlock2NEON(dst[c-vecMatBlock2:], x, m[c-vecMatBlock2:], stride)
		}
		vecMatBlock2NEON(dst, x, m, stride)
	}
}

// vecMatBlock16NEON computes dst[0:16] of VecMat with eight two-lane accumulators.
//
//go:noescape
func vecMatBlock16NEON(dst, x, m []float64, stride int)

// vecMatBlock8NEON computes dst[0:8] of VecMat with four two-lane accumulators.
//
//go:noescape
func vecMatBlock8NEON(dst, x, m []float64, stride int)

// vecMatBlock4NEON computes dst[0:4] of VecMat with two two-lane accumulators.
//
//go:noescape
func vecMatBlock4NEON(dst, x, m []float64, stride int)

// vecMatBlock2NEON computes dst[0:2] of VecMat with one two-lane accumulator.
//
//go:noescape
func vecMatBlock2NEON(dst, x, m []float64, stride int)

func quantizePow34Bands(dst []int32, src []float64, widths []int, scales []float64, rounding, limit, z float64) {
	if hasNEON {
		quantizePow34BandsNEON(dst, src, widths, scales, rounding, limit, z)
		return
	}
	quantizePow34BandsGo(dst, src, widths, scales, rounding, limit, z)
}

//go:noescape
func quantizePow34BandsNEON(dst []int32, src []float64, widths []int, scales []float64, rounding, limit, z float64)
