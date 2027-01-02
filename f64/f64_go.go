package f64

import (
	"math"
	"sync/atomic"
)

// Loop unroll factors for SIMD-width matching
const (
	unrollFactor = 4 // Match AVX 256-bit = 4 x float64
	unrollMask   = unrollFactor - 1
)

// Numerical stability thresholds
const (
	tanhClampThreshold   = 2.5   // fast approximation threshold: tanh(±2.5) saturates to ±1
	expOverflowThreshold = 709.0 // exp(709.78) = max float64; clamp to prevent overflow
)

// Pure Go implementations - used as fallback on all architectures

func dotProductGo(a, b []float64) float64 {
	var sum float64
	n := min(len(a), len(b))
	n4 := n &^ unrollMask // Round down to multiple of 4

	// Unrolled loop: 4 FMAs per iteration
	for i := 0; i < n4; i += 4 {
		sum = math.FMA(a[i], b[i], sum)
		sum = math.FMA(a[i+1], b[i+1], sum)
		sum = math.FMA(a[i+2], b[i+2], sum)
		sum = math.FMA(a[i+3], b[i+3], sum)
	}

	// Handle remainder
	for i := n4; i < n; i++ {
		sum = math.FMA(a[i], b[i], sum)
	}
	return sum
}

func addGo(dst, a, b []float64) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	_ = b[len(dst)-1]
	for i := range dst {
		dst[i] = a[i] + b[i]
	}
}

func subGo(dst, a, b []float64) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	_ = b[len(dst)-1]
	for i := range dst {
		dst[i] = a[i] - b[i]
	}
}

func mulGo(dst, a, b []float64) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	_ = b[len(dst)-1]
	for i := range dst {
		dst[i] = a[i] * b[i]
	}
}

func divGo(dst, a, b []float64) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	_ = b[len(dst)-1]
	for i := range dst {
		dst[i] = a[i] / b[i]
	}
}

func scaleGo(dst, a []float64, s float64) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	for i := range dst {
		dst[i] = a[i] * s
	}
}

func affineGo(dst, a []float64, alpha, beta float64) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	// float64() rounds the product before beta is added; the Go spec forbids
	// fusing float64(x*y) + z, so this stays bit-identical to scaleGo then
	// addScalarGo on backends that contract a multiply-add (arm64 and amd64 v3+,
	// among others).
	for i := range dst {
		dst[i] = float64(a[i]*alpha) + beta
	}
}

func addScalarGo(dst, a []float64, s float64) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	for i := range dst {
		dst[i] = a[i] + s
	}
}

func sumGo(a []float64) float64 {
	var sum float64
	for _, v := range a {
		sum += v
	}
	return sum
}

func minGo(a []float64) float64 {
	if len(a) == 0 {
		return posInf
	}
	m := a[0]
	for _, v := range a[1:] {
		if v < m {
			m = v
		}
	}
	return m
}

func maxGo(a []float64) float64 {
	if len(a) == 0 {
		return negInf
	}
	m := a[0]
	for _, v := range a[1:] {
		if v > m {
			m = v
		}
	}
	return m
}

// maxAbsGo returns max_i |a[i]| (the infinity norm), 0 for an empty slice.
// It is the bit-exact source of truth for the MaxAbs kernels.
func maxAbsGo(a []float64) float64 {
	m := 0.0
	for _, v := range a {
		av := math.Abs(v)
		if av > m {
			m = av
		}
	}
	return m
}

func absGo(dst, a []float64) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	for i := range dst {
		dst[i] = math.Abs(a[i])
	}
}

func negGo(dst, a []float64) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	for i := range dst {
		dst[i] = -a[i]
	}
}

func fmaGo(dst, a, b, c []float64) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	_ = b[len(dst)-1]
	_ = c[len(dst)-1]
	for i := range dst {
		dst[i] = math.FMA(a[i], b[i], c[i])
	}
}

func clampGo(dst, a []float64, minVal, maxVal float64) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	for i := range dst {
		v := a[i]
		if v < minVal {
			v = minVal
		}
		if v > maxVal { // not else: maxVal wins when the bounds are reversed, as in the kernels
			v = maxVal
		}
		dst[i] = v
	}
}

func sqrt64Go(dst, a []float64) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	for i := range dst {
		dst[i] = math.Sqrt(a[i])
	}
}

func round64Go(dst, src []float64) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		dst[i] = math.Round(src[i])
	}
}

func subFromScalarGo(dst, a []float64, s float64) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	for i := range dst {
		dst[i] = s - a[i]
	}
}

func reciprocal64Go(dst, a []float64) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	for i := range dst {
		dst[i] = 1.0 / a[i]
	}
}

func variance64Go(a []float64, mean float64) float64 {
	var sum float64
	for _, v := range a {
		diff := v - mean
		sum += diff * diff
	}
	return sum / float64(len(a))
}

// varianceFullGo computes variance including mean calculation (two-pass).
// Used for fair benchmarking against the public Variance function.
func varianceFullGo(a []float64) float64 {
	if len(a) == 0 {
		return 0
	}
	// First pass: compute mean
	var sum float64
	for _, v := range a {
		sum += v
	}
	mean := sum / float64(len(a))
	// Second pass: compute variance
	return variance64Go(a, mean)
}

func euclideanDistance64Go(a, b []float64) float64 {
	var sum float64
	n := len(a)
	n4 := n &^ unrollMask // Round down to multiple of 4

	// Unrolled loop: 4 operations per iteration
	for i := 0; i < n4; i += 4 {
		d0 := a[i] - b[i]
		d1 := a[i+1] - b[i+1]
		d2 := a[i+2] - b[i+2]
		d3 := a[i+3] - b[i+3]
		sum = math.FMA(d0, d0, sum)
		sum = math.FMA(d1, d1, sum)
		sum = math.FMA(d2, d2, sum)
		sum = math.FMA(d3, d3, sum)
	}

	// Handle remainder
	for i := n4; i < n; i++ {
		diff := a[i] - b[i]
		sum = math.FMA(diff, diff, sum)
	}
	return math.Sqrt(sum)
}

func cumulativeSum64Go(dst, a []float64) {
	if len(dst) == 0 {
		return
	}
	sum := 0.0
	for i := range dst {
		sum += a[i]
		dst[i] = sum
	}
}

func dotProductBatch64Go(results []float64, rows [][]float64, vec []float64) {
	vecLen := len(vec)
	for i, row := range rows {
		n := min(len(row), vecLen)
		if n == 0 {
			results[i] = 0
			continue
		}
		results[i] = dotProductGo(row[:n], vec[:n])
	}
}

const (
	// dotProductBatchMaxProducts is the work of one part of a long DotProductBatch call. The runtime
	// cannot stop a goroutine in assembly, so a garbage collection has to wait until a part is done:
	// about 50 us on a Cortex-A76. If batchDotRows rows have more products than that, every part but the
	// last has that many rows and takes longer.
	dotProductBatchMaxProducts = 1 << 16
	batchDotRows               = 4 // the rows of the batch kernels
)

// dotProductBatchLong scores the rows of a long call in parts. Each but the last is a whole number of
// four rows, because the kernel for four rows and dotProduct add up in different orders. The check in
// dotProductBatch64 leaves four rows out, so a part never counts as long itself.
func dotProductBatchLong(results []float64, rows [][]float64, vec []float64) {
	part := max(dotProductBatchMaxProducts/len(vec)&^(batchDotRows-1), batchDotRows)
	for len(results) > 0 {
		n := min(len(results), part)
		dotProductBatchPart(results[:n], rows[:n], vec)
		results, rows = results[n:], rows[n:]
	}
}

// dotProductBatchPart has a stack check, where the runtime can stop the goroutine.
//
//go:noinline
func dotProductBatchPart(results []float64, rows [][]float64, vec []float64) {
	dotProductBatch64(results, rows, vec)
}

func convolveValid64Go(dst, signal, kernel []float64) {
	kLen := len(kernel)
	for i := range dst {
		dst[i] = dotProductGo(signal[i:i+kLen], kernel)
	}
}

// convolveValidMaxAbsGo is the Go-level fused fallback for ConvolveValidMaxAbs:
// it loops over the dispatched dotProduct and folds the abs-max in, so it is
// bit-identical to max|ConvolveValid output| on every backend. The dedicated
// convolveValidMaxAbs* kernels supersede it where present.
func convolveValidMaxAbsGo(signal, kernel []float64) float64 {
	kLen := len(kernel)
	validLen := len(signal) - kLen + 1
	var m float64 // abs values are >= 0, so 0 is the correct identity
	for i := range validLen {
		if v := math.Abs(dotProduct(signal[i:i+kLen], kernel)); v > m {
			m = v
		}
	}
	return m
}

// convolveMaxProducts is the most products that a kernel of ConvolveDecimate or ConvolveValidMaxAbs
// computes in one call, one output aside. The runtime cannot stop a goroutine in assembly, so a
// garbage collection has to wait until the kernel returns: on a Cortex-A76 about 0.25 ms for
// ConvolveDecimate with 1 tap, and at most 0.1 ms from 4 taps up to 65536. A call for a longer filter
// computes one output, however long that takes, and steps of ConvolveDecimate that miss the cache take
// longer too. The ARM64 kernels of ConvolveValid and ConvolveValidMaxAbs compute 8 outputs at a time,
// which are more products than this above 8192 taps, and up to 5 outputs twice.
const convolveMaxProducts = 1 << 16

// convolveValidMaxAbsLong splits a call that has more products. convolveValidMaxAbs64 hands it the
// arguments it was given, and gets the parts back. Its check leaves one output out, so a part never
// counts as long itself, however many taps there are. Any other part replaces one that is NaN, so a
// NaN hides no peak outside its own part, and the result is NaN only if every part is. The ARM64 kernel
// has a split of its own.
func convolveValidMaxAbsLong(signal, kernel []float64) float64 {
	outputs := len(signal) - len(kernel) + 1
	part := max(convolveMaxProducts/len(kernel), 1)
	m := convolveValidMaxAbsPart(signal[:part+len(kernel)-1], kernel)
	for i := part; i < outputs; i += part {
		pm := convolveValidMaxAbsPart(signal[i:min(i+part, outputs)+len(kernel)-1], kernel)
		if pm > m || m != m { // m != m is true for NaN
			m = pm
		}
	}
	return m
}

// convolveValidMaxAbsPart has a stack check, where the runtime can stop the goroutine.
//
//go:noinline
func convolveValidMaxAbsPart(signal, kernel []float64) float64 {
	return convolveValidMaxAbs64(signal, kernel)
}

// convolveDecimateLong computes the outputs of a long call in parts. It moves phase and not the
// start of signal, which can end before the output behind the last one.
func convolveDecimateLong(dst, signal, kernel []float64, factor, phase int) {
	part := max(convolveMaxProducts/len(kernel), 1)
	for len(dst) > 0 {
		n := min(len(dst), part)
		convolveDecimatePart(dst[:n], signal, kernel, factor, phase)
		dst, phase = dst[n:], phase+n*factor
	}
}

// convolveDecimatePart has a stack check, where the runtime can stop the goroutine.
//
//go:noinline
func convolveDecimatePart(dst, signal, kernel []float64, factor, phase int) {
	convolveDecimate64(dst, signal, kernel, factor, phase)
}

// convolveDecimate64Go is the pure-Go decimating valid convolution. It is the
// correctness oracle for the SIMD paths and the fallback on non-asm platforms.
func convolveDecimate64Go(dst, signal, kernel []float64, factor, phase int) {
	kLen := len(kernel)
	pos := phase
	for k := range dst {
		dst[k] = dotProductGo(signal[pos:pos+kLen], kernel)
		pos += factor
	}
}

func accumulateAdd64Go(dst, src []float64) {
	for i := range dst {
		dst[i] += src[i]
	}
}

// autocorrelateGo is the reference for Autocorrelate: autoc[lag] is the sum of
// x[i]*x[i-lag] over i in lag..len(x)-1, from +0.0 in ascending i. The float64
// conversion makes each product round before the add, which the Go specification otherwise
// lets a compiler fuse (arm64 and others do).
func autocorrelateGo(autoc, x []float64) {
	for lag := range autoc {
		var sum float64
		if lag < len(x) {
			y := x[lag:]
			w := x[:len(y)]
			for i, v := range y {
				sum += float64(v * w[i])
			}
		}
		autoc[lag] = sum
	}
}

// autocorrHead4 returns the sums of lags 3, 2, 1 and 0 of y against x over the first
// three samples of y, in the order the kernels keep their accumulators. A 4-lag pass
// continues from i = 3, where every lag has its sample. The 0 + turns a first product
// of -0 into +0, as a sum from +0.0 does.
func autocorrHead4(x, y []float64) [4]float64 {
	_, _ = x[2], y[2]
	return [4]float64{
		0,
		0 + float64(y[2]*x[0]),
		0 + float64(y[1]*x[0]) + float64(y[2]*x[1]),
		0 + float64(y[0]*x[0]) + float64(y[1]*x[1]) + float64(y[2]*x[2]),
	}
}

// autocorrHeadGo sets acc[len(acc)-1-lag] to the sum of y[i]*x[i-lag] over i in
// lag..len(y)-1. It replaces the sums of a zero-padded head that an infinity or a NaN
// spoiled.
func autocorrHeadGo(acc, x, y []float64) {
	for lag := range acc {
		var sum float64
		for i := lag; i < len(y); i++ {
			sum += float64(y[i] * x[i-lag])
		}
		acc[len(acc)-1-lag] = sum
	}
}

func interleave2Go(dst, a, b []float64) {
	for i := range a {
		dst[i*2] = a[i]
		dst[i*2+1] = b[i]
	}
}

func deinterleave2Go(a, b, src []float64) {
	for i := range a {
		a[i] = src[i*2]
		b[i] = src[i*2+1]
	}
}

// interleaveNGo is the generic strided interleave: dst[i*nc+c] = srcs[c][i] for
// nc = len(srcs) streams and n frames. It is the portable fallback and the
// correctness reference for the SIMD specializations. The caller guarantees
// len(dst) >= n*nc and len(srcs[c]) >= n for every c.
func interleaveNGo(dst []float64, srcs [][]float64, n int) {
	nc := len(srcs)
	dst = dst[:n*nc]
	for c := range nc {
		s := srcs[c][:n]
		di := c
		for i := range n {
			dst[di] = s[i]
			di += nc
		}
	}
}

// deinterleaveNGo is the generic strided deinterleave: dsts[c][i] = src[i*nc+c]
// for nc = len(dsts) streams and n frames. The caller guarantees
// len(src) >= n*nc and len(dsts[c]) >= n for every c.
func deinterleaveNGo(dsts [][]float64, src []float64, n int) {
	nc := len(dsts)
	src = src[:n*nc]
	for c := range nc {
		d := dsts[c][:n]
		si := c
		for i := range n {
			d[i] = src[si]
			si += nc
		}
	}
}

// cubicInterpDotGo computes: Σ hist[i] * (a[i] + x*(b[i] + x*(c[i] + x*d[i])))
// Uses Horner's method for numerical stability.
func cubicInterpDotGo(hist, a, b, c, d []float64, x float64) float64 {
	var sum float64
	n := len(hist)
	n4 := n &^ unrollMask // Round down to multiple of 4

	// Unrolled loop: 4 elements per iteration
	for i := 0; i < n4; i += 4 {
		// Horner's method: coef = a + x*(b + x*(c + x*d))
		coef0 := math.FMA(x, math.FMA(x, math.FMA(x, d[i], c[i]), b[i]), a[i])
		coef1 := math.FMA(x, math.FMA(x, math.FMA(x, d[i+1], c[i+1]), b[i+1]), a[i+1])
		coef2 := math.FMA(x, math.FMA(x, math.FMA(x, d[i+2], c[i+2]), b[i+2]), a[i+2])
		coef3 := math.FMA(x, math.FMA(x, math.FMA(x, d[i+3], c[i+3]), b[i+3]), a[i+3])

		sum = math.FMA(hist[i], coef0, sum)
		sum = math.FMA(hist[i+1], coef1, sum)
		sum = math.FMA(hist[i+2], coef2, sum)
		sum = math.FMA(hist[i+3], coef3, sum)
	}

	// Handle remainder
	for i := n4; i < n; i++ {
		coef := math.FMA(x, math.FMA(x, math.FMA(x, d[i], c[i]), b[i]), a[i])
		sum = math.FMA(hist[i], coef, sum)
	}

	return sum
}

func convolveValidMultiGo(dsts [][]float64, signal []float64, kernels [][]float64, n, _ int) {
	// Kernel-major loop order: each kernel stays hot in cache for entire signal pass
	for k, kernel := range kernels {
		convolveValid64Go(dsts[k][:n], signal, kernel)
	}
}

func minIdxGo64(a []float64) int {
	if len(a) == 0 {
		return -1
	}
	idx := 0
	m := a[0]
	for i, v := range a[1:] {
		if v < m {
			m = v
			idx = i + 1
		}
	}
	return idx
}

func maxIdxGo64(a []float64) int {
	if len(a) == 0 {
		return -1
	}
	idx := 0
	m := a[0]
	for i, v := range a[1:] {
		if v > m {
			m = v
			idx = i + 1
		}
	}
	return idx
}

func addScaledGo64(dst []float64, alpha float64, s []float64) {
	if len(dst) == 0 {
		return
	}
	_ = s[len(dst)-1]
	for i := range dst {
		dst[i] += alpha * s[i]
	}
}

// sigmoid64Go computes sigmoid(x) = 1 / (1 + e^(-x)) using math.Exp.
// This is accurate but slower than SIMD approximations.
func sigmoid64Go(dst, src []float64) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		// sigmoid(x) = 1/(1+e^-x). Clamp the exponent to ±expOverflowThreshold so
		// e^z cannot overflow to +Inf; the quotient then saturates smoothly to 0
		// (x -> -inf) or 1 (x -> +inf). This matches the accurate exp-based SIMD
		// kernels (issue #33) within tolerance. The previous hard flush to 0 for
		// x < -20 diverged from those kernels (sigmoid(-25) is ~1.4e-11, not 0),
		// so TestSigmoidAccuracy failed on the scalar fallback path that runs on
		// CPUs without AVX2.
		z := -src[i]
		switch {
		case z > expOverflowThreshold:
			z = expOverflowThreshold
		case z < -expOverflowThreshold:
			z = -expOverflowThreshold
		}
		dst[i] = 1.0 / (1.0 + math.Exp(z))
	}
}

// relu64Go computes ReLU activation: dst[i] = max(0, src[i]).
func relu64Go(dst, src []float64) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		if src[i] <= 0 { // false for a NaN, which stays
			dst[i] = 0
		} else {
			dst[i] = src[i]
		}
	}
}

// clampScale64Go performs fused clamp and scale operation.
// dst[i] = (clamp(src[i], minVal, maxVal) - minVal) * scale
func clampScale64Go(dst, src []float64, minVal, maxVal, scale float64) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		v := src[i]
		if v < minVal {
			v = minVal
		}
		if v > maxVal { // not else: maxVal wins when the bounds are reversed, as in the kernels
			v = maxVal
		}
		dst[i] = (v - minVal) * scale
	}
}

// tanh64Go computes hyperbolic tangent using math.Tanh for accuracy.
// This is the accurate implementation used as a fallback when SIMD is unavailable.
func tanh64Go(dst, src []float64) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		dst[i] = math.Tanh(src[i])
	}
}

// exp64Go computes exponential function: dst[i] = e^src[i].
// Uses math.Exp with overflow/underflow protection.
func exp64Go(dst, src []float64) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		x := src[i]
		// Clamp to prevent overflow/underflow
		switch {
		case x > expOverflowThreshold:
			dst[i] = math.Exp(expOverflowThreshold)
		case x < -expOverflowThreshold:
			dst[i] = 0.0
		default:
			dst[i] = math.Exp(x)
		}
	}
}

// logSubnormScale64 normalizes a positive subnormal so math.Log sees a normal
// input: math.Log's amd64 assembly extracts the exponent field without
// normalizing, so it returns ~-709.09 for every subnormal x. Scaling by 2^54
// and subtracting 54*ln(2) is exact in the scale step (2^54 is a power of
// two) and accurate to ~1 ulp overall.
const (
	dblMinNormal64    = 2.2250738585072014e-308
	logSubnormScale64 = 0x1p54
	logSubnormExp64   = 54
)

// logGo computes the natural logarithm: dst[i] = ln(src[i]).
// Edge cases follow math.Log: ln(0) = -Inf, ln(x<0) = NaN, ln(+Inf) = +Inf,
// ln(NaN) = NaN. Positive subnormal inputs are normalized first (see
// logSubnormScale64); plain math.Log would return ~-709.09 for all of them
// on amd64. This is the scalar reference and the fallback when no SIMD log
// kernel is selected.
func logGo(dst, src []float64) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		x := src[i]
		if x > 0 && x < dblMinNormal64 {
			dst[i] = math.Log(x*logSubnormScale64) - logSubnormExp64*math.Ln2
			continue
		}
		dst[i] = math.Log(x)
	}
}

// log2Go computes the base-2 logarithm: dst[i] = log2(src[i]).
// math.Log2 normalizes subnormals itself (it is Frexp-based) and is exact for
// powers of two, but its log2(frac)+exp formulation cancels at ~ulp(1)
// absolute error near x = 1, which is ~2e-8 relative where log2(x) ~ 1e-9.
// Inputs near 1 are routed through the relative-accurate math.Log instead.
func log2Go(dst, src []float64) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		x := src[i]
		if x > 0.99 && x < 1.01 {
			dst[i] = math.Log(x) * (1 / math.Ln2)
			continue
		}
		dst[i] = math.Log2(x)
	}
}

// log10Go computes the base-10 logarithm: dst[i] = log10(src[i]).
// math.Log10 is math.Log scaled, so positive subnormal inputs need the same
// normalization as logGo.
func log10Go(dst, src []float64) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		x := src[i]
		if x > 0 && x < dblMinNormal64 {
			dst[i] = (math.Log(x*logSubnormScale64) - logSubnormExp64*math.Ln2) * (1 / math.Ln10)
			continue
		}
		dst[i] = math.Log10(x)
	}
}

// powSubnormal64 is x**exp for a positive subnormal x, where math.Pow inherits
// the error of math.Log on amd64 (see logSubnormScale64). It splits x into two
// normal factors below 1. Their powers are on the same side of 1, so one can
// overflow or underflow only if the product does.
func powSubnormal64(x, exp float64) float64 {
	return math.Pow(x*logSubnormScale64, exp) * math.Pow(1/logSubnormScale64, exp)
}

// powGo raises each element to a scalar power: dst[i] = src[i]**exp.
// Edge cases follow math.Pow (for example pow(x, 0) = 1, pow(negative,
// non-integer) = NaN, pow(0, negative) = +Inf). A positive subnormal base goes
// through powSubnormal64.
func powGo(dst, src []float64, exp float64) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		x := src[i]
		if x > 0 && x < dblMinNormal64 {
			dst[i] = powSubnormal64(x, exp)
			continue
		}
		dst[i] = math.Pow(x, exp)
	}
}

// powElemGo raises each base to its own exponent: dst[i] = base[i]**exp[i], with
// the edge cases and the subnormal bases of powGo.
func powElemGo(dst, base, exp []float64) {
	if len(dst) == 0 {
		return
	}
	_ = base[len(dst)-1]
	_ = exp[len(dst)-1]
	for i := range dst {
		x := base[i]
		if x > 0 && x < dblMinNormal64 {
			dst[i] = powSubnormal64(x, exp[i])
			continue
		}
		dst[i] = math.Pow(x, exp[i])
	}
}

// butterflyComplex64Go performs FFT butterfly with twiddle multiply:
//
//	temp = lower * twiddle (complex multiply)
//	upper, lower = upper + temp, upper - temp
func butterflyComplex64Go(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm []float64) {
	for i := range upperRe {
		// Complex multiply: temp = lower * twiddle
		lr, li := lowerRe[i], lowerIm[i]
		tr, ti := twRe[i], twIm[i]
		tempRe := lr*tr - li*ti
		tempIm := lr*ti + li*tr

		// Butterfly: upper' = upper + temp, lower' = upper - temp
		ur, ui := upperRe[i], upperIm[i]
		upperRe[i] = ur + tempRe
		upperIm[i] = ui + tempIm
		lowerRe[i] = ur - tempRe
		lowerIm[i] = ui - tempIm
	}
}

// butterflyComplexStage64Go applies one radix-2 decimation-in-time stage in
// place over split-complex data. blocks is the number of complete 2*span
// blocks; the caller has already reconciled it against len(re)/len(im).
//
// It is the source of truth for ButterflyComplexStage's bits: each of the four
// products rounds to float64 on its own, then the real part is a subtraction and
// the imaginary part an addition, in this operand order. The float64()
// conversions are what guarantee that. The Go spec says "An explicit
// floating-point type conversion rounds to the precision of the target type,
// preventing fusion that would discard that rounding". Without them gc contracts
// both parts into fused multiply-adds on arm64 and the imaginary part under
// GOAMD64=v3 (measured), and the result would differ from the vector kernels.
func butterflyComplexStage64Go(re, im []float64, span, blocks int, twRe, twIm []float64) {
	tr, ti := twRe[:span], twIm[:span]
	for b := range blocks {
		k := b * butterflyStageRadix * span
		mid, end := k+span, k+butterflyStageRadix*span
		upRe, upIm := re[k:mid:mid], im[k:mid:mid]
		loRe, loIm := re[mid:end:end], im[mid:end:end]
		for j := range upRe {
			lr, li := loRe[j], loIm[j]
			wr, wi := tr[j], ti[j]
			tempRe := float64(lr*wr) - float64(li*wi)
			tempIm := float64(lr*wi) + float64(li*wr)

			ur, ui := upRe[j], upIm[j]
			upRe[j] = ur + tempRe
			upIm[j] = ui + tempIm
			loRe[j] = ur - tempRe
			loIm[j] = ui - tempIm
		}
	}
}

// butterflyComplexStage4x64Go applies one radix-4 decimation-in-time stage in
// place over split-complex data. blocks is the number of complete 4*span blocks;
// the caller has already reconciled it against len(re)/len(im). The six twiddle
// slices carry w^(2j), w^j and w^(3j) with w = exp(-2*pi*i/(4*span)); see
// ButterflyComplexStage4 for the convention. It is the source of truth for the
// operation: the SIMD kernels reproduce this arithmetic within rounding.
func butterflyComplexStage4x64Go(re, im []float64, span, blocks int,
	tw1Re, tw1Im, tw2Re, tw2Im, tw3Re, tw3Im []float64) {
	// Reslice the twiddles to exactly span so the bounds prover discharges the
	// inner-loop index from the loop condition alone; the caller has validated
	// these lengths.
	t1r, t1i := tw1Re[:span], tw1Im[:span]
	t2r, t2i := tw2Re[:span], tw2Im[:span]
	t3r, t3i := tw3Re[:span], tw3Im[:span]
	for b := range blocks {
		k := b * butterflyStage4Radix * span
		// Reslice the four sub-vectors to exactly span so the bounds prover
		// discharges the inner-loop indices from the loop condition alone, the same
		// per-block reslice the radix-2 butterflyComplexStage64Go uses. Each reslice
		// costs one bounds check per block, amortised over span elements, versus
		// eight per element without it.
		e1 := k + span
		e2 := e1 + span
		e3 := e2 + span
		e4 := e3 + span
		x0re, x0im := re[k:e1:e1], im[k:e1:e1]
		x1re, x1im := re[e1:e2:e2], im[e1:e2:e2]
		x2re, x2im := re[e2:e3:e3], im[e2:e3:e3]
		x3re, x3im := re[e3:e4:e4], im[e3:e4:e4]
		for j := range span {
			x0r, x0i := x0re[j], x0im[j]
			x1r, x1i := x1re[j], x1im[j]
			x2r, x2i := x2re[j], x2im[j]
			x3r, x3i := x3re[j], x3im[j]

			// Full complex multiplies against the three twiddle powers.
			t1re := x1r*t1r[j] - x1i*t1i[j]
			t1im := x1r*t1i[j] + x1i*t1r[j]
			t2re := x2r*t2r[j] - x2i*t2i[j]
			t2im := x2r*t2i[j] + x2i*t2r[j]
			t3re := x3r*t3r[j] - x3i*t3i[j]
			t3im := x3r*t3i[j] + x3i*t3r[j]

			// Radix-4 butterfly combine.
			ar, ai := x0r+t1re, x0i+t1im
			br, bi := x0r-t1re, x0i-t1im
			cr, ci := t2re+t3re, t2im+t3im
			dr, di := t2re-t3re, t2im-t3im

			x0re[j], x0im[j] = ar+cr, ai+ci
			x1re[j], x1im[j] = br+di, bi-dr
			x2re[j], x2im[j] = ar-cr, ai-ci
			x3re[j], x3im[j] = br-di, bi+dr
		}
	}
}

// realFFTUnpackHalf is the constant 0.5 used in real FFT unpack computation.
const realFFTUnpackHalf = 0.5

// realFFTUnpack64Go performs the unpacking step of real FFT.
// For k in [1, len(outRe)-1], at most n-1:
//
//	X[k] = 0.5*(Z[k] + conj(Z[n-k])) + W[k]*(-0.5i)*(Z[k] - conj(Z[n-k]))
//
// STFTPlan.packInverseScalar (stft.go) hand-inlines this same per-bin math for
// small inverse transforms; keep the two in sync if the formula changes.
func realFFTUnpack64Go(outRe, outIm, zRe, zIm, twRe, twIm []float64, n int) {
	if n < realFFTUnpackMinN {
		return
	}
	// Reslice to exactly the range the loop touches, so the prover can discharge
	// the bounds checks from the loop condition alone. Without this the mirrored
	// index n-k defeats it and every iteration pays eight IsInBounds; the caller
	// has already validated these lengths, so the reslices cannot panic. Same
	// change as realFFTUnpack32Go (#204).
	zRe, zIm = zRe[:n], zIm[:n]
	end := min(len(outRe), n)
	outRe, outIm = outRe[:end], outIm[:end]
	twRe, twIm = twRe[:n-1], twIm[:n-1]

	// Process k from 1 to end-1
	// For each k, we need Z[k] and Z[n-k] (mirrored)
	for k := 1; k < end; k++ {
		nk := n - k // Mirror index

		// Load Z[k] and conj(Z[n-k])
		zkRe, zkIm := zRe[k], zIm[k]
		znkRe, znkIm := zRe[nk], -zIm[nk] // Conjugate

		// even = 0.5 * (Z[k] + conj(Z[n-k]))
		evenRe := realFFTUnpackHalf * (zkRe + znkRe)
		evenIm := realFFTUnpackHalf * (zkIm + znkIm)

		// diff = Z[k] - conj(Z[n-k])
		diffRe := zkRe - znkRe
		diffIm := zkIm - znkIm

		// odd = W[k] * (-0.5i) * diff
		// W[k] is at twRe[k-1], twIm[k-1]
		wr, wi := twRe[k-1], twIm[k-1]
		// (-0.5i) * diff = 0.5*diffIm - 0.5i*diffRe
		// W * (-0.5i * diff) = (wr + i*wi) * (0.5*diffIm - 0.5i*diffRe)
		//   = 0.5*(wr*diffIm + wi*diffRe) + 0.5i*(wi*diffIm - wr*diffRe)
		oddRe := realFFTUnpackHalf * (wr*diffIm + wi*diffRe)
		oddIm := realFFTUnpackHalf * (wi*diffIm - wr*diffRe)

		// X[k] = even + odd
		outRe[k] = evenRe + oddRe
		outIm[k] = evenIm + oddIm
	}
}

// realFFTPower64Go writes dst[k] = |X[k]|^2 for k in [1, len(dst)-1] from the half-size
// complex spectrum Z: it unpacks bin X[k] exactly as realFFTUnpack64Go does, then
// squares and sums in place so the complex bins are never materialised. It is the
// source of truth for RealFFTPower.
//
// The magnitude-squared and odd-term multiply-adds are written as separate
// multiply and add, but the Go compiler may contract them into hardware FMAs on
// targets that fuse (arm64, amd64 at GOAMD64=v3 or higher, and others such as
// ppc64, s390x, riscv64 and loong64), so the exact rounding of the pure-Go path
// is not portable. RealFFTPower therefore agrees with an independent
// unpack-then-square only to within rounding, not bit-for-bit, on every path.
func realFFTPower64Go(dst, zRe, zIm, twRe, twIm []float64, n int) {
	if n < realFFTUnpackMinN {
		return
	}
	// Reslice to the exact ranges the loop touches so the prover can discharge the
	// bounds checks from the loop condition alone; the mirror index n-k otherwise
	// defeats it, the same way realFFTUnpack64Go handles it. The caller has already
	// validated these lengths, so the reslices cannot panic.
	zRe, zIm = zRe[:n], zIm[:n]
	end := min(len(dst), n)
	dst = dst[:end]
	twRe, twIm = twRe[:n-1], twIm[:n-1]

	for k := 1; k < end; k++ {
		nk := n - k // Mirror index

		zkRe, zkIm := zRe[k], zIm[k]
		znkRe, znkIm := zRe[nk], -zIm[nk] // conj(Z[n-k])

		evenRe := realFFTUnpackHalf * (zkRe + znkRe)
		evenIm := realFFTUnpackHalf * (zkIm + znkIm)
		diffRe := zkRe - znkRe
		diffIm := zkIm - znkIm

		wr, wi := twRe[k-1], twIm[k-1]
		oddRe := realFFTUnpackHalf * (wr*diffIm + wi*diffRe)
		oddIm := realFFTUnpackHalf * (wi*diffIm - wr*diffRe)

		xRe := evenRe + oddRe
		xIm := evenIm + oddIm
		dst[k] = xRe*xRe + xIm*xIm
	}
}

// int32ToFloat64MulGo is the reference for Int32ToFloat64Mul. src and b have the length
// of dst.
func int32ToFloat64MulGo(dst []float64, src []int32, b []float64) {
	src, b = src[:len(dst)], b[:len(dst)]
	for i := range dst {
		dst[i] = float64(src[i]) * b[i]
	}
}

// vecMatGo is the reference for VecMat: dst[c] = sum over r of x[r]*m[r*stride+c],
// each column summed from +0.0 in ascending r with every product rounded to
// float64 before its add. The caller has validated the shapes (len(x) >= 1 and
// the matrix covers every element read).
//
// The float64() conversion around the product is the fusion barrier the Go spec
// guarantees (Arithmetic operators: an explicit conversion rounds, so d[j] +=
// float64(x*y) may not be contracted into a fused multiply-add). Without it the
// compiler may fuse on arm64 and on amd64 with GOAMD64=v3, changing the result.
func vecMatGo(dst, x, m []float64, stride int) {
	clear(dst) // each column is the empty sum, +0.0, before row 0
	for r, xr := range x {
		row := m[r*stride : r*stride+len(dst)]
		for j := range dst {
			dst[j] += float64(xr * row[j])
		}
	}
}

// pow34ZeroBoundMargin biases the zero-skip boundary estimate low. The estimate
// only has to be cheap and close; pow34ZeroBound verifies it against the real
// float64 chain, so a low bias costs a few ulps of skip range and nothing else.
const pow34ZeroBoundMargin = 1 - 0x1p-20

// pow34ZeroBound returns a threshold z such that every t >= 0 with t < z gives
// a quantized magnitude of 0 in QuantizePow34Bands, or -Inf when no such
// threshold can be proven (no line is then skipped; t < -Inf is false for every
// t including NaN).
//
// Let N(t) = fl(fl(sqrt(fl(t*fl(sqrt(t))))) + rounding) for float64 t >= 0.
// Each step is a correctly rounded IEEE operation on non-negative operands
// (sqrt, a product of non-negative values, an addition of the constant
// rounding), and correct rounding is monotone non-decreasing, so N is
// non-decreasing in t, and N(t) >= rounding. For -1 < rounding < 1 and
// N(z) < 1 it follows that every t < z has N(t) in (-1, 1): the int32
// truncation is 0, and a clamp to limit < 1 gives int32(limit) = 0 as well.
// Only the one evaluation N(z) < 1 is checked; z itself comes from an estimate
// of the true boundary (1-rounding)^(4/3), biased low by
// pow34ZeroBoundMargin. rounding outside (-1, 1) (or NaN) disables the skip.
// The caller must also disable it for a negative or NaN band scale (see
// quantPow34Threshold) and guarantee limit >= 0; this proof covers neither.
func pow34ZeroBound(rounding float64) float64 {
	if !(rounding > -1 && rounding < 1) {
		return math.Inf(-1)
	}
	u := 1 - rounding
	c := float64(u*math.Cbrt(u)) * pow34ZeroBoundMargin
	// The add operand is a sqrt result, not a product, so nothing here can fuse.
	if math.Sqrt(float64(c*math.Sqrt(c)))+rounding < 1 {
		return c
	}
	return math.Inf(-1)
}

// pow34BoundCache remembers the last pow34ZeroBound result, keyed by the bits of
// its rounding, so callers that pass the same rounding band after band compute
// it once. seq is 0 while the cache is empty (its zero rounding field would
// otherwise match a rounding of +0), even and nonzero while rounding and bound
// hold a matching pair, and odd while a writer replaces them. A writer takes
// the odd value with one CompareAndSwap from the even value it read, so two
// writers never interleave, and gives up instead of spinning when that fails.
// A reader accepts the pair only if seq was even, nonzero and unchanged across
// its loads. Every field is atomic, so the cache is race-free, and a miss
// stores in place without allocating. A caller alternating roundings misses
// on every call, and concurrent callers with different roundings can evict
// each other's pair and miss; a miss pays the computation plus the store.
type pow34BoundCache struct {
	seq, rounding, bound atomic.Uint64
}

// get returns pow34ZeroBound(rounding), from the cache when it holds rounding.
func (c *pow34BoundCache) get(rounding float64) float64 {
	key := math.Float64bits(rounding)
	s := c.seq.Load()
	if s != 0 && s&1 == 0 && c.rounding.Load() == key {
		b := c.bound.Load()
		if c.seq.Load() == s {
			return math.Float64frombits(b)
		}
	}
	z := pow34ZeroBound(rounding)
	if s&1 == 0 && c.seq.CompareAndSwap(s, s+1) {
		c.rounding.Store(key)
		c.bound.Store(math.Float64bits(z))
		c.seq.Add(1)
	}
	return z
}

// pow34Bounds is the bound cache QuantizePow34Bands uses.
var pow34Bounds pow34BoundCache

// quantPow34Threshold returns the zero-skip threshold QuantizePow34Bands passes
// to its kernels: the cached pow34ZeroBound(rounding) when the proof applies
// (every band scale is >= 0; the wrapper's domain check guarantees limit >= 0),
// else -Inf.
func quantPow34Threshold(scales []float64, rounding float64) float64 {
	for _, s := range scales {
		if !(s >= 0) {
			return math.Inf(-1)
		}
	}
	return pow34Bounds.get(rounding)
}

// quantizePow34BandsGo is the portable QuantizePow34Bands loop. Every product
// is wrapped in an explicit float64 conversion, which the Go specification
// guarantees is never fused, so the chain keeps the five separate roundings
// that the SIMD kernels perform. dst and src hold exactly sum(widths) lines.
func quantizePow34BandsGo(dst []int32, src []float64, widths []int, scales []float64, rounding, limit, z float64) {
	limitInt := int32(limit)
	i := 0
	for b, w := range widths {
		s := scales[b]
		for end := i + w; i < end; i++ {
			x := src[i]
			t := float64(math.Abs(x) * s)
			if t < z {
				dst[i] = 0
				continue
			}
			v := math.Sqrt(float64(t * math.Sqrt(t)))
			var m int32
			if n := v + rounding; n <= limit {
				m = int32(n)
			} else {
				m = limitInt
			}
			if x < 0 {
				m = -m
			}
			dst[i] = m
		}
	}
}
