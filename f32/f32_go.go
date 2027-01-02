package f32

import "math"

// Loop unroll factors for SIMD-width matching
const (
	unrollFactor      = 8 // Match AVX 256-bit = 8 x float32
	unrollMask        = unrollFactor - 1
	float32SignBitPos = 31 // IEEE 754 float32 sign bit position
)

// Numerical stability thresholds
const (
	sigmoidClampThreshold = 20.0 // sigmoid(±20) ≈ 1.0 - 2e-9 (float precision limit)
	tanhClampThreshold    = 2.5  // fast approximation threshold: tanh(±2.5) saturates to ±1
	expOverflowThreshold  = 88.0 // exp(88.72) = max float32; clamp to prevent overflow
)

// Pure Go implementations

func dotProductGo(a, b []float32) float32 {
	var sum float32
	n := min(len(a), len(b))
	n8 := n &^ unrollMask

	for i := 0; i < n8; i += 8 {
		sum += a[i] * b[i]
		sum += a[i+1] * b[i+1]
		sum += a[i+2] * b[i+2]
		sum += a[i+3] * b[i+3]
		sum += a[i+4] * b[i+4]
		sum += a[i+5] * b[i+5]
		sum += a[i+6] * b[i+6]
		sum += a[i+7] * b[i+7]
	}

	for i := n8; i < n; i++ {
		sum += a[i] * b[i]
	}
	return sum
}

func addGo(dst, a, b []float32) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	_ = b[len(dst)-1]
	for i := range dst {
		dst[i] = a[i] + b[i]
	}
}

func subGo(dst, a, b []float32) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	_ = b[len(dst)-1]
	for i := range dst {
		dst[i] = a[i] - b[i]
	}
}

func mulGo(dst, a, b []float32) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	_ = b[len(dst)-1]
	for i := range dst {
		dst[i] = a[i] * b[i]
	}
}

func divGo(dst, a, b []float32) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	_ = b[len(dst)-1]
	for i := range dst {
		dst[i] = a[i] / b[i]
	}
}

func scaleGo(dst, a []float32, s float32) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	for i := range dst {
		dst[i] = a[i] * s
	}
}

func affineGo(dst, a []float32, alpha, beta float32) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	for i := range dst {
		// Two roundings: the explicit float32() rounds the product to float32
		// before the add, so the compiler cannot contract a*alpha+beta into a
		// single FMADD on backends that contract one (arm64 and amd64 v3+, among
		// others). This matches scaleGo then
		// addScalarGo and the split-rounding VMULPS+VADDPS / FMUL+FADD kernels.
		dst[i] = float32(a[i]*alpha) + beta
	}
}

func addScalarGo(dst, a []float32, s float32) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	for i := range dst {
		dst[i] = a[i] + s
	}
}

func subFromScalarGo(dst, a []float32, s float32) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	for i := range dst {
		dst[i] = s - a[i]
	}
}

func sumGo(a []float32) float32 {
	var sum float32
	for _, v := range a {
		sum += v
	}
	return sum
}

func minGo(a []float32) float32 {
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

func maxGo(a []float32) float32 {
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
func maxAbsGo(a []float32) float32 {
	var m float32
	for _, v := range a {
		if v < 0 {
			v = -v
		}
		if v > m {
			m = v
		}
	}
	return m
}

func absGo(dst, a []float32) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	for i := range dst {
		dst[i] = math.Float32frombits(math.Float32bits(a[i]) &^ (1 << float32SignBitPos))
	}
}

func negGo(dst, a []float32) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	for i := range dst {
		dst[i] = -a[i]
	}
}

// copySign32Go is the pure-Go reference for CopySign: dst[i] carries |mag[i]|
// with the sign bit of sign[i]. It is the exact IEEE copysign bit formula (clear
// mag's sign bit, OR in sign's sign bit), so it matches the SIMD kernels
// bit-for-bit, including NaN payloads and signed zeros, and equals math.Copysign
// for every non-NaN input (math.Copysign's float64 round trip does not guarantee
// the same NaN payload). mag and sign are indexed independently, so dst may alias
// either.
func copySign32Go(dst, mag, sign []float32) {
	if len(dst) == 0 {
		return
	}
	_ = mag[len(dst)-1]
	_ = sign[len(dst)-1]
	for i := range dst {
		m := math.Float32bits(mag[i]) &^ (1 << float32SignBitPos)
		s := math.Float32bits(sign[i]) & (1 << float32SignBitPos)
		dst[i] = math.Float32frombits(m | s)
	}
}

func fmaGo(dst, a, b, c []float32) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	_ = b[len(dst)-1]
	_ = c[len(dst)-1]
	for i := range dst {
		dst[i] = a[i]*b[i] + c[i]
	}
}

func clampGo(dst, a []float32, minVal, maxVal float32) {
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

func dotProductBatch32Go(results []float32, rows [][]float32, vec []float32) {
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

// dotProductBatchMaxProducts is the work of one part of a long DotProductBatch call, about 20 us on a
// Cortex-A76 (see convolveMaxProducts). If four rows have more products than that, every part but the last
// has four rows and takes longer.
const dotProductBatchMaxProducts = 1 << 16

// dotProductBatchLong scores the rows of a long call in parts. Each but the last is a whole number of
// four rows, because the kernel for four rows and dotProduct add up in different orders. The check in
// dotProductBatch32 leaves four rows out, so a part never counts as long itself.
func dotProductBatchLong(results []float32, rows [][]float32, vec []float32) {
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
func dotProductBatchPart(results []float32, rows [][]float32, vec []float32) {
	dotProductBatch32(results, rows, vec)
}

func dotProductIndexedGo(dst, base, query []float32, rowIDs []uint32, dims int) {
	n := min(len(dst), len(rowIDs))
	if n == 0 {
		return
	}
	if dims <= 0 || len(query) == 0 {
		clear(dst[:n])
		return
	}
	for i := range n {
		dst[i] = dotProductIndexedOneGo(base, query, rowIDs[i], dims)
	}
}

func dotProductIndexedOneGo(base, query []float32, rowID uint32, dims int) float32 {
	if dims <= 0 || len(query) == 0 {
		return 0
	}
	offset, ok := rowOffsetUint32InBase(rowID, dims, len(base))
	if !ok {
		return 0
	}
	n := min(dims, len(query))
	if remaining := len(base) - offset; remaining < n {
		n = remaining
	}
	if n <= 0 {
		return 0
	}
	return dotProduct(base[offset:offset+n], query[:n])
}

func dotProductStridedGo(dst, base, query []float32, rowCount, dims, stride int) {
	if rowCount <= 0 || len(dst) == 0 {
		return
	}
	n := min(len(dst), rowCount)
	if dims <= 0 || stride <= 0 || len(query) == 0 {
		clear(dst[:n])
		return
	}
	for i := range n {
		dst[i] = dotProductStridedOneGo(base, query, i, dims, stride)
	}
}

func dotProductStridedOneGo(base, query []float32, row, dims, stride int) float32 {
	if row < 0 || dims <= 0 || stride <= 0 || len(query) == 0 {
		return 0
	}
	offset, ok := rowOffsetStrideInBase(row, stride, len(base))
	if !ok {
		return 0
	}
	n := min(dims, len(query))
	if remaining := len(base) - offset; remaining < n {
		n = remaining
	}
	if n <= 0 {
		return 0
	}
	return dotProduct(base[offset:offset+n], query[:n])
}

func rowOffsetUint32InBase(rowID uint32, stride, baseLen int) (int, bool) {
	if stride <= 0 || baseLen <= 0 {
		return 0, false
	}
	offset, ok := mulUint64(uint64(rowID), uint64(stride))
	if !ok || offset >= uint64(baseLen) {
		return 0, false
	}
	return int(offset), true
}

func rowOffsetStrideInBase(row, stride, baseLen int) (int, bool) {
	if row < 0 || stride <= 0 || baseLen <= 0 {
		return 0, false
	}
	offset, ok := mulUint64(uint64(row), uint64(stride))
	if !ok || offset >= uint64(baseLen) {
		return 0, false
	}
	return int(offset), true
}

func mulUint64(a, b uint64) (uint64, bool) {
	if a != 0 && b > ^uint64(0)/a {
		return 0, false
	}
	return a * b, true
}

func convolveValid32Go(dst, signal, kernel []float32) {
	kLen := len(kernel)
	for i := range dst {
		dst[i] = dotProductGo(signal[i:i+kLen], kernel)
	}
}

// convolveValidMaxAbsGo is the Go-level fused fallback for ConvolveValidMaxAbs:
// it loops over the dispatched dotProduct and folds the abs-max in, so it is
// bit-identical to max|ConvolveValid output| on every backend. The dedicated
// convolveValidMaxAbs* kernels supersede it where present.
func convolveValidMaxAbsGo(signal, kernel []float32) float32 {
	kLen := len(kernel)
	validLen := len(signal) - kLen + 1
	var m float32 // abs values are >= 0, so 0 is the correct identity
	for i := range validLen {
		v := dotProduct(signal[i:i+kLen], kernel)
		if v < 0 {
			v = -v
		}
		if v > m {
			m = v
		}
	}
	return m
}

// convolveMaxProducts is the most products that a kernel of ConvolveDecimate or ConvolveValidMaxAbs
// computes in one call, one output aside. The runtime cannot stop a goroutine in assembly, so a
// garbage collection has to wait until the kernel returns: on a Cortex-A76 about 0.33 ms for
// ConvolveDecimate with 1 tap, and at most 0.1 ms from 4 taps up to 65536. A call for a longer filter
// computes one output, however long that takes, and steps of ConvolveDecimate that miss the cache take
// longer too. The ARM64 kernels of ConvolveValid and ConvolveValidMaxAbs compute 8 outputs at a time,
// which are more products than this above 8192 taps, and up to 5 outputs twice.
const convolveMaxProducts = 1 << 16

// convolveValidMaxAbsLong splits a call that has more products. convolveValidMaxAbs32 hands it the
// arguments it was given, and gets the parts back. Its check leaves one output out, so a part never
// counts as long itself, however many taps there are. Any other part replaces one that is NaN, so a
// NaN hides no peak outside its own part, and the result is NaN only if every part is. The ARM64 kernel
// has a split of its own.
func convolveValidMaxAbsLong(signal, kernel []float32) float32 {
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
func convolveValidMaxAbsPart(signal, kernel []float32) float32 {
	return convolveValidMaxAbs32(signal, kernel)
}

// convolveDecimateLong computes the outputs of a long call in parts. It moves phase and not the
// start of signal, which can end before the output behind the last one.
func convolveDecimateLong(dst, signal, kernel []float32, factor, phase int) {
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
func convolveDecimatePart(dst, signal, kernel []float32, factor, phase int) {
	convolveDecimate32(dst, signal, kernel, factor, phase)
}

// convolveDecimate32Go is the pure-Go decimating valid convolution. It is the
// correctness oracle for the SIMD paths and the fallback on non-asm platforms.
func convolveDecimate32Go(dst, signal, kernel []float32, factor, phase int) {
	kLen := len(kernel)
	pos := phase
	for k := range dst {
		dst[k] = dotProductGo(signal[pos:pos+kLen], kernel)
		pos += factor
	}
}

func accumulateAdd32Go(dst, src []float32) {
	for i := range dst {
		dst[i] += src[i]
	}
}

func interleave2Go(dst, a, b []float32) {
	for i := range a {
		dst[i*2] = a[i]
		dst[i*2+1] = b[i]
	}
}

func deinterleave2Go(a, b, src []float32) {
	for i := range a {
		a[i] = src[i*2]
		b[i] = src[i*2+1]
	}
}

// interleaveNGo is the generic strided interleave: dst[i*nc+c] = srcs[c][i] for
// nc = len(srcs) streams and n frames. It is the portable fallback and the
// correctness reference for the SIMD specializations. The caller guarantees
// len(dst) >= n*nc and len(srcs[c]) >= n for every c.
func interleaveNGo(dst []float32, srcs [][]float32, n int) {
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
func deinterleaveNGo(dsts [][]float32, src []float32, n int) {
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

func convolveValidMultiGo(dsts [][]float32, signal []float32, kernels [][]float32, n, _ int) {
	// Kernel-major loop order: each kernel stays hot in cache for entire signal pass
	for k, kernel := range kernels {
		convolveValid32Go(dsts[k][:n], signal, kernel)
	}
}

func sqrt32Go(dst, a []float32) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	for i := range dst {
		dst[i] = float32(math.Sqrt(float64(a[i])))
	}
}

// absPow34Go is the pure-Go reference for AbsPow34: dst[i] = |src[i]|^(3/4),
// evaluated as sqrt(|x| * sqrt(|x|)) with every step at float32 precision so it
// matches the SIMD kernels bit-for-bit. The middle multiply MUST stay in float32
// (p := ax * s, both operands float32): widening it to float64 would suppress the
// intermediate overflow to +Inf (for |x| >~ 2^85.33) and underflow to 0 (tiny
// |x|) that are part of the AbsPow34 contract, mirroring C's sqrtf(a*sqrtf(a)).
// See the AbsPow34 doc comment.
func absPow34Go(dst, src []float32) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		ax := math.Float32frombits(math.Float32bits(src[i]) &^ (1 << float32SignBitPos))
		s := float32(math.Sqrt(float64(ax)))
		p := ax * s // genuine float32 product: overflows to +Inf / underflows to 0
		dst[i] = float32(math.Sqrt(float64(p)))
	}
}

// round32Go rounds each element to the nearest integer, half away from zero,
// matching math.Round. This is the trusted reference and the path that runs on
// architectures without SIMD.
func round32Go(dst, src []float32) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		dst[i] = float32(math.Round(float64(src[i])))
	}
}

func reciprocal32Go(dst, a []float32) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	for i := range dst {
		dst[i] = 1.0 / a[i]
	}
}

func minIdxGo(a []float32) int {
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

func maxIdxGo(a []float32) int {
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

func addScaledGo(dst []float32, alpha float32, s []float32) {
	for i := range dst {
		dst[i] += alpha * s[i]
	}
}

func cumulativeSum32Go(dst, a []float32) {
	if len(dst) == 0 {
		return
	}
	sum := float32(0)
	for i := range dst {
		sum += a[i]
		dst[i] = sum
	}
}

func variance32Go(a []float32, mean float32) float32 {
	var sum float32
	for _, v := range a {
		diff := v - mean
		sum += diff * diff
	}
	return sum / float32(len(a))
}

func euclideanDistance32Go(a, b []float32) float32 {
	var sum float32
	for i := range a {
		diff := a[i] - b[i]
		sum += diff * diff
	}
	return float32(math.Sqrt(float64(sum)))
}

// cubicInterpDotGo computes: Σ hist[i] * (a[i] + x*(b[i] + x*(c[i] + x*d[i])))
// Uses Horner's method for numerical stability.
func cubicInterpDotGo(hist, a, b, c, d []float32, x float32) float32 {
	var sum float32
	n := len(hist)
	n8 := n &^ unrollMask // Round down to multiple of 8

	// Unrolled loop: 8 elements per iteration (match AVX width)
	for i := 0; i < n8; i += 8 {
		// Horner's method: coef = a + x*(b + x*(c + x*d))
		coef0 := a[i] + x*(b[i]+x*(c[i]+x*d[i]))
		coef1 := a[i+1] + x*(b[i+1]+x*(c[i+1]+x*d[i+1]))
		coef2 := a[i+2] + x*(b[i+2]+x*(c[i+2]+x*d[i+2]))
		coef3 := a[i+3] + x*(b[i+3]+x*(c[i+3]+x*d[i+3]))
		coef4 := a[i+4] + x*(b[i+4]+x*(c[i+4]+x*d[i+4]))
		coef5 := a[i+5] + x*(b[i+5]+x*(c[i+5]+x*d[i+5]))
		coef6 := a[i+6] + x*(b[i+6]+x*(c[i+6]+x*d[i+6]))
		coef7 := a[i+7] + x*(b[i+7]+x*(c[i+7]+x*d[i+7]))

		sum += hist[i]*coef0 + hist[i+1]*coef1 + hist[i+2]*coef2 + hist[i+3]*coef3
		sum += hist[i+4]*coef4 + hist[i+5]*coef5 + hist[i+6]*coef6 + hist[i+7]*coef7
	}

	// Handle remainder
	for i := n8; i < n; i++ {
		coef := a[i] + x*(b[i]+x*(c[i]+x*d[i]))
		sum += hist[i] * coef
	}

	return sum
}

// sigmoid32Go computes sigmoid(x) = 1 / (1 + e^(-x)) using math.Exp.
// This is accurate but slower than SIMD approximations.
func sigmoid32Go(dst, src []float32) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		x := src[i]
		// Clamp extreme values for numerical stability
		switch {
		case x > sigmoidClampThreshold:
			dst[i] = 1.0
		case x < -sigmoidClampThreshold:
			dst[i] = 0.0
		default:
			dst[i] = float32(1.0 / (1.0 + math.Exp(float64(-x))))
		}
	}
}

// relu32Go computes ReLU(x) = max(0, x).
func relu32Go(dst, src []float32) {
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

// clampScale32Go performs fused clamp and scale operation.
func clampScale32Go(dst, src []float32, minVal, maxVal, scale float32) {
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

// tanh32Go computes hyperbolic tangent using math.Tanh for accuracy.
// This is the accurate implementation used as a fallback when SIMD is unavailable.
func tanh32Go(dst, src []float32) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		dst[i] = float32(math.Tanh(float64(src[i])))
	}
}

// exp32Go computes e^x using math.Exp.
func exp32Go(dst, src []float32) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		x := src[i]
		// Clamp extreme values
		switch {
		case x > expOverflowThreshold:
			dst[i] = float32(math.Exp(expOverflowThreshold)) // Prevent overflow
		case x < -expOverflowThreshold:
			dst[i] = 0.0 // Prevent underflow
		default:
			dst[i] = float32(math.Exp(float64(x)))
		}
	}
}

// logGo computes the natural logarithm: dst[i] = ln(src[i]).
// Edge cases follow math.Log: ln(0) = -Inf, ln(x<0) = NaN, ln(+Inf) = +Inf,
// ln(NaN) = NaN. This is the scalar reference and the fallback when no SIMD log
// kernel is selected.
func logGo(dst, src []float32) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		dst[i] = float32(math.Log(float64(src[i])))
	}
}

// log2Go computes the base-2 logarithm: dst[i] = log2(src[i]).
func log2Go(dst, src []float32) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		dst[i] = float32(math.Log2(float64(src[i])))
	}
}

// log10Go computes the base-10 logarithm: dst[i] = log10(src[i]).
func log10Go(dst, src []float32) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		dst[i] = float32(math.Log10(float64(src[i])))
	}
}

// log10FlooredAffineGo is the reference for Log10FlooredAffine. It computes in float64 and
// rounds once. The compare keeps a NaN in src and ignores a NaN floor.
func log10FlooredAffineGo(dst, src []float32, floor, alpha, beta float32) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		x := src[i]
		if x < floor {
			x = floor
		}
		dst[i] = float32(float64(alpha)*math.Log10(float64(x)) + float64(beta))
	}
}

// powGo raises each element to a scalar power: dst[i] = src[i]**exp.
// Edge cases follow math.Pow (for example pow(x, 0) = 1, pow(negative,
// non-integer) = NaN, pow(0, negative) = +Inf).
func powGo(dst, src []float32, exp float32) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	e := float64(exp)
	for i := range dst {
		dst[i] = float32(math.Pow(float64(src[i]), e))
	}
}

// powElemGo raises each base to its own exponent: dst[i] = base[i]**exp[i].
func powElemGo(dst, base, exp []float32) {
	if len(dst) == 0 {
		return
	}
	_ = base[len(dst)-1]
	_ = exp[len(dst)-1]
	for i := range dst {
		dst[i] = float32(math.Pow(float64(base[i]), float64(exp[i])))
	}
}

// Abramowitz and Stegun coefficients for E1. expE1A0..A5 are the 5.1.53
// polynomial (E1(x) + ln x for 0 < x < 1), highest degree first. expE1N0..N3 and
// expE1D0..D3 complete the 5.1.56 numerator and denominator, each of the form
// x^4 + N0*x^3 + N1*x^2 + N2*x + N3, whose ratio approximates x*exp(x)*E1(x)
// for x >= 1. The SIMD kernels hold the same values rounded to float32.
const (
	expE1A0 = 0.00107857
	expE1A1 = -0.00976004
	expE1A2 = 0.05519968
	expE1A3 = -0.24991055
	expE1A4 = 0.99999193
	expE1A5 = -0.57721566

	expE1N0 = 8.5733287401
	expE1N1 = 18.0590169730
	expE1N2 = 8.6347608925
	expE1N3 = 0.2677737343

	expE1D0 = 9.5733223454
	expE1D1 = 25.6329561486
	expE1D2 = 21.0996530827
	expE1D3 = 3.9584969228

	// expE1ZeroCutoff is the argument from which every path returns 0: E1(88)
	// is 6.8e-41, deep in the float32 subnormal range.
	expE1ZeroCutoff = 88.0
)

// expE1Scalar evaluates E1 by the Abramowitz and Stegun approximations in
// float64: 5.1.53 for 0 < x < 1 and 5.1.56 from 1 up to expE1ZeroCutoff.
// x <= 0 gives +Inf, x >= expE1ZeroCutoff (including +Inf) gives 0, and NaN
// stays NaN.
func expE1Scalar(x float64) float64 {
	switch {
	case x <= 0:
		return math.Inf(1)
	case x < 1:
		return -math.Log(x) + (((((expE1A0*x+expE1A1)*x+expE1A2)*x+expE1A3)*x+expE1A4)*x + expE1A5)
	case x < expE1ZeroCutoff:
		num := (((x+expE1N0)*x+expE1N1)*x+expE1N2)*x + expE1N3
		den := (((x+expE1D0)*x+expE1D1)*x+expE1D2)*x + expE1D3
		return num / den * math.Exp(-x) / x
	case x >= expE1ZeroCutoff:
		return 0
	default:
		return x // NaN
	}
}

// expE1Go computes the exponential integral E1 elementwise through float64
// and rounds to float32. It is the fallback when no SIMD E1 kernel is selected.
func expE1Go(dst, src []float32) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		dst[i] = float32(expE1Scalar(float64(src[i])))
	}
}

// int32ToFloat32ScaleGo converts int32 samples to float32 and scales.
// dst[i] = float32(src[i]) * scale
// Uses loop unrolling for better performance.
func int32ToFloat32ScaleGo(dst []float32, src []int32, scale float32) {
	n := len(src)
	n8 := n &^ unrollMask // Round down to multiple of 8

	// Unrolled loop: 8 elements per iteration
	for i := 0; i < n8; i += 8 {
		dst[i] = float32(src[i]) * scale
		dst[i+1] = float32(src[i+1]) * scale
		dst[i+2] = float32(src[i+2]) * scale
		dst[i+3] = float32(src[i+3]) * scale
		dst[i+4] = float32(src[i+4]) * scale
		dst[i+5] = float32(src[i+5]) * scale
		dst[i+6] = float32(src[i+6]) * scale
		dst[i+7] = float32(src[i+7]) * scale
	}

	// Handle remainder
	for i := n8; i < n; i++ {
		dst[i] = float32(src[i]) * scale
	}
}

// int32ToFloat32ScaleAddGo is the pure-Go reference for Int32ToFloat32ScaleAdd:
// dst[i] = a[i] + float32(src[i])*scale, with the product rounded to float32 before
// the add (two roundings, never an FMA). The explicit float32() on the product is
// load-bearing: without it the Go compiler may contract a[i] + float32(src[i])*scale
// into a single fused multiply-add on targets that fuse (arm64, amd64 at GOAMD64=v3
// or higher, and others), which rounds once and would break bit-parity with the SIMD
// kernels and with the two-pass Int32ToFloat32Scale + Add composition. Same contract
// as Float32ToInt32ScaleClamp (#155/#156); see #248.
func int32ToFloat32ScaleAddGo(dst, a []float32, src []int32, scale float32) {
	n := len(dst)
	if n == 0 {
		return
	}
	a = a[:n] // hoist the a/src bounds checks out of the loop
	src = src[:n]
	for i := range dst {
		dst[i] = a[i] + float32(float32(src[i])*scale)
	}
}

// pairSumScaleAddGo is the pure-Go reference for PairSumScaleAdd:
// dst[i] = acc[i] + c*(a[i]+b[i]) with three separate roundings (the sum, the
// product, the accumulate). The explicit float32() on both the sum and the product
// is load-bearing: the sum conversion pins the reference to a[i]+b[i] rounded
// before the multiply (never c*a + c*b), and the product conversion stops the Go
// compiler from contracting the multiply and the add into a fused multiply-add on
// targets that fuse (arm64, amd64 at GOAMD64=v3 or higher, and others), which would
// round once and break bit-parity with the SIMD kernels and the Add, Scale, Add
// composition (#156).
func pairSumScaleAddGo(dst, acc, a, b []float32, c float32) {
	n := len(dst)
	if n == 0 {
		return
	}
	acc = acc[:n] // hoist the acc/a/b bounds checks out of the loop
	a = a[:n]
	b = b[:n]
	for i := range dst {
		dst[i] = acc[i] + float32(c*float32(a[i]+b[i]))
	}
}

// int16ToFloat32ScaleGo converts int16 samples to float32 and scales.
// dst[i] = float32(src[i]) * scale
// int16 values are exactly representable in float32, so this is a single
// rounding (the multiply); the SIMD paths produce bit-identical results.
func int16ToFloat32ScaleGo(dst []float32, src []int16, scale float32) {
	for i := range src {
		dst[i] = float32(src[i]) * scale
	}
}

// float32ToInt16ScaleGo scales float32 samples and converts to int16 PCM.
// dst[i] = clamp(roundTiesToEven(src[i]*scale), -32768, 32767), with
// NaN -> 0, +Inf -> 32767, -Inf -> -32768.
//
// These are exactly the results of ARM64 FCVTNS + SQXTN; the AVX2 path and this
// fallback are written to match that bit-for-bit so output is identical across
// architectures. Rounding is round-to-nearest, ties to even (one LSB tighter
// than a truncating int16(f*scale) cast).
func float32ToInt16ScaleGo(dst []int16, src []float32, scale float32) {
	for i := range src {
		v := src[i] * scale
		switch {
		case v != v: // NaN
			dst[i] = 0
		case v >= math.MaxInt16: // includes +Inf
			dst[i] = math.MaxInt16
		case v <= math.MinInt16: // includes -Inf
			dst[i] = math.MinInt16
		default:
			dst[i] = int16(math.RoundToEven(float64(v)))
		}
	}
}

// float32ToInt32ScaleClampGo converts float32 to int32 in one pass:
//
//	v = src[i]*scale + offset, clamped to [minV, maxV], truncated toward zero.
//
// The multiply and the add are two SEPARATE float32 roundings, never contracted
// into an FMA: the product rounds to float32 before offset is added. The SIMD
// kernels emit VMULPS+VADDPS / FMUL+FADD (not VFMADD / FMLA) to match this
// bit-for-bit, so output is identical across architectures and against this
// reference. See #156 for the library-wide single-rounding contract.
//
// The float32(src[i]*scale) conversion is a mandatory rounding barrier: without
// it the Go compiler legally fuses src*scale+offset into a single FMADDS on
// arm64 (verified with go1.26 -gcflags=-S), which would round once and diverge
// from both the SIMD kernels and this reference's own intent.
//
// NaN -> 0 (matching Float32ToInt16Scale). +Inf clamps to maxV, -Inf to minV.
// Truncation toward zero matches Go's int32(v) and the hardware CVTTPS2DQ /
// FCVTZS. Callers must keep minV and maxV non-NaN and within the float32-
// representable int32 range: minV >= -2147483648.0 and maxV <= 2147483520.0
// (the largest float32 <= MaxInt32; float32(math.MaxInt32) rounds up to 2^31 and
// overflows). Outside that contract the conversion of an out-of-range value is
// architecture-dependent.
func float32ToInt32ScaleClampGo(dst []int32, src []float32, scale, offset, minV, maxV float32) {
	for i := range src {
		v := float32(src[i]*scale) + offset // two roundings; the conversion blocks FMA fusion
		if v != v {                         // NaN -> 0, as on both kernels
			dst[i] = 0
			continue
		}
		// Clamp order mirrors the kernels' FMAX(minV) then FMIN(maxV).
		if v < minV {
			v = minV
		}
		if v > maxV {
			v = maxV
		}
		dst[i] = int32(v) // truncate toward zero
	}
}

// float32ToInt32ScaleClampSignedGo is the pure-Go reference for
// Float32ToInt32ScaleClampSigned. The magnitude path is exactly
// float32ToInt32ScaleClampGo; the sign of sign[i] (IEEE-754 copysign, bit 31) is
// applied to the clamped value in the float domain before the truncating
// conversion. Truncation toward zero commutes with the sign, so the result
// equals copysign(int32(clamp(mag[i]*scale+offset, minV, maxV)), sign[i]).
func float32ToInt32ScaleClampSignedGo(dst []int32, mag, sign []float32, scale, offset, minV, maxV float32) {
	for i := range mag {
		v := float32(mag[i]*scale) + offset // two roundings; the conversion blocks FMA fusion
		if v != v {                         // NaN magnitude -> 0 (sign not applied), as on both kernels
			dst[i] = 0
			continue
		}
		// Clamp order mirrors the kernels' FMAX(minV) then FMIN(maxV).
		if v < minV {
			v = minV
		}
		if v > maxV {
			v = maxV
		}
		// Copysign in the float domain: |v| carrying sign[i]'s sign bit. This is
		// the same bit operation the AVX (VANDPS/VORPS) and NEON (BIT) kernels run
		// before their truncating conversion.
		v = math.Float32frombits(
			(math.Float32bits(v) &^ (1 << float32SignBitPos)) |
				(math.Float32bits(sign[i]) & (1 << float32SignBitPos)))
		dst[i] = int32(v) // truncate toward zero
	}
}

// float32ToUint8BucketGo is the pure-Go reference for Float32ToUint8Bucket; hi is
// float32(buckets-1). Any non-finite input (NaN, +Inf, -Inf) is tested on the
// input, before the affine, and maps to bucket 0. A finite input whose affine
// overflows to +Inf is not special: it clamps to hi like any large value.
//
// The multiply and the add are two SEPARATE float32 roundings (see #156): the
// float32(x*scale) conversion is the same mandatory FMA barrier as in
// float32ToInt32ScaleClampGo, so this matches the SIMD kernels bit for bit.
// A NaN affine (a NaN scale or offset, or 0 times an infinite scale) maps to 0,
// as on both kernels. The clamp order mirrors the kernels' max(v, 0) then
// min(v, hi), and v is then in [0, 255], so the truncating conversion is exact.
func float32ToUint8BucketGo(dst []uint8, src []float32, scale, offset, hi float32) {
	src = src[:min(len(dst), len(src))] // never extend dst into its capacity
	dst = dst[:len(src)]                // BCE hint
	for i, x := range src {
		if x != x || x == posInf || x == negInf { // non-finite input -> bucket 0
			dst[i] = 0
			continue
		}
		v := float32(x*scale) + offset // two roundings; the conversion blocks FMA fusion
		if v != v {                    // NaN affine -> 0, as on both kernels
			dst[i] = 0
			continue
		}
		if v < 0 {
			v = 0
		}
		if v > hi {
			v = hi
		}
		dst[i] = uint8(v) // truncate toward zero; v is in [0, 255]
	}
}

// ============================================================================
// SPLIT-FORMAT COMPLEX OPERATIONS (Pure Go)
// ============================================================================

// mulComplex32Go computes element-wise complex multiplication:
//
//	dstRe[i] = aRe[i]*bRe[i] - aIm[i]*bIm[i]
//	dstIm[i] = aRe[i]*bIm[i] + aIm[i]*bRe[i]
func mulComplex32Go(dstRe, dstIm, aRe, aIm, bRe, bIm []float32) {
	for i := range dstRe {
		ar, ai := aRe[i], aIm[i]
		br, bi := bRe[i], bIm[i]
		dstRe[i] = ar*br - ai*bi
		dstIm[i] = ar*bi + ai*br
	}
}

// mulConjComplex32Go computes element-wise multiplication by conjugate:
//
//	dstRe[i] = aRe[i]*bRe[i] + aIm[i]*bIm[i]
//	dstIm[i] = aIm[i]*bRe[i] - aRe[i]*bIm[i]
func mulConjComplex32Go(dstRe, dstIm, aRe, aIm, bRe, bIm []float32) {
	for i := range dstRe {
		ar, ai := aRe[i], aIm[i]
		br, bi := bRe[i], bIm[i]
		dstRe[i] = ar*br + ai*bi
		dstIm[i] = ai*br - ar*bi
	}
}

// absSqComplex32Go computes element-wise magnitude squared:
//
//	dst[i] = aRe[i]^2 + aIm[i]^2
func absSqComplex32Go(dst, aRe, aIm []float32) {
	for i := range dst {
		r, im := aRe[i], aIm[i]
		dst[i] = r*r + im*im
	}
}

// butterflyComplex32Go performs FFT butterfly with twiddle multiply:
//
//	temp = lower * twiddle (complex multiply)
//	upper, lower = upper + temp, upper - temp
func butterflyComplex32Go(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm []float32) {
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

// butterflyComplexStage32Go applies one radix-2 decimation-in-time stage in
// place over split-complex data. blocks is the number of complete 2*span
// blocks; the caller has already reconciled it against len(re)/len(im).
func butterflyComplexStage32Go(re, im []float32, span, blocks int, twRe, twIm []float32) {
	tr, ti := twRe[:span], twIm[:span]
	for b := range blocks {
		k := b * butterflyStageRadix * span
		mid, end := k+span, k+butterflyStageRadix*span
		upRe, upIm := re[k:mid:mid], im[k:mid:mid]
		loRe, loIm := re[mid:end:end], im[mid:end:end]
		butterflyComplex32Go(upRe, upIm, loRe, loIm, tr, ti)
	}
}

// butterflyComplexStage4x32Go applies one radix-4 decimation-in-time stage in
// place over split-complex data. blocks is the number of complete 4*span blocks;
// the caller has already reconciled it against len(re)/len(im). The six twiddle
// slices carry w^(2j), w^j and w^(3j) with w = exp(-2*pi*i/(4*span)); see
// ButterflyComplexStage4 for the convention. It is the source of truth for the
// operation: the SIMD kernels reproduce this arithmetic within rounding. It is
// the float32 counterpart of f64.butterflyComplexStage4x64Go.
func butterflyComplexStage4x32Go(re, im []float32, span, blocks int,
	tw1Re, tw1Im, tw2Re, tw2Im, tw3Re, tw3Im []float32) {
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
		// per-block reslice the radix-2 butterflyComplexStage32Go uses. Each reslice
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

// realFFTUnpack32Go performs the unpacking step of real FFT.
// For k in [1, len(outRe)-1], at most n-1:
//
//	X[k] = 0.5*(Z[k] + conj(Z[n-k])) + W[k]*(-0.5i)*(Z[k] - conj(Z[n-k]))
//
// STFTPlan.packInverseScalar (stft.go) hand-inlines this same per-bin math for
// small inverse transforms; keep the two in sync if the formula changes.
func realFFTUnpack32Go(outRe, outIm, zRe, zIm, twRe, twIm []float32, n int) {
	if n < realFFTUnpackMinN {
		return
	}
	// Reslice to exactly the range the loop touches, so the prover can discharge
	// the bounds checks from the loop condition alone. Without this the mirrored
	// index n-k defeats it and every iteration pays eight IsInBounds; the caller
	// has already validated these lengths, so the reslices cannot panic. This is
	// the only realFFTUnpack path on an AVX+FMA3 part without AVX2 (#204).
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

// realFFTPower32Go is the pure-Go reference for RealFFTPower: it unpacks each bin
// exactly as realFFTUnpack32Go does and writes the power |X[k]|^2 for k in [1, len(dst)-1].
// The magnitude-squared is a separate multiply and add here; the Go compiler may
// contract it into an FMA on targets that fuse (arm64, amd64 at GOAMD64=v3 or
// higher, and others such as ppc64, s390x, riscv64 and loong64), so dst[k] equals
// squaring realFFTUnpack32Go's output only to within rounding, and the exact bits
// are not portable. The dispatched SIMD kernels fuse it with an FMA, so they too
// agree with this reference only to within rounding. See RealFFTPower.
func realFFTPower32Go(dst, zRe, zIm, twRe, twIm []float32, n int) {
	if n < realFFTUnpackMinN {
		return
	}
	// Reslice to exactly the range the loop touches so the prover can discharge the
	// bounds checks from the loop condition alone; the mirror index n-k otherwise
	// defeats it, the same way realFFTUnpack32Go handles it. The caller has already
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

// reverse32Go reverses a slice in pure Go.
// dst[i] = src[n-1-i] for i in [0, n)
func reverse32Go(dst, src []float32) {
	n := len(src)
	// Check for in-place operation
	if &dst[0] == &src[0] {
		// In-place reversal: swap elements from both ends
		for i, j := 0, n-1; i < j; i, j = i+1, j-1 {
			dst[i], dst[j] = dst[j], dst[i]
		}
		return
	}
	// Out-of-place: copy in reverse order
	// Process 4 elements at a time for better performance
	i := 0
	for ; i+3 < n; i += 4 {
		j := n - 1 - i
		dst[i] = src[j]
		dst[i+1] = src[j-1]
		dst[i+2] = src[j-2]
		dst[i+3] = src[j-3]
	}
	// Handle remainder
	for ; i < n; i++ {
		dst[i] = src[n-1-i]
	}
}

// addSub32Go computes element-wise sum and difference in pure Go.
// sumDst[i] = a[i] + b[i], diffDst[i] = a[i] - b[i]
func addSub32Go(sumDst, diffDst, a, b []float32) {
	n := len(a)
	// Process 4 elements at a time for better performance
	i := 0
	for ; i+3 < n; i += 4 {
		a0, a1, a2, a3 := a[i], a[i+1], a[i+2], a[i+3]
		b0, b1, b2, b3 := b[i], b[i+1], b[i+2], b[i+3]
		sumDst[i] = a0 + b0
		sumDst[i+1] = a1 + b1
		sumDst[i+2] = a2 + b2
		sumDst[i+3] = a3 + b3
		diffDst[i] = a0 - b0
		diffDst[i+1] = a1 - b1
		diffDst[i+2] = a2 - b2
		diffDst[i+3] = a3 - b3
	}
	// Handle remainder
	for ; i < n; i++ {
		sumDst[i] = a[i] + b[i]
		diffDst[i] = a[i] - b[i]
	}
}

// minIdxOfSumGo is the bit-exact reference for the pairwise argmin-of-sum. Each
// candidate a[i]+b[i] is a single float32 addition (one rounding, never fused).
// The comparison is strict less-than, so ties resolve to the lowest index and a
// NaN candidate never displaces the incumbent (c < m is false when c is NaN,
// and if the first candidate is NaN nothing later can beat it). Returns (-1, 0)
// for empty input. This is the authority the SIMD kernels must match.
func minIdxOfSumGo(a, b []float32) (idx int, val float32) {
	n := min(len(a), len(b))
	if n == 0 {
		return -1, 0
	}
	val = a[0] + b[0]
	for i := 1; i < n; i++ {
		c := a[i] + b[i]
		if c < val {
			val = c
			idx = i
		}
	}
	return idx, val
}

// minIdxOfSumRowsGo is the batched sliding-window reference: row r slides the k
// window to base+r*slide and runs minIdxOfSumGo over it. The caller
// (MinIdxOfSumRows) validates that every reached window is in range before this
// runs. It is the bit-exact authority for the SIMD row kernels.
func minIdxOfSumRowsGo(vals []float32, idxs []int32, a, k []float32, base, slide int) {
	for r := range vals {
		off := base + r*slide
		i, v := minIdxOfSumGo(a, k[off:off+len(a)])
		vals[r] = v
		idxs[r] = int32(i)
	}
}

// minIdxOfSumRowsAddGo is the bit-exact reference for MinIdxOfSumRowsAdd. Per row r
// it takes minIdxOfSumGo over the k window (the same argmin as minIdxOfSumRowsGo),
// then gates on the minimum alone: v < limit writes node[r]+v and the argmin,
// anything else (v >= limit, NaN v, NaN limit, an empty a) writes sentinel and -1.
// node[r] is read before dst[r] is written, so dst == node exactly is safe. The
// caller validates the windows.
func minIdxOfSumRowsAddGo(dst []float32, idxs []int32, node, a, k []float32, base, slide int, limit, sentinel float32) {
	for r := range dst {
		off := base + r*slide
		i, v := minIdxOfSumGo(a, k[off:off+len(a)])
		if len(a) > 0 && v < limit {
			dst[r] = node[r] + v
			idxs[r] = int32(i)
		} else {
			dst[r] = sentinel
			idxs[r] = -1
		}
	}
}

// minIdxOfSumRowsScalar runs the scalar reference for a run of rows: the raw form
// (MinIdxOfSumRows) when node is empty, the fused form otherwise. vals is dst in
// the fused form.
func minIdxOfSumRowsScalar(vals []float32, idxs []int32, node, a, k []float32, base, slide int, limit, sentinel float32) {
	if len(node) == 0 {
		minIdxOfSumRowsGo(vals, idxs, a, k, base, slide)
		return
	}
	minIdxOfSumRowsAddGo(vals, idxs, node, a, k, base, slide, limit, sentinel)
}

// valsAliasNode reports whether vals and node start at the same element, the
// dst == node overlay of MinIdxOfSumRowsAdd. A dispatcher must then not recompute
// rows through an overlapping block: the recomputed row would read the node[r]+v
// it already wrote and add v a second time. The scalar reference reads node[r]
// before it writes dst[r], so it is safe.
func valsAliasNode(vals, node []float32) bool {
	return len(node) != 0 && &vals[0] == &node[0]
}

// nodeRows reslices node to rows [r, r+w) next to the matching vals rows, keeping
// a nil (raw mode) node nil.
func nodeRows(node []float32, r, w int) []float32 {
	if len(node) == 0 {
		return nil
	}
	return node[r : r+w]
}

// nodePtr returns the first node of the block of rows at r, or nil in raw mode.
func nodePtr(node []float32, r int) *float32 {
	if len(node) == 0 {
		return nil
	}
	return &node[r]
}

// minIdxBlockOff returns the first k index that a block of w rows starting at row r
// reads: the window start of its first row for slide +1, of its last row for -1.
func minIdxBlockOff(base, slide, r, w int) int {
	if slide < 0 {
		return base - r - (w - 1)
	}
	return base + r
}

// biquadCascadeGo is the pure-Go reference for BiquadCascade. It runs the
// cascade section by section: each section makes one pass with its state in
// locals, the first over src and the others in place over dst. That order gives
// the same bits as sample-by-sample, because a section's output depends only on
// its own input stream and state.
//
// The float32 conversion around each product is the mandatory FMA barrier (see
// #156): the sums need none, since Go evaluates + and - left to right and the
// converted products cannot fuse.
func biquadCascadeGo(dst, src, coeffs, state []float32) {
	src = src[:min(len(dst), len(src))] // never extend dst into its capacity
	dst = dst[:len(src)]
	if len(dst) == 0 {
		return
	}
	for k := range len(coeffs) / biquadCoeffs {
		c := coeffs[biquadCoeffs*k : biquadCoeffs*(k+1)]
		s := state[biquadStateLen*k : biquadStateLen*(k+1)]
		b0, b1, b2, a1, a2 := c[0], c[1], c[2], c[3], c[4]
		x1, x2, y1, y2 := s[0], s[1], s[2], s[3]
		in := src
		if k > 0 {
			in = dst
		}
		for i, x := range in[:len(dst)] {
			y := float32(b0*x) + float32(b1*x1) + float32(b2*x2) - float32(a1*y1) - float32(a2*y2)
			x2, x1 = x1, x
			y2, y1 = y1, y
			dst[i] = y
		}
		s[0], s[1], s[2], s[3] = x1, x2, y1, y2
	}
}
