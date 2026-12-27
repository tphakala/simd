//go:build !amd64 && !arm64

package f64

// Fallback implementations for unsupported architectures

func dotProduct(a, b []float64) float64                { return dotProductGo(a, b) }
func add(dst, a, b []float64)                          { addGo(dst, a, b) }
func sub(dst, a, b []float64)                          { subGo(dst, a, b) }
func mul(dst, a, b []float64)                          { mulGo(dst, a, b) }
func div(dst, a, b []float64)                          { divGo(dst, a, b) }
func scale(dst, a []float64, s float64)                { scaleGo(dst, a, s) }
func addScalar(dst, a []float64, s float64)            { addScalarGo(dst, a, s) }
func subFromScalar64(dst, a []float64, s float64)      { subFromScalarGo(dst, a, s) }
func sum(a []float64) float64                          { return sumGo(a) }
func min64(a []float64) float64                        { return minGo(a) }
func max64(a []float64) float64                        { return maxGo(a) }
func maxAbs64(a []float64) float64                     { return maxAbsGo(a) }
func abs64(dst, a []float64)                           { absGo(dst, a) }
func neg64(dst, a []float64)                           { negGo(dst, a) }
func fma64(dst, a, b, c []float64)                     { fmaGo(dst, a, b, c) }
func clamp64(dst, a []float64, minVal, maxVal float64) { clampGo(dst, a, minVal, maxVal) }
func sqrt64(dst, a []float64)                          { sqrt64Go(dst, a) }
func reciprocal64(dst, a []float64)                    { reciprocal64Go(dst, a) }
func round64(dst, src []float64)                       { round64Go(dst, src) }
func variance64(a []float64, mean float64) float64     { return variance64Go(a, mean) }
func euclideanDistance64(a, b []float64) float64       { return euclideanDistance64Go(a, b) }
func cumulativeSum64(dst, a []float64)                 { cumulativeSum64Go(dst, a) }

func affine64(dst, a []float64, alpha, beta float64) {
	affineGo(dst, a, alpha, beta)
}
func dotProductBatch64(results []float64, rows [][]float64, vec []float64) {
	dotProductBatch64Go(results, rows, vec)
}
func convolveValid64(dst, signal, kernel []float64) { convolveValid64Go(dst, signal, kernel) }
func convolveValidMaxAbs64(signal, kernel []float64) float64 {
	return convolveValidMaxAbsGo(signal, kernel)
}
func convolveDecimate64(dst, signal, kernel []float64, factor, phase int) {
	convolveDecimate64Go(dst, signal, kernel, factor, phase)
}
func accumulateAdd64(dst, src []float64) { accumulateAdd64Go(dst, src) }
func autocorrelate64(autoc, x []float64) {
	autocorrelateGo(autoc, x)
}
func interleave2_64(dst, a, b []float64)   { interleave2Go(dst, a, b) }
func deinterleave2_64(a, b, src []float64) { deinterleave2Go(a, b, src) }
func interleaveN64(dst []float64, srcs [][]float64, n int) {
	interleaveNGo(dst, srcs, n)
}
func deinterleaveN64(dsts [][]float64, src []float64, n int) {
	deinterleaveNGo(dsts, src, n)
}
func convolveValidMulti64(dsts [][]float64, signal []float64, kernels [][]float64, n, kLen int) {
	convolveValidMultiGo(dsts, signal, kernels, n, kLen)
}
func minIdx64(a []float64) int                              { return minIdxGo64(a) }
func maxIdx64(a []float64) int                              { return maxIdxGo64(a) }
func addScaled64(dst []float64, alpha float64, s []float64) { addScaledGo64(dst, alpha, s) }
func cubicInterpDot64(hist, a, b, c, d []float64, x float64) float64 {
	return cubicInterpDotGo(hist, a, b, c, d, x)
}
func sigmoid64(dst, src []float64) { sigmoid64Go(dst, src) }
func relu64(dst, src []float64)    { relu64Go(dst, src) }
func clampScale64(dst, src []float64, minVal, maxVal, scale float64) {
	clampScale64Go(dst, src, minVal, maxVal, scale)
}
func tanh64(dst, src []float64) { tanh64Go(dst, src) }
func exp64(dst, src []float64)  { exp64Go(dst, src) }

func log64(dst, src []float64)              { logGo(dst, src) }
func log2_64(dst, src []float64)            { log2Go(dst, src) }
func log10_64(dst, src []float64)           { log10Go(dst, src) }
func pow64(dst, src []float64, exp float64) { powGo(dst, src, exp) }
func powElem64(dst, base, exp []float64)    { powElemGo(dst, base, exp) }
func butterflyComplex64(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm []float64) {
	butterflyComplex64Go(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm)
}
func butterflyComplexStage64(re, im []float64, span, blocks int, twRe, twIm []float64) {
	butterflyComplexStage64Go(re, im, span, blocks, twRe, twIm)
}

func butterflyComplexStage4x64(re, im []float64, span, blocks int,
	tw1Re, tw1Im, tw2Re, tw2Im, tw3Re, tw3Im []float64) {
	butterflyComplexStage4x64Go(re, im, span, blocks, tw1Re, tw1Im, tw2Re, tw2Im, tw3Re, tw3Im)
}

// realFFTBlock is 1 without a vector kernel: the Go loop writes one bin at a time.
const realFFTBlock = 1

func realFFTUnpack64(outRe, outIm, zRe, zIm, twRe, twIm []float64, n int) {
	realFFTUnpack64Go(outRe, outIm, zRe, zIm, twRe, twIm, n)
}

func realFFTPower64(dst, zRe, zIm, twRe, twIm []float64, n int) {
	realFFTPower64Go(dst, zRe, zIm, twRe, twIm, n)
}

func int32ToFloat64Mul(dst []float64, src []int32, b []float64) {
	int32ToFloat64MulGo(dst, src, b)
}

func vecMat(dst, x, m []float64, stride int) { vecMatGo(dst, x, m, stride) }

func quantizePow34Bands(dst []int32, src []float64, widths []int, scales []float64, rounding, limit, z float64) {
	quantizePow34BandsGo(dst, src, widths, scales, rounding, limit, z)
}
