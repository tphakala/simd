package f32

import (
	"math"
	"testing"

	"github.com/tphakala/simd/internal/steptest"
)

// CumulativeSum and NewSTFTPlan have no row. CumulativeSum is a Go loop on every target, and the plan runs no
// kernel before its first transform.
func TestRoutes(t *testing.T) {
	const taps = 9000 // a call with so many is long from a few outputs on
	x, y, dst, tw := make([]float32, 70000), make([]float32, taps), make([]float32, 128), make([]float32, 64)
	for i := range x {
		x[i] = float32(i%7) + 1
	}
	copy(y, x[1:])
	re, im := make([]float32, 512), make([]float32, 512) // zeros, because the stages work in place
	streams, outs := make([][]float32, 8), make([][]float32, 8)
	for i := range streams {
		streams[i], outs[i] = x[:16], make([]float32, 16)
	}
	rows, kernels := [][]float32{x[:64], x[:64], x[:64], x[:64], x[:64], x[:64], x[:64], x[:64]}, make([][]float32, 1)
	i16, i32, u8, ids := make([]int16, 64), make([]int32, 64), make([]uint8, 64), []uint32{0, 1, 2, 3, 4, 5, 6, 7}
	coeffs, state := make([]float32, 5*biquadCoeffs), make([]float32, 5*biquadStateLen)
	states := [][]float32{state[:2*biquadStateLen], make([]float32, 2*biquadStateLen)}
	spec := make([]complex64, 64)
	forTiers(t, func(t *testing.T) {
		t.Helper()
		steptest.Check(t, "Add", "AVXFMA 1 addAVX, SSE2 1 addSSE", "NEON 4 addNEON", func(n int) { Add(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Sub", "AVXFMA 1 subAVX, SSE2 1 subSSE", "NEON 4 subNEON", func(n int) { Sub(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Mul", "AVXFMA 1 mulAVX, SSE2 1 mulSSE", "NEON 4 mulNEON", func(n int) { Mul(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Div", "AVXFMA 32 divAVX, AVXFMA 8 divAVX, AVXFMA 1 divAVX, SSE2 1 divSSE", "NEON 4 divNEON", func(n int) { Div(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Scale", "AVXFMA 1 scaleAVX, SSE2 1 scaleSSE", "NEON 4 scaleNEON", func(n int) { Scale(dst[:n], x[:n], 2) })
		steptest.Check(t, "AddScalar", "AVXFMA 1 addScalarAVX, SSE2 1 addScalarSSE", "NEON 4 addScalarNEON", func(n int) { AddScalar(dst[:n], x[:n], 2) })
		steptest.Check(t, "SubFromScalar", "AVXFMA 1 negAVX addScalarAVX, SSE2 1 negSSE addScalarSSE", "NEON 4 negNEON addScalarNEON", func(n int) { SubFromScalar(dst[:n], x[:n], 2) })
		steptest.Check(t, "Affine", "AVXFMA 1 affineAVX, SSE2 1 affineSSE", "NEON 4 affineNEON", func(n int) { Affine(dst[:n], x[:n], 2, 3) })
		steptest.Check(t, "AddScaled", "AVXFMA 1 addScaledAVX, SSE2 1 addScaledSSE", "NEON 4 addScaledNEON", func(n int) { AddScaled(dst[:n], 2, x[:n]) })
		steptest.Check(t, "AccumulateAdd", "AVXFMA 1 addAVX, SSE2 1 addSSE", "NEON 4 addNEON", func(n int) { AccumulateAdd(dst, x[:n], 1) })
		steptest.Check(t, "FMA", "AVXFMA 1 fmaAVX, SSE2 1 fmaSSE", "NEON 4 fmaNEON", func(n int) { FMA(dst[:n], x[:n], y[:n], x[:n]) })
		steptest.Check(t, "MulAdd", "AVXFMA 1 fmaAVX, SSE2 1 fmaSSE", "NEON 4 fmaNEON", func(n int) { MulAdd(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Abs", "AVXFMA 1 absAVX, SSE2 1 absSSE", "NEON 4 absNEON", func(n int) { Abs(dst[:n], x[:n]) })
		steptest.Check(t, "Neg", "AVXFMA 1 negAVX, SSE2 1 negSSE", "NEON 4 negNEON", func(n int) { Neg(dst[:n], x[:n]) })
		steptest.Check(t, "Sqrt", "AVXFMA 32 sqrtAVX, AVXFMA 8 sqrtAVX, AVXFMA 1 sqrtAVX, SSE2 1 sqrtSSE", "NEON 4 sqrtNEON", func(n int) { Sqrt(dst[:n], x[:n]) })
		steptest.Check(t, "Reciprocal", "AVXFMA 32 reciprocalAVX, AVXFMA 8 reciprocalAVX, AVXFMA 1 reciprocalAVX, SSE2 1 reciprocalSSE", "NEON 4 reciprocalNEON", func(n int) { Reciprocal(dst[:n], x[:n]) })
		steptest.Check(t, "Clamp", "AVXFMA 1 clampAVX, SSE2 1 clampSSE", "NEON 4 clampNEON", func(n int) { Clamp(dst[:n], x[:n], 2, 3) })
		steptest.Check(t, "Normalize", "AVXFMA 1 dotProductAVX scaleAVX, SSE2 1 dotProductSSE scaleSSE", "NEON 4 dotProductNEON scaleNEON", func(n int) { Normalize(dst[:n], x[:n]) })
		steptest.Check(t, "Sum", "AVXFMA 32 sumAVX, AVXFMA 8 sumAVX, AVXFMA 1 sumAVX, SSE2 1 sumSSE", "NEON 4 sumNEON", func(n int) { Sum(x[:n]) })
		steptest.Check(t, "Mean", "AVXFMA 1 sumAVX, SSE2 1 sumSSE", "NEON 4 sumNEON", func(n int) { Mean(x[:n]) })
		steptest.Check(t, "Variance", "AVXFMA 1 sumAVX varianceAVX, SSE2 1 sumSSE varianceSSE", "NEON 4 sumNEON varianceNEON32", func(n int) { Variance(x[:n]) })
		steptest.Check(t, "StdDev", "AVXFMA 1 sumAVX varianceAVX, SSE2 1 sumSSE varianceSSE", "NEON 4 sumNEON varianceNEON32", func(n int) { StdDev(x[:n]) })
		steptest.Check(t, "variance32", "AVXFMA 32 varianceAVX, AVXFMA 8 varianceAVX, AVXFMA 1 varianceAVX, SSE2 16 varianceSSE, SSE2 4 varianceSSE, SSE2 1 varianceSSE", "NEON 4 varianceNEON32", func(n int) { variance32(x[:n], 3) }) // without the loops of sum
		steptest.Check(t, "DotProduct", "AVXFMA 32 dotProductAVX, AVXFMA 8 dotProductAVX, AVXFMA 1 dotProductAVX, SSE2 1 dotProductSSE", "NEON 4 dotProductNEON", func(n int) { DotProduct(x[:n], y[:n]) })
		steptest.Check(t, "WeightedSum", "AVXFMA 1 dotProductAVX, SSE2 1 dotProductSSE", "NEON 4 dotProductNEON", func(n int) { WeightedSum(x[:n], y[:n]) })
		steptest.Check(t, "SumOfSquares", "AVXFMA 1 dotProductAVX, SSE2 1 dotProductSSE", "NEON 4 dotProductNEON", func(n int) { SumOfSquares(x[:n]) })
		steptest.Check(t, "CopySign", "AVX 1 copySignAVX, SSE2 1 copySignSSE", "NEON 4 copySignNEON", func(n int) { CopySign(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "AbsPow34", "AVX 1 absPow34AVX, SSE2 1 absPow34SSE", "NEON 4 absPow34NEON", func(n int) { AbsPow34(dst[:n], x[:n]) })
		steptest.Check(t, "Round", "AVXFMA 1 roundAVX", "NEON 4 roundNEON", func(n int) { Round(dst[:n], x[:n]) })
		steptest.Check(t, "EuclideanDistance", "AVXFMA 32 euclideanDistanceAVX, AVXFMA 8 euclideanDistanceAVX, AVXFMA 1 euclideanDistanceAVX, SSE2 16 euclideanDistanceSSE, SSE2 4 euclideanDistanceSSE, SSE2 1 euclideanDistanceSSE", "NEON 32 euclideanDistanceNEON32, NEON 4 euclideanDistanceNEON32", func(n int) { EuclideanDistance(x[:n], y[:n]) })
		steptest.Check(t, "Min", "AVXFMA 8 minAVX, SSE2 8 minSSE", "NEON 4 minNEON", func(n int) { Min(x[:n]) })
		steptest.Check(t, "Max", "AVXFMA 8 maxAVX, SSE2 8 maxSSE", "NEON 4 maxNEON", func(n int) { Max(x[:n]) })
		steptest.Check(t, "MaxAbs", "AVXFMA 8 maxAbsAVX, SSE2 8 maxAbsSSE", "NEON 4 maxAbsNEON", func(n int) { MaxAbs(x[:n]) })
		steptest.Check(t, "ReLU", "AVX 1 reluAVX", "NEON 1 reluNEON", func(n int) { ReLU(dst[:n], x[:n]) })
		steptest.Check(t, "Sigmoid", "AVX2 1 sigmoidAVX", "NEON 1 sigmoidNEON", func(n int) { Sigmoid(dst[:n], x[:n]) })
		steptest.Check(t, "Tanh", "AVX2 1 tanhAVX", "NEON 1 tanhNEON", func(n int) { Tanh(dst[:n], x[:n]) })
		steptest.Check(t, "Exp", "AVX2 1 expAVX", "NEON 1 expNEON", func(n int) { Exp(dst[:n], x[:n]) })
		steptest.Check(t, "ExpE1", "AVX2 1 expE1AVX2", "NEON 2 expE1NEON", func(n int) { ExpE1(dst[:n], x[:n]) })
		steptest.Check(t, "ClampScale", "AVX 1 clampScaleAVX", "NEON 1 clampScaleNEON", func(n int) { ClampScale(dst[:n], x[:n], 2, 3, 4) })
		steptest.Check(t, "Log", "AVX2 16 logAVX, AVX2 8 logAVX, AVX2 1 logAVX", "NEON 16 logNEON32, NEON 4 logNEON32, NEON 1 logNEON32", func(n int) { Log(dst[:n], x[:n]) })
		steptest.Check(t, "Log2", "AVX2 1 logAVX", "NEON 1 logNEON32", func(n int) { Log2(dst[:n], x[:n]) })
		steptest.Check(t, "Log10", "AVX2 1 logAVX", "NEON 1 logNEON32", func(n int) { Log10(dst[:n], x[:n]) })
		steptest.Check(t, "Log10Floored", "AVX2 1 clampAVX logAVX, AVXFMA 1 clampAVX, SSE2 1 clampSSE", "NEON 4 clampNEON logNEON32, NEON 1 logNEON32", func(n int) { Log10Floored(dst[:n], x[:n], 2) })
		steptest.Check(t, "Log10FlooredAffine, smallest floor", "AVX2 1 log10FlooredAffineAVX2", "NEON 1 log10FlooredAffineNEON", func(n int) { Log10FlooredAffine(dst[:n], x[:n], 0x1p-126, 3, 4) })
		steptest.Check(t, "Log10FlooredAffine, largest floor", "AVX2 1 log10FlooredAffineAVX2", "NEON 1 log10FlooredAffineNEON", func(n int) { Log10FlooredAffine(dst[:n], x[:n], math.MaxFloat32, 3, 4) })
		steptest.Check(t, "Log10FlooredAffine, floor 0", "AVX2 1 clampAVX logAVX affineAVX", "NEON 4 clampNEON logNEON32 affineNEON, NEON 1 logNEON32", func(n int) { Log10FlooredAffine(dst[:n], x[:n], 0, 3, 4) })
		steptest.Check(t, "Pow", "AVX2 16 posFiniteAVX2 powAVX, AVX2 8 posFiniteAVX2 powAVX, AVX2 1 powAVX", "NEON 16 posFiniteNEON powNEON32, NEON 4 posFiniteNEON powNEON32, NEON 1 powNEON32", func(n int) { Pow(dst[:n], x[:n], 0.75) })
		steptest.Check(t, "Pow, negative exponent", "AVX2 8 posFiniteAVX2 powAVX, AVX2 1 powAVX", "NEON 4 posFiniteNEON powNEON32, NEON 1 powNEON32", func(n int) { Pow(dst[:n], x[:n], -0.75) })
		steptest.Check(t, "PowElem", "AVX2 16 posFiniteAVX2 allFiniteAVX2 powElemAVX, AVX2 8 posFiniteAVX2 allFiniteAVX2 powElemAVX, AVX2 1 powElemAVX", "NEON 16 posFiniteNEON allFiniteNEON powElemNEON32, NEON 4 posFiniteNEON allFiniteNEON powElemNEON32, NEON 1 powElemNEON32", func(n int) { PowElem(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "CubicInterpDot", "AVXFMA 8 cubicInterpDotAVX", "NEON 4 cubicInterpDotNEON", func(n int) { CubicInterpDot(x[:n], y[:n], x[:n], y[:n], x[:n], 0.5) })
		steptest.Check(t, "Interleave2", "AVXFMA 8 interleave2AVX", "NEON 4 interleave2NEON", func(n int) { Interleave2(dst[:2*n], x[:n], y[:n]) })
		steptest.Check(t, "Deinterleave2", "AVXFMA 8 deinterleave2AVX", "NEON 4 deinterleave2NEON", func(n int) { Deinterleave2(dst[:n], dst[32:32+n], x[:2*n]) })
		steptest.Check(t, "InterleaveN, 2 streams", "AVXFMA 8 interleave2AVX", "NEON 4 interleave2NEON", func(n int) { InterleaveN(dst[:2*n], streams[:2]) })
		steptest.Check(t, "InterleaveN, 3 streams", "AVX2 8 interleave3AVX", "NEON 4 interleave3NEON", func(n int) { InterleaveN(dst[:3*n], streams[:3]) })
		steptest.Check(t, "InterleaveN, 4 streams", "AVX 4 interleave4AVX", "NEON 4 interleave4NEON", func(n int) { InterleaveN(dst[:4*n], streams[:4]) })
		steptest.Check(t, "InterleaveN, 6 streams", "AVX2 8 interleave6AVX", "NEON 4 interleave6NEON", func(n int) { InterleaveN(dst[:6*n], streams[:6]) })
		steptest.Check(t, "InterleaveN, 8 streams", "AVX 8 interleave8AVX", "NEON 4 interleave8NEON", func(n int) { InterleaveN(dst[:8*n], streams[:8]) })
		steptest.Check(t, "DeinterleaveN, 2 streams", "AVXFMA 8 deinterleave2AVX", "NEON 4 deinterleave2NEON", func(n int) { DeinterleaveN(outs[:2], x[:2*n]) })
		steptest.Check(t, "DeinterleaveN, 3 streams", "AVX2 8 deinterleave3AVX", "NEON 4 deinterleave3NEON", func(n int) { DeinterleaveN(outs[:3], x[:3*n]) })
		steptest.Check(t, "DeinterleaveN, 4 streams", "AVX 4 deinterleave4AVX", "NEON 4 deinterleave4NEON", func(n int) { DeinterleaveN(outs[:4], x[:4*n]) })
		steptest.Check(t, "DeinterleaveN, 6 streams", "AVX2 8 deinterleave6AVX", "NEON 4 deinterleave6NEON", func(n int) { DeinterleaveN(outs[:6], x[:6*n]) })
		steptest.Check(t, "DeinterleaveN, 8 streams", "AVX 8 deinterleave8AVX", "NEON 4 deinterleave8NEON", func(n int) { DeinterleaveN(outs[:8], x[:8*n]) })
		steptest.Check(t, "DotProductBatch, length", "AVXFMA 32 dotProduct4AVX, AVXFMA 8 dotProduct4AVX, AVXFMA 1 dotProduct4AVX, SSE2 1 dotProductSSE", "NEON 1 dotProduct4NEON", func(n int) { DotProductBatch(dst[:8], rows, y[:n]) })
		steptest.Check(t, "DotProductBatch, rows", "AVXFMA 5 dotProduct4AVX dotProductAVX, AVXFMA 4 dotProduct4AVX, AVXFMA 1 dotProductAVX, SSE2 1 dotProductSSE", "NEON 5 dotProduct4NEON dotProductNEON, NEON 4 dotProduct4NEON, NEON 1 dotProductNEON", func(n int) { DotProductBatch(dst[:n], rows[:n], y[:64]) })
		steptest.Check(t, "DotProductIndexed, length", "AVXFMA 1 dotProduct4AVX, SSE2 1 dotProductSSE", "NEON 1 dotProduct4NEON", func(n int) { DotProductIndexed(dst[:8], x[:8*n], y, ids, n) })
		steptest.Check(t, "DotProductIndexed, rows", "AVXFMA 5 dotProduct4AVX dotProductAVX, AVXFMA 4 dotProduct4AVX, AVXFMA 1 dotProductAVX, SSE2 1 dotProductSSE", "NEON 5 dotProduct4NEON dotProductNEON, NEON 4 dotProduct4NEON, NEON 1 dotProductNEON", func(n int) { DotProductIndexed(dst[:n], x[:64*n], y, ids[:n], 64) })
		steptest.Check(t, "DotProductStrided, length", "AVXFMA 1 dotProduct4AVX, SSE2 1 dotProductSSE", "NEON 1 dotProduct4NEON", func(n int) { DotProductStrided(dst[:8], x[:7*70+n], y, 8, n, 70) })
		steptest.Check(t, "DotProductStrided, rows", "AVXFMA 5 dotProduct4AVX dotProductAVX, AVXFMA 4 dotProduct4AVX, AVXFMA 1 dotProductAVX, SSE2 1 dotProductSSE", "NEON 5 dotProduct4NEON dotProductNEON, NEON 4 dotProduct4NEON, NEON 1 dotProductNEON", func(n int) { DotProductStrided(dst[:n], x[:70*n-6], y, n, 64, 70) })
		steptest.Check(t, "ConvolveValid, outputs", "AVXFMA 1 dotProductAVX, SSE2 1 dotProductSSE", "NEON 11 convolveValidNEON, NEON 9 convolveValidNEON convolveDecimateNEON, NEON 8 convolveValidNEON, NEON 1 convolveDecimateNEON", func(n int) { ConvolveValid(dst[:n], x[:n+15], y[:16]) })
		steptest.Check(t, "ConvolveValid, long", "", "NEON 8 convolveValidPart convolveValidNEON, NEON 1 convolveDecimateNEON", func(n int) { ConvolveValid(dst[:n], x[:n+8999], y[:9000]) })
		steptest.Check(t, "ConvolveValidMulti, taps", "AVXFMA 1 dotProductAVX, SSE2 1 dotProductSSE", "NEON 1 convolveValidNEON", func(n int) { kernels[0] = y[:n]; ConvolveValidMulti(outs[:1], x[:n+7], kernels) })
		steptest.Check(t, "ConvolveDecimate, taps", "AVXFMA 32 convolveDecimateAVX, AVXFMA 8 convolveDecimateAVX, AVXFMA 1 convolveDecimateAVX, SSE2 1 convolveDecimateSSE", "NEON 1 convolveDecimateNEON", func(n int) { ConvolveDecimate(dst[:4], x[:n+6], y[:n], 2, 0) })
		steptest.Check(t, "ConvolveValidMaxAbs, outputs", "AVXFMA 1 convolveValidMaxAbsAVX, SSE2 1 convolveValidMaxAbsSSE", "NEON 8 convolveValidMaxAbsNEON, NEON 1 convolveValidMaxAbsNEON", func(n int) { ConvolveValidMaxAbs(x[:n+15], y[:16]) })
		steptest.Check(t, "ConvolveValidMaxAbsMulti, taps", "AVXFMA 32 convolveValidMaxAbsAVX, AVXFMA 8 convolveValidMaxAbsAVX, AVXFMA 1 convolveValidMaxAbsAVX, SSE2 1 convolveValidMaxAbsSSE", "NEON 1 convolveValidMaxAbsNEON", func(n int) { kernels[0] = y[:n]; ConvolveValidMaxAbsMulti(x[:n+7], kernels) })
		steptest.Check(t, "ConvolveValidMaxAbs, long, outputs", "", "NEON 9 convolveValidMaxAbsBlocksPart convolveValidMaxAbsNEON, NEON 1 convolveValidMaxAbsNEON", func(n int) { ConvolveValidMaxAbs(x[:n+8999], y[:9000]) })
		steptest.Check(t, "ConvolveValidMaxAbs, long, taps", "", "NEON 1 convolveValidMaxAbsBlocksPart convolveValidMaxAbsNEON", func(n int) { ConvolveValidMaxAbs(x, y[:n]) })
		steptest.Check(t, "MulComplex", "AVXFMA 8 mulComplexAVX", "NEON 4 mulComplexNEON", func(n int) { MulComplex(dst[:n], outs[0][:n], x[:n], y[:n], y[:n], x[:n]) })
		steptest.Check(t, "MulConjComplex", "AVXFMA 8 mulConjComplexAVX", "NEON 4 mulConjComplexNEON", func(n int) { MulConjComplex(dst[:n], outs[0][:n], x[:n], y[:n], y[:n], x[:n]) })
		steptest.Check(t, "AbsSqComplex", "AVXFMA 8 absSqComplexAVX", "NEON 4 absSqComplexNEON", func(n int) { AbsSqComplex(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "ButterflyComplex", "AVXFMA 8 butterflyComplexAVX", "NEON 4 butterflyComplexNEON", func(n int) { ButterflyComplex(dst[:n], outs[0][:n], outs[1][:n], outs[2][:n], x[:n], y[:n]) })
		steptest.Check(t, "ButterflyComplexStage, blocks of span 1", "AVXFMA 8 butterflyComplexStageAVX", "NEON 4 butterflyComplexStageNEON", func(n int) { ButterflyComplexStage(re[:2*n], im[:2*n], 1, tw, tw) })
		steptest.Check(t, "ButterflyComplexStage, one block", "AVXFMA 8 butterflyComplexStageAVX", "NEON 4 butterflyComplexStageNEON", func(n int) { ButterflyComplexStage(re[:2*n], im[:2*n], n, tw, tw) })
		steptest.Check(t, "ButterflyComplexStage, span", "AVXFMA 8 butterflyComplexStageAVX, AVXFMA 4 butterflyComplexStageAVX, AVXFMA 3 butterflyComplexStageAVX, AVXFMA 2 butterflyComplexStageAVX, AVXFMA 1 butterflyComplexStageAVX", "NEON 4 butterflyComplexStageNEON, NEON 3 butterflyComplexStageNEON, NEON 2 butterflyComplexStageNEON, NEON 1 butterflyComplexStageNEON", func(n int) { ButterflyComplexStage(re[:16+2*n], im[:16+2*n], n, tw, tw) })
		steptest.Check(t, "ButterflyComplexStage4, blocks of span 1", "AVXFMA 8 butterflyComplexStage4AVX", "NEON 4 butterflyComplexStage4NEON", func(n int) { ButterflyComplexStage4(re[:4*n], im[:4*n], 1, tw, tw, tw, tw, tw, tw) })
		steptest.Check(t, "ButterflyComplexStage4, one block", "AVXFMA 8 butterflyComplexStage4AVX", "NEON 4 butterflyComplexStage4NEON", func(n int) { ButterflyComplexStage4(re[:4*n], im[:4*n], n, tw, tw, tw, tw, tw, tw) })
		steptest.Check(t, "ButterflyComplexStage4, span", "AVXFMA 8 butterflyComplexStage4AVX, AVXFMA 5 butterflyComplexStage4AVX, AVXFMA 4 butterflyComplexStage4AVX, AVXFMA 2 butterflyComplexStage4AVX, AVXFMA 1 butterflyComplexStage4AVX", "NEON 4 butterflyComplexStage4NEON, NEON 2 butterflyComplexStage4NEON, NEON 1 butterflyComplexStage4NEON", func(n int) { ButterflyComplexStage4(re[:32+4*n], im[:32+4*n], n, tw, tw, tw, tw, tw, tw) })
		steptest.Check(t, "RealFFTUnpack", "AVXFMA 9 realFFTUnpackAVX", "NEON 5 realFFTUnpackNEON", func(n int) { RealFFTUnpack(dst[:n], outs[0][:n], x[:n], y[:n], tw, tw) })
		steptest.Check(t, "RealFFTPower", "AVXFMA 9 realFFTPowerAVX", "NEON 5 realFFTPowerNEON", func(n int) { RealFFTPower(dst[:n], x[:n], y[:n], tw, tw) })
		steptest.Check(t, "Int16ToFloat32Scale", "AVX2 8 int16ToFloat32ScaleAVX", "NEON 4 int16ToFloat32ScaleNEON", func(n int) { Int16ToFloat32Scale(dst[:n], i16[:n], 2) })
		steptest.Check(t, "Int32ToFloat32Scale", "AVX 8 int32ToFloat32ScaleAVX", "NEON 4 int32ToFloat32ScaleNEON", func(n int) { Int32ToFloat32Scale(dst[:n], i32[:n], 2) })
		steptest.Check(t, "Int32ToFloat32ScaleAdd", "AVX 8 int32ToFloat32ScaleAddAVX", "NEON 4 int32ToFloat32ScaleAddNEON", func(n int) { Int32ToFloat32ScaleAdd(dst[:n], x[:n], i32[:n], 2) })
		steptest.Check(t, "PairSumScaleAdd", "AVX 8 pairSumScaleAddAVX", "NEON 4 pairSumScaleAddNEON", func(n int) { PairSumScaleAdd(dst[:n], x[:n], y[:n], x[:n], 2) })
		steptest.Check(t, "Float32ToInt16Scale", "AVX2 8 float32ToInt16ScaleAVX", "NEON 4 float32ToInt16ScaleNEON", func(n int) { Float32ToInt16Scale(i16[:n], x[:n], 2) })
		steptest.Check(t, "Float32ToInt32ScaleClamp", "AVX 8 float32ToInt32ScaleClampAVX", "NEON 4 float32ToInt32ScaleClampNEON", func(n int) { Float32ToInt32ScaleClamp(i32[:n], x[:n], 2, 1, 3, 4) })
		steptest.Check(t, "Float32ToInt32ScaleClampSigned", "AVX 8 float32ToInt32ScaleClampSignedAVX", "NEON 4 float32ToInt32ScaleClampSignedNEON", func(n int) { Float32ToInt32ScaleClampSigned(i32[:n], x[:n], y[:n], 2, 1, 3, 4) })
		steptest.Check(t, "Float32ToUint8Bucket", "AVX2 16 float32ToUint8BucketAVX2", "NEON 16 float32ToUint8BucketNEON", func(n int) { Float32ToUint8Bucket(u8[:n], x[:n], 2, 1, 9) })
		steptest.Check(t, "Reverse", "AVX 8 reverseAVX", "NEON 4 reverseNEON", func(n int) { Reverse(dst[:n], x[:n]) })
		steptest.Check(t, "AddSub", "AVX 8 addSubAVX", "NEON 4 addSubNEON", func(n int) { AddSub(dst[:n], outs[0][:n], x[:n], y[:n]) })
		steptest.Check(t, "MinIdxOfSumRows", "AVX2 16 minIdxOfSumRows16AVX2, AVX2 8 minIdxOfSumRows8AVX2, AVX2 4 minIdxOfSumRows4AVX2", "NEON 8 minIdxOfSumRows8NEON, NEON 4 minIdxOfSumRows4NEON", func(n int) { MinIdxOfSumRows(dst[:n], i32[:n], x[:2], y[:100], 0, 1) })
		steptest.Check(t, "MinIdxOfSumRows, slide -1", "AVX2 16 minIdxOfSumRows16AVX2, AVX2 8 minIdxOfSumRows8AVX2, AVX2 4 minIdxOfSumRows4AVX2", "NEON 8 minIdxOfSumRows8NEON, NEON 4 minIdxOfSumRows4NEON", func(n int) { MinIdxOfSumRows(dst[:n], i32[:n], x[:2], y[:100], 64, -1) })
		steptest.Check(t, "MinIdxOfSumRows, rows behind 16", "AVX2 9 minIdxOfSumRows16AVX2, AVX2 5 minIdxOfSumRows16AVX2 minIdxOfSumRows8AVX2, AVX2 2 minIdxOfSumRows16AVX2 minIdxOfSumRows4AVX2, AVX2 1 minIdxOfSumRows16AVX2", "", func(n int) { MinIdxOfSumRows(dst[:16+n], i32[:16+n], x[:2], y[:100], 0, 1) })
		steptest.Check(t, "MinIdxOfSumRowsAdd, rows behind 16", "AVX2 9 minIdxOfSumRows16AVX2, AVX2 5 minIdxOfSumRows16AVX2 minIdxOfSumRows8AVX2, AVX2 2 minIdxOfSumRows16AVX2 minIdxOfSumRows4AVX2, AVX2 1 minIdxOfSumRows16AVX2", "", func(n int) { MinIdxOfSumRowsAdd(dst[:16+n], i32[:16+n], x[:16+n], x[:2], y[:100], 0, 1, 100, 200) })
		steptest.Check(t, "MinIdxOfSumRows, rows behind 8", "", "NEON 5 minIdxOfSumRows8NEON, NEON 2 minIdxOfSumRows8NEON minIdxOfSumRows4NEON, NEON 1 minIdxOfSumRows8NEON", func(n int) { MinIdxOfSumRows(dst[:8+n], i32[:8+n], x[:2], y[:100], 0, 1) })
		steptest.Check(t, "MinIdxOfSumRowsAdd, rows behind 8", "", "NEON 5 minIdxOfSumRows8NEON, NEON 2 minIdxOfSumRows8NEON minIdxOfSumRows4NEON, NEON 1 minIdxOfSumRows8NEON", func(n int) { MinIdxOfSumRowsAdd(dst[:8+n], i32[:8+n], x[:8+n], x[:2], y[:100], 0, 1, 100, 200) })
		steptest.Check(t, "MinIdxOfSumRowsAdd", "AVX2 16 minIdxOfSumRows16AVX2, AVX2 8 minIdxOfSumRows8AVX2, AVX2 4 minIdxOfSumRows4AVX2", "NEON 8 minIdxOfSumRows8NEON, NEON 4 minIdxOfSumRows4NEON", func(n int) { MinIdxOfSumRowsAdd(dst[:n], i32[:n], x[:n], x[:2], y[:100], 0, 1, 100, 200) })
		steptest.Check(t, "BiquadCascade, 2 sections", "AVX 32 biquadCascade4AVX", "NEON 32 biquadCascade4NEON", func(n int) { BiquadCascade(dst[:n], x[:n], coeffs[:2*biquadCoeffs], state[:2*biquadStateLen]) })
		steptest.Check(t, "BiquadCascade, 5 sections", "AVX2 13 biquadCascade8AVX2, AVX 16 biquadCascade4AVX", "NEON 13 biquadCascade8NEON", func(n int) { BiquadCascade(dst[:n], x[:n], coeffs, state) })
		steptest.Check(t, "BiquadCascadeN", "AVX 8 biquadCascadePair4AVX", "NEON 8 biquadCascadePair4NEON", func(n int) { BiquadCascadeN(outs[:2], [][]float32{x[:n], y[:n]}, coeffs[:2*biquadCoeffs], states) })
		ffts := map[int]*RealFFT{}
		steptest.Check(t, "RealFFT.Forward, 64<<n", "AVX2 3 realFFTFirstAVX2 realFFTPassAVX2 realFFTLast4AVX2 realFFTSplitAVX2, AVX2 2 realFFTFirstAVX2 realFFTPassAVX2 realFFTLast2AVX2 realFFTSplitAVX2, AVX2 1 realFFTFirstAVX2 realFFTLast8AVX2 realFFTSplitAVX2, SSE2 3 realFFTFirstSSE2 realFFTPassSSE2 realFFTLast4SSE2 realFFTSplitSSE2, SSE2 2 realFFTFirstSSE2 realFFTPassSSE2 realFFTLast2SSE2 realFFTSplitSSE2, SSE2 1 realFFTFirstSSE2 realFFTLast8SSE2 realFFTSplitSSE2", "NEON 3 realFFTFirstNEON realFFTPassNEON realFFTLast4NEON realFFTSplitNEON, NEON 2 realFFTFirstNEON realFFTPassNEON realFFTLast2NEON realFFTSplitNEON, NEON 1 realFFTFirstNEON realFFTLast8NEON realFFTSplitNEON", func(n int) {
			size := 64 << min(n, 3) // the kernels repeat from the next size on
			if ffts[size] == nil {
				ffts[size], _ = NewRealFFT(size)
			}
			ffts[size].Forward(re, im, x, nil)
		})
		plans := map[int]*STFTPlan{}
		steptest.Check(t, "STFTPlan.IRFFT, 8<<n", "AVXFMA 2 realFFTUnpackAVX scaleAVX interleave2AVX, SSE2 2 scaleSSE", "NEON 2 butterflyComplexStage4NEON realFFTUnpackNEON scaleNEON interleave2NEON, NEON 1 butterflyComplexStageNEON", func(n int) {
			size := 8 << min(n, 2)
			if plans[size] == nil {
				plans[size], _ = NewSTFTPlan(size)
			}
			plans[size].IRFFT(dst[:size], spec[:size/2+1])
		})
	})
}
