package f64

import (
	"testing"

	"github.com/tphakala/simd/internal/steptest"
)

// CumulativeSum and NewSTFTPlan have no row. CumulativeSum is a Go loop on every target, and the plan runs no
// kernel before its first transform.
func TestRoutes(t *testing.T) {
	const taps = 9000 // a call with so many is long from a few outputs on
	x, y, dst, tw := make([]float64, 70000), make([]float64, taps), make([]float64, 128), make([]float64, 64)
	for i := range x {
		x[i] = float64(i%7) + 1
	}
	copy(y, x[1:])
	re, im := make([]float64, 512), make([]float64, 512) // zeros, because the stages work in place
	streams, outs := make([][]float64, 8), make([][]float64, 8)
	for i := range streams {
		streams[i], outs[i] = x[:16], make([]float64, 16)
	}
	rows, kernels := [][]float64{x[:64], x[:64], x[:64], x[:64], x[:64], x[:64], x[:64], x[:64]}, make([][]float64, 1)
	const vecMatRows = 3<<15/32 - 2     // two rows more make a matrix of 32 columns large enough for row pairs
	const vecMatCols8Rows = 3 << 15 / 8 // and so many make one of 8 columns large enough
	m, i32, widths, scales := make([]float64, 18*vecMatCols8Rows), make([]int32, 64), make([]int, 1), []float64{1}
	dft, _ := NewDFTPlan(128)
	spec := make([]complex128, 64)
	forTiers(t, func(t *testing.T) {
		t.Helper()
		steptest.Check(t, "Add", "AVX 1 addAVX, SSE2 1 addSSE2", "NEON 2 addNEON", func(n int) { Add(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Sub", "AVX 1 subAVX, SSE2 1 subSSE2", "NEON 2 subNEON", func(n int) { Sub(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Mul", "AVX 1 mulAVX, SSE2 1 mulSSE2", "NEON 2 mulNEON", func(n int) { Mul(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Div", "AVX 16 divAVX, AVX 4 divAVX, AVX 1 divAVX, SSE2 1 divSSE2", "NEON 2 divNEON", func(n int) { Div(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Scale", "AVX 1 scaleAVX, SSE2 1 scaleSSE2", "NEON 2 scaleNEON", func(n int) { Scale(dst[:n], x[:n], 2) })
		steptest.Check(t, "AddScalar", "AVX 1 addScalarAVX, SSE2 1 addScalarSSE2", "NEON 2 addScalarNEON", func(n int) { AddScalar(dst[:n], x[:n], 2) })
		steptest.Check(t, "SubFromScalar", "AVX 1 negAVX addScalarAVX, SSE2 1 negSSE2 addScalarSSE2", "NEON 2 negNEON addScalarNEON", func(n int) { SubFromScalar(dst[:n], x[:n], 2) })
		steptest.Check(t, "Affine", "AVX 1 affineAVX, SSE2 1 affineSSE2", "NEON 2 affineNEON", func(n int) { Affine(dst[:n], x[:n], 2, 3) })
		steptest.Check(t, "AddScaled", "AVXFMA 1 addScaledAVX, SSE2 1 addScaledSSE2", "NEON 2 addScaledNEON", func(n int) { AddScaled(dst[:n], 2, x[:n]) })
		steptest.Check(t, "AccumulateAdd", "AVX 1 addAVX, SSE2 1 addSSE2", "NEON 2 addNEON", func(n int) { AccumulateAdd(dst, x[:n], 1) })
		steptest.Check(t, "FMA", "AVXFMA 1 fmaAVX, SSE2 1 fmaSSE2", "NEON 2 fmaNEON", func(n int) { FMA(dst[:n], x[:n], y[:n], x[:n]) })
		steptest.Check(t, "MulAdd", "AVXFMA 1 fmaAVX, SSE2 1 fmaSSE2", "NEON 2 fmaNEON", func(n int) { MulAdd(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Abs", "AVX 1 absAVX, SSE2 1 absSSE2", "NEON 2 absNEON", func(n int) { Abs(dst[:n], x[:n]) })
		steptest.Check(t, "Neg", "AVX 1 negAVX, SSE2 1 negSSE2", "NEON 2 negNEON", func(n int) { Neg(dst[:n], x[:n]) })
		steptest.Check(t, "Sqrt", "AVX 16 sqrtAVX, AVX 4 sqrtAVX, AVX 1 sqrtAVX, SSE2 1 sqrtSSE2", "NEON 2 sqrtNEON", func(n int) { Sqrt(dst[:n], x[:n]) })
		steptest.Check(t, "Reciprocal", "AVX 16 reciprocalAVX, AVX 4 reciprocalAVX, AVX 1 reciprocalAVX, SSE2 1 reciprocalSSE2", "NEON 2 reciprocalNEON", func(n int) { Reciprocal(dst[:n], x[:n]) })
		steptest.Check(t, "Clamp", "AVX 1 clampAVX, SSE2 1 clampSSE2", "NEON 2 clampNEON", func(n int) { Clamp(dst[:n], x[:n], 2, 3) })
		steptest.Check(t, "Normalize", "AVX 1 scaleAVX, SSE2 1 scaleSSE2", "NEON 2 scaleNEON", func(n int) { Normalize(dst[:n], x[:n]) })
		steptest.Check(t, "Sum", "AVX 16 sumAVX, AVX 4 sumAVX, AVX 1 sumAVX, SSE2 1 sumSSE2", "NEON 2 sumNEON", func(n int) { Sum(x[:n]) })
		steptest.Check(t, "Mean", "AVX 1 sumAVX, SSE2 1 sumSSE2", "NEON 2 sumNEON", func(n int) { Mean(x[:n]) })
		steptest.Check(t, "Variance", "AVXFMA 1 sumAVX varianceAVX, AVX 1 sumAVX varianceSSE2, SSE2 1 sumSSE2 varianceSSE2", "NEON 2 sumNEON varianceNEON", func(n int) { Variance(x[:n]) })
		steptest.Check(t, "StdDev", "AVXFMA 1 sumAVX varianceAVX, AVX 1 sumAVX varianceSSE2, SSE2 1 sumSSE2 varianceSSE2", "NEON 2 sumNEON varianceNEON", func(n int) { StdDev(x[:n]) })
		steptest.Check(t, "variance64", "AVXFMA 16 varianceAVX, AVXFMA 4 varianceAVX, AVXFMA 1 varianceAVX, SSE2 8 varianceSSE2, SSE2 2 varianceSSE2, SSE2 1 varianceSSE2", "NEON 2 varianceNEON", func(n int) { variance64(x[:n], 3) }) // without the loops of sum
		steptest.Check(t, "DotProduct", "AVXFMA 16 dotProductAVX, AVXFMA 4 dotProductAVX, AVXFMA 1 dotProductAVX, SSE2 1 dotProductSSE2", "NEON 2 dotProductNEON", func(n int) { DotProduct(x[:n], y[:n]) })
		steptest.Check(t, "WeightedSum", "AVXFMA 1 dotProductAVX, SSE2 1 dotProductSSE2", "NEON 2 dotProductNEON", func(n int) { WeightedSum(x[:n], y[:n]) })
		steptest.Check(t, "SumOfSquares", "AVXFMA 1 dotProductAVX, SSE2 1 dotProductSSE2", "NEON 2 dotProductNEON", func(n int) { SumOfSquares(x[:n]) })
		steptest.Check(t, "Round", "AVX 1 roundAVX", "NEON 2 roundNEON", func(n int) { Round(dst[:n], x[:n]) })
		steptest.Check(t, "EuclideanDistance", "AVXFMA 16 euclideanDistanceAVX, AVXFMA 4 euclideanDistanceAVX, AVXFMA 1 euclideanDistanceAVX, SSE2 1 euclideanDistanceSSE2", "NEON 32 euclideanDistanceNEON, NEON 2 euclideanDistanceNEON", func(n int) { EuclideanDistance(x[:n], y[:n]) })
		steptest.Check(t, "Min", "AVX 4 minAVX, SSE2 4 minSSE2", "NEON 2 minNEON", func(n int) { Min(x[:n]) })
		steptest.Check(t, "Max", "AVX 4 maxAVX, SSE2 4 maxSSE2", "NEON 2 maxNEON", func(n int) { Max(x[:n]) })
		steptest.Check(t, "MaxAbs", "AVX 4 maxAbsAVX, SSE2 4 maxAbsSSE2", "NEON 2 maxAbsNEON", func(n int) { MaxAbs(x[:n]) })
		steptest.Check(t, "ReLU", "AVX 1 reluAVX", "NEON 1 reluNEON64", func(n int) { ReLU(dst[:n], x[:n]) })
		steptest.Check(t, "Sigmoid", "AVX2 1 sigmoidAVX", "NEON 1 sigmoidNEON64", func(n int) { Sigmoid(dst[:n], x[:n]) })
		steptest.Check(t, "Tanh", "AVX2 1 tanhAVX", "NEON 1 tanhNEON64", func(n int) { Tanh(dst[:n], x[:n]) })
		steptest.Check(t, "Exp", "AVX2 1 expAVX", "NEON 1 expNEON64", func(n int) { Exp(dst[:n], x[:n]) })
		steptest.Check(t, "ClampScale", "AVX 1 clampScaleAVX", "NEON 1 clampScaleNEON64", func(n int) { ClampScale(dst[:n], x[:n], 2, 3, 4) })
		steptest.Check(t, "Log", "AVX2 8 logAVX, AVX2 4 logAVX, AVX2 1 logAVX", "NEON 8 logNEON64, NEON 2 logNEON64, NEON 1 logNEON64", func(n int) { Log(dst[:n], x[:n]) })
		steptest.Check(t, "Log2", "AVX2 1 logAVX", "NEON 1 logNEON64", func(n int) { Log2(dst[:n], x[:n]) })
		steptest.Check(t, "Log10", "AVX2 1 logAVX", "NEON 1 logNEON64", func(n int) { Log10(dst[:n], x[:n]) })
		steptest.Check(t, "Log10Floored", "AVX2 1 clampAVX logAVX, AVX 1 clampAVX, SSE2 1 clampSSE2", "NEON 2 clampNEON logNEON64, NEON 1 logNEON64", func(n int) { Log10Floored(dst[:n], x[:n], 2) })
		steptest.Check(t, "Pow", "AVX2 4 posFiniteAVX2 powAVX, AVX2 1 powAVX", "NEON 8 posFiniteNEON powNEON64, NEON 2 posFiniteNEON powNEON64, NEON 1 powNEON64", func(n int) { Pow(dst[:n], x[:n], 0.75) })
		steptest.Check(t, "Pow, negative exponent", "AVX2 4 posFiniteAVX2 powAVX, AVX2 1 powAVX", "NEON 2 posFiniteNEON powNEON64, NEON 1 powNEON64", func(n int) { Pow(dst[:n], x[:n], -0.75) })
		steptest.Check(t, "PowElem", "AVX2 4 posFiniteAVX2 allFiniteAVX2 powElemAVX, AVX2 1 powElemAVX", "NEON 8 posFiniteNEON allFiniteNEON powElemNEON64, NEON 2 posFiniteNEON allFiniteNEON powElemNEON64, NEON 1 powElemNEON64", func(n int) { PowElem(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "CubicInterpDot", "AVXFMA 16 cubicInterpDotAVX, AVXFMA 4 cubicInterpDotAVX", "NEON 2 cubicInterpDotNEON", func(n int) { CubicInterpDot(x[:n], y[:n], x[:n], y[:n], x[:n], 0.5) })
		steptest.Check(t, "Interleave2", "AVX 4 interleave2AVX, SSE2 4 interleave2SSE2", "NEON 2 interleave2NEON", func(n int) { Interleave2(dst[:2*n], x[:n], y[:n]) })
		steptest.Check(t, "Deinterleave2", "AVX 4 deinterleave2AVX, SSE2 4 deinterleave2SSE2", "NEON 2 deinterleave2NEON", func(n int) { Deinterleave2(dst[:n], dst[32:32+n], x[:2*n]) })
		steptest.Check(t, "InterleaveN, 2 streams", "AVX 4 interleave2AVX, SSE2 4 interleave2SSE2", "NEON 2 interleave2NEON", func(n int) { InterleaveN(dst[:2*n], streams[:2]) })
		steptest.Check(t, "InterleaveN, 3 streams", "AVX2 4 interleave3AVX", "NEON 2 interleave3NEON", func(n int) { InterleaveN(dst[:3*n], streams[:3]) })
		steptest.Check(t, "InterleaveN, 4 streams", "AVX 4 interleave4AVX", "NEON 2 interleave4NEON", func(n int) { InterleaveN(dst[:4*n], streams[:4]) })
		steptest.Check(t, "InterleaveN, 6 streams", "AVX2 4 interleave6AVX", "", func(n int) { InterleaveN(dst[:6*n], streams[:6]) })
		steptest.Check(t, "InterleaveN, 8 streams", "AVX 4 interleave8AVX", "", func(n int) { InterleaveN(dst[:8*n], streams[:8]) })
		steptest.Check(t, "DeinterleaveN, 2 streams", "AVX 4 deinterleave2AVX, SSE2 4 deinterleave2SSE2", "NEON 2 deinterleave2NEON", func(n int) { DeinterleaveN(outs[:2], x[:2*n]) })
		steptest.Check(t, "DeinterleaveN, 3 streams", "AVX2 4 deinterleave3AVX", "NEON 2 deinterleave3NEON", func(n int) { DeinterleaveN(outs[:3], x[:3*n]) })
		steptest.Check(t, "DeinterleaveN, 4 streams", "AVX 4 deinterleave4AVX", "NEON 2 deinterleave4NEON", func(n int) { DeinterleaveN(outs[:4], x[:4*n]) })
		steptest.Check(t, "DeinterleaveN, 6 streams", "AVX2 4 deinterleave6AVX", "", func(n int) { DeinterleaveN(outs[:6], x[:6*n]) })
		steptest.Check(t, "DeinterleaveN, 8 streams", "AVX 4 deinterleave8AVX", "", func(n int) { DeinterleaveN(outs[:8], x[:8*n]) })
		steptest.Check(t, "DotProductBatch, length", "AVXFMA 16 dotProduct4AVX, AVXFMA 4 dotProduct4AVX, AVXFMA 1 dotProduct4AVX, SSE2 1 dotProductSSE2", "NEON 1 dotProduct4NEON", func(n int) { DotProductBatch(dst[:8], rows, y[:n]) })
		steptest.Check(t, "DotProductBatch, rows", "AVXFMA 5 dotProduct4AVX dotProductAVX, AVXFMA 4 dotProduct4AVX, AVXFMA 1 dotProductAVX, SSE2 1 dotProductSSE2", "NEON 5 dotProduct4NEON dotProductNEON, NEON 4 dotProduct4NEON, NEON 1 dotProductNEON", func(n int) { DotProductBatch(dst[:n], rows[:n], y[:64]) })
		steptest.Check(t, "ConvolveValid, outputs", "AVXFMA 1 dotProductAVX, SSE2 1 dotProductSSE2", "NEON 11 convolveValidNEON, NEON 9 convolveValidNEON convolveDecimateNEON, NEON 8 convolveValidNEON, NEON 1 convolveDecimateNEON", func(n int) { ConvolveValid(dst[:n], x[:n+15], y[:16]) })
		steptest.Check(t, "ConvolveValid, long", "", "NEON 8 convolveValidPart convolveValidNEON, NEON 1 convolveDecimateNEON", func(n int) { ConvolveValid(dst[:n], x[:n+8999], y[:9000]) })
		steptest.Check(t, "ConvolveValidMulti, taps", "AVXFMA 1 dotProductAVX, SSE2 1 dotProductSSE2", "NEON 8 convolveValidNEON, NEON 1 convolveValidNEON", func(n int) { kernels[0] = y[:n]; ConvolveValidMulti(outs[:1], x[:n+7], kernels) })
		steptest.Check(t, "ConvolveDecimate, taps", "AVXFMA 16 convolveDecimateAVX, AVXFMA 4 convolveDecimateAVX, AVXFMA 1 convolveDecimateAVX, SSE2 1 convolveDecimateSSE2", "NEON 1 convolveDecimateNEON", func(n int) { ConvolveDecimate(dst[:4], x[:n+6], y[:n], 2, 0) })
		steptest.Check(t, "ConvolveValidMaxAbs, outputs", "AVXFMA 1 convolveValidMaxAbsAVX, SSE2 1 convolveValidMaxAbsSSE2", "NEON 8 convolveValidMaxAbsNEON, NEON 1 convolveValidMaxAbsNEON", func(n int) { ConvolveValidMaxAbs(x[:n+15], y[:16]) })
		steptest.Check(t, "ConvolveValidMaxAbsMulti, taps", "AVXFMA 16 convolveValidMaxAbsAVX, AVXFMA 4 convolveValidMaxAbsAVX, AVXFMA 1 convolveValidMaxAbsAVX, SSE2 1 convolveValidMaxAbsSSE2", "NEON 8 convolveValidMaxAbsNEON, NEON 1 convolveValidMaxAbsNEON", func(n int) { kernels[0] = y[:n]; ConvolveValidMaxAbsMulti(x[:n+7], kernels) })
		steptest.Check(t, "ConvolveValidMaxAbs, long, outputs", "", "NEON 9 convolveValidMaxAbsBlocksPart convolveValidMaxAbsNEON, NEON 1 convolveValidMaxAbsNEON", func(n int) { ConvolveValidMaxAbs(x[:n+8999], y[:9000]) })
		steptest.Check(t, "ConvolveValidMaxAbs, long, taps", "", "NEON 1 convolveValidMaxAbsBlocksPart convolveValidMaxAbsNEON", func(n int) { ConvolveValidMaxAbs(x, y[:n]) })
		steptest.Check(t, "ButterflyComplex", "AVXFMA 4 butterflyComplexAVX", "NEON 2 butterflyComplexNEON", func(n int) { ButterflyComplex(dst[:n], outs[0][:n], outs[1][:n], outs[2][:n], x[:n], y[:n]) })
		steptest.Check(t, "ButterflyComplexStage, blocks of span 1", "AVX 4 butterflyComplexStageAVX, SSE2 4 butterflyComplexStageSSE2", "NEON 2 butterflyComplexStageNEON", func(n int) { ButterflyComplexStage(re[:2*n], im[:2*n], 1, tw, tw) })
		steptest.Check(t, "ButterflyComplexStage, one block", "AVX 4 butterflyComplexStageAVX, SSE2 4 butterflyComplexStageSSE2", "NEON 2 butterflyComplexStageNEON", func(n int) { ButterflyComplexStage(re[:2*n], im[:2*n], n, tw, tw) })
		steptest.Check(t, "ButterflyComplexStage, span", "AVX 4 butterflyComplexStageAVX, AVX 3 butterflyComplexStageAVX, AVX 2 butterflyComplexStageAVX, AVX 1 butterflyComplexStageAVX, SSE2 3 butterflyComplexStageSSE2, SSE2 2 butterflyComplexStageSSE2, SSE2 1 butterflyComplexStageSSE2", "NEON 3 butterflyComplexStageNEON, NEON 2 butterflyComplexStageNEON, NEON 1 butterflyComplexStageNEON", func(n int) { ButterflyComplexStage(re[:8+2*n], im[:8+2*n], n, tw, tw) })
		steptest.Check(t, "ButterflyComplexStage4, blocks of span 1", "AVXFMA 4 butterflyComplexStage4AVX", "NEON 2 butterflyComplexStage4NEON", func(n int) { ButterflyComplexStage4(re[:4*n], im[:4*n], 1, tw, tw, tw, tw, tw, tw) })
		steptest.Check(t, "ButterflyComplexStage4, one block", "AVXFMA 4 butterflyComplexStage4AVX", "NEON 2 butterflyComplexStage4NEON", func(n int) { ButterflyComplexStage4(re[:4*n], im[:4*n], n, tw, tw, tw, tw, tw, tw) })
		steptest.Check(t, "ButterflyComplexStage4, span", "AVXFMA 4 butterflyComplexStage4AVX, AVXFMA 2 butterflyComplexStage4AVX, AVXFMA 1 butterflyComplexStage4AVX", "NEON 3 butterflyComplexStage4NEON, NEON 2 butterflyComplexStage4NEON, NEON 1 butterflyComplexStage4NEON", func(n int) { ButterflyComplexStage4(re[:16+4*n], im[:16+4*n], n, tw, tw, tw, tw, tw, tw) })
		steptest.Check(t, "RealFFTUnpack", "AVX2 5 realFFTUnpackAVX", "NEON 3 realFFTUnpackNEON", func(n int) { RealFFTUnpack(dst[:n], outs[0][:n], x[:n], y[:n], tw, tw) })
		steptest.Check(t, "RealFFTPower", "AVX2 5 realFFTPowerAVX", "NEON 3 realFFTPowerNEON", func(n int) { RealFFTPower(dst[:n], x[:n], y[:n], tw, tw) })
		steptest.Check(t, "Int32ToFloat64Mul", "AVX 6 int32ToFloat64MulAVX, SSE2 6 int32ToFloat64MulSSE2", "NEON 6 int32ToFloat64MulNEON", func(n int) { Int32ToFloat64Mul(dst[:n], i32[:n], x[:n]) })
		steptest.Check(t, "QuantizePow34Bands", "SSE2 2 quantizePow34BandsSSE2, SSE2 1 quantizePow34BandsSSE2", "NEON 2 quantizePow34BandsNEON, NEON 1 quantizePow34BandsNEON", func(n int) { widths[0] = n; QuantizePow34Bands(i32[:n], x[:n], widths, scales, 0.4054, 8191) })
		steptest.Check(t, "Autocorrelate, samples", "AVX 8 autocorrStep4AVX", "NEON 9 autocorrStepNEON", func(n int) { Autocorrelate(dst[:4], x[:n], 3) })
		steptest.Check(t, "Autocorrelate, lags", "AVX 17 autocorrStep16AVX autocorrStep4AVX, AVX 5 autocorrStep16AVX, AVX 1 autocorrStep4AVX", "NEON 11 autocorrStepNEON, NEON 9 autocorrStepNEON, NEON 5 autocorrStepNEON, NEON 3 autocorrStepNEON, NEON 1 autocorrStepNEON", func(n int) { Autocorrelate(dst[:n], x[:32], n-1) })
		steptest.Check(t, "VecMat", "AVX 49 vecMatBlock32AVX, AVX 41 vecMatBlock32AVX vecMatBlock16AVX, AVX 37 vecMatBlock32AVX vecMatBlock8AVX, AVX 33 vecMatBlock32AVX vecMatBlock4AVX, AVX 32 vecMatBlock32AVX, AVX 25 vecMatBlock16AVX, AVX 21 vecMatBlock16AVX vecMatBlock8AVX, AVX 17 vecMatBlock16AVX vecMatBlock4AVX, AVX 16 vecMatBlock16AVX, AVX 13 vecMatBlock8AVX, AVX 9 vecMatBlock8AVX vecMatBlock4AVX, AVX 8 vecMatBlock8AVX, AVX 4 vecMatBlock4AVX", "NEON 25 vecMatBlock16NEON, NEON 21 vecMatBlock16NEON vecMatBlock8NEON, NEON 17 vecMatBlock16NEON vecMatBlock4NEON, NEON 16 vecMatBlock16NEON, NEON 13 vecMatBlock8NEON, NEON 9 vecMatBlock8NEON vecMatBlock4NEON, NEON 8 vecMatBlock8NEON, NEON 4 vecMatBlock4NEON, NEON 2 vecMatBlock2NEON", func(n int) { VecMat(dst[:n], x[:2], m[:2*n], n) })
		steptest.Check(t, "VecMat, long, rows", "", "NEON 2 vecMatBlock16NEON vecMatRowPair vecMatRowPairNEON, NEON 1 vecMatBlock16NEON", func(n int) { VecMat(dst[:32], x[:vecMatRows+n], m, 32) })
		steptest.Check(t, "VecMat, long, columns", "", "NEON 17 vecMatBlock16NEON vecMatBlock4NEON vecMatRowPair vecMatRowPairNEON, NEON 16 vecMatBlock16NEON, NEON 13 vecMatBlock8NEON vecMatRowPair vecMatRowPairNEON, NEON 10 vecMatBlock8NEON vecMatBlock4NEON vecMatRowPair vecMatRowPairNEON, NEON 9 vecMatBlock8NEON vecMatBlock4NEON vecMatRowPair vecMatRowPairNEON, NEON 8 vecMatBlock8NEON, NEON 4 vecMatBlock4NEON, NEON 2 vecMatBlock2NEON", func(n int) { VecMat(dst[:n], x[:vecMatCols8Rows], m, n) })
		steptest.Check(t, "DFTPlan.Forward, 2<<2n", "AVXFMA 2 butterflyComplexStage4AVX butterflyComplexStageAVX, AVX 1 butterflyComplexStageAVX, SSE2 1 butterflyComplexStageSSE2", "NEON 1 butterflyComplexStage4NEON butterflyComplexStageNEON", func(n int) { dft.Forward(re[:2<<(2*n)], im[:2<<(2*n)]) })
		plans := map[int]*STFTPlan{}
		steptest.Check(t, "STFTPlan.IRFFT, 8<<n", "AVX2 2 butterflyComplexStage4AVX realFFTUnpackAVX scaleAVX interleave2AVX, AVXFMA 2 butterflyComplexStage4AVX scaleAVX interleave2AVX, AVX 2 scaleAVX interleave2AVX, SSE2 2 scaleSSE2 interleave2SSE2, AVX 1 butterflyComplexStageAVX, SSE2 1 butterflyComplexStageSSE2", "NEON 2 butterflyComplexStage4NEON realFFTUnpackNEON scaleNEON interleave2NEON, NEON 1 butterflyComplexStage4NEON butterflyComplexStageNEON", func(n int) {
			size := 8 << min(n, 2)
			if plans[size] == nil {
				plans[size], _ = NewSTFTPlan(size)
			}
			plans[size].IRFFT(dst[:size], spec[:size/2+1])
		})
	})
}
