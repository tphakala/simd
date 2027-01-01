package f16

import (
	"testing"

	"github.com/tphakala/simd/internal/steptest"
)

// CumulativeSum and ConvolveValid have no row: they are Go loops on every target.
func TestRoutes(t *testing.T) {
	x, y, dst, wide := make([]Float16, 64), make([]Float16, 64), make([]Float16, 64), make([]float32, 64)
	for i := range x {
		x[i], y[i] = FromFloat32(float32(i+1)), FromFloat32(float32(i+2))
	}
	rows := [][]Float16{x}
	forTiers(t, func(t *testing.T) {
		t.Helper()
		steptest.Check(t, "ToFloat32Slice", "F16C 8 toFloat32SliceF16C", "FP16 8 toFloat32SliceNEON", func(n int) { ToFloat32Slice(wide[:n], x[:n]) })
		steptest.Check(t, "FromFloat32Slice", "F16C 8 fromFloat32SliceF16C", "FP16 8 fromFloat32SliceNEON", func(n int) { FromFloat32Slice(dst[:n], wide[:n]) })
		steptest.Check(t, "DotProduct", "", "FP16 8 dotProductNEON", func(n int) { DotProduct(x[:n], y[:n]) })
		steptest.Check(t, "DotProductF32", "", "NEON 8 dotProductWideNEON", func(n int) { DotProductF32(x[:n], y[:n]) })
		steptest.Check(t, "DotProductBatch", "", "FP16 8 dotProductNEON", func(n int) { DotProductBatch(wide, rows, x[:n]) })
		steptest.Check(t, "Add", "", "FP16 8 addNEON", func(n int) { Add(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Sub", "", "FP16 8 subNEON", func(n int) { Sub(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Mul", "", "FP16 8 mulNEON", func(n int) { Mul(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Div", "", "FP16 8 divNEON", func(n int) { Div(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "FMA", "", "FP16 8 fmaNEON", func(n int) { FMA(dst[:n], x[:n], y[:n], x[:n]) })
		steptest.Check(t, "Scale", "", "FP16 8 scaleNEON", func(n int) { Scale(dst[:n], x[:n], x[1]) })
		steptest.Check(t, "AddScalar", "", "FP16 8 addScalarNEON", func(n int) { AddScalar(dst[:n], x[:n], x[1]) })
		steptest.Check(t, "Abs", "", "FP16 8 absNEON", func(n int) { Abs(dst[:n], x[:n]) })
		steptest.Check(t, "Neg", "", "FP16 8 negNEON", func(n int) { Neg(dst[:n], x[:n]) })
		steptest.Check(t, "ReLU", "", "FP16 8 reluNEON", func(n int) { ReLU(dst[:n], x[:n]) })
		steptest.Check(t, "Sqrt", "", "FP16 8 sqrtNEON", func(n int) { Sqrt(dst[:n], x[:n]) })
		steptest.Check(t, "Reciprocal", "", "FP16 8 reciprocalNEON", func(n int) { Reciprocal(dst[:n], x[:n]) })
		steptest.Check(t, "Clamp", "", "FP16 8 clampNEON", func(n int) { Clamp(dst[:n], x[:n], x[0], x[1]) })
		steptest.Check(t, "ClampScale", "", "NEON 8 clampScaleNEON", func(n int) { ClampScale(dst[:n], x[:n], x[0], x[1], x[2]) })
		steptest.Check(t, "AddScaled", "", "FP16 8 addScaledNEON", func(n int) { AddScaled(dst[:n], x[1], x[:n]) })
		steptest.Check(t, "AccumulateAdd", "", "FP16 8 accumulateAddNEON", func(n int) { AccumulateAdd(dst, x[:n], 1) })
		steptest.Check(t, "Sum", "", "FP16 8 sumNEON", func(n int) { Sum(x[:n]) })
		steptest.Check(t, "Min", "", "FP16 8 minNEON", func(n int) { Min(x[:n]) })
		steptest.Check(t, "Max", "", "FP16 8 maxNEON", func(n int) { Max(x[:n]) })
		steptest.Check(t, "Mean", "", "FP16 8 sumNEON", func(n int) { Mean(x[:n]) })
		steptest.Check(t, "Variance", "", "FP16 8 sumNEON sumSqDevNEON, NEON 8 sumSqDevNEON", func(n int) { Variance(x[:n]) })
		steptest.Check(t, "StdDev", "", "FP16 8 sumNEON sumSqDevNEON, NEON 8 sumSqDevNEON", func(n int) { StdDev(x[:n]) })
		steptest.Check(t, "EuclideanDistance", "", "NEON 8 sumSqDiffNEON", func(n int) { EuclideanDistance(x[:n], y[:n]) })
		steptest.Check(t, "Normalize", "", "FP16 8 dotProductNEON scaleNEON", func(n int) { Normalize(dst[:n], x[:n]) })
		steptest.Check(t, "Interleave2", "", "NEON 8 interleave2NEON", func(n int) { Interleave2(dst[:2*n], x[:n], y[:n]) })
		steptest.Check(t, "Deinterleave2", "", "NEON 8 deinterleave2NEON", func(n int) { Deinterleave2(dst[:n], dst[32:32+n], x[:2*n]) })
	})
}
