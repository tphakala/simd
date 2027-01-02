package i8

import (
	"testing"

	"github.com/tphakala/simd/internal/steptest"
)

func TestRoutes(t *testing.T) {
	x, y, dst := make([]int8, 128), make([]int8, 128), make([]int8, 128)
	wide16, wide32, floats := make([]int16, 128), make([]int32, 128), make([]float32, 128)
	rows := [][]int8{x, x, x, x, x, x, x, x}
	forTiers(t, func(t *testing.T) {
		t.Helper()
		steptest.Check(t, "AddSaturate", "AVX2 8 addSatAVX2", "NEON 8 addSatNEON", func(n int) { AddSaturate(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "SubSaturate", "AVX2 8 subSatAVX2", "NEON 8 subSatNEON", func(n int) { SubSaturate(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Min", "AVX2 8 minAVX2", "NEON 8 minNEON", func(n int) { Min(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Max", "AVX2 8 maxAVX2", "NEON 8 maxNEON", func(n int) { Max(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "AbsDiff", "AVX2 8 absDiffAVX2", "NEON 8 absDiffNEON", func(n int) { AbsDiff(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Abs", "AVX2 8 absAVX2", "NEON 8 absNEON", func(n int) { Abs(dst[:n], x[:n]) })
		steptest.Check(t, "Neg", "AVX2 8 negAVX2", "NEON 8 negNEON", func(n int) { Neg(dst[:n], x[:n]) })
		steptest.Check(t, "AddScalarSaturate", "AVX2 8 addScalarSatAVX2", "NEON 8 addScalarSatNEON", func(n int) { AddScalarSaturate(dst[:n], x[:n], 3) })
		steptest.Check(t, "SubScalarSaturate", "AVX2 8 subScalarSatAVX2", "NEON 8 subScalarSatNEON", func(n int) { SubScalarSaturate(dst[:n], x[:n], 3) })
		steptest.Check(t, "Clamp", "AVX2 8 clampAVX2", "NEON 8 clampNEON", func(n int) { Clamp(dst[:n], x[:n], -3, 3) })
		steptest.Check(t, "MinMax", "AVX2 8 minMaxAVX2", "NEON 8 minMaxNEON", func(n int) { MinMax(x[:n]) })
		steptest.Check(t, "MaxAbs", "AVX2 8 maxAbsAVX2", "NEON 8 maxAbsNEON", func(n int) { MaxAbs(x[:n]) })
		steptest.Check(t, "SumAbs", "AVX2 8 sumAbsAVX2", "NEON 8 sumAbsNEON", func(n int) { SumAbs(x[:n]) })
		steptest.Check(t, "SAD", "AVX2 8 sadAVX2", "NEON 8 sadNEON", func(n int) { SAD(x[:n], y[:n]) })
		steptest.Check(t, "Sum", "AVX2 8 sumAVX2", "NEON 64 sumNEON, NEON 8 sumNEON", func(n int) { Sum(x[:n]) })
		steptest.Check(t, "ToInt16", "AVX2 8 toI16AVX2", "NEON 8 toI16NEON", func(n int) { ToInt16(wide16[:n], x[:n]) })
		steptest.Check(t, "ToInt32", "AVX2 4 toI32AVX2", "NEON 8 toI32NEON", func(n int) { ToInt32(wide32[:n], x[:n]) })
		steptest.Check(t, "Quantize", "AVX2 8 quantizeAVX2", "NEON 16 quantizeNEON, NEON 4 quantizeNEON", func(n int) { Quantize(dst[:n], floats[:n], 0.5, 1) })
		steptest.Check(t, "Dequantize", "AVX2 4 dequantizeAVX2", "NEON 8 dequantizeNEON", func(n int) { Dequantize(floats[:n], x[:n], 0.5, 1) })
		steptest.Check(t, "Requantize, shift -31", "AVX2 4 requantizeAVX2", "NEON 4 requantizeNEON", func(n int) { Requantize(dst[:n], wide32[:n], 1<<30, -31, 1) })
		steptest.Check(t, "Requantize, shift 30", "AVX2 4 requantizeAVX2", "NEON 4 requantizeNEON", func(n int) { Requantize(dst[:n], wide32[:n], 1<<30, 30, 1) })
		steptest.Check(t, "DotProduct", "AVX2 8 dotAVX2", "DotProd 8 dotSDOT, NEON 8 dotNEON", func(n int) { DotProduct(x[:n], y[:n]) })
		// All of the AVX-VNNI kernel is new at 64. 65 adds the masked block, and nothing if single elements are all it runs.
		steptest.Check(t, "DotProductBatch, length", "AVXVNNI 65 dotProduct4AVXVNNI, AVXVNNI 64 dotProduct4AVXVNNI, AVX2 16 dotProduct4AVX2, AVX2 1 dotProduct4AVX2", "DotProd 16 dotProduct4SDOT, DotProd 1 dotProduct4SDOT, NEON 8 dotNEON", func(n int) { DotProductBatch(wide32, rows, y[:n]) })
		steptest.Check(t, "DotProductBatch, rows", "AVXVNNI 5 dotProduct4AVXVNNI dotAVX2, AVXVNNI 4 dotProduct4AVXVNNI, AVX2 5 dotProduct4AVX2 dotAVX2, AVX2 4 dotProduct4AVX2, AVX2 1 dotAVX2", "DotProd 5 dotProduct4SDOT dotSDOT, DotProd 4 dotProduct4SDOT, DotProd 1 dotSDOT, NEON 1 dotNEON", func(n int) { DotProductBatch(wide32, rows[:n], y[:65]) })
	})
}
