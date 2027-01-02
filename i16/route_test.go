package i16

import (
	"testing"

	"github.com/tphakala/simd/internal/steptest"
)

func TestRoutes(t *testing.T) {
	x, y, dst, sums := make([]int16, 64), make([]int16, 64), make([]int16, 64), make([]int32, 8)
	forTiers(t, func(t *testing.T) {
		t.Helper()
		steptest.Check(t, "DotProduct", "AVX2 16 dotAVX2, SSE2 8 dotSSE2", "NEON 8 dotNEON", func(n int) { DotProduct(x[:n], y[:n]) })
		steptest.Check(t, "DotProductShifted", "AVX2 8 dotShiftedAVX2", "NEON 8 dotShiftedNEON", func(n int) { DotProductShifted(x[:n], y[:n], 3) })
		steptest.Check(t, "DotProductShifted, shift 0", "AVX2 16 dotAVX2, SSE2 8 dotSSE2", "NEON 8 dotNEON", func(n int) { DotProductShifted(x[:n], y[:n], 0) })
		steptest.Check(t, "XCorr, samples", "AVXVNNI 4 xcorr4AVXVNNI, AVX2 4 xcorr4AVX2, SSE2 8 xcorr4SSE2", "NEON 4 xcorr4NEON", func(n int) { XCorr(sums, x[:n], y) })
		steptest.Check(t, "XCorr, samples with 3 lags left over", "AVXVNNI 16 xcorr4AVXVNNI dotAVX2, AVXVNNI 8 xcorr4AVXVNNI dotSSE2, AVXVNNI 4 xcorr4AVXVNNI, AVX2 16 xcorr4AVX2 dotAVX2, AVX2 8 xcorr4AVX2 dotSSE2, AVX2 4 xcorr4AVX2, SSE2 8 xcorr4SSE2 dotSSE2", "NEON 8 xcorr4NEON dotNEON, NEON 4 xcorr4NEON", func(n int) { XCorr(sums[:7], x[:n], y) })
		steptest.Check(t, "XCorr, lags", "AVXVNNI 5 xcorr4AVXVNNI dotAVX2, AVXVNNI 4 xcorr4AVXVNNI, AVX2 5 xcorr4AVX2 dotAVX2, AVX2 4 xcorr4AVX2, AVX2 1 dotAVX2, SSE2 5 xcorr4SSE2 dotSSE2, SSE2 4 xcorr4SSE2, SSE2 1 dotSSE2", "NEON 5 xcorr4NEON dotNEON, NEON 4 xcorr4NEON, NEON 1 dotNEON", func(n int) { XCorr(sums[:n], x[:16], y) })
		steptest.Check(t, "Interleave2", "AVX2 16 interleave2AVX2, SSE2 8 interleave2SSE2", "NEON 4 interleave2NEON", func(n int) { Interleave2(dst[:2*n], x[:n], y[:n]) })
		steptest.Check(t, "Deinterleave2", "AVX2 16 deinterleave2AVX2, SSE2 8 deinterleave2SSE2", "NEON 4 deinterleave2NEON", func(n int) { Deinterleave2(dst[:n], dst[32:32+n], x[:2*n]) })
		steptest.Check(t, "MulQ15", "AVX2 8 mulQ15AVX2", "NEON 4 mulQ15NEON", func(n int) { MulQ15(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Abs", "AVX2 8 absAVX2", "NEON 4 absNEON", func(n int) { Abs(dst[:n], x[:n]) })
		steptest.Check(t, "MaxAbs", "AVX2 8 maxAbsAVX2", "NEON 4 maxAbsNEON", func(n int) { MaxAbs(x[:n]) })
		steptest.Check(t, "Sum", "AVX2 8 sumAVX2", "NEON 32 sumNEON, NEON 8 sumNEON", func(n int) { Sum(x[:n]) })
		steptest.Check(t, "MinMax", "AVX2 8 minMaxAVX2", "NEON 8 minMaxNEON", func(n int) { MinMax(x[:n]) })
	})
}
