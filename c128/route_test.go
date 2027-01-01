package c128

import (
	"testing"

	"github.com/tphakala/simd/internal/steptest"
)

func TestRoutes(t *testing.T) {
	x, y, dst, re := make([]complex128, 8), make([]complex128, 8), make([]complex128, 8), make([]float64, 8)
	forTiers(t, func(t *testing.T) {
		t.Helper()
		steptest.Check(t, "Mul", "AVXFMA 1 mulAVX, SSE2 1 mulSSE2", "DotProd 1 mulInterleavedNEON, NEON 1 mulNEON", func(n int) { Mul(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "MulConj", "AVXFMA 1 mulConjAVX, SSE2 1 mulConjSSE2", "DotProd 1 mulConjInterleavedNEON, NEON 1 mulConjNEON", func(n int) { MulConj(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "DotProduct", "AVXFMA 1 dotProductAVX, SSE2 1 dotProductSSE2", "NEON 1 dotProductNEON", func(n int) { DotProduct(x[:n], y[:n]) })
		steptest.Check(t, "DotProductConj", "AVXFMA 1 dotProductConjAVX, SSE2 1 dotProductConjSSE2", "NEON 1 dotProductConjNEON", func(n int) { DotProductConj(x[:n], y[:n]) })
		steptest.Check(t, "Scale", "AVXFMA 1 scaleAVX, SSE2 1 scaleSSE2", "NEON 4 scaleNEON, NEON 1 scaleNEON", func(n int) { Scale(dst[:n], x[:n], 2) })
		steptest.Check(t, "Add", "AVX 1 addAVX, SSE2 1 addSSE2", "NEON 4 addNEON, NEON 1 addNEON", func(n int) { Add(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Sub", "AVX 1 subAVX, SSE2 1 subSSE2", "NEON 4 subNEON, NEON 1 subNEON", func(n int) { Sub(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Abs", "AVX 1 absAVX, SSE2 1 absSSE2", "NEON 2 absNEON, NEON 1 absNEON", func(n int) { Abs(re[:n], x[:n]) })
		steptest.Check(t, "AbsSq", "AVX 1 absSqAVX, SSE2 1 absSqSSE2", "NEON 4 absSqNEON, NEON 1 absSqNEON", func(n int) { AbsSq(re[:n], x[:n]) })
		steptest.Check(t, "Conj", "AVX 1 conjAVX, SSE2 1 conjSSE2", "NEON 4 conjNEON, NEON 1 conjNEON", func(n int) { Conj(dst[:n], x[:n]) })
		steptest.Check(t, "FromReal", "AVX 1 fromRealAVX, SSE2 1 fromRealSSE2", "NEON 2 fromRealNEON, NEON 1 fromRealNEON", func(n int) { FromReal(dst[:n], re[:n]) })
	})
}
