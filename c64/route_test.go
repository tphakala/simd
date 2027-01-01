package c64

import (
	"testing"

	"github.com/tphakala/simd/internal/steptest"
)

func TestRoutes(t *testing.T) {
	x, y, dst, re := make([]complex64, 16), make([]complex64, 16), make([]complex64, 16), make([]float32, 16)
	forTiers(t, func(t *testing.T) {
		t.Helper()
		steptest.Check(t, "Mul", "AVXFMA 1 mulAVX, SSE41 1 mulSSE2", "NEON 1 mulNEON", func(n int) { Mul(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "MulConj", "AVXFMA 1 mulConjAVX, SSE41 1 mulConjSSE2", "NEON 1 mulConjNEON", func(n int) { MulConj(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "DotProduct", "AVXFMA 1 dotProductAVX, SSE41 1 dotProductSSE2", "NEON 1 dotProductNEON", func(n int) { DotProduct(x[:n], y[:n]) })
		steptest.Check(t, "DotProductConj", "AVXFMA 1 dotProductConjAVX, SSE41 1 dotProductConjSSE2", "NEON 1 dotProductConjNEON", func(n int) { DotProductConj(x[:n], y[:n]) })
		steptest.Check(t, "Scale", "AVXFMA 1 scaleAVX, SSE41 1 scaleSSE2", "NEON 8 scaleNEON, NEON 1 scaleNEON", func(n int) { Scale(dst[:n], x[:n], 2) })
		steptest.Check(t, "Add", "AVXFMA 1 addAVX, SSE41 1 addSSE2", "NEON 8 addNEON, NEON 1 addNEON", func(n int) { Add(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Sub", "AVXFMA 1 subAVX, SSE41 1 subSSE2", "NEON 8 subNEON, NEON 1 subNEON", func(n int) { Sub(dst[:n], x[:n], y[:n]) })
		steptest.Check(t, "Abs", "AVXFMA 1 absAVX, SSE41 1 absSSE2", "NEON 4 absNEON, NEON 1 absNEON", func(n int) { Abs(re[:n], x[:n]) })
		steptest.Check(t, "AbsSq", "AVXFMA 1 absSqAVX, SSE41 1 absSqSSE2", "NEON 8 absSqNEON, NEON 1 absSqNEON", func(n int) { AbsSq(re[:n], x[:n]) })
		steptest.Check(t, "Conj", "AVXFMA 1 conjAVX, SSE41 1 conjSSE2", "NEON 8 conjNEON, NEON 1 conjNEON", func(n int) { Conj(dst[:n], x[:n]) })
		steptest.Check(t, "FromReal", "AVXFMA 1 fromRealAVX, SSE41 1 fromRealSSE2", "NEON 4 fromRealNEON, NEON 1 fromRealNEON", func(n int) { FromReal(dst[:n], re[:n]) })
	})
}
