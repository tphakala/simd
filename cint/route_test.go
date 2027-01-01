//go:build amd64 || arm64

package cint

import (
	"testing"

	"github.com/tphakala/simd/internal/steptest"
)

// TestRoutes counts in complex values, because the functions round an odd length down.
func TestRoutes(t *testing.T) {
	x, y, dst, tw := make([]int32, 64), make([]int32, 64), make([]int32, 64), make([]int16, 64)
	forTiers(t, func(t *testing.T) {
		t.Helper()
		steptest.Check(t, "Add", "AVX2 4 addAVX2", "NEON 2 addNEON", func(n int) { Add(dst[:2*n], x[:2*n], y[:2*n]) })
		steptest.Check(t, "Sub", "AVX2 4 subAVX2", "NEON 2 subNEON", func(n int) { Sub(dst[:2*n], x[:2*n], y[:2*n]) })
		steptest.Check(t, "MulByScalar", "AVX2 4 mulByScalarAVX2", "NEON 2 mulByScalarNEON", func(n int) { MulByScalar(x[:2*n], 5) })
		steptest.Check(t, "Mul", "AVX2 4 mulAVX2", "NEON 4 mulNEON", func(n int) { Mul(dst[:2*n], x[:2*n], tw[:2*n]) })
		steptest.Check(t, "MulConj", "AVX2 4 mulConjAVX2", "NEON 4 mulConjNEON", func(n int) { MulConj(dst[:2*n], x[:2*n], tw[:2*n]) })
	})
}
