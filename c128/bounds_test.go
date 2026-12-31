//go:build linux || darwin

package c128

import (
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestStaysInBounds puts every slice against a guard page, so that a load or a store outside it
// faults, also a load whose value is dropped.
func TestStaysInBounds(t *testing.T) {
	const maxLen = 40
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for _, side := range memtest.Sides {
			dsts, as, bs := memtest.Guarded[complex128](t, side, maxLen), memtest.Guarded[complex128](t, side, maxLen), memtest.Guarded[complex128](t, side, maxLen)
			reals := memtest.Guarded[float64](t, side, maxLen)
			for n := range maxLen + 1 {
				dst, a, b := memtest.Touching(dsts, side, n), memtest.Touching(as, side, n), memtest.Touching(bs, side, n)
				floats := memtest.Touching(reals, side, n)
				Mul(dst, a, b)
				MulConj(dst, a, b)
				Add(dst, a, b)
				Sub(dst, a, b)
				Scale(dst, a, 1+2i)
				Conj(dst, a)
				FromReal(dst, floats)
				MulReal(dst, a, floats)
				Abs(floats, a)
				AbsSq(floats, a)
				DotProduct(a, b)
				DotProductConj(a, b)
			}
		}
	})
}
