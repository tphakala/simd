//go:build linux || darwin

package f64

import (
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestSumAndEuclideanDistance_StayInBounds puts every slice against a guard page, so that a load outside
// it faults, also one whose value is dropped.
func TestSumAndEuclideanDistance_StayInBounds(t *testing.T) {
	const maxLen = 100
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for _, side := range memtest.Sides {
			as, bs := memtest.Guarded[float64](t, side, maxLen), memtest.Guarded[float64](t, side, maxLen)
			for n := range maxLen + 1 {
				a, b := memtest.Touching(as, side, n), memtest.Touching(bs, side, n)
				Sum(a)
				EuclideanDistance(a, b)
			}
		}
	})
}
