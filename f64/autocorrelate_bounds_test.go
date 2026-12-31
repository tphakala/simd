//go:build linux || darwin

package f64

import (
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestAutocorrelateStaysInBounds puts x and autoc against a guard page, once in front of
// it and once behind it. The lanes that pad a pass to its full width load samples that no
// result shows, so only a fault reveals one outside x.
func TestAutocorrelateStaysInBounds(t *testing.T) {
	const maxN, maxLags = 40, 34
	for _, side := range memtest.Sides {
		xs, autocs := memtest.Guarded[float64](t, side, maxN), memtest.Guarded[float64](t, side, maxLags)
		for n := 1; n <= maxN; n++ {
			for lags := 1; lags <= maxLags; lags++ {
				x, autoc := memtest.Touching(xs, side, n), memtest.Touching(autocs, side, lags)
				Autocorrelate(autoc, x, lags-1)
				for _, p := range autocorrPaths() {
					p.fn(autoc, x)
				}
			}
		}
	}
}
