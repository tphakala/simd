//go:build linux

package f64

import (
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestAutocorrelateStaysInBounds puts x and autoc against a guard page, once in front of
// it and once behind it. The lanes that pad a pass to its full width load samples that no
// result shows, so only a fault reveals one outside x.
func TestAutocorrelateStaysInBounds(t *testing.T) {
	for _, side := range []struct {
		name string
		at   func(tb testing.TB, n int) []float64
	}{{"BeforeGuard", memtest.BeforeGuard[float64]}, {"AfterGuard", memtest.AfterGuard[float64]}} {
		t.Run(side.name, func(t *testing.T) {
			const maxN, maxLags = 40, 34
			for n := 1; n <= maxN; n++ {
				x := side.at(t, n)
				for lags := 1; lags <= maxLags; lags++ {
					autoc := side.at(t, lags)
					Autocorrelate(autoc, x, lags-1)
					for _, p := range autocorrPaths() {
						p.fn(autoc, x)
					}
				}
			}
		})
	}
}
