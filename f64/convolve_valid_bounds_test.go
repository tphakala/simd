//go:build linux || darwin

package f64

import (
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestConvolveValid_StaysInBounds puts signal, kernel and dst of ConvolveValid and ConvolveValidMaxAbs
// against a guard page, so that a load or a store outside them faults, also a load whose value is dropped.
func TestConvolveValid_StaysInBounds(t *testing.T) {
	const maxTaps, maxOutputs = 20, 20
	for _, side := range memtest.Sides {
		signals := memtest.Guarded[float64](t, side, maxOutputs+maxTaps-1)
		kernels := memtest.Guarded[float64](t, side, maxTaps)
		dsts := memtest.Guarded[float64](t, side, maxOutputs)
		for taps := 1; taps <= maxTaps; taps++ {
			for outputs := 1; outputs <= maxOutputs; outputs++ {
				signal, kernel := memtest.Touching(signals, side, outputs+taps-1), memtest.Touching(kernels, side, taps)
				ConvolveValid(memtest.Touching(dsts, side, outputs), signal, kernel)
				ConvolveValidMaxAbs(signal, kernel)
			}
		}
	}
}
