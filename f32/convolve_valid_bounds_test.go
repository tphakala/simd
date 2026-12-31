//go:build linux

package f32

import (
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestConvolveValid_StaysInBounds puts signal, kernel and dst against a guard page, so that a load or a
// store outside them faults, also a load whose value is dropped.
func TestConvolveValid_StaysInBounds(t *testing.T) {
	const maxTaps, maxOutputs = 20, 20
	for _, side := range memtest.Sides {
		signals := memtest.Guarded[float32](t, side, maxOutputs+maxTaps-1)
		kernels := memtest.Guarded[float32](t, side, maxTaps)
		dsts := memtest.Guarded[float32](t, side, maxOutputs)
		for i := range signals {
			signals[i] = float32(i%7) - 2.5
		}
		for i := range kernels {
			kernels[i] = float32(i%5) - 1.25
		}
		for taps := 1; taps <= maxTaps; taps++ {
			for outputs := 1; outputs <= maxOutputs; outputs++ {
				signal := memtest.Touching(signals, side, outputs+taps-1)
				kernel := memtest.Touching(kernels, side, taps)
				dst := memtest.Touching(dsts, side, outputs)
				ConvolveValid(dst, signal, kernel)
				for i, got := range dst {
					if want := DotProductUnsafe(signal[i:i+taps], kernel); got != want {
						t.Fatalf("%s: %d taps, %d outputs: dst[%d] = %v, want %v", side, taps, outputs, i, got, want)
					}
				}
			}
		}
	}
}
