//go:build linux || darwin

package f32

import (
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestRealFFT_StaysInBounds puts every slice in front of a guard page: a load past the end
// whose value is dropped leaves the result right, so only a fault shows it.
func TestRealFFT_StaysInBounds(t *testing.T) {
	for _, n := range realFFTSizes {
		src, window := memtest.BeforeGuard[float32](t, n), memtest.BeforeGuard[float32](t, n)
		re, im := memtest.BeforeGuard[float32](t, n/2+1), memtest.BeforeGuard[float32](t, n/2+1)
		for _, p := range realFFTKernelPlans(t, n) {
			p.Forward(re, im, src, window)
		}
	}
}
