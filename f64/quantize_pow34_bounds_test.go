//go:build linux || darwin

package f64

import (
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestQuantizePow34BandsStaysInBounds puts every slice right before a guard page and then right
// after one: a load past the band total whose value is dropped leaves the result right, so only a
// fault shows it. The kernels take two lines at a time, and a line that rounds to zero takes
// another branch, so it runs up to two pairs and one line with every choice of such lines.
func TestQuantizePow34BandsStaysInBounds(t *testing.T) {
	const maxN = 5
	for _, side := range memtest.Sides {
		dsts, srcs := memtest.Guarded[int32](t, side, maxN), memtest.Guarded[float64](t, side, maxN)
		widths, scales := memtest.Guarded[int](t, side, 1), memtest.Guarded[float64](t, side, 1)
		scales[0] = 1
		for n := 1; n <= maxN; n++ {
			dst, src := memtest.Touching(dsts, side, n), memtest.Touching(srcs, side, n)
			widths[0] = n
			for ones := range 1 << n {
				for i := range src {
					src[i] = float64(ones >> i & 1)
				}
				for _, k := range quantPow34Kernels() {
					runQuantPow34Kernel(k, dst, src, widths, scales, 0.4054, 8206)
				}
			}
		}
	}
}
