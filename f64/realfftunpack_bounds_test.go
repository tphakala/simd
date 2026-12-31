//go:build linux || darwin

package f64

import (
	"slices"
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestRealFFTUnpackStaysInBounds puts every slice against a guard page, in front of it and
// behind it, for every number of bins. The last block of a kernel and its mirrored reads
// move with that number.
func TestRealFFTUnpackStaysInBounds(t *testing.T) {
	const maxN = 34
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for _, side := range memtest.Sides {
			var s [7][]float64
			for i := range s {
				s[i] = memtest.Guarded[float64](t, side, maxN)
			}
			for n := 2; n <= maxN; n++ {
				zRe, zIm := memtest.Touching(s[0], side, n), memtest.Touching(s[1], side, n)
				twRe, twIm := memtest.Touching(s[2], side, n-1), memtest.Touching(s[3], side, n-1)
				for end := min(n, realFFTBlock+1); end <= n; end++ {
					outRe, outIm := memtest.Touching(s[4], side, end), memtest.Touching(s[5], side, end)
					realFFTUnpack64(outRe, outIm, zRe, zIm, twRe, twIm, n)
					realFFTPower64(memtest.Touching(s[6], side, end), zRe, zIm, twRe, twIm, n)
				}
			}
		}
	})
}

// TestRealFFTUnpackLongerOutput pins that the public functions write bins 1 to n-1 when the
// output has room for more: the kernels take the number of bins from the output slice.
func TestRealFFTUnpackLongerOutput(t *testing.T) {
	const extra, sentinel = 20, -7
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for n := 2; n <= 34; n++ {
			z, tw := make([]float64, n), make([]float64, n-1)
			outRe := slices.Repeat([]float64{sentinel}, n+extra)
			outIm, pow := slices.Clone(outRe), slices.Clone(outRe)
			RealFFTUnpack(outRe, outIm, z, z, tw, tw)
			RealFFTPower(pow, z, z, tw, tw)
			for name, out := range map[string][]float64{"outRe": outRe, "outIm": outIm, "power": pow} {
				for i, v := range out {
					if interior := i > 0 && i < n; (v == sentinel) == interior {
						t.Fatalf("n=%d %s[%d] = %v", n, name, i, v)
					}
				}
			}
		}
	})
}
