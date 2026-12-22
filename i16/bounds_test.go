//go:build linux

package i16

import (
	"fmt"
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestXCorr_StaysInBounds ends every slice at an unmapped page, so a kernel that loads past
// one of them faults. The lengths cover every remainder against the longest pass of a
// kernel, and the lags cover zero to two blocks of four with every number left over.
func TestXCorr_StaysInBounds(t *testing.T) {
	const maxX, maxLags = 44, 9
	xs, ys := memtest.BeforeGuard[int16](t, maxX), memtest.BeforeGuard[int16](t, maxX+maxLags-1)
	lags := memtest.BeforeGuard[int32](t, maxLags)
	copy(xs, genI16(len(xs), 141))
	copy(ys, genI16(len(ys), 142))
	for n := 1; n <= maxX; n++ {
		for m := 1; m <= maxLags; m++ {
			x, y, dst := xs[len(xs)-n:], ys[len(ys)-(n+m-1):], lags[len(lags)-m:]
			XCorr(dst, x, y)
			equalI32(t, fmt.Sprintf("XCorr len(x)=%d", n), dst, xcorrOracle(make([]int32, m), x, y))
		}
	}
}

// TestDotProducts_StayInBounds does the same for both dot products. One operand is up to
// two elements longer than the other, which gives every pair of alignments too.
func TestDotProducts_StayInBounds(t *testing.T) {
	const maxN = 69
	as, bs := memtest.BeforeGuard[int16](t, maxN), memtest.BeforeGuard[int16](t, maxN+2)
	copy(as, genI16(len(as), 143))
	copy(bs, genI16(len(bs), 144))
	for n := range maxN + 1 {
		for longer := range 3 {
			a, b := as[len(as)-n:], bs[len(bs)-(n+longer):]
			want := dotOracle(a, b)
			if got, swapped := DotProduct(a, b), DotProduct(b, a); got != want || swapped != want {
				t.Fatalf("DotProduct n=%d, b %d longer: got %d and %d, want %d", n, longer, got, swapped, want)
			}
			for _, shift := range dotShifts {
				if got, want := DotProductShifted(a, b, shift), dotShiftedOracle(a, b, shift); got != want {
					t.Fatalf("DotProductShifted n=%d, b %d longer, shift=%d: got %d, want %d", n, longer, shift, got, want)
				}
			}
		}
	}
}
