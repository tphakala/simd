//go:build linux || darwin

package i16

import (
	"fmt"
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestXCorr_StaysInBounds puts every slice right before an unmapped page and then right after one,
// so a kernel that loads outside of one of them faults. The lengths cover every remainder against
// the longest pass of a kernel, and the lags cover zero to two blocks of four with every number
// left over.
func TestXCorr_StaysInBounds(t *testing.T) {
	forTiers(t, xcorrStaysInBounds)
}

func xcorrStaysInBounds(t *testing.T) {
	t.Helper()
	const maxX, maxLags = 44, 9
	for _, side := range memtest.Sides {
		xs, ys := memtest.Guarded[int16](t, side, maxX), memtest.Guarded[int16](t, side, maxX+maxLags-1)
		lags := memtest.Guarded[int32](t, side, maxLags)
		copy(xs, genI16(len(xs), 141))
		copy(ys, genI16(len(ys), 142))
		for n := 1; n <= maxX; n++ {
			for m := 1; m <= maxLags; m++ {
				x, y, dst := memtest.Touching(xs, side, n), memtest.Touching(ys, side, n+m-1), memtest.Touching(lags, side, m)
				XCorr(dst, x, y)
				equalI32(t, fmt.Sprintf("XCorr %s the page, len(x)=%d", side, n), dst, xcorrOracle(make([]int32, m), x, y))
			}
		}
	}
}

// TestDotProducts_StayInBounds does the same for both dot products. One operand is up to
// two elements longer than the other, which gives every pair of alignments too.
func TestDotProducts_StayInBounds(t *testing.T) {
	const maxN = 69
	for _, side := range memtest.Sides {
		as, bs := memtest.Guarded[int16](t, side, maxN), memtest.Guarded[int16](t, side, maxN+2)
		copy(as, genI16(len(as), 143))
		copy(bs, genI16(len(bs), 144))
		for n := range maxN + 1 {
			for longer := range 3 {
				a, b := memtest.Touching(as, side, n), memtest.Touching(bs, side, n+longer)
				want := dotOracle(a, b)
				if got, swapped := DotProduct(a, b), DotProduct(b, a); got != want || swapped != want {
					t.Fatalf("DotProduct %s the page, n=%d, b %d longer: got %d and %d, want %d", side, n, longer, got, swapped, want)
				}
				for _, shift := range dotShifts {
					if got, want := DotProductShifted(a, b, shift), dotShiftedOracle(a, b, shift); got != want {
						t.Fatalf("DotProductShifted %s the page, n=%d, b %d longer, shift=%d: got %d, want %d", side, n, longer, shift, got, want)
					}
				}
			}
		}
	}
}

// TestStaysInBounds does the same for all other operations. A load outside of a slice faults even when
// the kernel drops the value. The results are up to the parity tests.
func TestStaysInBounds(t *testing.T) {
	const maxN = 32 + 31
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for _, side := range memtest.Sides {
			as, bs, dsts, pairs := memtest.Guarded[int16](t, side, maxN), memtest.Guarded[int16](t, side, maxN), memtest.Guarded[int16](t, side, maxN), memtest.Guarded[int16](t, side, 2*maxN)
			for n := range maxN + 1 {
				a, b, dst := memtest.Touching(as, side, n), memtest.Touching(bs, side, n), memtest.Touching(dsts, side, n)
				MulQ15(dst, a, b)
				Abs(dst, a)
				MaxAbs(a)
				MinMax(a)
				Sum(a)
				Interleave2(memtest.Touching(pairs, side, 2*n), a, b)
				Deinterleave2(a, b, memtest.Touching(pairs, side, 2*n))
			}
		}
	})
}
