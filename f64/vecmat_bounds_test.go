//go:build linux || darwin

package f64

import (
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestVecMatStaysInBounds puts dst, x and m against a guard page, once in front of it and once
// behind it. A kernel that loads a row, or an element of x, that it then drops still returns the
// right result, so only a fault reveals one outside the slices.
func TestVecMatStaysInBounds(t *testing.T) {
	const maxRows, maxCols, pad = 4, 50, 3
	for _, side := range memtest.Sides {
		dsts, xs := memtest.Guarded[float64](t, side, maxCols), memtest.Guarded[float64](t, side, maxRows)
		ms := memtest.Guarded[float64](t, side, (maxRows-1)*(maxCols+pad)+maxCols)
		for rows := 1; rows <= maxRows; rows++ {
			for cols := 1; cols <= maxCols; cols++ {
				for _, stride := range []int{cols, cols + pad} {
					dst, x := memtest.Touching(dsts, side, cols), memtest.Touching(xs, side, rows)
					m := memtest.Touching(ms, side, (rows-1)*stride+cols)
					VecMat(dst, x, m, stride)
					for _, p := range vecMatPaths() {
						if cols >= p.minC {
							p.fn(dst, x, m, stride)
						}
					}
				}
			}
		}
	}
}
