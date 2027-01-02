//go:build linux || darwin

package f32

import (
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestBatchDot_StaysInBounds puts the rows, the vector and the results of DotProductBatch, DotProductIndexed and DotProductStrided
// against a guard page, so that a load or a store outside them faults, also a load whose value is
// dropped.
func TestBatchDot_StaysInBounds(t *testing.T) {
	const rows, maxLen = 4, 70
	for _, side := range memtest.Sides {
		vecs, dst := memtest.Guarded[float32](t, side, maxLen), memtest.Guarded[float32](t, side, rows)
		var guarded [rows][]float32
		for i := range guarded {
			guarded[i] = memtest.Guarded[float32](t, side, maxLen)
		}
		bases := memtest.Guarded[float32](t, side, rows*maxLen)
		for n := 1; n <= maxLen; n++ {
			vec, batch := memtest.Touching(vecs, side, n), make([][]float32, rows)
			for i := range batch {
				batch[i] = memtest.Touching(guarded[i], side, n)
			}
			DotProductBatch(dst, batch, vec)
			for i, row := range batch { // one row of the group is shorter than vec
				batch[i] = memtest.Touching(guarded[i], side, n-1)
				DotProductBatch(dst, batch, vec)
				batch[i] = row
			}
			base := memtest.Touching(bases, side, rows*n)
			DotProductIndexed(dst, base, vec, []uint32{3, 1, 2, 0}, n)
			DotProductStrided(dst, base, vec, rows, n, n)
		}
	}
}
