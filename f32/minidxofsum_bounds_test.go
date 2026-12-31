//go:build linux || darwin

package f32

import (
	"math/rand"
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestMinIdxOfSumRows_StaysInBounds puts every slice next to a guard page, on one side and then on the
// other. A load outside a slice whose value is dropped leaves the results right, so only a fault shows it.
func TestMinIdxOfSumRows_StaysInBounds(t *testing.T) {
	const maxRows, maxN, limit, sentinel = 40, 40, 1, 99
	rng := rand.New(rand.NewSource(6))
	for _, side := range memtest.Sides {
		as, ks := memtest.Guarded[float32](t, side, maxN), memtest.Guarded[float32](t, side, maxRows+maxN-1)
		nodes, dsts := memtest.Guarded[float32](t, side, maxRows), memtest.Guarded[float32](t, side, maxRows)
		ixs := memtest.Guarded[int32](t, side, maxRows)
		want, wi := make([]float32, maxRows), make([]int32, maxRows)
		for rows := 1; rows <= maxRows; rows++ {
			for n := 1; n <= maxN; n++ {
				for _, slide := range []int{1, -1} {
					srcA, srcK, srcNode, base := rowsAddInputs(rng, rows, n, slide)
					a, k := memtest.Touching(as, side, n), memtest.Touching(ks, side, rows+n-1)
					node, dst, idxs := memtest.Touching(nodes, side, rows), memtest.Touching(dsts, side, rows), memtest.Touching(ixs, side, rows)
					copy(a, srcA)
					copy(k, srcK)
					copy(node, srcNode)

					minIdxOfSumRowsGo(want[:rows], wi[:rows], a, k, base, slide)
					MinIdxOfSumRows(dst, idxs, a, k, base, slide)
					if r, ok := rowsAddEqual(dst, idxs, want, wi); !ok {
						t.Fatalf("%s: rows=%d n=%d slide=%d row %d: got (%v,%d), want (%v,%d)", side, rows, n, slide, r, dst[r], idxs[r], want[r], wi[r])
					}
					minIdxOfSumRowsAddGo(want[:rows], wi[:rows], node, a, k, base, slide, limit, sentinel)
					MinIdxOfSumRowsAdd(dst, idxs, node, a, k, base, slide, limit, sentinel)
					if r, ok := rowsAddEqual(dst, idxs, want, wi); !ok {
						t.Fatalf("Add, %s: rows=%d n=%d slide=%d row %d: got (%v,%d), want (%v,%d)", side, rows, n, slide, r, dst[r], idxs[r], want[r], wi[r])
					}
				}
			}
		}
	}
}
