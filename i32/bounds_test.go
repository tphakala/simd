//go:build linux

package i32

import (
	"bytes"
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestInterleave2LE_StaysInBounds puts every slice right before an unmapped page and then right
// after one, so a kernel that loads or stores outside of them faults.
func TestInterleave2LE_StaysInBounds(t *testing.T) {
	a, b := genI32(interleave2LEMax, 105), genI32(interleave2LEMax, 106)
	for _, side := range []struct {
		name  string
		ints  func(testing.TB, int) []int32
		bytes func(testing.TB, int) []byte
	}{
		{"before", memtest.BeforeGuard[int32], memtest.BeforeGuard[byte]},
		{"after", memtest.AfterGuard[int32], memtest.AfterGuard[byte]},
	} {
		for _, op := range interleave2LEOps {
			for n := range interleave2LEMax + 1 {
				x, y, dst := side.ints(t, n), side.ints(t, n), side.bytes(t, op.frame*n)
				copy(x, a)
				copy(y, b)
				op.fn(dst, x, y)
				if want := interleave2LEOracle(op.frame, x, y); !bytes.Equal(dst, want) {
					t.Fatalf("%s %s the page, n=%d:\n got %x\nwant %x", op.name, side.name, n, dst, want)
				}
			}
		}
	}
}
