//go:build linux

package i32

import (
	"bytes"
	"slices"
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestInterleave2LE_StaysInBounds puts every slice right before an unmapped page and then right after
// one, so a kernel that loads or stores outside of them faults.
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
		for n := range interleave2LEMax + 1 {
			x, y := side.ints(t, n), side.ints(t, n)
			for _, op := range interleave2LEOps {
				copy(x, a)
				copy(y, b)
				dst := side.bytes(t, op.channels*op.width*n)
				op.fn(dst, x, y)
				if want := interleave2LEOracle(op.channels, op.width, x, y); !bytes.Equal(dst, want) {
					t.Fatalf("%s %s the page, n=%d:\n got %x\nwant %x", op.name, side.name, n, dst, want)
				}
			}
			for _, op := range unpackLEOps {
				copy(x, a)
				copy(y, b)
				wantX, wantY := slices.Clone(x), slices.Clone(y)
				src := side.bytes(t, op.channels*op.width*n)
				copy(src, unpackLEInput(op.channels*n, op.width))
				op.fn(x, y, src)
				unpackLEOracle(op.channels, op.width, wantX, wantY, src)
				if !slices.Equal(x, wantX) || !slices.Equal(y, wantY) {
					t.Fatalf("%s %s the page, n=%d:\n got %x %x\nwant %x %x", op.name, side.name, n, x, y, wantX, wantY)
				}
			}
		}
	}
}
