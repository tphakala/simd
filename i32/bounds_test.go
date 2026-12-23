//go:build linux

package i32

import (
	"bytes"
	"slices"
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestPCM_StaysInBounds puts every slice right before an unmapped page and then right after
// one, so a kernel that loads or stores outside of them faults.
func TestPCM_StaysInBounds(t *testing.T) {
	a, b := genI32(pcmMaxFrames, 105), genI32(pcmMaxFrames, 106)
	for _, side := range []struct {
		name   string
		before bool
		ints   func(testing.TB, int) []int32
		bytes  func(testing.TB, int) []byte
	}{
		{"before", true, memtest.BeforeGuard[int32], memtest.BeforeGuard[byte]},
		{"after", false, memtest.AfterGuard[int32], memtest.AfterGuard[byte]},
	} {
		xs, ys := side.ints(t, pcmMaxFrames), side.ints(t, pcmMaxFrames)
		buf := side.bytes(t, frameInt24LE*pcmMaxFrames)
		for n := range pcmMaxFrames + 1 {
			x, y := atGuard(xs, n, side.before), atGuard(ys, n, side.before)
			for _, op := range packLEOps {
				copy(x, a)
				copy(y, b)
				dst := atGuard(buf, op.channels*op.width*n, side.before)
				clear(dst)
				op.fn(dst, x, y)
				if want := packLEOracle(op.channels, op.width, x, y); !bytes.Equal(dst, want) {
					t.Fatalf("%s %s the page, n=%d:\n got %x\nwant %x", op.name, side.name, n, dst, want)
				}
			}
			for _, op := range unpackLEOps {
				copy(x, a)
				copy(y, b)
				wantX, wantY := slices.Clone(x), slices.Clone(y)
				src := atGuard(buf, op.channels*op.width*n, side.before)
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

// atGuard returns the n elements of s that touch the page: the last ones when s ends before it,
// the first ones when s starts after it.
func atGuard[T any](s []T, n int, before bool) []T {
	if before {
		return s[len(s)-n:]
	}
	return s[:n]
}
