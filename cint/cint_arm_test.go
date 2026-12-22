//go:build linux && arm.6

package cint

import (
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestMulCint_ByteOffsets runs the kernel on slices at every offset from a word boundary. A
// []int32 made from bytes with unsafe can start on any of them, and a MOVM would fault there.
func TestMulCint_ByteOffsets(t *testing.T) {
	for _, n := range evenLengths {
		for off := range 4 {
			dst, a, tw := memtest.Offset[int32](n, 3-off), memtest.Offset[int32](n, off), memtest.Offset[int16](n, off)
			copy(a, genI32(n, 101))
			copy(tw, genI16(n, 102))
			mulCint(dst, a, tw)
			checkMul(t, "mulCint", false, dst, a, tw)
		}
	}
}
