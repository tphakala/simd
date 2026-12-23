//go:build linux

package i32

import (
	"bytes"
	"math"
	"slices"
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// guardSides are the two places of a slice next to an unmapped page.
var guardSides = []struct {
	name   string
	before bool
	ints   func(testing.TB, int) []int32
	bytes  func(testing.TB, int) []byte
}{
	{"before", true, memtest.BeforeGuard[int32], memtest.BeforeGuard[byte]},
	{"after", false, memtest.AfterGuard[int32], memtest.AfterGuard[byte]},
}

// TestShift_StaysInBounds puts dst and a right before an unmapped page and then right after one,
// so a kernel that loads or stores outside of them faults. The lengths cover two passes of the
// longest loop with every remainder.
func TestShift_StaysInBounds(t *testing.T) {
	const maxN, shift = 2*16 + 15, 12
	input := shiftInput(maxN, 94)
	for _, side := range guardSides {
		dsts, as := side.ints(t, maxN), side.ints(t, maxN)
		copy(as, input)
		for n := range maxN + 1 {
			dst, a := atGuard(dsts, n, side.before), atGuard(as, n, side.before)
			for _, op := range shiftOps {
				op.fn(dst, a, shift)
				for i, v := range a {
					if want := op.oracle(v, shift); dst[i] != want {
						t.Fatalf("%s %s the page, n=%d: dst[%d] = %d, want %d", op.name, side.name, n, i, dst[i], want)
					}
				}
			}
		}
	}
}

// TestPCM_StaysInBounds does the same for the PCM byte functions.
func TestPCM_StaysInBounds(t *testing.T) {
	a, b := genI32(pcmMaxFrames, 105), genI32(pcmMaxFrames, 106)
	for _, side := range guardSides {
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

// TestStaysInBounds does the same for the other operations that have a kernel on 32-bit ARM. A load
// outside of a slice faults even when the kernel drops the value. The results are up to the parity
// tests.
func TestStaysInBounds(t *testing.T) {
	const maxN = 40
	pairs := memtest.BeforeGuard[int16](t, len(twoPairs))
	copy(pairs, twoPairs)
	for _, side := range guardSides {
		as, dsts := side.ints(t, maxN), side.ints(t, maxN)
		copy(as, genI32(maxN, 171))
		for n := range maxN + 1 {
			a, dst := atGuard(as, n, side.before), atGuard(dsts, n, side.before)
			DotProduct(a, a)
			SumAbsShifted(a, 12)
			SumSqShiftedQ31(a, 3)
			for _, k := range q31RangeEdges {
				ScaleQ31(dst, a, k)
				GainQ31(dst, a, k, 9, 12)
			}
			FIRSymValidQ15(dst[min(n, 4):], a, twoPairsCenter, pairs)
			FIRSymValidQ15(dst[min(n, 2):], a, twoPairsCenter, pairs[1:]) // the general loop on ARM
			MaxAbs(a)
			if n > 0 {
				last := a[n-1]
				a[n-1] = math.MinInt32 // MaxAbs has a second loop for it
				MaxAbs(a)
				a[n-1] = last
			}
		}
	}
}
