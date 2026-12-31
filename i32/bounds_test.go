//go:build linux || darwin

package i32

import (
	"bytes"
	"math"
	"slices"
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestShift_StaysInBounds puts dst and a right before an unmapped page and then right after one,
// so a kernel that loads or stores outside of them faults. The lengths cover two passes of the
// longest loop with every remainder.
func TestShift_StaysInBounds(t *testing.T) {
	const maxN, shift = 2*16 + 15, 12
	input := shiftInput(maxN, 94)
	for _, side := range memtest.Sides {
		dsts, as := memtest.Guarded[int32](t, side, maxN), memtest.Guarded[int32](t, side, maxN)
		copy(as, input)
		for n := range maxN + 1 {
			dst, a := memtest.Touching(dsts, side, n), memtest.Touching(as, side, n)
			for _, op := range shiftOps {
				op.fn(dst, a, shift)
				for i, v := range a {
					if want := op.oracle(v, shift); dst[i] != want {
						t.Fatalf("%s %s the page, n=%d: dst[%d] = %d, want %d", op.name, side, n, i, dst[i], want)
					}
				}
			}
		}
	}
}

// TestPCM_StaysInBounds does the same for the PCM byte functions.
func TestPCM_StaysInBounds(t *testing.T) {
	a, b := genI32(pcmMaxFrames, 105), genI32(pcmMaxFrames, 106)
	for _, side := range memtest.Sides {
		xs, ys := memtest.Guarded[int32](t, side, pcmMaxFrames), memtest.Guarded[int32](t, side, pcmMaxFrames)
		buf := memtest.Guarded[byte](t, side, frameInt24LE*pcmMaxFrames)
		for n := range pcmMaxFrames + 1 {
			x, y := memtest.Touching(xs, side, n), memtest.Touching(ys, side, n)
			for _, op := range packLEOps {
				copy(x, a)
				copy(y, b)
				dst := memtest.Touching(buf, side, op.channels*op.width*n)
				clear(dst)
				op.fn(dst, x, y)
				if want := op.want(x, y); !bytes.Equal(dst, want) {
					t.Fatalf("%s %s the page, n=%d:\n got %x\nwant %x", op.name, side, n, dst, want)
				}
			}
			for _, op := range unpackLEOps {
				copy(x, a)
				copy(y, b)
				wantX, wantY := slices.Clone(x), slices.Clone(y)
				src := memtest.Touching(buf, side, op.channels*op.width*n)
				copy(src, unpackLEInput(op.channels*n, op.width))
				op.fn(x, y, src)
				unpackLEOracle(op.channels, op.width, wantX, wantY, src)
				if !slices.Equal(x, wantX) || !slices.Equal(y, wantY) {
					t.Fatalf("%s %s the page, n=%d:\n got %x %x\nwant %x %x", op.name, side, n, x, y, wantX, wantY)
				}
			}
		}
	}
}

// TestStaysInBounds does the same for all other operations. A load outside of a slice faults even
// when the kernel drops the value. The results are up to the parity tests.
func TestStaysInBounds(t *testing.T) {
	const maxN = 40
	for _, side := range memtest.Sides {
		ints := func() []int32 { return memtest.Guarded[int32](t, side, maxN) }
		as, bs, ws, dsts, signs := ints(), ints(), ints(), ints(), memtest.Guarded[float32](t, side, maxN)
		copy(as, genI32(maxN, 171))
		pairs := memtest.Guarded[int16](t, side, len(twoPairs))
		copy(pairs, twoPairs)
		onePair := memtest.Touching(pairs, side, 1)
		at := func(s []int32, n int) []int32 { return memtest.Touching(s, side, n) }
		for n := range maxN + 1 {
			a, b, dst := at(as, n), at(bs, n), at(dsts, n)
			Sum(a)
			MinMax(a)
			DotProduct(a, a)
			SumAbsShifted(a, 12)
			SumSqShiftedQ31(a, 3)
			Add(dst, a, a)
			Sub(dst, a, a)
			Abs(dst, a)
			Clamp(dst, a, aliasClampMin, aliasClampMax)
			NegWhereNeg(dst, a, memtest.Touching(signs, side, n))
			ScaleQ15(dst, a, aliasScaleKI16)
			for _, k := range q31RangeEdges {
				ScaleQ31(dst, a, k)
				GainQ31(dst, a, k, 9, 12)
			}
			Butterfly(dst, b)
			WindowOverlapAddQ31(at(dsts, n/2*2), at(as, n/2), at(bs, n/2), at(ws, n/2*2))
			Interleave2(dst, at(as, n/2), at(bs, n/2))
			Deinterleave2(at(bs, n/2), at(dsts, n/2), a)
			// dst has the length of the result, so it touches the page too.
			FIRValidQ15(at(dsts, max(n-1, 0)), a, pairs)
			FIRSymValidQ15(at(dsts, max(n-4, 0)), a, twoPairsCenter, pairs)
			FIRSymValidQ15(at(dsts, max(n-2, 0)), a, twoPairsCenter, onePair) // the general loop on ARM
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
