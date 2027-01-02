package i16

import (
	"slices"
	"testing"

	"github.com/tphakala/simd/internal/aliastest"
)

// Aliasing sweep for the i16 exact-overlay contract (issue #221). Each element-
// wise op is run once into a separate destination and once with the destination
// overlaid on an input, then compared under both the Go and SIMD kernels. The
// widening ops (DotProduct, XCorr) and the length-changing shuffles (Interleave2,
// Deinterleave2) cannot take an element-for-element overlay and are not swept
// here; TestInterleaves_WithinOneBuffer is about those two. It asserts nothing about how a shifted overlay (dst offset from an input)
// corrupts, which is undefined.

func aliasEqI16(x, y int16) bool { return x == y }

// aliasGenI16 spreads values over the full int16 range, including -32768 (the
// wrapping edge for Abs and the MinInt16*MinInt16 case for MulQ15).
func aliasGenI16(i int) int16 {
	u := uint32(i)*2654435761 + 1013904223
	return int16(u >> 16) //nolint:gosec // deliberate wrap to cover [-32768,32767]
}

func i16AliasCases() []aliastest.Case {
	return []aliastest.Case{
		aliastest.UnaryCase("Abs", aliasEqI16, aliasGenI16, Abs),
		aliastest.BinaryCase("MulQ15", aliasEqI16, aliasGenI16, MulQ15),
	}
}

// TestAliasingSweep drives the exact-overlay sweep across every kernel tier.
func TestAliasingSweep(t *testing.T) {
	forTiers(t, func(t *testing.T) {
		t.Helper()
		aliastest.Sweep(t, i16AliasCases())
	})
}

// TestAliasingZeroAlloc asserts the in-place overlay path is allocation-free for
// every swept op under both the Go and SIMD kernels.
func TestAliasingZeroAlloc(t *testing.T) {
	forTiers(t, func(t *testing.T) {
		t.Helper()
		aliastest.SweepAlloc(t, i16AliasCases())
	})
}

// TestInterleaves_WithinOneBuffer splits a stereo buffer into its own front half and joins two
// channels one of which lies in the upper half of the destination. The package does not promise
// that this works, but a kernel that goes forward through the slices gets it right, and callers
// may rely on it. A last block that is stored before the loop in front of it breaks it.
func TestInterleaves_WithinOneBuffer(t *testing.T) {
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for n := 1; n <= 40; n++ {
			stereo, left, right := genI16(2*n, 151), make([]int16, n), make([]int16, n)
			deinterleave2Go(left, right, stereo)

			buf, other := slices.Clone(stereo), make([]int16, n)
			Deinterleave2(buf[:n], other, buf)
			equalI16(t, "Deinterleave2, a in src", buf[:n], left)
			equalI16(t, "Deinterleave2, a in src: b", other, right)
			buf = slices.Clone(stereo)
			Deinterleave2(other, buf[:n], buf)
			equalI16(t, "Deinterleave2, b in src", buf[:n], right)
			equalI16(t, "Deinterleave2, b in src: a", other, left)

			copy(buf[n:], left)
			Interleave2(buf, buf[n:], right)
			equalI16(t, "Interleave2, a in dst", buf, stereo)
			copy(buf[n:], right)
			Interleave2(buf, left, buf[n:])
			equalI16(t, "Interleave2, b in dst", buf, stereo)
		}
	})
}
