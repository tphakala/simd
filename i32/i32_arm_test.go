//go:build linux && arm.6

package i32

import (
	"math"
	"slices"
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// offsetI32 returns n elements and a MaxInt32 after them, starting off bytes past a
// word boundary.
func offsetI32(n, off int) []int32 {
	s := memtest.Offset[int32](n+1, off)
	s[n] = math.MaxInt32
	return s
}

// TestARMv6Kernels_ByteOffsets runs the kernels on slices that are word aligned and on
// slices that are not, where a MOVM would fault. The offset pairs tell a check of both addresses from
// one that looks at a single address, their difference or their sum. The MaxInt32 after
// each slice shows an element past n that is stored or used in a result, but not a load
// whose value is dropped.
func TestARMv6Kernels_ByteOffsets(t *testing.T) {
	const pre, post = 9, 12
	for _, off := range []struct{ a, dst int }{{0, 0}, {1, 0}, {2, 0}, {0, 2}, {3, 3}, {1, 3}} {
		for _, n := range tier3Lengths {
			a, got, want := offsetI32(n, off.a), offsetI32(n, off.dst), offsetI32(n, 0)
			b := offsetI32(n, off.dst)
			copy(a, genI32(n, 41))
			copy(b, genI32(n, 42))
			for _, k := range q31RangeEdges {
				scaleQ31I32(got[:n], a[:n], k)
				scaleQ31Go(want[:n], a[:n], k)
				if !slices.Equal(got, want) {
					t.Fatalf("scaleQ31I32 n=%d off=%v k=%d: got %v, want %v", n, off, k, got, want)
				}
				gainQ31I32(got[:n], a[:n], k, pre, post)
				gainQ31Go(want[:n], a[:n], k, pre, post)
				if !slices.Equal(got, want) {
					t.Fatalf("gainQ31I32 n=%d off=%v gain=%d: got %v, want %v", n, off, k, got, want)
				}
			}
			if got, want := maxAbsI32(a[:n]), maxAbsOracle(a[:n]); got != want {
				t.Fatalf("maxAbsI32 n=%d off=%d: got %d, want %d", n, off.a, got, want)
			}
			if got, want := dotI32(a[:n], b[:n]), dotGo(a[:n], b[:n]); got != want {
				t.Fatalf("dotI32 n=%d off=%v: got %d, want %d", n, off, got, want)
			}
			for _, shift := range []int{0, post, 31} {
				if got, want := sumAbsShiftedI32(a[:n], shift), sumAbsShiftedOracle(a[:n], shift); got != want {
					t.Fatalf("sumAbsShiftedI32 n=%d off=%d shift=%d: got %d, want %d", n, off.a, shift, got, want)
				}
				if got, want := sumSqShiftedQ31I32(a[:n], shift), sumSqShiftedQ31Go(a[:n], shift); got != want {
					t.Fatalf("sumSqShiftedQ31I32 n=%d off=%d shift=%d: got %d, want %d", n, off.a, shift, got, want)
				}
			}
			if out := n - 2*len(twoPairs); out > 0 {
				firSymValidQ15I32(got[:out], a[:n], twoPairsCenter, twoPairs)
				firSymValidQ15Oracle(want[:out], a[:n], twoPairsCenter, twoPairs)
				if !slices.Equal(got, want) {
					t.Fatalf("firSymValidQ15I32 n=%d off=%v: got %v, want %v", n, off, got, want)
				}
			}
			shiftRightI32(got[:n], a[:n], 1<<(post-1), post)
			shiftRightGo(want[:n], a[:n], 1<<(post-1), post)
			if !slices.Equal(got, want) {
				t.Fatalf("shiftRightI32 n=%d off=%v: got %v, want %v", n, off, got, want)
			}
			shiftLeftI32(got[:n], a[:n], pre)
			shiftLeftGo(want[:n], a[:n], pre)
			if !slices.Equal(got, want) {
				t.Fatalf("shiftLeftI32 n=%d off=%v: got %v, want %v", n, off, got, want)
			}
		}
	}
}
