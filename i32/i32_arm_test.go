//go:build linux && arm.6

package i32

import (
	"math"
	"slices"
	"testing"
	"unsafe"

	"github.com/tphakala/simd/cpu"
)

// TestDispatch_ReachesARMv6 pins the flag the dispatchers of ScaleQ31, GainQ31,
// DotProduct, the right shifts and MaxAbs test, and every threshold. The kernels are bit-identical to
// the Go loops, so no parity test fails when one of these sends every call to Go.
// TestArmKernelDispatchRequiresARMv6 in the root package checks that the dispatchers
// test the flag. It must not call t.Parallel(): it reads package-level dispatch state.
func TestDispatch_ReachesARMv6(t *testing.T) {
	if hasARMv6 != cpu.ARM.ARMv6 {
		t.Fatalf("hasARMv6 = %v but cpu.ARM.ARMv6 = %v: dispatch flag is not wired to the cpu package", hasARMv6, cpu.ARM.ARMv6)
	}
	if m := max(minARMv6ScaleQ31, minARMv6GainQ31, minARMv6Dot); m > 2*4 {
		t.Fatalf("a dispatch threshold is %d, above two kernel blocks: short calls would run the Go loop", m)
	}
	if minARMv6ShiftRight > 4*4 {
		t.Fatalf("minARMv6ShiftRight = %d is above four kernel blocks: short calls would run the Go loop", minARMv6ShiftRight)
	}
}

// offsetI32 returns n elements and a MaxInt32 after them, starting off bytes past a
// word boundary.
func offsetI32(n, off int) []int32 {
	buf := make([]int32, n+2)
	s := unsafe.Slice((*int32)(unsafe.Add(unsafe.Pointer(&buf[0]), off)), n+1)
	s[n] = math.MaxInt32
	return s
}

// TestARMv6Kernels_ByteOffsets calls the kernels directly, so it covers the lengths
// below the dispatch cuts too, on slices that are word aligned and on slices that are
// not, where a MOVM would fault. The offset pairs tell a check of both addresses from
// one that looks at a single address, their difference or their sum. The MaxInt32 after
// each slice shows a read or a store past n.
func TestARMv6Kernels_ByteOffsets(t *testing.T) {
	const pre, post = 9, 12
	for _, off := range []struct{ a, dst int }{{0, 0}, {1, 0}, {0, 2}, {3, 3}, {1, 3}} {
		for _, n := range tier3Lengths {
			a, got, want := offsetI32(n, off.a), offsetI32(n, off.dst), offsetI32(n, 0)
			b := offsetI32(n, off.dst)
			copy(a, genI32(n, 41))
			copy(b, genI32(n, 42))
			for _, k := range q31RangeEdges {
				scaleQ31ARMv6(got[:n], a[:n], k)
				scaleQ31Go(want[:n], a[:n], k)
				if !slices.Equal(got, want) {
					t.Fatalf("scaleQ31ARMv6 n=%d off=%v k=%d: got %v, want %v", n, off, k, got, want)
				}
				gainQ31ARMv6(got[:n], a[:n], k, pre, post)
				gainQ31Go(want[:n], a[:n], k, pre, post)
				if !slices.Equal(got, want) {
					t.Fatalf("gainQ31ARMv6 n=%d off=%v gain=%d: got %v, want %v", n, off, k, got, want)
				}
			}
			if got, want := maxAbsARMv6(a[:n]), maxAbsOracle(a[:n]); got != want {
				t.Fatalf("maxAbsARMv6 n=%d off=%d: got %d, want %d", n, off.a, got, want)
			}
			if got, want := dotARMv6(a[:n], b[:n]), dotGo(a[:n], b[:n]); got != want {
				t.Fatalf("dotARMv6 n=%d off=%v: got %d, want %d", n, off, got, want)
			}
			shiftRightARMv6(got[:n], a[:n], 1<<(post-1), post)
			shiftRightGo(want[:n], a[:n], 1<<(post-1), post)
			if !slices.Equal(got, want) {
				t.Fatalf("shiftRightARMv6 n=%d off=%v: got %v, want %v", n, off, got, want)
			}
		}
	}
}
