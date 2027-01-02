//go:build arm64

package i8

import (
	"testing"

	"github.com/tphakala/simd/cpu"
)

// TestMaxAbsNEON_ParityWithGo drives the kernel directly across lengths that force
// the 2-block-unrolled 16-wide body plus every overlap-tail remainder (block
// boundaries and ragged residues up to 128), over lengths the dispatcher would
// route the same way, so a threshold change cannot quietly reduce this to a test of
// the Go reference against itself. -128 rides index 0 and the last index: its
// magnitude 128 is the unique peak, so the overlap block must fold the tail lane in
// or the result drops below 128.
func TestMaxAbsNEON_ParityWithGo(t *testing.T) {
	if !cpu.ARM64.NEON {
		t.Skip("NEON not available")
	}
	lens := []int{8, 9, 12, 15, 16, 17, 19, 23, 31, 32, 33, 40, 47, 48, 63, 64, 65, 79, 80, 95, 127, 128}
	for _, n := range lens {
		a := genI8(n, 71)
		a[0] = -128
		a[n-1] = -128
		if got, want := maxAbsNEON(a), maxAbsGo(a); got != want {
			t.Fatalf("maxAbsNEON n=%d = %d, want %d (reference)", n, got, want)
		}
	}
}

// TestMaxAbsNEON_AllocFree asserts the kernel runs allocation-free, the repo's
// zero-allocation contract enforced at the kernel boundary.
func TestMaxAbsNEON_AllocFree(t *testing.T) {
	if !cpu.ARM64.NEON {
		t.Skip("NEON not available")
	}
	a := make([]int8, 1024)
	for i := range a {
		a[i] = int8(i*7 - 500)
	}
	if got := testing.AllocsPerRun(100, func() { _ = maxAbsNEON(a) }); got != 0 {
		t.Errorf("maxAbsNEON allocated %v times per run, want 0", got)
	}
}
