//go:build arm64

package i32

import (
	"fmt"
	"math"
	"testing"

	"github.com/tphakala/simd/cpu"
)

// TestGainQ31NEON_ParityWithGo drives the kernel directly across the full tier-3
// sweep, over lengths the dispatcher would never route to it, so a threshold
// change cannot quietly reduce this to a test of the Go reference against itself.
func TestGainQ31NEON_ParityWithGo(t *testing.T) {
	if !cpu.ARM64.NEON {
		t.Skip("NEON not available")
	}
	checkGainQ31(t, gainQ31NEON)
}

// TestGainQ31NEON_NoOverwrite guards the scalar tail: the kernel may not write past
// n. n=15 runs the 8-lane loop, the block of 4 and 3 tail elements.
func TestGainQ31NEON_NoOverwrite(t *testing.T) {
	if !cpu.ARM64.NEON {
		t.Skip("NEON not available")
	}
	const n = 15
	a := genI32(n, 62)
	dst := make([]int32, n+8)
	for i := range dst {
		dst[i] = math.MaxInt32 // sentinel
	}
	gainQ31NEON(dst[:n], a, 0x0BADBEEF, 9, 12)
	for i := n; i < len(dst); i++ {
		if dst[i] != math.MaxInt32 {
			t.Errorf("gainQ31NEON wrote past end at dst[%d] = %d", i, dst[i])
		}
	}
}

// TestGainQ31NEON_AllocFree asserts the kernel runs allocation-free, the repo's
// zero-allocation contract enforced at the kernel boundary.
func TestGainQ31NEON_AllocFree(t *testing.T) {
	if !cpu.ARM64.NEON {
		t.Skip("NEON not available")
	}
	const n = 1024
	a := make([]int32, n)
	dst := make([]int32, n)
	if got := testing.AllocsPerRun(100, func() { gainQ31NEON(dst, a, 0x12345678, 9, 12) }); got != 0 {
		t.Errorf("gainQ31NEON allocated %v times per run, want 0", got)
	}
}

// BenchmarkGainQ31CrossoverNEON sweeps the NEON kernel directly against the Go
// reference across small n so minNEONGainQ31 (#251) can be re-tuned on other
// hardware. The NEON kernel has no large fixed per-call cost, so it beats gainQ31Go
// from the smallest sizes and the threshold stays at one block (4).
func BenchmarkGainQ31CrossoverNEON(b *testing.B) {
	if !cpu.ARM64.NEON {
		b.Skip("NEON not available")
	}
	for _, n := range []int{4, 8, 12, 16, 24, 32, 64} {
		b.Run(fmt.Sprintf("NEON_n%d", n), func(b *testing.B) { benchmarkGainQ31(b, n, gainQ31NEON) })
		b.Run(fmt.Sprintf("Go_n%d", n), func(b *testing.B) { benchmarkGainQ31(b, n, gainQ31Go) })
	}
}
