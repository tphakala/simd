//go:build amd64

package i32

import (
	"fmt"
	"math"
	"testing"

	"github.com/tphakala/simd/cpu"
)

// TestGainQ31AVX2_ParityWithGo drives the kernel directly across the full tier-3
// sweep, over lengths the dispatcher would never route to it, so a threshold
// change cannot quietly reduce this to a test of the Go reference against itself.
func TestGainQ31AVX2_ParityWithGo(t *testing.T) {
	if !cpu.X86.AVX2 {
		t.Skip("AVX2 not available")
	}
	checkGainQ31(t, gainQ31AVX2)
}

// TestGainQ31AVX2_NoOverwrite guards the scalar tail: the kernel may not write past
// n when n is not a multiple of the 8-lane block.
func TestGainQ31AVX2_NoOverwrite(t *testing.T) {
	if !cpu.X86.AVX2 {
		t.Skip("AVX2 not available")
	}
	const n = 11
	a := genI32(n, 62)
	dst := make([]int32, n+8)
	for i := range dst {
		dst[i] = math.MaxInt32 // sentinel
	}
	gainQ31AVX2(dst[:n], a, 0x0BADBEEF, 9, 12)
	for i := n; i < len(dst); i++ {
		if dst[i] != math.MaxInt32 {
			t.Errorf("gainQ31AVX2 wrote past end at dst[%d] = %d", i, dst[i])
		}
	}
}

// TestGainQ31AVX2_AllocFree asserts the kernel runs allocation-free, the repo's
// zero-allocation contract enforced at the kernel boundary.
func TestGainQ31AVX2_AllocFree(t *testing.T) {
	if !cpu.X86.AVX2 {
		t.Skip("AVX2 not available")
	}
	const n = 1024
	a := make([]int32, n)
	dst := make([]int32, n)
	if got := testing.AllocsPerRun(100, func() { gainQ31AVX2(dst, a, 0x12345678, 9, 12) }); got != 0 {
		t.Errorf("gainQ31AVX2 allocated %v times per run, want 0", got)
	}
}

// BenchmarkGainQ31CrossoverAVX2 sweeps the AVX2 kernel directly against the Go
// reference across the SIMD/scalar crossover region so minAVX2GainQ31 (#251) can be
// re-tuned on other hardware. It benchmarks the kernel directly rather than the
// dispatched GainQ31, so the threshold under test does not gate the measurement.
// Since #268 the kernel has no fixed per-call cost and beats gainQ31Go from the first
// 8-wide block (n=8), so the crossover is one block; before #268 a ~80-90 ns AVX-SSE
// transition assist put it near n=160.
func BenchmarkGainQ31CrossoverAVX2(b *testing.B) {
	if !cpu.X86.AVX2 {
		b.Skip("AVX2 not available")
	}
	for _, n := range []int{8, 16, 32, 64, 128, 160, 256, 512} {
		b.Run(fmt.Sprintf("AVX2_n%d", n), func(b *testing.B) { benchmarkGainQ31(b, n, gainQ31AVX2) })
		b.Run(fmt.Sprintf("Go_n%d", n), func(b *testing.B) { benchmarkGainQ31(b, n, gainQ31Go) })
	}
}
