//go:build arm64

package f32

import (
	"testing"
)

// TestAbsPow34NEON_ParityWithGo drives the hand-encoded NEON kernel directly over
// every prefix length, catching a wrong WORD, a mishandled 4-element remainder, a
// dropped scalar tail, or a lane error that SIMD-vs-SIMD agreement would miss.
// Each result must be bit-identical to absPow34Go, including the +Inf/0
// saturation lanes and NaN (compared NaN-equal).
func TestAbsPow34NEON_ParityWithGo(t *testing.T) {
	if !hasNEON {
		t.Skip("NEON required")
	}
	checkAbsPow34Kernel(t, "absPow34NEON", absPow34NEON)
}

// TestAbsPow34NEON_AllocFree asserts the kernel runs allocation-free at the
// kernel boundary.
func TestAbsPow34NEON_AllocFree(t *testing.T) {
	if !hasNEON {
		t.Skip("NEON required")
	}
	const n = 1024
	src := make([]float32, n)
	dst := make([]float32, n)
	if got := testing.AllocsPerRun(100, func() { absPow34NEON(dst, src) }); got != 0 {
		t.Errorf("absPow34NEON allocated %v times per run, want 0", got)
	}
}
