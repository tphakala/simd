//go:build amd64

package f32

import (
	"testing"

	"github.com/tphakala/simd/cpu"
)

func TestAbsPow34AVX_ParityWithGo(t *testing.T) {
	if !cpu.X86.AVX {
		t.Skip("AVX not available")
	}
	checkAbsPow34Kernel(t, "absPow34AVX", absPow34AVX)
}

func TestAbsPow34SSE_ParityWithGo(t *testing.T) {
	if !cpu.X86.SSE2 {
		t.Skip("SSE2 not available")
	}
	checkAbsPow34Kernel(t, "absPow34SSE", absPow34SSE)
}

// TestAbsPow34Kernels_AllocFree asserts the kernels run allocation-free at the
// kernel boundary, mirroring the public-API alloc test.
func TestAbsPow34Kernels_AllocFree(t *testing.T) {
	const n = 1024
	src := make([]float32, n)
	dst := make([]float32, n)
	kernels := []struct {
		name string
		fn   func()
		skip bool
	}{
		{"absPow34AVX", func() { absPow34AVX(dst, src) }, !cpu.X86.AVX},
		{"absPow34SSE", func() { absPow34SSE(dst, src) }, !cpu.X86.SSE2},
	}
	for _, k := range kernels {
		if k.skip {
			continue
		}
		if got := testing.AllocsPerRun(100, k.fn); got != 0 {
			t.Errorf("%s allocated %v times per run, want 0", k.name, got)
		}
	}
}
