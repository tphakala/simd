//go:build amd64

package c128

import (
	"math"
	"testing"

	"github.com/tphakala/simd/cpu"
)

// TestAbsSqKernels compares each available AbsSq assembly kernel against the Go
// reference across sizes that exercise the wide loop, narrow loop, and scalar
// remainder paths. Guards #23 (loop widening) against tail-handling bugs.
func TestAbsSqKernels(t *testing.T) {
	sizes := []int{0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17}

	kernels := []struct {
		name string
		fn   func(dst []float64, a []complex128)
		skip bool
	}{
		{"SSE2", absSqSSE2, !cpu.X86.SSE2},
		{"AVX", absSqAVX, !cpu.X86.AVX},
		{"AVX512", absSqAVX512, !cpu.X86.AVX512F || !cpu.X86.AVX512VL},
	}

	for _, k := range kernels {
		if k.skip {
			continue
		}
		t.Run(k.name, func(t *testing.T) {
			for _, n := range sizes {
				a := make([]complex128, n)
				for i := range a {
					a[i] = complex(float64(i+1), float64(2*i+3))
				}
				got := make([]float64, n)
				want := make([]float64, n)
				k.fn(got, a)
				absSqGo(want, a)
				for i := range got {
					if math.Abs(got[i]-want[i]) > epsilon {
						t.Errorf("%s n=%d: AbsSq[%d] = %v, want %v", k.name, n, i, got[i], want[i])
					}
				}
			}
		})
	}
}

// TestFromRealKernels compares each available FromReal assembly kernel against
// the Go reference across sizes that exercise the wide loop and the scalar
// remainder, including odd lengths so the 2-element YMM stride and its tail both
// run. AVX-512 is skipped on hosts without it (verified in CI), but its logic is
// identical to the AVX kernel exercised here.
func TestFromRealKernels(t *testing.T) {
	sizes := []int{0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17}

	kernels := []struct {
		name string
		fn   func(dst []complex128, src []float64)
		skip bool
	}{
		{"SSE2", fromRealSSE2, !cpu.X86.SSE2},
		{"AVX", fromRealAVX, !cpu.X86.AVX},
		{"AVX512", fromRealAVX512, !cpu.X86.AVX512F || !cpu.X86.AVX512VL},
	}

	for _, k := range kernels {
		if k.skip {
			continue
		}
		t.Run(k.name, func(t *testing.T) {
			for _, n := range sizes {
				src := make([]float64, n)
				for i := range src {
					src[i] = float64(i+1) - 5
				}
				got := make([]complex128, n)
				want := make([]complex128, n)
				k.fn(got, src)
				fromRealGo(want, src)
				for i := range got {
					if got[i] != want[i] {
						t.Errorf("%s n=%d: FromReal[%d] = %v, want %v", k.name, n, i, got[i], want[i])
					}
				}
			}
		})
	}
}
