//go:build linux && arm.6

package i16

import (
	"slices"
	"testing"

	"github.com/tphakala/simd/cpu"
)

// TestDispatch_ReachesARMv6 pins the flag the dispatchers of DotProduct,
// DotProductShifted, XCorr and MaxAbs test, and the thresholds of the first three. The kernels are bit-identical to
// the Go loops, so no parity test fails when one of these sends every call to Go.
// TestArmKernelDispatchRequiresARMv6 in the root package checks that the dispatchers
// test the flag. It must not call t.Parallel(): it reads package-level dispatch state.
func TestDispatch_ReachesARMv6(t *testing.T) {
	if hasARMv6 != cpu.ARM.ARMv6 {
		t.Fatalf("hasARMv6 = %v but cpu.ARM.ARMv6 = %v: dispatch flag is not wired to the cpu package", hasARMv6, cpu.ARM.ARMv6)
	}
	if minARMv6Dot > 2*8 {
		t.Fatalf("minARMv6Dot = %d exceeds two kernel blocks: short dot products would run the Go loop", minARMv6Dot)
	}
	if minARMv6DotShifted > 2*4 {
		t.Fatalf("minARMv6DotShifted = %d exceeds two kernel blocks: short calls would run the Go loop", minARMv6DotShifted)
	}
	if minARMv6XCorr > 2*4 {
		t.Fatalf("minARMv6XCorr = %d: correlations of short x would run the Go loop", minARMv6XCorr)
	}
}

// TestDotARMv6_ParityWithOracle calls the kernel directly, so it keeps covering the
// assembly, and the lengths below the dispatch cut, whatever the threshold is. The
// operands are subslices of longer random data, so reading past n changes the sum,
// and one of the two is always only 2-byte aligned.
func TestDotARMv6_ParityWithOracle(t *testing.T) {
	span := slices.Max(dotLengths) + 5
	base, other := genI16(span, 121), genI16(span, 122)
	for _, n := range dotLengths {
		for off := range 4 {
			a, b := base[off:off+n], other[off+1:off+1+n]
			if got, want := dotARMv6(a, b), dotOracle(a, b); got != want {
				t.Fatalf("dotARMv6 n=%d off=%d: got %d, want %d", n, off, got, want)
			}
		}
	}
}

// TestXCorr4ARMv6_ParityWithOracle calls the 4-lag kernel directly with the exact
// window the dispatcher passes, and with longer and shorter ones, so that each side
// of the in-assembly clamp decides the length.
func TestXCorr4ARMv6_ParityWithOracle(t *testing.T) {
	base := genI16(300, 123)
	for _, xn := range []int{0, 1, 2, 3, 4, 5, 8, 17, 240} {
		for _, yn := range []int{xn + xcorrLagBlock - 1, xn + 20, xn, 2, 0} {
			x, y := base[1:1+xn], base[4:4+yn]
			n := max(min(xn, yn-(xcorrLagBlock-1)), 0)
			dst := make([]int32, xcorrLagBlock)
			xcorr4ARMv6(dst, x, y)
			for k := range xcorrLagBlock {
				if got, want := dst[k], dotOracle(x[:n], y[min(k, yn):]); got != want {
					t.Fatalf("xcorr4ARMv6 xn=%d yn=%d: dst[%d] = %d, want %d", xn, yn, k, got, want)
				}
			}
		}
	}
}

func TestDotShiftedARMv6_ParityWithOracle(t *testing.T) {
	checkDotShiftedKernel(t, dotShiftedARMv6)
}
