//go:build linux && arm.6

package i16

import "testing"

// TestDispatch_ReachesARMv6 pins the length cut of XCorr. The kernel is bit-identical to the
// Go loop, so no parity test fails when the cut sends every call to Go. The other kernels
// have no cut, and TestArmKernelDispatchRequiresARMv6 in the root package checks how all of
// them are reached. It must not call t.Parallel(): it reads package-level dispatch state.
func TestDispatch_ReachesARMv6(t *testing.T) {
	if minARMv6XCorr > 2*4 {
		t.Fatalf("minARMv6XCorr = %d: correlations of short x would run the Go loop", minARMv6XCorr)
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
	checkDotShiftedKernel(t, dotShiftedI16)
}
