//go:build linux && arm.6

package i32

import (
	"math"
	"testing"

	"github.com/tphakala/simd/cpu"
)

// TestScaleQ31Dispatch_ReachesARMv6 pins the dispatch state ScaleQ31 depends on. The
// kernel is bit-identical to the Go loop, so a dispatcher that sent every call to Go
// would pass every parity test. It must not call t.Parallel(): it reads package-level
// dispatch state.
func TestScaleQ31Dispatch_ReachesARMv6(t *testing.T) {
	if hasARMv6 != cpu.ARM.ARMv6 {
		t.Fatalf("hasARMv6 = %v but cpu.ARM.ARMv6 = %v: dispatch flag is not wired to the cpu package", hasARMv6, cpu.ARM.ARMv6)
	}
	if minARMv6ScaleQ31 > 2*4 {
		t.Fatalf("minARMv6ScaleQ31 = %d: short calls would run the Go loop", minARMv6ScaleQ31)
	}
}

// TestScaleQ31ARMv6_ParityWithOracle calls the kernel directly, so it keeps covering
// the assembly, and the lengths below the dispatch cut, whatever the threshold is.
func TestScaleQ31ARMv6_ParityWithOracle(t *testing.T) {
	for _, n := range tier3Lengths {
		a := genI32(n, 41)
		if n > 0 {
			a[0], a[n-1] = math.MinInt32, math.MaxInt32
		}
		for _, k := range []int32{math.MinInt32, math.MaxInt32, 1, -1, 0x12345678} {
			dst := make([]int32, n)
			scaleQ31ARMv6(dst, a, k)
			for i := range dst {
				if want := scaleQ31Oracle(a[i], k); dst[i] != want {
					t.Fatalf("scaleQ31ARMv6 n=%d k=%d: dst[%d] = %d, want %d", n, k, i, dst[i], want)
				}
			}
		}
	}
}
