//go:build linux && arm.6

package cint

import (
	"testing"

	"github.com/tphakala/simd/cpu"
)

// TestMulDispatch_ReachesARMv6 pins the flag and the threshold the dispatcher of Mul
// compares with. The kernel is bit-identical to mulGo, so no parity test fails when one
// of these sends every call to Go. TestArmKernelDispatchRequiresARMv6 in the root
// package checks that the dispatcher tests the flag. It must not call t.Parallel(): it
// reads package-level dispatch state.
func TestMulDispatch_ReachesARMv6(t *testing.T) {
	if hasARMv6 != cpu.ARM.ARMv6 {
		t.Fatalf("hasARMv6 = %v but cpu.ARM.ARMv6 = %v: dispatch flag is not wired to the cpu package", hasARMv6, cpu.ARM.ARMv6)
	}
	if minARMv6Mul > 2*4 {
		t.Fatalf("minARMv6Mul = %d lanes: short calls would run the Go loop", minARMv6Mul)
	}
}

// TestMulARMv6_Parity calls the kernel directly, so it keeps covering the assembly,
// and the lengths below the dispatch cut, whatever the threshold is. checkMul
// compares with both the Go reference and the arbitrary-precision oracle.
func TestMulARMv6_Parity(t *testing.T) {
	for _, n := range evenLengths {
		a, tw := genI32(n, 101), genI16(n, 102)
		plantExtremes(a, tw)
		dst := make([]int32, n)
		mulARMv6(dst, a, tw)
		checkMul(t, "mulARMv6", false, dst, a, tw)
	}
}
