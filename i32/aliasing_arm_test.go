//go:build linux && arm.6

package i32

import (
	"testing"

	"github.com/tphakala/simd/internal/aliastest"
)

// forTiers runs the aliasing sweep on both the pure-Go reference and the ARMv6
// kernels by flipping the package hasARMv6 gate.
func forTiers(t *testing.T, run func(t *testing.T)) {
	t.Helper()
	aliastest.ForGate(t, &hasARMv6, "ARMv6", run)
}
