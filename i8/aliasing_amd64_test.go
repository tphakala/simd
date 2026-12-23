//go:build amd64

package i8

import (
	"testing"

	"github.com/tphakala/simd/internal/aliastest"
)

// forTiers runs run with the AVX2 kernels, if the host has AVX2, and with the Go code, which then
// runs at every length and not just for the tail.
func forTiers(t *testing.T, run func(t *testing.T)) {
	t.Helper()
	aliastest.ForGate(t, &hasAVX2, "AVX2", run)
}
