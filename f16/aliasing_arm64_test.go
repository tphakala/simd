//go:build arm64

package f16

import (
	"testing"

	"github.com/tphakala/simd/internal/aliastest"
)

// forTiers runs run on every arm64 tier of the package that the host can take. Arithmetic
// dispatches on hasFP16 (the FEAT_FP16 half-precision kernels), and ReLU and Neg on hasNEON. The run
// named NEON has only the latter, as on a Cortex-A72.
func forTiers(t *testing.T, run func(t *testing.T)) {
	t.Helper()
	aliastest.ForTiers(t, []aliastest.Tier{
		{Name: "FP16", Flag: &hasFP16},
		{Name: "NEON", Flag: &hasNEON},
	}, run)
}
