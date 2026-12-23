//go:build arm64

package f16

import (
	"testing"

	"github.com/tphakala/simd/internal/aliastest"
)

// forTiers runs run on every arm64 tier of the package that the host can take. Of the
// swept operations only ClampScale dispatches on hasNEON, the others test hasFP16 (the FEAT_FP16
// half-precision kernels) or have no kernel. The run named NEON has hasNEON alone, as on a Cortex-A72.
func forTiers(t *testing.T, run func(t *testing.T)) {
	t.Helper()
	aliastest.ForTiers(t, []aliastest.Tier{
		{Name: "FP16", Flag: &hasFP16},
		{Name: "NEON", Flag: &hasNEON},
	}, run)
}
