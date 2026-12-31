//go:build arm64

package c128

import (
	"testing"

	"github.com/tphakala/simd/internal/aliastest"
)

// forTiers runs run on every arm64 tier of the package that the host can take.
func forTiers(t *testing.T, run func(t *testing.T)) {
	t.Helper()
	aliastest.ForTiers(t, []aliastest.Tier{
		{Name: "DotProd", Flag: &hasDotProd},
		{Name: "NEON", Flag: &hasNEON},
	}, run)
}
