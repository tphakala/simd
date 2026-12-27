//go:build amd64

package i32

import (
	"testing"

	"github.com/tphakala/simd/internal/aliastest"
)

// forTiers runs run on every amd64 tier of the package that the host can take.
func forTiers(t *testing.T, run func(t *testing.T)) {
	t.Helper()
	aliastest.ForTiers(t, []aliastest.Tier{
		{Name: "AVX2", Flag: &hasAVX2},
		{Name: "AVX", Flag: &hasAVX},
	}, run)
}
