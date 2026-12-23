//go:build amd64

package c64

import (
	"testing"

	"github.com/tphakala/simd/internal/aliastest"
)

// forTiers runs run on every amd64 tier of the package that the host can take.
func forTiers(t *testing.T, run func(t *testing.T)) {
	t.Helper()
	aliastest.ForTiers(t, []aliastest.Tier{
		{Name: "AVX512", Flag: &hasAVX512},
		{Name: "AVXFMA", Flag: &hasAVXFMA},
		{Name: "SSE41", Flag: &hasSSE41},
	}, run)
}
