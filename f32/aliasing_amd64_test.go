//go:build amd64

package f32

import (
	"testing"

	"github.com/tphakala/simd/cpu"
	"github.com/tphakala/simd/internal/aliastest"
)

// forTiers runs run on every amd64 tier of the package that the host can take.
func forTiers(t *testing.T, run func(t *testing.T)) {
	t.Helper()
	aliastest.ForTiers(t, []aliastest.Tier{
		{Name: "AVX512", Flag: &hasAVX512},
		{Name: "AVXFMA", Flag: &hasAVXFMA},
		{Name: "SSE2", Flag: &hasSSE2},
	}, run)
}

// TestAliasingDirectKernels exercises the exact-overlay property of the SSE and
// Go kernels of CopySign and AbsPow34 directly. Both ops dispatch inline on
// cpu.X86.AVX with no length guard (f32_amd64.go copySign32, absPow34_32), so on
// an AVX host the tier-forcing sweep only ever reaches their AVX kernel; their SSE
// and Go kernels are never covered by TestAliasingSweep. The package doc promises
// the overlay on the amd64 SSE path, so it is checked here directly. The AVX
// kernels are included for symmetry (also covered by the main sweep). CopySign is
// binary (dst, mag, sign); AbsPow34 is unary (dst, src).
func TestAliasingDirectKernels(t *testing.T) {
	for _, n := range aliastest.Sizes {
		aliastest.Binary(t, n, aliasEqF32, genF32, copySign32Go)
		aliastest.Unary(t, n, aliasEqF32, genF32, absPow34Go)
		aliastest.Ternary(t, n, aliasEqF32, genF32, func(d, x, y, z []float32) {
			pairSumScaleAddGo(d, x, y, z, aliasScaleK)
		})
		if cpu.X86.SSE2 {
			aliastest.Binary(t, n, aliasEqF32, genF32, copySignSSE)
			aliastest.Unary(t, n, aliasEqF32, genF32, absPow34SSE)
		}
		if cpu.X86.AVX {
			aliastest.Binary(t, n, aliasEqF32, genF32, copySignAVX)
			aliastest.Unary(t, n, aliasEqF32, genF32, absPow34AVX)
			aliastest.Ternary(t, n, aliasEqF32, genF32, func(d, x, y, z []float32) {
				pairSumScaleAddAVX(d, x, y, z, aliasScaleK)
			})
		}
	}
}
