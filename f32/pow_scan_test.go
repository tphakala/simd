//go:build linux && (amd64 || arm64)

package f32

import (
	"math"
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestPowScansMatchPredicates checks that the vector scans accept and reject what the test of one
// element does, for each class of float32 at each place of the slice, which touches a guard page on
// one side and then on the other. No other test sees a scan that rejects too much: the results stay
// the same and only take longer.
func TestPowScansMatchPredicates(t *testing.T) {
	const maxN = 21 // two AVX2 passes and a last block that overlaps them
	if !logSIMDOK32(maxN) {
		t.Skip("no kernel for this CPU")
	}
	for _, k := range []struct {
		name string
		scan func(a []float32) bool
		ok   func(x float32) bool
	}{{"posFinite", posFiniteSIMD32, posFinite32}, {"allFinite", allFiniteSIMD32, finite32}} {
		for _, side := range memtest.Sides {
			mem := memtest.Guarded[float32](t, side, maxN)
			for n := range maxN + 1 {
				if !logSIMDOK32(n) {
					continue // no scan of a slice this short
				}
				s := memtest.Touching(mem, side, n)
				for i := range s {
					s[i] = 1
				}
				for i := range s {
					for _, bits := range []uint32{
						0, 1, 0x007fffff, 0x00800000, 0x7f7fffff, 0x7f800000, 0x7f800001, 0x7fc00000, 0x7fffffff,
						0x80000000, 0x80000001, 0xbf800000, 0xff7fffff, 0xff800000, 0xffc00000, 0xffffffff,
					} {
						s[i] = math.Float32frombits(bits)
						if got, want := k.scan(s), k.ok(s[i]); got != want {
							t.Errorf("%s: n=%d, %#08x at %d: got %v, want %v", k.name, n, bits, i, got, want)
						}
					}
					s[i] = 1
				}
			}
		}
	}
}
