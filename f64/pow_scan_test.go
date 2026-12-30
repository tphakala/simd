//go:build linux && (amd64 || arm64)

package f64

import (
	"math"
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestPowScansMatchPredicates checks that the vector scans accept and reject what the test of one
// element does, for each class of float64 at each place of the slice, which touches a guard page on
// one side and then on the other. No other test sees a scan that rejects too much: the results stay
// the same and only take longer.
func TestPowScansMatchPredicates(t *testing.T) {
	const maxN = 11 // two AVX2 passes and a last block that overlaps them
	if !logSIMDOK(maxN) {
		t.Skip("no kernel for this CPU")
	}
	for _, k := range []struct {
		name string
		scan func(a []float64) bool
		ok   func(x float64) bool
	}{{"posFinite", posFiniteSIMD64, posFinite64}, {"allFinite", allFiniteSIMD64, finite64}} {
		for _, side := range memtest.Sides {
			mem := memtest.Guarded[float64](t, side, maxN)
			for n := range maxN + 1 {
				if !logSIMDOK(n) {
					continue // no scan of a slice this short
				}
				s := memtest.Touching(mem, side, n)
				for i := range s {
					s[i] = 1
				}
				for i := range s {
					for _, bits := range []uint64{
						0, 1, 0x00000000ffffffff, 0x000fffffffffffff, 0x0010000000000000, 0x7fefffffffffffff, 0x7ff0000000000000,
						0x7ff0000000000001, 0x7ff8000000000000, 0x7fffffffffffffff, 0x8000000000000000, 0x8000000000000001,
						0xbff0000000000000, 0xffefffffffffffff, 0xfff0000000000000, 0xfff8000000000000, 0xffffffffffffffff,
					} {
						s[i] = math.Float64frombits(bits)
						if got, want := k.scan(s), k.ok(s[i]); got != want {
							t.Errorf("%s: n=%d, %#016x at %d: got %v, want %v", k.name, n, bits, i, got, want)
						}
					}
					s[i] = 1
				}
			}
		}
	}
}
