//go:build linux || darwin

package f64

import (
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestInt32ToFloat64MulStaysInBounds ends every slice at a guard page: the conversions load
// 8 or 16 bytes of src, so a tail that uses a form too wide reads past it.
func TestInt32ToFloat64MulStaysInBounds(t *testing.T) {
	const maxN = 40
	dsts, srcs, bs := memtest.BeforeGuard[float64](t, maxN), memtest.BeforeGuard[int32](t, maxN), memtest.BeforeGuard[float64](t, maxN)
	for n := range maxN + 1 {
		dst, src, b := memtest.Touching(dsts, memtest.Before, n), memtest.Touching(srcs, memtest.Before, n), memtest.Touching(bs, memtest.Before, n)
		Int32ToFloat64Mul(dst, src, b)
		for _, p := range int32MulPaths() {
			p.fn(dst, src, b)
		}
	}
}
