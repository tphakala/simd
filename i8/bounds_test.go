//go:build linux || darwin

package i8

import (
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestStaysInBounds puts every slice right before an unmapped page and then right after one, so a kernel
// that loads or stores outside of one of them faults, even when it drops the value. The lengths cover the
// longest loop, which takes 64 elements, with every rest. The results are up to the parity tests.
func TestStaysInBounds(t *testing.T) {
	const maxN, rows = 64 + 63, 5
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for _, side := range memtest.Sides {
			a8, b8, d8 := memtest.Guarded[int8](t, side, maxN), memtest.Guarded[int8](t, side, maxN), memtest.Guarded[int8](t, side, maxN)
			d16, d32, f32 := memtest.Guarded[int16](t, side, maxN), memtest.Guarded[int32](t, side, maxN), memtest.Guarded[float32](t, side, maxN)
			sums, batch := memtest.Guarded[int32](t, side, rows), make([][]int8, rows)
			for n := range maxN + 1 {
				a, b, dst := memtest.Touching(a8, side, n), memtest.Touching(b8, side, n), memtest.Touching(d8, side, n)
				i16s, i32s, floats := memtest.Touching(d16, side, n), memtest.Touching(d32, side, n), memtest.Touching(f32, side, n)
				AddSaturate(dst, a, b)
				SubSaturate(dst, a, b)
				Min(dst, a, b)
				Max(dst, a, b)
				AbsDiff(dst, a, b)
				Abs(dst, a)
				Neg(dst, a)
				AddScalarSaturate(dst, a, aliasScalarI8)
				SubScalarSaturate(dst, a, aliasScalarI8)
				Clamp(dst, a, aliasClampLoI8, aliasClampHiI8)
				MinMax(a)
				MaxAbs(a)
				Sum(a)
				SumAbs(a)
				SAD(a, b)
				DotProduct(a, b)
				for i := range batch {
					batch[i] = a
				}
				DotProductBatch(sums, batch, b)
				ToInt16(i16s, a)
				ToInt32(i32s, a)
				Quantize(dst, floats, 0.5, 1)
				Dequantize(floats, a, 0.5, 1)
				Requantize(dst, i32s, 1<<30, -3, 1)
			}
		}
	})
}
