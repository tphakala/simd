package bitrev

import (
	"fmt"
	"math/bits"
	"testing"
)

// TestPermute checks both loops against bits.Reverse for every power of two up to
// 1<<17, which is past tiledBytes for both element types. Every size runs with a table of
// its own, so that one that is too short panics, and with the table of the largest size.
func TestPermute(t *testing.T) {
	t.Run("float32", testPermute[float32])
	t.Run("float64", testPermute[float64])
}

func testPermute[T float32 | float64](t *testing.T) {
	t.Helper()
	const maxLog = 17
	largest := Table(1 << maxLog)
	for logN := range maxLog + 1 {
		n := 1 << logN
		for _, table := range [][]uint{Table(n), largest} {
			name := fmt.Sprintf("n=%d, %d table entries", n, len(table))
			re, im := ramp[T](n), ramp[T](n)
			for i := range im {
				im[i] = -im[i]
			}
			Permute(re, im, table)
			checkReversed(t, name+": re", re, 1)
			checkReversed(t, name+": im", im, -1)

			if n >= tile*tile {
				x := ramp[T](n)
				permuteTiled(x, table)
				checkReversed(t, name+": tiled", x, 1)
			}
		}
	}
}

// ramp returns 1, 2, 3, ... with n elements.
func ramp[T float32 | float64](n int) []T {
	x := make([]T, n)
	for i := range x {
		x[i] = T(i + 1)
	}
	return x
}

// checkReversed fails unless x is a ramp times sign in bit-reversed order.
func checkReversed[T float32 | float64](t *testing.T, name string, x []T, sign T) {
	t.Helper()
	logN := bits.TrailingZeros(uint(len(x)))
	for i, got := range x {
		if want := sign * T(bits.Reverse(uint(i))>>(bits.UintSize-logN)+1); got != want {
			t.Fatalf("%s: element %d is %v, want %v", name, i, got, want)
		}
	}
}
