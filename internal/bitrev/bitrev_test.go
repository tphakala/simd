package bitrev

import (
	"fmt"
	"math"
	"math/bits"
	"slices"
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

// TestInvalidInput checks that sizes outside the contract panic before an element moves.
func TestInvalidInput(t *testing.T) {
	// rows allocates nothing. Table would ask for up to 32 GiB if it accepted 0.
	for _, n := range []int{0, -8, math.MinInt, 12} {
		if !panics(func() { rows(n) }) {
			t.Errorf("rows(%d) did not panic", n)
		}
	}
	if !panics(func() { Table(12) }) {
		t.Error("Table(12) did not panic")
	}

	table := Table(1 << 14)
	for _, c := range []struct{ re, im int }{
		{12, 12}, {5000, 5000}, // not a power of two, in one pass and in tiles
		{16, 8}, {8, 16}, {8192, 4096}, // lengths that differ
	} {
		// The elements behind im are spare capacity: without them slicing im to len(re) panics.
		buf := ramp[float64](2*c.re + c.im)
		re, im := buf[:c.re], buf[c.re:c.re+c.im]
		if !panics(func() { Permute(re, im, table) }) {
			t.Errorf("Permute with lengths %d and %d did not panic", c.re, c.im)
		}
		if !slices.Equal(buf, ramp[float64](len(buf))) {
			t.Errorf("Permute with lengths %d and %d moved elements", c.re, c.im)
		}
	}
}

func panics(f func()) (panicked bool) {
	defer func() { panicked = recover() != nil }()
	f()
	return false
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
