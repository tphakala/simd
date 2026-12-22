package i16

import (
	"math"
	"slices"
	"testing"
)

// dotShiftedOracle recomputes DotProductShifted in int64. A product and a floor shift
// are exact there, and so is the sum of a few thousand terms of at most 2^30, so
// truncating it once gives the wrapping int32 sum. dotShiftedGo works in int32 only.
func dotShiftedOracle(a, b []int16, shift int) int32 {
	var sum int64
	for i := range min(len(a), len(b)) {
		sum += int64(a[i]) * int64(b[i]) >> shift
	}
	return int32(sum) //nolint:gosec // deliberate truncation: this is the wrapping contract
}

// dotShifts holds the ends of the range, and 2 and 16 with their neighbors: between those two
// the ARMv6 kernel runs another loop. A shift of 0 is left out, because the public function
// does not pass it on to a kernel.
var dotShifts = []int{1, 2, 15, 16, 17, 30, 31}

// TestDotProductShifted sweeps every block and tail split against the oracle. MinInt16
// sits at both ends of both operands, and one operand is longer than the other, so the
// sweep also covers the clamp to the shorter one.
func TestDotProductShifted(t *testing.T) {
	for _, n := range dotLengths {
		a, b := genI16(n, 131), genI16(n+5, 132)
		if n > 0 {
			a[0], a[n-1], b[0], b[n-1] = math.MinInt16, math.MinInt16, math.MinInt16, math.MinInt16
		}
		for _, shift := range append([]int{0}, dotShifts...) {
			want := dotShiftedOracle(a, b, shift)
			if got := DotProductShifted(a, b, shift); got != want {
				t.Fatalf("DotProductShifted n=%d shift=%d: got %d, want %d", n, shift, got, want)
			}
			if got := DotProductShifted(b, a, shift); got != want {
				t.Fatalf("DotProductShifted (swapped) n=%d shift=%d: got %d, want %d", n, shift, got, want)
			}
		}
	}
}

// TestDotProductShifted_WrapAndPerTerm pins two properties with results worked out by
// hand: the sum wraps rather than saturates, and the shift applies to each term rather
// than to the sum.
func TestDotProductShifted_WrapAndPerTerm(t *testing.T) {
	for _, c := range []struct {
		name  string
		a, b  int16
		n     int
		shift int
		want  int32
	}{
		// n * 2^29 and n * 2^28 modulo 2^32. A length that is a multiple of 8 gives 0 at
		// shift 1 whatever the kernel does with whole blocks.
		{"wraps", math.MinInt16, math.MinInt16, 5, 1, -3 << 29},
		{"wraps", math.MinInt16, math.MinInt16, 19, 1, 3 << 29},
		{"wraps", math.MinInt16, math.MinInt16, 37, 1, -3 << 29},
		{"wraps", math.MinInt16, math.MinInt16, 19, 2, 3 << 28},
		{"wraps", math.MinInt16, math.MinInt16, 37, 2, 5 << 28},
		{"shifts each term", -1, 1, 20, 1, -20}, // the sum shifted once is -10
	} {
		a, b := slices.Repeat([]int16{c.a}, c.n), slices.Repeat([]int16{c.b}, c.n)
		if got := DotProductShifted(a, b, c.shift); got != c.want {
			t.Errorf("%s n=%d shift=%d: got %d, want %d", c.name, c.n, c.shift, got, c.want)
		}
	}
}

func TestDotProductShifted_ShiftRange(t *testing.T) {
	for _, a := range [][]int16{nil, {1, 2}} {
		for _, shift := range []int{-1, 32} {
			func() {
				defer func() {
					if recover() == nil {
						t.Errorf("DotProductShifted with shift=%d on %d elements did not panic", shift, len(a))
					}
				}()
				DotProductShifted(a, a, shift)
			}()
		}
	}
}

// checkDotShiftedKernel runs a kernel directly, so it covers the assembly below the
// dispatch cut too. The operands are subslices of longer random data, so reading past n
// changes the sum, and one of the two is always only 2-byte aligned.
func checkDotShiftedKernel(t *testing.T, kernel func(a, b []int16, shift int) int32) {
	t.Helper()
	span := slices.Max(dotLengths) + 5
	base, other := genI16(span, 133), genI16(span, 134)
	for _, n := range dotLengths {
		for off := range 4 {
			a, b := base[off:off+n], other[off+1:off+1+n]
			for _, shift := range dotShifts {
				if got, want := kernel(a, b, shift), dotShiftedOracle(a, b, shift); got != want {
					t.Fatalf("n=%d off=%d shift=%d: got %d, want %d", n, off, shift, got, want)
				}
			}
		}
	}
}
