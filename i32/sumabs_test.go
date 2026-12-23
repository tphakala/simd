package i32

import (
	"math"
	"testing"
)

// sumAbsShiftedOracle adds the exact magnitudes in int64, which holds the sum of 2^32 of
// them, and wraps once at the end.
func sumAbsShiftedOracle(a []int32, shift int) int32 {
	var sum int64
	for _, v := range a {
		s := int64(v) >> shift
		sum += max(s, -s)
	}
	return int32(sum) //nolint:gosec // deliberate truncation: this is the wrapping contract
}

// checkSumAbsShifted sweeps every block and tail split at every shift. It runs the kernels as well
// as the dispatcher, which covers the assembly below the dispatch cut. The second input has MinInt32
// at both ends, so a vector block and the scalar tail each get one. More random data follows the
// input, so reading past n changes the sum.
func checkSumAbsShifted(t *testing.T, fn func(a []int32, shift int) int32) {
	t.Helper()
	for _, n := range tier3Lengths {
		random, extreme := genI32(n+16, 151)[:n], genI32(n+16, 151)[:n]
		if n > 0 {
			extreme[0], extreme[n-1] = math.MinInt32, math.MinInt32
		}
		for shift := range 32 {
			for _, a := range [][]int32{random, extreme} {
				if got, want := fn(a, shift), sumAbsShiftedOracle(a, shift); got != want {
					t.Fatalf("n=%d shift=%d: got %d, want %d", n, shift, got, want)
				}
			}
		}
	}
}

func TestSumAbsShifted(t *testing.T) { checkSumAbsShifted(t, SumAbsShifted) }

// TestSumAbsShifted_AllocFree declares the buffer INSIDE the measured closure, see
// TestSum_AllocFree.
func TestSumAbsShifted_AllocFree(t *testing.T) {
	if n := testing.AllocsPerRun(50, func() {
		var a [100]int32
		_ = SumAbsShifted(a[:], 3)
	}); n != 0 {
		t.Errorf("SumAbsShifted forces %v caller allocations per run, want 0", n)
	}
}
