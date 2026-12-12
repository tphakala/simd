package i32

import (
	"math"
	"math/big"
	"slices"
	"testing"
)

// dotOracle sums the exact products and reduces the total modulo 2^64, which is what
// int64 accumulation with wraparound has to give.
func dotOracle(a, b []int32) int64 {
	sum := new(big.Int)
	for i := range min(len(a), len(b)) {
		sum.Add(sum, new(big.Int).Mul(big.NewInt(int64(a[i])), big.NewInt(int64(b[i]))))
	}
	return int64(sum.And(sum, new(big.Int).SetUint64(math.MaxUint64)).Uint64()) //nolint:gosec // deliberate wrap
}

// TestDotProduct sweeps every block and tail split. Each planted MinInt32 pair adds
// 2^62, and two of them already leave the int64 range. One operand is longer than the
// other, which covers the clamp to the shorter one.
func TestDotProduct(t *testing.T) {
	for _, n := range tier3Lengths {
		a, b := genI32(n, 81), genI32(n+5, 82)
		for i := 0; i < n; i += 5 {
			a[i], b[i] = math.MinInt32, math.MinInt32
		}
		want := dotOracle(a, b)
		if got := DotProduct(a, b); got != want {
			t.Fatalf("DotProduct n=%d: got %d, want %d", n, got, want)
		}
		if got := DotProduct(b, a); got != want {
			t.Fatalf("DotProduct (swapped) n=%d: got %d, want %d", n, got, want)
		}
	}
}

// TestDotProduct_AllocFree declares the buffer INSIDE the measured closure, see
// TestSum_AllocFree.
func TestDotProduct_AllocFree(t *testing.T) {
	if n := testing.AllocsPerRun(50, func() {
		var a [100]int32
		_ = DotProduct(a[:], a[:])
	}); n != 0 {
		t.Errorf("DotProduct forces %v caller allocations per run, want 0", n)
	}
}

// checkDotKernel runs a kernel directly, so it covers the assembly below the dispatch
// cut too. The operands are subslices of longer random data, so reading past n changes
// the sum.
func checkDotKernel(t *testing.T, kernel func(a, b []int32) int64) {
	t.Helper()
	span := slices.Max(tier3Lengths) + 8
	base, other := genI32(span, 83), genI32(span, 84)
	for _, n := range tier3Lengths {
		if got, want := kernel(base[:n], other[:n]), dotOracle(base[:n], other[:n]); got != want {
			t.Fatalf("n=%d: got %d, want %d", n, got, want)
		}
	}
}
