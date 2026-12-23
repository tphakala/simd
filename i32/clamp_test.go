package i32

import (
	"fmt"
	"math"
	"testing"
)

// clampOracle spells the contract out case by case, without a minimum or a maximum.
func clampOracle(v, minVal, maxVal int32) int32 {
	switch {
	case minVal > maxVal, v > maxVal:
		return maxVal
	case v < minVal:
		return minVal
	}
	return v
}

// checkClamp covers ordered bounds, equal ones and a minVal above maxVal, with the extremes of int32
// among the bounds and in the input. It runs the NEON kernel as well as the dispatcher, which covers
// the assembly below the dispatch cut.
func checkClamp(t *testing.T, fn func(dst, a []int32, minVal, maxVal int32)) {
	t.Helper()
	for _, b := range [][2]int32{
		{-1 << 29, 1 << 29}, {0, math.MaxInt32}, {math.MinInt32, 0}, {math.MinInt32, math.MaxInt32},
		{-7, -7}, {math.MinInt32, math.MinInt32}, {math.MaxInt32, math.MaxInt32},
		{7, -7}, {math.MaxInt32, math.MinInt32},
	} {
		checkElementwise(t, fmt.Sprintf("Clamp to %d", b),
			func(dst, a []int32) { fn(dst, a, b[0], b[1]) },
			func(v int32) int32 { return clampOracle(v, b[0], b[1]) })
	}
}

func TestClamp(t *testing.T) { checkClamp(t, Clamp) }

// TestClamp_AllocFree declares the buffers INSIDE the measured closure, see
// TestSum_AllocFree.
func TestClamp_AllocFree(t *testing.T) {
	if n := testing.AllocsPerRun(50, func() {
		var a, dst [100]int32
		Clamp(dst[:], a[:], -3, 3)
	}); n != 0 {
		t.Errorf("Clamp forces %v caller allocations per run, want 0", n)
	}
}
