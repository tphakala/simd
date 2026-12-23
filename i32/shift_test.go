package i32

import (
	"math"
	"testing"
)

// shiftRightRoundOracle computes one element in int64, where the sum with the bias is exact,
// and wraps that sum to int32 before the shift. The bias is spelled out per shift
// because the top of the range is easy to get wrong: int32(1)<<31 is negative, so half
// of it is -2^30.
func shiftRightRoundOracle(v int32, shift int) int32 {
	var bias int64
	switch shift {
	case 0:
	case 31:
		bias = -1 << 30
	default:
		bias = 1 << (shift - 1)
	}
	return int32(int64(v)+bias) >> shift //nolint:gosec // deliberate wrap
}

// shiftLeftOracle multiplies in int64, where the product is exact, and wraps it to int32.
func shiftLeftOracle(v int32, shift int) int32 {
	return int32(int64(v) * (1 << shift)) //nolint:gosec // deliberate wrap
}

// shiftOps lists the three shifts with their oracles.
var shiftOps = []struct {
	name   string
	fn     func(dst, a []int32, shift int)
	oracle func(v int32, shift int) int32
}{
	{"ShiftRight", ShiftRight, func(v int32, shift int) int32 { return v >> shift }},
	{"ShiftRightRound", ShiftRightRound, shiftRightRoundOracle},
	{"ShiftLeft", ShiftLeft, shiftLeftOracle},
}

// shiftInput returns n values whose extremes make the rounding add overflow. They sit at
// both ends, so the scalar tail gets one as well as the first block.
func shiftInput(n int, seed uint32) []int32 {
	a := genI32(n, seed)
	for i := 0; i < n; i += 3 {
		a[i] = math.MaxInt32 - int32(i)
	}
	if n > 1 {
		a[1], a[n-1] = math.MinInt32, math.MaxInt32
	}
	return a
}

// TestShift covers the three shifts at every count. dst is longer than a, so the sweep
// also covers the clamp, and its extra elements have to survive.
func TestShift(t *testing.T) {
	const sentinel = 0x5A5A5A5A
	for _, op := range shiftOps {
		for _, n := range tier3Lengths {
			a := shiftInput(n, 91)
			got, want := make([]int32, n+8), make([]int32, n+8)
			for shift := range 32 {
				for i := range got {
					got[i], want[i] = sentinel, sentinel
				}
				for i, v := range a {
					want[i] = op.oracle(v, shift)
				}
				op.fn(got, a, shift)
				equalI32(t, op.name, got, want)

				// a longer than dst: nothing from n/2 on may change.
				for i := range got {
					got[i], want[i] = sentinel, sentinel
				}
				for i, v := range a[:n/2] {
					want[i] = op.oracle(v, shift)
				}
				op.fn(got[:n/2], a, shift)
				equalI32(t, op.name+" short dst", got, want)
			}
		}
	}
}

func TestShiftRange(t *testing.T) {
	fns := map[string]func(dst, a []int32, shift int){
		"SumAbsShifted": func(_, a []int32, shift int) { SumAbsShifted(a, shift) },
	}
	for _, op := range shiftOps {
		fns[op.name] = op.fn
	}
	for name, fn := range fns {
		for _, a := range [][]int32{nil, {1, 2}} {
			for _, shift := range []int{-1, 32} {
				func() {
					defer func() {
						if recover() == nil {
							t.Errorf("%s with shift=%d on %d elements did not panic", name, shift, len(a))
						}
					}()
					fn(a, a, shift)
				}()
			}
		}
	}
}

// checkShiftKernel runs a kernel directly, so it covers the assembly below the dispatch cut
// too. The elements after dst[n-1] show a store past n.
func checkShiftKernel(t *testing.T, kernel, ref func(dst, a []int32, shift int)) {
	t.Helper()
	for _, n := range tier3Lengths {
		a := shiftInput(n+8, 92)
		got, want := make([]int32, n+8), make([]int32, n+8)
		for _, shift := range []int{0, 12, 31} {
			kernel(got[:n], a[:n], shift)
			ref(want[:n], a[:n], shift)
			equalI32(t, "shift kernel", got, want)
		}
	}
}

// withBias passes a right shift the bias of ShiftRightRound.
func withBias(fn func(dst, a []int32, bias int32, shift int)) func(dst, a []int32, shift int) {
	return func(dst, a []int32, shift int) { fn(dst, a, int32(1)<<shift>>1, shift) }
}

// TestShift_AllocFree declares the buffers INSIDE the measured closure, see
// TestSum_AllocFree.
func TestShift_AllocFree(t *testing.T) {
	if n := testing.AllocsPerRun(50, func() {
		var a, dst [100]int32
		ShiftRight(dst[:], a[:], 3)
		ShiftRightRound(dst[:], a[:], 3)
		ShiftLeft(dst[:], a[:], 3)
	}); n != 0 {
		t.Errorf("the shifts force %v caller allocations per run, want 0", n)
	}
}
