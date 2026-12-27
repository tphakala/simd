package i32

import (
	"fmt"
	"math"
	"math/big"
	"slices"
	"testing"
)

// windowOracle follows the definition with integers of any size. It walks the output instead of the
// input: dst[k] needs the element of a that is as far from the start as k is from the nearer end.
func windowOracle(a, b, w []int32) []int32 {
	size := len(w)
	dst := make([]int32, size)
	for k := range dst {
		i := min(k, size-1-k)
		x, y := big.NewInt(int64(a[i])), big.NewInt(int64(b[size/2-1-i]))
		sum := x.Mul(x, big.NewInt(int64(w[size-1-k])))
		y.Mul(y, big.NewInt(int64(w[k])))
		if k < size/2 {
			sum.Sub(sum, y)
		} else {
			sum.Add(sum, y)
		}
		sum.Add(sum, big.NewInt(1<<30))
		sum.Rsh(sum, 31)
		dst[k] = int32(trunc32Big(sum).Int64())
	}
	return dst
}

// windowInputs returns blocks and windows for n: random values, the ends of int32 and small values in
// changing pairs, and MinInt32 alone, where a sum is 2^63.
func windowInputs(n int) [][3][]int32 {
	edges := [...]int32{math.MinInt32, math.MaxInt32, 1 << 30, -1 << 30, 1, -1, 0}
	at := func(n, step, start int) []int32 {
		s := make([]int32, n)
		for i := range s {
			s[i] = edges[(i*step+start)%len(edges)]
		}
		return s
	}
	lowest := slices.Repeat([]int32{math.MinInt32}, 2*n)
	return [][3][]int32{
		{genI32(n, 181), genI32(n, 182), genI32(2*n, 183)},
		{at(n, 1, 0), at(n, 2, 1), at(2*n, 3, 2)},
		{lowest[:n], lowest[:n], lowest},
	}
}

// TestWindowOverlapAddQ31 checks every length around the blocks. a, b and dst are longer than the window
// asks for, and nothing from dst[len(w)] on may change.
func TestWindowOverlapAddQ31(t *testing.T) {
	const sentinel, margin = 0x5A5A5A5A, 9
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for _, n := range tier3Lengths {
			rest := slices.Repeat([]int32{sentinel}, margin)
			for _, in := range windowInputs(n) {
				a, b, w := in[0], in[1], in[2]
				got := slices.Repeat([]int32{sentinel}, 2*n+margin)
				WindowOverlapAddQ31(got, slices.Concat(a, rest), slices.Concat(b, rest), w)
				equalI32(t, "WindowOverlapAddQ31", got, slices.Concat(windowOracle(a, b, w), rest))
			}
		}
	})
}

// TestWindowOverlapAddQ31_Lengths covers the lengths that do not fit together. They have to panic before
// the first store. a and b have spare capacity, or slicing them to n would panic without the check.
func TestWindowOverlapAddQ31_Lengths(t *testing.T) {
	const n = 16
	for _, c := range [][4]int{
		{2*n - 1, n, n, 2 * n}, {2 * n, n - 1, n, 2 * n}, {2 * n, n, n - 1, 2 * n},
		{2 * n, n, n, 2*n - 1},
	} {
		dst := make([]int32, c[0])
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("lengths %d of dst, a, b and w did not panic", c)
				}
			}()
			WindowOverlapAddQ31(dst, genI32(2*n, 1)[:c[1]], genI32(2*n, 2)[:c[2]], genI32(c[3], 3))
		}()
		if !slices.Equal(dst, make([]int32, c[0])) {
			t.Errorf("lengths %d of dst, a, b and w: dst is written before the panic", c)
		}
	}
}

// TestWindowOverlapAddQ31_AllocFree declares the buffers INSIDE the measured closure, see
// TestSum_AllocFree.
func TestWindowOverlapAddQ31_AllocFree(t *testing.T) {
	if n := testing.AllocsPerRun(50, func() {
		var ab, w, dst [40]int32
		WindowOverlapAddQ31(dst[:], ab[:20], ab[20:], w[:])
	}); n != 0 {
		t.Errorf("WindowOverlapAddQ31 forces %v caller allocations per run, want 0", n)
	}
}

// checkWindowShort calls a kernel with fewer samples than its block, which the dispatcher never does. It
// has to return without a store.
func checkWindowShort(t *testing.T, block int, kernel func(dst, a, b, w []int32)) {
	t.Helper()
	const margin = 16
	in, untouched := genI32(2*block, 184), genI32(margin+2*block+margin, 185)
	for n := range block {
		dst := slices.Clone(untouched)
		kernel(dst[margin:margin+2*n], in[:n], in[:n], in[:2*n])
		equalI32(t, fmt.Sprintf("%d samples", n), dst, untouched)
	}
}
