//go:build linux || darwin

package f64

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// fillLogInput writes values that the 8 lane loop of the log kernels takes. Over some it then
// writes values that send a block of 8 to the loop with fewer lanes: none, one or two, or one
// at every second place.
func fillLogInput(rng *rand.Rand, src []float64) {
	inRange := []uint64{
		0x0010000000000000, 0x00100000ffffffff, 0x3fe6a09dffffffff, 0x3fe6a09e00000000, 0x3fefffffffffffff,
		0x3ff0000000000000, 0x3ff0000000000001, 0x7fefffff00000000, 0x7fefffffffffffff,
	}
	outside := []uint64{
		0, 1, 0x00000000ffffffff, 0x000fffff00000000, 0x000fffffffffffff, 0x7ff0000000000000, 0x7ff0000000000001,
		0x7ff8000000000000, 0x7fffffffffffffff, 0x8000000000000000, 0x8000000000000001, 0x8010000000000000,
		0xbff0000000000000, 0xffefffffffffffff, 0xfff0000000000000, 0xfff8000000000000, 0xffffffffffffffff,
	}
	for i := range src {
		switch rng.IntN(8) {
		case 0:
			src[i] = math.Float64frombits(inRange[rng.IntN(len(inRange))])
		case 1, 2, 3, 4: // 0.7 to 1.4, where no exponent term hides the bits of the polynomial
			src[i] = math.Float64frombits(0x3fe6a09e00000000 + rng.Uint64N(1<<52))
		default:
			src[i] = math.Float64frombits(0x0010000000000000 + rng.Uint64N(0x7fe0000000000000))
		}
	}
	if n := rng.IntN(4); n < 3 { // none, one or two
		for range n {
			src[rng.IntN(len(src))] = math.Float64frombits(outside[rng.IntN(len(outside))])
		}
	} else {
		for i := rng.IntN(2); i < len(src); i += 2 {
			src[i] = math.Float64frombits(outside[rng.IntN(len(outside))])
		}
	}
	if rng.IntN(2) == 0 { // low words that a range test must not take for high words
		for i, x := range src {
			src[i] = math.Float64frombits(math.Float64bits(x)&^0xffffffff | 0x3ff00000)
		}
	}
}

// testWideLoopMatchesBlocks checks that the 8 lane loop of a kernel and its loop for single elements give
// the bits of its loop with 2 or 4 lanes, which a call with 4 elements runs, wherever an element lands in
// the slice. The slices touch a guard page on one side and then on the other, and each length runs into
// another slice and in place. fill writes the input.
func testWideLoopMatchesBlocks(t *testing.T, fill func(src []float64), kernel func(dst, src []float64)) {
	t.Helper()
	const maxN = 35 // four wide passes, and three elements left over
	want, block := make([]float64, maxN), make([]float64, 4)
	for _, side := range memtest.Sides {
		srcs, dsts := memtest.Guarded[float64](t, side, maxN), memtest.Guarded[float64](t, side, maxN)
		for n := 1; n <= maxN; n++ {
			src := memtest.Touching(srcs, side, n)
			fill(src)
			for i, x := range src {
				for j := range block {
					block[j] = x
				}
				kernel(block, block)
				want[i] = block[0]
			}
			for _, dst := range [][]float64{memtest.Touching(dsts, side, n), src} { // in place last
				kernel(dst, src)
				if i, ok := bitsDiff(dst, want[:n]); !ok {
					t.Fatalf("n=%d element %d = %#016x, want %#016x", n, i, math.Float64bits(dst[i]), math.Float64bits(want[i]))
				}
			}
		}
	}
}

// TestLogWideLoopMatchesBlocks covers the values that the 8 lane loop of the log kernels takes, and
// those that send a block of 8 to the loop with fewer lanes.
func TestLogWideLoopMatchesBlocks(t *testing.T) {
	rng := rand.New(rand.NewPCG(439, 0))
	fill := func(src []float64) { fillLogInput(rng, src) }
	for _, k := range []struct {
		name string
		log  func(dst, src []float64)
	}{{"Log", log64}, {"Log2", log2_64}, {"Log10", log10_64}} {
		t.Run(k.name, func(t *testing.T) {
			for range 40 {
				testWideLoopMatchesBlocks(t, fill, k.log)
			}
		})
	}
}

// TestActivationsMatchBlocks covers kernels that have no 8 lane loop, next to NaN and around the
// values where a clamp or the scaling changes the result.
func TestActivationsMatchBlocks(t *testing.T) {
	inf := math.Inf(1)
	special := []float64{0, math.Copysign(0, -1), 5e-324, -1e-17, 10, -20, 708.7, -708.75, 709, -inf, inf, math.NaN()}
	rng := rand.New(rand.NewPCG(473, 0))
	fill := func(src []float64) {
		for i := range src {
			src[i] = 40*rng.Float64() - 20
			if rng.IntN(4) == 0 {
				src[i] = special[rng.IntN(len(special))]
			}
		}
	}
	for _, k := range []struct {
		name string
		fn   func(dst, src []float64)
	}{
		{"Sigmoid", Sigmoid}, {"Tanh", Tanh}, {"Exp", Exp}, {"ReLU", ReLU},
		{"ClampScale", func(dst, src []float64) { ClampScale(dst, src, -3, 4, 0.25) }},
	} {
		t.Run(k.name, func(t *testing.T) {
			for range 20 {
				testWideLoopMatchesBlocks(t, fill, k.fn)
			}
		})
	}
}

// TestPowWideLoopMatchesBlocks covers the 8 lane loop of the pow kernels on arm64. The input of
// PowElem is also its exponents, so that a lane that takes a value of another one is noticed.
func TestPowWideLoopMatchesBlocks(t *testing.T) {
	special := []uint64{1, 0x000fffffffffffff, 0x0010000000000000, 0x3fe6a09dffffffff, 0x3fe6a09e00000000, 0x3ff0000000000000, 0x7fefffffffffffff}
	rng := rand.New(rand.NewPCG(331, 0))
	fill := func(src []float64) {
		for i := range src {
			src[i] = math.Float64frombits(1 + rng.Uint64N(0x7fefffffffffffff))
			switch rng.IntN(8) {
			case 0:
				src[i] = math.Float64frombits(special[rng.IntN(len(special))])
			case 1, 2, 3: // 0.7 to 1.4, where no exponent term hides the bits of the polynomial
				src[i] = math.Float64frombits(0x3fe6a09e00000000 + rng.Uint64N(1<<52))
			}
		}
	}
	for _, p := range []float64{0.4, 2, -1.7, 40, 300} {
		t.Run(fmt.Sprintf("Pow/%v", p), func(t *testing.T) {
			testWideLoopMatchesBlocks(t, fill, func(dst, src []float64) { Pow(dst, src, p) })
		})
	}
	t.Run("PowElem", func(t *testing.T) {
		testWideLoopMatchesBlocks(t, fill, func(dst, src []float64) { PowElem(dst, src, src) })
	})
}
