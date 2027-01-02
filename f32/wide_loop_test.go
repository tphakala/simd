//go:build linux || darwin

package f32

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// testWideLoopMatchesBlocks checks that the 16 lane loop of a kernel and its loop for single
// elements give the bits of its loop for blocks of 4 or 8 lanes, which a call with 8 elements
// runs, wherever an element lands in the slice. The slices touch a guard page on one side and
// then on the other, and each length runs into another slice and in place. fill writes the input.
func testWideLoopMatchesBlocks(t *testing.T, fill func(src []float32), kernel func(dst, src []float32)) {
	t.Helper()
	const maxN = 67 // four wide passes, and three elements left over
	want, block := make([]float32, maxN), make([]float32, 8)
	for _, side := range memtest.Sides {
		srcs, dsts := memtest.Guarded[float32](t, side, maxN), memtest.Guarded[float32](t, side, maxN)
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
			for _, dst := range [][]float32{memtest.Touching(dsts, side, n), src} { // in place last
				kernel(dst, src)
				for i := range dst {
					if got, want := math.Float32bits(dst[i]), math.Float32bits(want[i]); got != want {
						t.Fatalf("n=%d element %d = %#08x, want %#08x", n, i, got, want)
					}
				}
			}
		}
	}
}

// randomPositive returns a positive finite value, often one from 0.7 to 1.4, where no
// exponent term hides the bits of the log polynomial.
func randomPositive(rng *rand.Rand) float32 {
	if rng.IntN(2) == 0 {
		return math.Float32frombits(0x3f350000 + rng.Uint32N(0x00800000))
	}
	return math.Float32frombits(1 + rng.Uint32N(0x7f7fffff))
}

// TestLogWideLoopMatchesBlocks covers the values that the 16 lane loop of the log kernels
// takes, and those that send a block of 16 to the loop with fewer lanes.
func TestLogWideLoopMatchesBlocks(t *testing.T) {
	inRange := []uint32{0x00800000, 0x3f34ffff, 0x3f350000, 0x3f7fffff, 0x3f800000, 0x3f800001, 0x7f7fffff}
	outside := []uint32{
		0, 1, 0x007fffff, 0x7f800000, 0x7f800001, 0x7fc00000, 0x7fffffff,
		0x80000000, 0x80000001, 0x80800000, 0xbf800000, 0xff7fffff, 0xff800000, 0xffc00000, 0xffffffff,
	}
	rng := rand.New(rand.NewPCG(434, 0))
	fill := func(src []float32) {
		for i := range src {
			src[i] = randomPositive(rng)
			if rng.IntN(8) == 0 {
				src[i] = math.Float32frombits(inRange[rng.IntN(len(inRange))])
			}
		}
		for range rng.IntN(3) { // none, one or two
			src[rng.IntN(len(src))] = math.Float32frombits(outside[rng.IntN(len(outside))])
		}
	}
	for _, k := range []struct {
		name string
		log  func(dst, src []float32)
	}{{"Log", log32}, {"Log2", log2_32}, {"Log10", log10_32}} {
		t.Run(k.name, func(t *testing.T) {
			for range 20 {
				testWideLoopMatchesBlocks(t, fill, k.log)
			}
		})
	}
}

// TestLog10FlooredAffineTail checks that an element of Log10FlooredAffine has the same bits in a block
// of 16 as in the tail behind the blocks, next to NaN and +Inf too.
func TestLog10FlooredAffineTail(t *testing.T) {
	special := []uint32{0, 1, 0x7f7fffff, 0x7f800000, 0x7f800001, 0x7fc00000, 0x80000000, 0xbf800000, 0xff800000, 0xffc00000}
	rng := rand.New(rand.NewPCG(435, 0))
	fill := func(src []float32) {
		for i := range src {
			src[i] = randomPositive(rng)
			if rng.IntN(16) == 0 {
				src[i] = math.Float32frombits(special[rng.IntN(len(special))])
			}
		}
	}
	for range 20 {
		testWideLoopMatchesBlocks(t, fill, func(dst, src []float32) { Log10FlooredAffine(dst, src, 1e-10, 10, -20) })
	}
}

// TestActivationsMatchBlocks covers kernels that have no 16 lane loop, next to NaN and around the
// values where a clamp or the scaling changes the result.
func TestActivationsMatchBlocks(t *testing.T) {
	inf := float32(math.Inf(1))
	special := []float32{0, float32(math.Copysign(0, -1)), 1e-45, -1e-8, 10, -20, 87.68, -87.69, 88, -inf, inf, float32(math.NaN())}
	rng := rand.New(rand.NewPCG(473, 0))
	fill := func(src []float32) {
		for i := range src {
			src[i] = float32(40*rng.Float64() - 20)
			if rng.IntN(4) == 0 {
				src[i] = special[rng.IntN(len(special))]
			}
		}
	}
	for _, k := range []struct {
		name string
		fn   func(dst, src []float32)
	}{
		{"Sigmoid", Sigmoid}, {"Tanh", Tanh}, {"Exp", Exp}, {"ReLU", ReLU},
		{"ClampScale", func(dst, src []float32) { ClampScale(dst, src, -3, 4, 0.25) }},
	} {
		t.Run(k.name, func(t *testing.T) {
			for range 20 {
				testWideLoopMatchesBlocks(t, fill, k.fn)
			}
		})
	}
}

// TestPowWideLoopMatchesBlocks covers the 16 lane loop of the pow kernels. The input of
// PowElem is also its exponents, so that a lane that takes a value of another one is noticed.
func TestPowWideLoopMatchesBlocks(t *testing.T) {
	special := []uint32{1, 0x007fffff, 0x00800000, 0x3f3504f3, 0x3f3504f4, 0x3f800000, 0x7f7fffff}
	rng := rand.New(rand.NewPCG(331, 0))
	fill := func(src []float32) {
		for i := range src {
			src[i] = randomPositive(rng)
			if rng.IntN(8) == 0 {
				src[i] = math.Float32frombits(special[rng.IntN(len(special))])
			}
		}
	}
	for _, p := range []float32{0.4, 2, -1.7, 40, 300} {
		t.Run(fmt.Sprintf("Pow/%v", p), func(t *testing.T) {
			testWideLoopMatchesBlocks(t, fill, func(dst, src []float32) { Pow(dst, src, p) })
		})
	}
	t.Run("PowElem", func(t *testing.T) {
		testWideLoopMatchesBlocks(t, fill, func(dst, src []float32) { PowElem(dst, src, src) })
	})
}
