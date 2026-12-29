//go:build linux

package f64

import (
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

// TestLogWideLoopMatchesBlocks checks that the 8 lane loop of the log kernels gives the bits
// of the loop with fewer lanes, which a call with 4 elements runs, wherever an element lands
// in the slice. The slices touch a guard page on one side and then on the other, and each
// length runs into another slice and in place.
func TestLogWideLoopMatchesBlocks(t *testing.T) {
	const maxN = 35 // four wide passes, and three elements left over
	rng := rand.New(rand.NewPCG(439, 0))
	want, block := make([]float64, maxN), make([]float64, 4)
	check := func(t *testing.T, log func(dst, src []float64), dst, src []float64) {
		t.Helper()
		fillLogInput(rng, src)
		for i, x := range src {
			for j := range block {
				block[j] = x
			}
			log(block, block)
			want[i] = block[0]
		}
		for _, dst := range [][]float64{dst, src} { // in place last
			log(dst, src)
			if i, ok := bitsDiff(dst, want[:len(dst)]); !ok {
				t.Fatalf("n=%d element %d = %#016x, want %#016x", len(dst), i, math.Float64bits(dst[i]), math.Float64bits(want[i]))
			}
		}
	}
	for _, k := range []struct {
		name string
		log  func(dst, src []float64)
	}{{"Log", log64}, {"Log2", log2_64}, {"Log10", log10_64}} {
		t.Run(k.name, func(t *testing.T) {
			for _, side := range memtest.Sides {
				srcs, dsts := memtest.Guarded[float64](t, side, maxN), memtest.Guarded[float64](t, side, maxN)
				for range 40 {
					for n := 8; n <= maxN; n++ {
						check(t, k.log, memtest.Touching(dsts, side, n), memtest.Touching(srcs, side, n))
					}
				}
			}
		})
	}
}
