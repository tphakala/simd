//go:build linux

package f32

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestPowWideLoopMatchesBlocks pins that the 16 lane loop of powNEON32 gives the bits of the
// 4 lane loop, which a call with 4 elements runs, wherever an element lands in the slice.
// The slices touch a guard page on one side and then on the other, and each length runs
// into another slice and in place.
func TestPowWideLoopMatchesBlocks(t *testing.T) {
	if !hasNEON {
		t.Skip("NEON is masked")
	}
	const maxN = 67 // four wide passes, and three elements left over
	special := []uint32{1, 0x007fffff, 0x00800000, 0x3f3504f3, 0x3f3504f4, 0x3f800000, 0x7f7fffff}
	rng := rand.New(rand.NewPCG(331, 0))
	want, block := make([]float32, maxN), make([]float32, 4)
	for _, side := range memtest.Sides {
		srcs, dsts := memtest.Guarded[float32](t, side, maxN), memtest.Guarded[float32](t, side, maxN)
		for _, exp := range []float32{0.4, 2, -1.7, 40, 300} {
			for n := 16; n <= maxN; n++ {
				src := memtest.Touching(srcs, side, n)
				for i := range src {
					bits := 1 + rng.Uint32N(0x7f7fffff)
					switch rng.IntN(8) {
					case 0:
						bits = special[rng.IntN(len(special))]
					case 1, 2, 3:
						// 0.7 to 1.4, where no exponent term hides the bits of the log polynomial
						bits = 0x3f350000 + rng.Uint32N(0x00800000)
					}
					src[i] = math.Float32frombits(bits)
					for j := range block {
						block[j] = src[i]
					}
					powNEON32(block, block, exp)
					want[i] = block[0]
				}
				for _, dst := range [][]float32{memtest.Touching(dsts, side, n), src} { // in place last
					powNEON32(dst, src, exp)
					for i := range dst {
						if !bitsEqF32(dst[i], want[i]) {
							t.Fatalf("n=%d exp=%v element %d = %v, want %v", n, exp, i, dst[i], want[i])
						}
					}
				}
			}
		}
	}
}

// TestPowOKMatchesScan pins that the vector scan accepts and rejects what the Go scan does,
// for each class of float32 at each place of the slice. The slice ends at a guard page.
func TestPowOKMatchesScan(t *testing.T) {
	if !hasNEON {
		t.Skip("NEON is masked")
	}
	const maxN = 13
	src := memtest.BeforeGuard[float32](t, maxN)
	for n := 4; n <= maxN; n++ {
		s := src[maxN-n:]
		for i := range s {
			for _, bits := range []uint32{
				0, 1, 0x007fffff, 0x00800000, 0x7f7fffff, 0x7f800000, 0x7f800001, 0x7fc00000, 0x7fffffff,
				0x80000000, 0x80000001, 0xbf800000, 0xff7fffff, 0xff800000, 0xffc00000, 0xffffffff,
			} {
				for j := range s {
					s[j] = 1
				}
				s[i] = math.Float32frombits(bits)
				if got, want := powOKNEON(s), powSIMDOK32(s); got != want {
					t.Errorf("n=%d, %#08x at %d: got %v, want %v", n, bits, i, got, want)
				}
			}
		}
	}
}
