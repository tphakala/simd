//go:build linux

package f32

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestPowWideLoopMatchesBlocks pins that the 16 lane loop of powNEON32 gives the bits of the
// 4 lane loop.
func TestPowWideLoopMatchesBlocks(t *testing.T) {
	if !hasNEON {
		t.Skip("NEON is masked")
	}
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
	for _, exp := range []float32{0.4, 2, -1.7, 40, 300} {
		t.Run(fmt.Sprint(exp), func(t *testing.T) {
			testWideLoopMatchesBlocks(t, fill, func(dst, src []float32) { powNEON32(dst, src, exp) })
		})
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
