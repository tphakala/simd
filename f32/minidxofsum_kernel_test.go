//go:build amd64 || arm64

package f32

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/tphakala/simd/cpu"
)

// minIdxRowKernel is an entry of minIdxRowKernels, the block kernels of an
// architecture. Each scores width rows, one per SIMD lane, against a:
//
//	rev == 0 (slide +1): k starts at the window of the block's first row.
//	rev == 1 (slide -1): k starts at the window of its last row, and the kernel
//	                     reverses the results at the store.
//
// Both load k[i:i+width] for candidate i, so a block reads n+width-1 elements of k.
type minIdxRowKernel struct {
	name   string
	width  int
	kernel func(vals *float32, idxs *int32, a *float32, n int, k *float32, rev int, node *float32, limit, sentinel float32)
}

// TestMinIdxOfSumRowsKernels_ParityWithGo drives each kernel directly with ties,
// zeros of both signs, NaN and +Inf in both operands, a[0] and a[n-1] included.
// Every lane must be bit-identical to the Go reference.
func TestMinIdxOfSumRowsKernels_ParityWithGo(t *testing.T) {
	if !cpu.X86.AVX2 && !cpu.ARM64.NEON {
		t.Skip("no AVX2 or NEON")
	}
	negZero := float32(math.Copysign(0, -1))
	set := append(quant025Set(), negZero, negZero)
	nan := float32(math.NaN())
	pinf := float32(math.Inf(1))
	for _, c := range minIdxRowKernels {
		t.Run(c.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(0xC0FFEE))
			for n := 1; n <= 80; n++ {
				for _, rev := range []int{0, 1} {
					base, slide := 0, 1
					if rev == 1 {
						base, slide = c.width-1, -1
					}
					for trial := range 24 {
						a := make([]float32, n)
						k := make([]float32, n+c.width-1)
						fillQuant025(rng, a, set)
						fillQuant025(rng, k, set)
						injectSpecials32(rng, a, nan, pinf)
						injectSpecials32(rng, k, nan, pinf)
						if trial%5 == 0 {
							a[0] = nan
						}
						if trial%7 == 0 && n > 1 {
							a[n-1] = nan
						}

						vals := make([]float32, c.width)
						idxs := make([]int32, c.width)
						c.kernel(&vals[0], &idxs[0], &a[0], n, &k[0], rev, nil, 0, 0)

						refVals := make([]float32, c.width)
						refIdxs := make([]int32, c.width)
						minIdxOfSumRowsGo(refVals, refIdxs, a, k, base, slide)
						if l, ok := rowsAddEqual(vals, idxs, refVals, refIdxs); !ok {
							t.Fatalf("n=%d rev=%d trial=%d lane=%d: kernel (%d,%#x) ref (%d,%#x)\n a=%v\n k=%v",
								n, rev, trial, l, idxs[l], math.Float32bits(vals[l]),
								refIdxs[l], math.Float32bits(refVals[l]), a, k)
						}
					}
				}
			}
		})
	}
}

// BenchmarkMinIdxOfSumRowsKernels_N drives each kernel directly for one block of
// slide +1.
func BenchmarkMinIdxOfSumRowsKernels_N(b *testing.B) {
	if !cpu.X86.AVX2 && !cpu.ARM64.NEON {
		b.Skip("no AVX2 or NEON")
	}
	for _, c := range minIdxRowKernels {
		for _, n := range []int{11, 14, 17} {
			a := make([]float32, n)
			k := make([]float32, n+c.width-1)
			for i := range a {
				a[i] = float32(i%100) + 0.5
			}
			for i := range k {
				k[i] = float32((i+37)%100) + 0.5
			}
			vals := make([]float32, c.width)
			idxs := make([]int32, c.width)
			b.Run(fmt.Sprintf("%s/%d", c.name, n), func(b *testing.B) {
				for i := 0; i < b.N; i++ {
					c.kernel(&vals[0], &idxs[0], &a[0], n, &k[0], 0, nil, 0, 0)
				}
			})
		}
	}
}
