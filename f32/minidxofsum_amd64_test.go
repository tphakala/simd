//go:build amd64

package f32

import (
	"math"
	"math/rand"
	"testing"

	"github.com/tphakala/simd/cpu"
)

var minIdxRowKernels = []minIdxRowKernel{
	{"4AVX2", minIdxRows4, minIdxOfSumRows4AVX2},
	{"8AVX2", minIdxRows8, minIdxOfSumRows8AVX2},
	{"16AVX2", minIdxRows16, minIdxOfSumRows16AVX2},
}

// TestMinIdxOfSumRowsDispatch_ReachesAVX2 drives the public API (which routes
// through the amd64 minIdxOfSumRows32 dispatcher) with a 13-row call (an
// 8-row block and another over the last 8 rows) and a 21-row call (a 16-row block
// and an 8-row block over the last 8 rows), for slide +1, slide -1, and a non-unit
// slide that must fall through to Go. Every result must match the batched Go
// reference bit-exactly.
func TestMinIdxOfSumRowsDispatch_ReachesAVX2(t *testing.T) {
	if !cpu.X86.AVX2 {
		t.Skip("AVX2 not available; minIdxOfSumRows32 AVX2 path requires AVX2")
	}
	set := quant025Set()
	nan := float32(math.NaN())
	pinf := float32(math.Inf(1))
	rng := rand.New(rand.NewSource(0xD15A))

	for _, rows := range []int{13, 21} {
		for _, slide := range []int{1, -1, 2} {
			const n = 7
			base, klen := windowLayout(rows, n, slide)

			a := make([]float32, n)
			k := make([]float32, klen)
			fillQuant025(rng, a, set)
			fillQuant025(rng, k, set)
			injectSpecials32(rng, k, nan, pinf)

			vals := make([]float32, rows)
			idxs := make([]int32, rows)
			MinIdxOfSumRows(vals, idxs, a, k, base, slide)

			refVals := make([]float32, rows)
			refIdxs := make([]int32, rows)
			minIdxOfSumRowsGo(refVals, refIdxs, a, k, base, slide)

			for r := range rows {
				if idxs[r] != refIdxs[r] || !bitsEqF32(vals[r], refVals[r]) {
					t.Fatalf("rows=%d slide=%d row=%d: got (%d,%#x) ref (%d,%#x)",
						rows, slide, r, idxs[r], math.Float32bits(vals[r]),
						refIdxs[r], math.Float32bits(refVals[r]))
				}
			}
		}
	}
}
