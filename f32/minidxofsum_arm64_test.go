//go:build arm64

package f32

import (
	"math"
	"testing"
)

var minIdxRowKernels = []minIdxRowKernel{
	{"4NEON", minIdxRows4, minIdxOfSumRows4NEON},
	{"8NEON", minIdxRows8, minIdxOfSumRows8NEON},
}

// TestMinIdxOfSumRows_NEONSignedZero drives the signed-zero incumbent case from
// Task B through the public API on this arch (a full four-row block, so the NEON
// kernel handles it) and asserts the -0.0 incumbent keeps its exact bits and
// index against a later +0.0 candidate, plus bit-exactness of the whole block.
func TestMinIdxOfSumRows_NEONSignedZero(t *testing.T) {
	if !hasNEON {
		t.Skip("NEON not available")
	}
	negZero := math.Float32frombits(0x80000000)
	const negZeroBits = uint32(0x80000000)

	// n=2, a = {-0.0, 1.0}. Row 0 window {-0.0, -1.0}:
	//   -0.0 + -0.0 = -0.0 (idx 0)
	//    1.0 + -1.0 = +0.0 (idx 1); +0.0 < -0.0 is false, so -0.0 keeps its bits.
	const n, rows, slide = 2, 4, 1
	base, klen := windowLayout(rows, n, slide)
	a := []float32{negZero, 1.0}
	k := make([]float32, klen)
	// Deterministic finite fill, then plant the signed-zero row at window 0.
	for i := range k {
		k[i] = float32(i)*0.25 - 1.0
	}
	k[0] = negZero
	k[1] = -1.0

	vals := make([]float32, rows)
	idxs := make([]int32, rows)
	MinIdxOfSumRows(vals, idxs, a, k, base, slide)

	refVals := make([]float32, rows)
	refIdxs := make([]int32, rows)
	minIdxOfSumRowsGo(refVals, refIdxs, a, k, base, slide)

	for r := range rows {
		if idxs[r] != refIdxs[r] || !bitsEqF32(vals[r], refVals[r]) {
			t.Fatalf("row=%d: got (%d,%#x) ref (%d,%#x)",
				r, idxs[r], math.Float32bits(vals[r]), refIdxs[r], math.Float32bits(refVals[r]))
		}
	}
	if idxs[0] != 0 || math.Float32bits(vals[0]) != negZeroBits {
		t.Errorf("signed-zero row 0 = (%d, %#x), want (0, %#x)",
			idxs[0], math.Float32bits(vals[0]), negZeroBits)
	}
}
