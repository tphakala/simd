//go:build amd64 || arm64

package i8

import (
	"slices"
	"testing"

	"github.com/tphakala/simd/internal/stoptest"
)

func TestDotProductBatch_LongCallCanBeStopped(t *testing.T) {
	stoptest.Run(t, func() {
		// Every row is 0, and so is every result.
		const n, dim = 1 << 12, 1 << 12
		vec := make([]int8, dim)
		rows := slices.Repeat([][]int8{vec}, n)
		stoptest.Halfway(t, n, func(dst []int32) { DotProductBatch(dst, rows, vec) })
	})
}
