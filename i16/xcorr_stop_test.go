//go:build amd64 || arm64 || (linux && arm.6)

package i16

import (
	"testing"

	"github.com/tphakala/simd/internal/stoptest"
)

func TestXCorr_LongCallCanBeStopped(t *testing.T) {
	stoptest.Run(t, func() {
		// Many lags and a long x, each with work for eight parts. y is 0, and so is every result.
		for _, c := range []struct{ lags, n int }{{1 << 9, 1 << 12}, {1 << 5, 1 << 16}} {
			x, y := genI16(c.n, 147), make([]int16, c.lags+c.n-1)
			stoptest.Halfway(t, c.lags, func(dst []int32) { XCorr(dst, x, y) })
		}
	})
}
