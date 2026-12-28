//go:build amd64 || arm64 || (linux && arm.6)

package i32

import (
	"testing"

	"github.com/tphakala/simd/internal/stoptest"
)

func TestFIRValidQ15_LongCallCanBeStopped(t *testing.T) {
	stoptest.Run(t, func() {
		// Many outputs and many taps, each with work for eight parts or more. x is 0, and so is
		// every result.
		for _, c := range []struct{ outputs, taps int }{{1 << 18, 3}, {1 << 11, 1 << 8}} {
			x, taps := make([]int32, c.outputs+c.taps), genI16(c.taps, 165)
			stoptest.Halfway(t, c.outputs, func(dst []int32) { FIRValidQ15(dst, x, taps) })
		}
	})
}

func TestFIRSymValidQ15_LongCallCanBeStopped(t *testing.T) {
	stoptest.Run(t, func() {
		// Many outputs and many pairs, each with work for eight parts or more. x is 0, and so is
		// every result.
		for _, c := range []struct{ outputs, pairs int }{{1 << 18, 2}, {1 << 11, 1 << 8}} {
			x, pairs := make([]int32, c.outputs+2*c.pairs), genI16(c.pairs, 162)
			stoptest.Halfway(t, c.outputs, func(dst []int32) { FIRSymValidQ15(dst, x, twoPairsCenter, pairs) })
		}
	})
}
