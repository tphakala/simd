//go:build amd64 || arm64

package f64

import (
	"runtime"
	"slices"
	"testing"

	"github.com/tphakala/simd/internal/stoptest"
)

// TestConvolveValid_LongCallCanBeStopped fails on amd64 when dotProduct has no stack check, because it
// is inlined or marked //go:nosplit, and on arm64 when convolveValidLong does not split the call.
func TestConvolveValid_LongCallCanBeStopped(t *testing.T) {
	stoptest.Run(t, func() {
		// signal is 0, and so is every result.
		const outputs, taps = 1 << 14, 1 << 9
		signal, kernel := make([]float64, outputs+taps-1), make([]float64, taps)
		for i := range kernel {
			kernel[i] = 1
		}
		stoptest.Halfway(t, outputs, func(dst []float64) { ConvolveValid(dst, signal, kernel) })
	})
}

func TestConvolveDecimate_LongCallCanBeStopped(t *testing.T) {
	stoptest.Run(t, func() {
		// signal is 0, and so is every result.
		const outputs, taps, factor = 1 << 14, 1 << 9, 2
		signal, kernel := make([]float64, outputs*factor+taps), make([]float64, taps)
		stoptest.Halfway(t, outputs, func(dst []float64) { ConvolveDecimate(dst, signal, kernel, factor, 0) })
	})
}

// TestConvolveValidMaxAbs_LongCallCanBeStopped covers many outputs, and a filter so long that a few
// outputs are a long call. The kernel of ARM64 computes fewer than 8 outputs one at a time.
func TestConvolveValidMaxAbs_LongCallCanBeStopped(t *testing.T) {
	stoptest.Run(t, func() {
		for _, c := range []struct{ outputs, taps int }{{1 << 14, 1 << 9}, {7, 1 << 20}} {
			stoptest.HalfwayMaxAbs(t, c.outputs, c.taps, ConvolveValidMaxAbs)
			stoptest.HalfwayMaxAbs(t, c.outputs, c.taps, func(signal, kernel []float64) float64 {
				return ConvolveValidMaxAbsMulti(signal, [][]float64{kernel})
			})
		}
	})
}

func TestDotProductBatch_LongCallCanBeStopped(t *testing.T) {
	stoptest.Run(t, func() {
		// Every row is 0, and so is every result.
		const n, dim = 1 << 12, 1 << 10
		vec := make([]float64, dim)
		rows := slices.Repeat([][]float64{vec}, n)
		stoptest.Halfway(t, n, func(dst []float64) { DotProductBatch(dst, rows, vec) })
	})
}

func TestVecMat_LongCallCanBeStopped(t *testing.T) {
	stoptest.Run(t, func() {
		if len(vecMatPaths()) == 1 {
			t.Skip("this CPU has no kernel for VecMat, and the Go loop runs in one piece")
		}
		type shape struct{ rows, columns int }
		narrow := shape{1 << 11, 96} // three AVX blocks
		if runtime.GOARCH == "arm64" {
			narrow = shape{1 << 15, 9} // the narrowest matrix that is split
		}
		// The matrix is 0 except for the last column, which has 1 in the first row and -1 in the last.
		// So the last element of dst is 1 until the last row, also in a call that goes through dst once
		// for each pair of rows. The one with two rows can only be stopped between parts of the columns.
		for _, c := range []shape{{1 << 10, 1 << 10}, narrow, {2, 1 << 19}} {
			x, m := slices.Repeat([]float64{1}, c.rows), make([]float64, c.rows*c.columns)
			m[c.columns-1], m[len(m)-1] = 1, -1
			stoptest.Halfway(t, c.columns, func(dst []float64) { VecMat(dst, x, m, c.columns) })
		}
	})
}
