//go:build amd64 || arm64

package f64

import (
	"slices"
	"testing"

	"github.com/tphakala/simd/internal/stoptest"
)

// TestConvolveValid_LongCallCanBeStopped fails when dotProduct has no stack check, because it is
// inlined or marked //go:nosplit.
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

func TestConvolveValidMaxAbs_LongCallCanBeStopped(t *testing.T) {
	stoptest.Run(t, func() {
		stoptest.HalfwayMaxAbs(t, ConvolveValidMaxAbs)
		stoptest.HalfwayMaxAbs(t, func(signal, kernel []float64) float64 {
			return ConvolveValidMaxAbsMulti(signal, [][]float64{kernel})
		})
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
		// The matrix is 0, and so is every result. The narrow one is three blocks wide.
		for _, c := range []struct{ rows, columns int }{{1 << 10, 1 << 10}, {1 << 11, 3 * vecMatMinPart}} {
			x, m := make([]float64, c.rows), make([]float64, c.rows*c.columns)
			stoptest.Halfway(t, c.columns, func(dst []float64) { VecMat(dst, x, m, c.columns) })
		}
	})
}
