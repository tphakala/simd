//go:build amd64 || arm64

package f64

import (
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
