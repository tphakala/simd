//go:build amd64 || arm64

package f32

import (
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
		signal, kernel := make([]float32, outputs+taps-1), make([]float32, taps)
		for i := range kernel {
			kernel[i] = 1
		}
		stoptest.Halfway(t, outputs, func(dst []float32) { ConvolveValid(dst, signal, kernel) })
	})
}

func TestConvolveDecimate_LongCallCanBeStopped(t *testing.T) {
	stoptest.Run(t, func() {
		// signal is 0, and so is every result.
		const outputs, taps, factor = 1 << 14, 1 << 9, 2
		signal, kernel := make([]float32, outputs*factor+taps), make([]float32, taps)
		stoptest.Halfway(t, outputs, func(dst []float32) { ConvolveDecimate(dst, signal, kernel, factor, 0) })
	})
}

// TestConvolveValidMaxAbs_LongCallCanBeStopped covers many outputs, and a filter so long that a few
// outputs are a long call. The kernel of ARM64 computes fewer than 8 outputs one at a time.
func TestConvolveValidMaxAbs_LongCallCanBeStopped(t *testing.T) {
	stoptest.Run(t, func() {
		for _, c := range []struct{ outputs, taps int }{{1 << 14, 1 << 9}, {7, 1 << 20}} {
			stoptest.HalfwayMaxAbs(t, c.outputs, c.taps, ConvolveValidMaxAbs)
			stoptest.HalfwayMaxAbs(t, c.outputs, c.taps, func(signal, kernel []float32) float32 {
				return ConvolveValidMaxAbsMulti(signal, [][]float32{kernel})
			})
		}
	})
}

func TestDotProductBatch_LongCallCanBeStopped(t *testing.T) {
	stoptest.Run(t, func() {
		// Every row is 0, and so is every result.
		const n, dim = 1 << 12, 1 << 10
		vec := make([]float32, dim)
		rows := slices.Repeat([][]float32{vec}, n)
		stoptest.Halfway(t, n, func(dst []float32) { DotProductBatch(dst, rows, vec) })
	})
}

func TestMinIdxOfSumRows_LongCallCanBeStopped(t *testing.T) {
	stoptest.Run(t, func() {
		// a, k and node are 0, and so is every minimum.
		const rows, n, limit = 1 << 12, 1 << 10, 1
		a, k, node, idxs := make([]float32, n), make([]float32, n+rows), make([]float32, rows), make([]int32, rows)
		stoptest.Halfway(t, rows, func(dst []float32) { MinIdxOfSumRows(dst, idxs, a, k, 0, 1) })
		stoptest.Halfway(t, rows, func(dst []float32) { MinIdxOfSumRowsAdd(dst, idxs, node, a, k, 0, 1, limit, 0) })
	})
}

// TestBiquadCascade_LongCallCanBeStopped runs a cascade of several passes. Without the split, the first
// pass sets all of dst before the world can stop.
func TestBiquadCascade_LongCallCanBeStopped(t *testing.T) {
	stoptest.Run(t, func() {
		if biquadKernelLanes() == 0 {
			t.Skip("this CPU has no kernel for BiquadCascade, and the Go loop runs in one piece")
		}
		// src and the state are 0, and so is dst.
		const n, sections = 1 << 17, 64
		src, coeffs, state := make([]float32, n), make([]float32, biquadCoeffs*sections), make([]float32, biquadStateLen*sections)
		stoptest.Halfway(t, n, func(dst []float32) { BiquadCascade(dst, src, coeffs, state) })
		stoptest.Halfway(t, n, func(dst []float32) {
			BiquadCascadeN([][]float32{dst}, [][]float32{src}, coeffs, [][]float32{state})
		})
	})
}
