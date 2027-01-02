//go:build arm64

package f32

import (
	"math"
	"slices"
	"testing"
)

// TestConvolveValidMaxAbs_NaNInShortCall pins that the NEON kernel returns NaN if one output is NaN, at
// each place in a block and behind the blocks. With infinities at both ends of one window, only that
// output is NaN, and the outputs around it are infinite, which must not win. With 1 tap a NaN in signal
// does that. The kernels of amd64 can lose a NaN.
func TestConvolveValidMaxAbs_NaNInShortCall(t *testing.T) {
	if !hasNEON {
		t.Skip("no NEON")
	}
	for _, taps := range []int{1, 2, 3, 4, 5, 8, 15, 33} {
		kernel := slices.Repeat([]float32{1}, taps)
		for outputs := 1; outputs <= 26; outputs++ {
			for nan := range outputs {
				signal := make([]float32, outputs+taps-1)
				signal[nan], signal[nan+taps-1] = float32(math.Inf(1)), float32(math.Inf(-1))
				if taps == 1 {
					signal[nan] = float32(math.NaN())
				}
				if got := ConvolveValidMaxAbs(signal, kernel); !math.IsNaN(float64(got)) {
					t.Fatalf("%d taps, %d outputs, output %d is NaN: got %v", taps, outputs, nan, got)
				}
			}
		}
	}
}
