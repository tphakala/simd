package f32

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// convolveSpecials are the values that TestConvolveValid_MatchesDotProductUnsafe mixes into its input. A sum
// with several NaNs keeps the payload of one of them, which depends on the order of the operations.
var convolveSpecials = []float32{
	0, float32(math.Copysign(0, -1)), float32(math.Inf(1)), float32(math.Inf(-1)),
	math.MaxFloat32, -math.MaxFloat32, math.SmallestNonzeroFloat32, -math.SmallestNonzeroFloat32,
	math.Float32frombits(0x7fc00001), math.Float32frombits(0xffc00002), // quiet NaNs
	math.Float32frombits(0x7f800003), math.Float32frombits(0xff800004), // signalling NaNs
}

// checkConvolveValid compares every output with DotProductUnsafe of its window, bit for bit, and then
// does the same call with dst == signal. dst has room for one output more than the call may write.
func checkConvolveValid(t *testing.T, signal, kernel []float32, outputs int) {
	t.Helper()
	const untouched = 99
	dst := slices.Repeat([]float32{untouched}, outputs+1)
	ConvolveValid(dst[:outputs], signal, kernel)
	for i, got := range dst[:outputs] {
		if want := DotProductUnsafe(signal[i:i+len(kernel)], kernel); math.Float32bits(got) != math.Float32bits(want) {
			t.Fatalf("%d taps, %d outputs: dst[%d] = %v (%#x), DotProductUnsafe = %v (%#x)",
				len(kernel), outputs, i, got, math.Float32bits(got), want, math.Float32bits(want))
		}
	}
	// The docs do not promise that dst may be signal. It gives the outputs of a separate dst because
	// an output is stored after the windows that read its place; this keeps that from changing unnoticed.
	inPlace := slices.Clone(signal)
	ConvolveValid(inPlace[:outputs], inPlace, kernel)
	for i, got := range inPlace[:outputs] {
		if math.Float32bits(got) != math.Float32bits(dst[i]) {
			t.Fatalf("%d taps, %d outputs, dst == signal: dst[%d] = %v, want %v", len(kernel), outputs, i, got, dst[i])
		}
	}
	if dst[outputs] != untouched {
		t.Fatalf("%d taps, %d outputs: wrote %v behind dst", len(kernel), outputs, dst[outputs])
	}
}

func TestConvolveValid_MatchesDotProductUnsafe(t *testing.T) {
	// Every product is NaN times NaN with different payloads, so the payload of an output shows which
	// operand each operation kept.
	for taps := 1; taps <= 9; taps++ {
		signal := slices.Repeat([]float32{math.Float32frombits(0x7fc00001)}, 17+taps-1)
		checkConvolveValid(t, signal, slices.Repeat([]float32{math.Float32frombits(0x7fc00002)}, taps), 17)
	}

	const maxTaps, maxOutputs = 40, 26
	rng := rand.New(rand.NewPCG(4, 56))
	for _, special := range []float64{0, 0.02, 0.5} { // share of convolveSpecials
		fill := func(n int) []float32 {
			s := make([]float32, n)
			for i := range s {
				s[i] = float32(rng.NormFloat64())
				if rng.Float64() < special {
					s[i] = convolveSpecials[rng.IntN(len(convolveSpecials))]
				}
			}
			return s
		}
		for taps := 1; taps <= maxTaps; taps++ {
			for outputs := 1; outputs <= maxOutputs; outputs++ {
				checkConvolveValid(t, fill(outputs+taps-1), fill(taps), outputs)
			}
		}
		// Calls up to and above convolveMaxProducts products, where ARM64 starts to compute in parts: a
		// short filter, and one with so many taps that a part is one block of 8 outputs. part+0 to part+8
		// has every count of outputs left over after the blocks of 8.
		for _, c := range []struct{ taps, part int }{{32, convolveMaxProducts / 32}, {convolveMaxProducts/8 + 1, 8}} {
			for _, extra := range []int{0, 1, 2, 3, 4, 5, 6, 7, 8, c.part, c.part + 7} {
				n := c.part + extra
				checkConvolveValid(t, fill(n+c.taps-1), fill(c.taps), n)
			}
		}
	}
}

func TestConvolveValid_AllocFree(t *testing.T) {
	const n = 1 << 15
	signal, kernel, dst := make([]float32, n), []float32{0.1, -0.2, 0.3, -0.4}, make([]float32, n)
	// On ARM64, 23 outputs are blocks of 8 and some left over, and n outputs with 4 taps are a call in
	// parts.
	for _, outputs := range []int{23, n} {
		if allocs := testing.AllocsPerRun(10, func() { ConvolveValid(dst[:outputs], signal, kernel) }); allocs != 0 {
			t.Errorf("ConvolveValid with %d outputs allocated %v times, want 0", outputs, allocs)
		}
	}
}
