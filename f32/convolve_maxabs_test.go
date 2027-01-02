package f32

import (
	"math"
	"math/rand/v2"
	"testing"
)

// refConvolveValidMaxAbs is the reference: a full valid convolution into a
// materialized output, then a scalar abs-max over it.
func refConvolveValidMaxAbs(signal, kernel []float32) float32 {
	if len(kernel) == 0 || len(signal) < len(kernel) {
		return 0
	}
	out := make([]float32, len(signal)-len(kernel)+1)
	ConvolveValid(out, signal, kernel)
	return scalarMaxAbs(out)
}

func TestConvolveValidMaxAbs(t *testing.T) {
	for _, sl := range []int{1, 4, 7, 16, 33, 128} {
		for _, kl := range []int{1, 2, 3, 5, 8} {
			if sl < kl {
				continue
			}
			signal := make([]float32, sl)
			kernel := make([]float32, kl)
			for i := range signal {
				signal[i] = float32(math.Sin(float64(i)*0.3)) - 0.4*float32(i%3)
			}
			for i := range kernel {
				kernel[i] = 0.5 - float32(i)*0.1
			}
			got := ConvolveValidMaxAbs(signal, kernel)
			want := refConvolveValidMaxAbs(signal, kernel)
			// Both paths give the bits of dotProduct, so they match exactly.
			if got != want {
				t.Errorf("sl=%d kl=%d: got %v want %v", sl, kl, got, want)
			}
		}
	}
}

// TestConvolveValidMaxAbs_OutputsAroundParts covers calls with about as many outputs as one part or two
// parts of a long call have. The only output that is not 0 is the first or the last one of a part or of the call, so
// a part that is too short loses it. 48 taps give a part of whole blocks on ARM64. With the last filter
// one output has too many products already, which must not be split again.
func TestConvolveValidMaxAbs_OutputsAroundParts(t *testing.T) {
	for _, c := range []struct{ taps, part int }{
		{32, convolveMaxProducts / 32}, {48, convolveMaxProducts / 48 &^ 7}, {convolveMaxProducts/8 + 1, 8}, {convolveMaxProducts + 1, 1},
	} {
		kernel := make([]float32, c.taps)
		kernel[0] = 1
		for _, n := range []int{c.part, c.part + 1, c.part + 2, 2 * c.part, 2*c.part + 7} {
			signal := make([]float32, n+c.taps-1)
			for _, peak := range []int{0, c.part - 1, c.part, 2*c.part - 1, 2 * c.part, n - 1} {
				if peak >= n {
					continue
				}
				signal[peak] = 1
				if got := ConvolveValidMaxAbs(signal, kernel); got != 1 {
					t.Errorf("%d taps, %d outputs, output %d is 1: got %v", c.taps, n, peak, got)
				}
				signal[peak] = 0
			}
		}
	}
}

// TestConvolveValidMaxAbs_NaNInOnePart covers a call in three parts. The last output of the first or
// the second part is NaN, and the peak is in a part in front of it or behind it. A last part of 7 or 11
// outputs is no multiple of 8, and must not take in the NaN in front of it.
func TestConvolveValidMaxAbs_NaNInOnePart(t *testing.T) {
	const taps, part = 32, convolveMaxProducts / 32
	kernel := make([]float32, taps)
	kernel[0] = 1
	for _, c := range []struct{ outputs, nan, peak int }{
		{3 * part, part - 1, 3*part - 1}, {3 * part, 2*part - 1, 3*part - 1}, {3 * part, 2*part - 1, 0},
		{2*part + 7, 2*part - 1, 2*part + 6}, {2*part + 11, 2*part - 1, 2*part + 10},
	} {
		signal := make([]float32, c.outputs+taps-1)
		signal[c.nan], signal[c.peak] = float32(math.NaN()), 1
		if got := ConvolveValidMaxAbs(signal, kernel); got != 1 {
			t.Errorf("ConvolveValidMaxAbs, output %d is NaN and output %d is 1: got %v, want 1", c.nan, c.peak, got)
		}
		if got := ConvolveValidMaxAbsMulti(signal, [][]float32{kernel}); got != 1 {
			t.Errorf("ConvolveValidMaxAbsMulti, output %d is NaN and output %d is 1: got %v, want 1", c.nan, c.peak, got)
		}
	}
}

// TestConvolveValidMaxAbs_AllNaN covers a call in three parts whose outputs are all NaN. That gives NaN
// if a short call does. The Go loop, which skips NaN, gives 0 for both.
func TestConvolveValidMaxAbs_AllNaN(t *testing.T) {
	const taps, part = 32, convolveMaxProducts / 32
	kernel, signal := make([]float32, taps), make([]float32, 3*part+taps-1)
	kernel[0] = float32(math.NaN())
	long, short := ConvolveValidMaxAbs(signal, kernel), ConvolveValidMaxAbs(signal[:2*taps], kernel)
	if math.IsNaN(float64(long)) != math.IsNaN(float64(short)) {
		t.Errorf("got %v for a long call and %v for a short one", long, short)
	}
}

// TestConvolveValidMaxAbsMulti_SkipsNaNKernel pins that a kernel whose maximum is NaN does not hide the
// peak of the others.
func TestConvolveValidMaxAbsMulti_SkipsNaNKernel(t *testing.T) {
	signal, good, bad := make([]float32, 40), make([]float32, 8), make([]float32, 8)
	signal[10], good[0], bad[0] = 1, 1, float32(math.NaN())
	if got := ConvolveValidMaxAbsMulti(signal, [][]float32{bad, good, bad}); got != 1 {
		t.Errorf("got %v, want 1", got)
	}
}

func TestConvolveValidMaxAbsEdge(t *testing.T) {
	if got := ConvolveValidMaxAbs(nil, nil); got != 0 {
		t.Errorf("nil/nil = %v want 0", got)
	}
	if got := ConvolveValidMaxAbs([]float32{1, 2}, []float32{1, 2, 3}); got != 0 {
		t.Errorf("short signal = %v want 0", got)
	}
	if got := ConvolveValidMaxAbs([]float32{1, 2, 3}, nil); got != 0 {
		t.Errorf("empty kernel = %v want 0", got)
	}
}

func TestConvolveValidMaxAbsMulti(t *testing.T) {
	signal := make([]float32, 64)
	for i := range signal {
		signal[i] = float32(math.Cos(float64(i) * 0.21))
	}
	kernels := [][]float32{
		{0.2, -0.1, 0.05, 0.3},
		{-0.4, 0.4, -0.2, 0.1},
		{0.9, 0.0, -0.9, 0.5},
		{0.1, 0.1, 0.1, 0.1},
	}
	got := ConvolveValidMaxAbsMulti(signal, kernels)
	var want float32
	for _, k := range kernels {
		if v := refConvolveValidMaxAbs(signal, k); v > want {
			want = v
		}
	}
	if got != want {
		t.Errorf("Multi got %v want %v", got, want)
	}
}

func TestConvolveValidMaxAbsMultiEdge(t *testing.T) {
	signal := []float32{1, 2, 3, 4}
	if got := ConvolveValidMaxAbsMulti(signal, nil); got != 0 {
		t.Errorf("no kernels = %v want 0", got)
	}
	if got := ConvolveValidMaxAbsMulti(signal, [][]float32{{}}); got != 0 {
		t.Errorf("empty first kernel = %v want 0", got)
	}
	if got := ConvolveValidMaxAbsMulti([]float32{1}, [][]float32{{1, 2, 3}}); got != 0 {
		t.Errorf("signal shorter than kernel = %v want 0", got)
	}
}

func TestConvolveValidMaxAbsMultiPanic(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("expected panic on mismatched kernel lengths")
		}
	}()
	ConvolveValidMaxAbsMulti([]float32{1, 2, 3, 4}, [][]float32{{1, 2}, {1, 2, 3}})
}

func TestConvolveValidMaxAbsNoAlloc(t *testing.T) {
	kernels := [][]float32{{0.1, -0.2, 0.3, -0.4}, {0.2, 0.2, 0.2, 0.2}}
	for _, samples := range []int{26, 1 << 15} { // the second one is enough for a call in parts
		signal := make([]float32, samples)
		for i := range signal {
			signal[i] = float32(i%9) - 4
		}
		if n := testing.AllocsPerRun(10, func() { _ = ConvolveValidMaxAbs(signal, kernels[0]) }); n != 0 {
			t.Errorf("ConvolveValidMaxAbs of %d samples allocated %v, want 0", samples, n)
		}
		if n := testing.AllocsPerRun(10, func() { _ = ConvolveValidMaxAbsMulti(signal, kernels) }); n != 0 {
			t.Errorf("ConvolveValidMaxAbsMulti of %d samples allocated %v, want 0", samples, n)
		}
	}
}

// TestConvolveValidMaxAbsScalarOracle checks the dispatched (SIMD) path against an
// independent pure-Go oracle rather than ConvolveValid, so a bug shared by the
// fused convolution and the dot-product path is still caught. Tolerance, since the
// SIMD lane-parallel summation order differs from the sequential float32 oracle.
func TestConvolveValidMaxAbsScalarOracle(t *testing.T) {
	for _, kl := range []int{1, 2, 3, 4, 5, 8, 13, 16, 17, 31, 32, 33, 64} {
		for _, sl := range []int{kl, kl + 1, 65, 128, 257} {
			if sl < kl {
				continue
			}
			signal := make([]float32, sl)
			kernel := make([]float32, kl)
			for i := range signal {
				signal[i] = float32(math.Sin(float64(i)*0.17)) - 0.25*float32(i%5)
			}
			for i := range kernel {
				kernel[i] = float32(math.Cos(float64(i)*0.23)) * 0.6
			}
			got := ConvolveValidMaxAbs(signal, kernel)
			var want float32
			for i := range sl - kl + 1 {
				var s float32
				for j := range kl {
					s += signal[i+j] * kernel[j]
				}
				if s < 0 {
					s = -s
				}
				if s > want {
					want = s
				}
			}
			if d := math.Abs(float64(got - want)); d > 1e-4*(1+float64(want)) {
				t.Errorf("sl=%d kl=%d: got %v want(scalar) %v diff=%g", sl, kl, got, want, d)
			}
		}
	}
}

// TestConvolveValidMaxAbs_PeakAtEveryOutput puts the peak at each output in turn, with either sign, so that
// an output that the kernel leaves out, or takes with the wrong sign, shows. The peak has to have the bits
// of that output of ConvolveValid. The last filter is long enough for parts of one block.
func TestConvolveValidMaxAbs_PeakAtEveryOutput(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 60))
	check := func(taps, outputs int) {
		t.Helper()
		signal, kernel := make([]float32, outputs+taps-1), make([]float32, taps)
		for i := range signal {
			signal[i] = float32(rng.Float64() - 0.5)
		}
		for i := range kernel {
			kernel[i] = float32(rng.Float64() - 0.5)
		}
		kernel[0] = 1
		out := make([]float32, outputs)
		for peak := range outputs {
			quiet := signal[peak]
			signal[peak] = float32(taps + 10)
			if peak%2 == 1 {
				signal[peak] = -signal[peak]
			}
			ConvolveValid(out, signal, kernel)
			want := float32(math.Abs(float64(out[peak])))
			if scalarMaxAbs(out) != want {
				t.Fatalf("%d taps, %d outputs: output %d is not the peak", taps, outputs, peak)
			}
			if got := ConvolveValidMaxAbs(signal, kernel); got != want {
				t.Fatalf("%d taps, %d outputs, peak at output %d: got %v, want %v", taps, outputs, peak, got, want)
			}
			signal[peak] = quiet
		}
	}
	for taps := 1; taps <= 40; taps++ {
		for outputs := 1; outputs <= 26; outputs++ {
			check(taps, outputs)
		}
	}
	for _, taps := range []int{255, 512, convolveMaxProducts/8 + 1} {
		for _, outputs := range []int{7, 8, 9, 16, 23} {
			check(taps, outputs)
		}
	}
}
