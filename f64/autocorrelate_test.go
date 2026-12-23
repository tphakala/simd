package f64

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

// autocorrPath is one implementation of Autocorrelate that a test can call directly.
type autocorrPath struct {
	name string
	fn   func(autoc, x []float64)
}

// autocorrAllPaths returns the public function, the reference and the kernel path. The
// public function gets autoc with its full capacity, so only maxLag limits what it writes.
func autocorrAllPaths() []autocorrPath {
	return append([]autocorrPath{
		{"Autocorrelate", func(autoc, x []float64) { Autocorrelate(autoc[:cap(autoc)], x, len(autoc)-1) }},
		{"Go", autocorrelateGo},
	}, autocorrPaths()...)
}

// autocorrNaive is the oracle: the textbook double loop, with the product rounded before
// the add. It shares no code with autocorrelateGo.
func autocorrNaive(x []float64, maxLag int) []float64 {
	out := make([]float64, maxLag+1)
	for lag := 0; lag <= maxLag; lag++ {
		var s float64
		for i := lag; i < len(x); i++ {
			s += float64(x[i] * x[i-lag])
		}
		out[lag] = s
	}
	return out
}

func bitsDiff(a, b []float64) (int, bool) {
	if len(a) != len(b) {
		return -1, false
	}
	for i := range a {
		if math.Float64bits(a[i]) != math.Float64bits(b[i]) {
			return i, false
		}
	}
	return -1, true
}

// checkAutocorrelate compares every path with the oracle, bit for bit. A NaN only has to
// be a NaN.
func checkAutocorrelate(t *testing.T, x []float64, maxLag int) {
	t.Helper()
	want := autocorrNaive(x, maxLag)
	for _, p := range autocorrAllPaths() {
		got := make([]float64, maxLag+2)
		for i := range got {
			got[i] = vecMatSentinel
		}
		p.fn(got[:maxLag+1], x)
		for lag, w := range want {
			if !bitsEqF64(got[lag], w) {
				t.Fatalf("%s: n=%d maxLag=%d lag=%d: got %v (%#x), want %v (%#x)", p.name, len(x), maxLag, lag,
					got[lag], math.Float64bits(got[lag]), w, math.Float64bits(w))
			}
		}
		if got[maxLag+1] != vecMatSentinel {
			t.Fatalf("%s: n=%d maxLag=%d: wrote past maxLag", p.name, len(x), maxLag)
		}
	}
}

// TestAutocorrelateMatchesReference covers every length up to 80 with every maxLag up to
// 40, so every split into passes, every head that is shorter than its pass, and lags
// beyond len(x). The inputs have rounding errors in nearly every sum, and signed zeros.
func TestAutocorrelateMatchesReference(t *testing.T) {
	rng := rand.New(rand.NewPCG(0xA17C0, 1))
	for n := 1; n <= 80; n++ {
		for maxLag := 0; maxLag <= 40; maxLag++ {
			checkAutocorrelate(t, vecMatRandom(rng, n), maxLag)
		}
	}
	for _, n := range []int{255, 1000, 4096} {
		x := vecMatRandom(rng, n)
		for maxLag := 0; maxLag <= 32; maxLag++ {
			checkAutocorrelate(t, x, maxLag)
		}
	}
}

// TestAutocorrelateNonFinite puts one special value at every position: in the zero-padded
// head it must reach only the lags whose sums contain it.
func TestAutocorrelateNonFinite(t *testing.T) {
	rng := rand.New(rand.NewPCG(0xA17C0, 2))
	for _, v := range []float64{math.Inf(1), math.Inf(-1), math.NaN(), math.MaxFloat64, math.SmallestNonzeroFloat64} {
		for pos := range 40 {
			x := vecMatRandom(rng, 40)
			x[pos] = v
			for _, maxLag := range []int{0, 1, 3, 7, 9, 13, 15, 32, 39} {
				checkAutocorrelate(t, x, maxLag)
			}
		}
	}
}

// TestAutocorrelateNegativeZeros flips the sign of a zero input every lag samples, so every
// product of that lag is -0. A sum from +0.0 stays +0.0; one that starts with the first
// product is -0.
func TestAutocorrelateNegativeZeros(t *testing.T) {
	x := make([]float64, 60)
	for lag := 1; lag <= 40; lag++ {
		for i := range x {
			x[i] = math.Copysign(0, float64(i/lag%2)-0.5)
		}
		for maxLag := lag; maxLag <= 40; maxLag++ {
			checkAutocorrelate(t, x, maxLag)
		}
	}
}

// TestAutocorrelateGolden pins the bits. The oracle above cannot tell that a compiler
// fuses its multiply and add if the kernels fuse as well, but 24 of these 33 lags change
// when that happens. The values were computed in exact rational arithmetic, with every
// product and every sum rounded to float64.
func TestAutocorrelateGolden(t *testing.T) {
	golden := []uint64{
		0x40fedcb000000000, 0x40ba85b6db6db6e0, 0x40b2e3397829cbbe, 0x40c336e5e0a72f05,
		0x40b51e249249248e, 0xc096496343eb1a2c, 0xc0c6600d0fac687c, 0x40d0dd0687d6343d,
		0x40b38aa72f053979, 0x40b6a3f05397829a, 0x40cbb00d0fac687d, 0x40c9211f58d0fac9,
		0x40ad0a924924924a, 0xc0ce1014e5e0a734, 0x40d6002343eb1a1c, 0xc0b7d19cbc14e5df,
		0xc0d43def05397829, 0x40a6a9397829cbc9, 0xc0c0063c14e5e0a4, 0x40b1dc6343eb1a21,
		0x40a382343eb1a1f7, 0x40d517287d6343eb, 0xc0a091397829cbc0, 0xc0ac1a87d6343eac,
		0xc0c167cbc14e5e08, 0xc0ca6f50fac687d6, 0xc088e94e5e0a7306, 0xc0b86fdb6db6db6e,
		0x40d10bb6db6db6da, 0x40b57a7829cbc14e, 0x40bd5b3eb1a1f58b, 0xc047edb6db6db910,
		0xc0a0660000000000,
	}
	x := make([]float64, 64)
	for i := range x {
		x[i] = float64((i*i*31+7*i+5)%1009-504) / 7
	}
	for maxLag := range golden {
		for _, p := range autocorrAllPaths() {
			autoc := make([]float64, maxLag+1)
			p.fn(autoc, x)
			for lag, want := range golden[:maxLag+1] {
				if got := math.Float64bits(autoc[lag]); got != want {
					t.Fatalf("%s: maxLag=%d lag=%d: got %#x, want %#x", p.name, maxLag, lag, got, want)
				}
			}
		}
	}
}

// TestAutocorrelateGuards covers the calls that write nothing and the clamp of maxLag.
func TestAutocorrelateGuards(t *testing.T) {
	x := []float64{1, 2, 3, 4, 5}
	autoc := []float64{-1, -2, -3, -4}
	Autocorrelate(autoc, x, -1)
	Autocorrelate(autoc, nil, 3)
	Autocorrelate(nil, x, 3)
	for i, v := range autoc {
		if v != float64(-1-i) {
			t.Fatalf("a call without work wrote autoc[%d] = %v", i, v)
		}
	}
	Autocorrelate(autoc, x, 99) // clamped to len(autoc)-1
	want := autocorrNaive(x, len(autoc)-1)
	if lag, ok := bitsDiff(autoc, want); !ok {
		t.Fatalf("clamped maxLag: lag %d: got %v, want %v", lag, autoc, want)
	}
}

// TestAutocorrelateAllocs declares the arrays inside the measured closure: a function
// variable in the dispatch would move them to the heap (#326).
func TestAutocorrelateAllocs(t *testing.T) {
	for _, maxLag := range []int{1, 3, 12, 32} {
		t.Run(fmt.Sprintf("maxLag=%d", maxLag), func(t *testing.T) {
			if n := testing.AllocsPerRun(100, func() {
				var x [64]float64
				var autoc [33]float64
				Autocorrelate(autoc[:], x[:], maxLag)
			}); n != 0 {
				t.Errorf("%v allocs per run, want 0", n)
			}
		})
	}
}
