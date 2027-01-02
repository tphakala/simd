package f64

import (
	"encoding/binary"
	"hash/fnv"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/tphakala/simd/cpu"
)

// Tolerances for the dispatched log/pow paths.
//
// The SIMD log core is an atanh-form minimax polynomial (SLEEF xlog_u1
// coefficients, 7 terms): worst-case relative error is a few float64 ulps.
// logRelTol64 leaves two orders of magnitude of headroom while still failing
// hard on a broken reduction, which is off by many orders of magnitude. A slip
// in a coefficient can stay below it; TestLogKernelGolden is there for that.
// The pure-Go fallback is math.Log, which passes trivially.
//
// Pow feeds p*Log(x) through the Exp core, whose degree-5 polynomial bounds
// the achievable relative error at ~3e-6 (see TestExpAccuracy); powRelTol64
// mirrors the Exp tests.
const (
	logRelTol64 = 1e-13
	powRelTol64 = 1e-5
)

// bitsEqF64 treats any NaN as equal to any NaN and otherwise requires bit
// equality, so -Inf, +Inf, and signed zeros are all compared exactly.
func bitsEqF64(a, b float64) bool {
	if a != a && b != b {
		return true
	}
	return math.Float64bits(a) == math.Float64bits(b)
}

// relErrF64 returns the relative error of got vs want, falling back to the
// absolute error when want is too small for a meaningful quotient.
func relErrF64(got, want float64) float64 {
	diff := math.Abs(got - want)
	if math.Abs(want) > 1e-12 {
		return diff / math.Abs(want)
	}
	return diff
}

// refLn64 is the accuracy reference for the natural log. math.Log cannot be
// used directly: its amd64 assembly implementation extracts the exponent
// without normalizing subnormal inputs, so it returns ~-709.09 for every
// subnormal x. Normalizing by 2^54 first gives the correct value on every
// architecture.
func refLn64(x float64) float64 {
	if x > 0 && x < dblMinNormal64 {
		return math.Log(x*0x1p54) - 54*math.Ln2
	}
	return math.Log(x)
}

// refLog2_64 scales refLn64 instead of using math.Log2: the Frexp-based
// math.Log2 carries an absolute error of ~ulp(1) near x = 1 (the
// log2(frac)+exp formulation cancels), which shows up as ~4e-8 relative
// error against a relative-accurate kernel.
func refLog2_64(x float64) float64 { return refLn64(x) * (1 / math.Ln2) }

func refLog10_64(x float64) float64 { return refLn64(x) * (1 / math.Ln10) }

func TestLogKnownValues(t *testing.T) {
	tests := []struct {
		name string
		fn   func(dst, src []float64)
		in   float64
		want float64
	}{
		{"Log(1)=0", Log, 1, 0},
		{"Log(e)=1", Log, math.E, 1},
		{"Log2(8)=3", Log2, 8, 3},
		{"Log2(1)=0", Log2, 1, 0},
		{"Log10(100)=2", Log10, 100, 2},
		{"Log10(1)=0", Log10, 1, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dst := make([]float64, 1)
			tt.fn(dst, []float64{tt.in})
			if d := math.Abs(dst[0] - tt.want); d > 1e-12 {
				t.Errorf("%s: got %v want %v", tt.name, dst[0], tt.want)
			}
		})
	}
}

// TestLogEdgeCases pins the documented non-finite behavior (matching math.Log)
// on the dispatched path. The slice is long enough to hit the SIMD body, so
// the kernel's special-lane blends are exercised alongside the scalar tail.
func TestLogEdgeCases(t *testing.T) {
	src := []float64{0, -1, math.Copysign(0, -1), math.Inf(1), math.Inf(-1), math.NaN()}
	for _, fn := range []struct {
		name string
		log  func(dst, src []float64)
		ref  func(float64) float64
	}{
		{"Log", Log, math.Log},
		{"Log2", Log2, math.Log2},
		{"Log10", Log10, math.Log10},
	} {
		dst := make([]float64, len(src))
		fn.log(dst, src)
		for i, x := range src {
			want := fn.ref(x)
			if !bitsEqF64(dst[i], want) {
				t.Errorf("%s(%v) = %v, want %v", fn.name, x, dst[i], want)
			}
		}
	}
}

// TestLogSubnormals checks that subnormal inputs go through the kernel's
// normalization pre-scale (or the scalar fallback) and still come out within
// tolerance of math.Log.
func TestLogSubnormals(t *testing.T) {
	src := []float64{
		5e-324,         // smallest subnormal
		1e-310, 1e-320, // assorted subnormals
		dblMinNormal64,         // DBL_MIN, smallest normal
		2.225073858507201e-308, // largest subnormal
		4e-308, 1e-300, 1,
	}
	for _, fn := range []struct {
		name string
		log  func(dst, src []float64)
		ref  func(float64) float64
	}{
		{"Log", Log, refLn64},
		{"Log2", Log2, refLog2_64},
		{"Log10", Log10, refLog10_64},
	} {
		dst := make([]float64, len(src))
		fn.log(dst, src)
		for i, x := range src {
			want := fn.ref(x)
			if re := relErrF64(dst[i], want); re > logRelTol64 {
				t.Errorf("%s(%g) = %v, want %v (relErr %g)", fn.name, x, dst[i], want, re)
			}
		}
	}
}

// TestLogAccuracy sweeps the full finite-positive range, the near-1
// neighborhood where the reduction switches sign, and the mantissa-reduction
// boundaries around sqrt(2)/2 and sqrt(2).
func TestLogAccuracy(t *testing.T) {
	src := make([]float64, 0, 4264)
	// Logarithmic sweep across the normal range.
	for e := -1022; e <= 1023; e += 3 {
		for _, m := range []float64{1.0, 1.3, 1.4142135623730950, 1.4142135623730952, 1.7, 1.9999999999999998} {
			src = append(src, math.Ldexp(m, e))
		}
	}
	// Dense near 1 (both sides), where log -> 0.
	for i := -40; i <= 40; i++ {
		src = append(src, 1+float64(i)*1e-3, 1+float64(i)*1e-9)
	}
	src = append(src, math.MaxFloat64, dblMinNormal64, math.Sqrt2, math.Sqrt2/2)

	for _, fn := range []struct {
		name string
		log  func(dst, src []float64)
		ref  func(float64) float64
	}{
		{"Log", Log, refLn64},
		{"Log2", Log2, refLog2_64},
		{"Log10", Log10, refLog10_64},
	} {
		dst := make([]float64, len(src))
		fn.log(dst, src)
		for i, x := range src {
			want := fn.ref(x)
			if re := relErrF64(dst[i], want); re > logRelTol64 {
				t.Errorf("%s(%g) = %v, want %v (relErr %g)", fn.name, x, dst[i], want, re)
			}
		}
	}
}

// TestLogKernelGolden pins the bits that the AVX2 and NEON log kernels return for fixed
// inputs, one hash per function. Both kernels do the same operations, so they share the
// hashes. A slip in a constant that all loops of a kernel read can stay below the tolerance of
// the tests above. A change of the bits on purpose needs new hashes.
func TestLogKernelGolden(t *testing.T) {
	if hasAVXKernel := cpu.X86.AVX2 && cpu.X86.FMA; !hasAVXKernel && !cpu.ARM64.NEON {
		t.Skip("no log kernel for this CPU")
	}
	rng := rand.New(rand.NewPCG(439, 1))
	src, dst := make([]float64, 4096), make([]float64, 4096)
	for i := range src {
		bits := 0x3fe6a09e00000000 + rng.Uint64N(1<<52) // 0.7 to 1.4, where the exponent term is 0
		if i%2 == 1 {
			bits = 0x0010000000000000 + rng.Uint64N(0x7fe0000000000000)
		}
		src[i] = math.Float64frombits(bits)
	}
	for _, c := range []struct {
		name string
		log  func(dst, src []float64)
		want uint64
	}{{"Log", log64, 0xa824c14862420d96}, {"Log2", log2_64, 0x5be6e53957351c1f}, {"Log10", log10_64, 0x461ed9493b855960}} {
		c.log(dst, src)
		h := fnv.New64a()
		if err := binary.Write(h, binary.LittleEndian, dst); err != nil {
			t.Fatal(err)
		}
		if got := h.Sum64(); got != c.want {
			t.Errorf("%s: hash of the results = %#016x, want %#016x", c.name, got, c.want)
		}
	}
}

// TestLogLengths runs Log over every length from 1 to 33 so the scalar
// remainder loop is exercised alongside the SIMD loops (8 elements per pass,
// then 4 on AVX or 2 on NEON).
func TestLogLengths(t *testing.T) {
	for n := 1; n <= 33; n++ {
		src := make([]float64, n)
		dst := make([]float64, n)
		for i := range src {
			src[i] = math.Ldexp(1+0.13*float64(i), 2*i-n)
		}
		Log(dst, src)
		for i, x := range src {
			want := refLn64(x)
			if re := relErrF64(dst[i], want); re > logRelTol64 {
				t.Errorf("len=%d Log(%v)[%d] = %v, want %v (relErr %g)", n, x, i, dst[i], want, re)
			}
		}
	}
}

func TestPowKnownAndEdge(t *testing.T) {
	tests := []struct {
		base, exp, want float64
	}{
		{2, 10, 1024},
		{9, 0.5, 3},
		{4, -1, 0.25},
		{2, 0, 1},
		{0, 0, 1},
		{0, 2, 0},
		{2, 1, 2},
		{10, 3, 1000},
	}
	for _, tt := range tests {
		dst := make([]float64, 1)
		Pow(dst, []float64{tt.base}, tt.exp)
		if d := math.Abs(dst[0]-tt.want) / (1 + math.Abs(tt.want)); d > powRelTol64 {
			t.Errorf("Pow(%v, %v) = %v, want %v", tt.base, tt.exp, dst[0], tt.want)
		}
	}

	edges := []struct{ base, exp float64 }{
		{-2, 0.5},
		{0, -1},
		{math.Inf(1), 2},
		{math.NaN(), 1},
		{2, math.Inf(1)},
	}
	for _, e := range edges {
		dst := make([]float64, 1)
		Pow(dst, []float64{e.base}, e.exp)
		want := math.Pow(e.base, e.exp)
		if !bitsEqF64(dst[0], want) {
			t.Errorf("Pow(%v, %v) = %v, want %v", e.base, e.exp, dst[0], want)
		}
	}
}

func finiteRef(x float64) bool { return math.Abs(x) <= math.MaxFloat64 }

// checkPowSpecialValues checks that pow gives an element outside the range of the kernels the result
// of math.Pow, and that every other one keeps the bits it has in a slice without such elements. The
// results go into another slice and over each input. Pow is called with exps[0].
func checkPowSpecialValues(t *testing.T, name string, pow func(dst, base, exps []float64), base, exps []float64) {
	t.Helper()
	cleanBase, cleanExps, special := slices.Clone(base), slices.Clone(exps), make([]bool, len(base))
	for i := range base {
		if !finiteRef(exps[i]) {
			cleanExps[i], special[i] = 1, true
		}
		if !finiteRef(base[i]) || base[i] <= 0 {
			cleanBase[i], special[i] = 1, true
		}
	}
	want := make([]float64, len(base))
	pow(want, cleanBase, cleanExps)
	for i, x := range base {
		if special[i] {
			want[i] = math.Pow(x, exps[i])
		}
		if exps[i] == 0 {
			want[i] = 1
		}
	}
	dst, overBase, overExps := make([]float64, len(base)), slices.Clone(base), slices.Clone(exps)
	pow(dst, base, exps)
	pow(overBase, overBase, exps)
	pow(overExps, base, overExps)
	for where, got := range map[string][]float64{"another slice": dst, "the bases": overBase, "the exponents": overExps} {
		for i := range got {
			if !bitsEqF64(got[i], want[i]) {
				t.Fatalf("%s into %s: bases %v exponents %v: element %d = %v, want %v", name, where, base, exps, i, got[i], want[i])
			}
		}
	}
}

// TestPowSpecialValues runs checkPowSpecialValues with special values at random places, about one
// element in 2 or in 12, and in slices with more than one block of the search for runs. A base of 1
// is not special, but there an infinite exponent gives 1 in math.Pow only.
func TestPowSpecialValues(t *testing.T) {
	inf, nan := math.Inf(1), math.NaN()
	bases := []float64{0, math.Copysign(0, -1), -2, -0.5, inf, -inf, nan, 1}
	exponents := []float64{0.4, 3, -1, 0, inf, -inf, nan}
	scalar := func(dst, base, exps []float64) { Pow(dst, base, exps[0]) }
	rng := rand.New(rand.NewPCG(331, 1))
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for i := range 400 {
			n, oneIn := i/8+1, 4+i%2*20
			if i >= 320 {
				n, oneIn = 100+i, 200
			}
			base, exps := make([]float64, n), make([]float64, n)
			for j := range base {
				base[j], exps[j] = math.Exp(4*rng.Float64()-2), 4*rng.Float64()-2
				if rng.IntN(oneIn) == 0 {
					base[j] = bases[rng.IntN(len(bases))]
				}
				if rng.IntN(oneIn) == 0 {
					exps[j] = exponents[rng.IntN(len(exponents))]
				}
			}
			checkPowSpecialValues(t, "PowElem", PowElem, base, exps)
			for _, p := range exponents {
				checkPowSpecialValues(t, "Pow", scalar, base, slices.Repeat([]float64{p}, n))
			}
		}
		for i := range 40 { // only the exponent of the base of 1 is special
			for _, p := range []float64{inf, -inf, nan} {
				base, exps := slices.Repeat([]float64{1.5}, 40), slices.Repeat([]float64{0.4}, 40)
				base[i], exps[i] = 1, p
				checkPowSpecialValues(t, "PowElem", PowElem, base, exps)
			}
		}
	})
}

// powBoth returns what Pow and PowElem give for n times base to the power exp.
func powBoth(base, exp float64, n int) map[string][]float64 {
	src, exps := slices.Repeat([]float64{base}, n), slices.Repeat([]float64{exp}, n)
	dst, elem := make([]float64, n), make([]float64, n)
	Pow(dst, src, exp)
	PowElem(elem, src, exps)
	return map[string][]float64{"Pow": dst, "PowElem": elem}
}

// TestPowSubnormalBase checks subnormal bases at each tier, with the kernels and with the Go loops, in
// slices of different lengths. The expected values are constants because math.Pow is wrong here on amd64,
// see refLn64. They are too small for relErrF64, which takes the absolute error below 1e-12.
func TestPowSubnormalBase(t *testing.T) {
	tests := []struct{ base, exp, want float64 }{
		{1e-310, 0.3, 1e-93},
		{1e-310, -0.7, 1e217},
		{5e-324, 0.1, 4.670662276233893e-33},
		{5e-324, 0.5, 0x1p-537},
		{0x1p-1023, -0.25, 0x1.ae89f995ad3adp+255},
		{1e-310, 1.5, 0},
		{1e-310, -1.5, math.Inf(1)},
	}
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for _, tt := range tests {
			for n := 1; n <= 9; n++ {
				for name, got := range powBoth(tt.base, tt.exp, n) {
					for i, g := range got {
						if g != tt.want && !(math.Abs(g/tt.want-1) <= powRelTol64) {
							t.Errorf("%s(%g, %g) of %d elements: element %d = %g, want %g", name, tt.base, tt.exp, n, i, g, tt.want)
						}
					}
				}
			}
		}
	})
}

// TestPowSubnormalEdgeExponents checks that a subnormal base gives the bits of math.Pow for the
// exponents that math.Pow computes without math.Log. The Go loops do that for all of them, and Pow and
// PowElem on each tier for an exponent that is zero or not finite.
func TestPowSubnormalEdgeExponents(t *testing.T) {
	inf := math.Inf(1)
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for _, x := range []float64{5e-324, 1e-310, math.Nextafter(dblMinNormal64, 0)} {
			for _, p := range []float64{0, 1, -1, 0.5, -0.5, 2, -2, inf, -inf, math.NaN()} {
				want := math.Pow(x, p)
				got := make([]float64, 1)
				powGo(got, []float64{x}, p)
				if !bitsEqF64(got[0], want) {
					t.Errorf("powGo(%g, %g) = %g, want %g", x, p, got[0], want)
				}
				powElemGo(got, []float64{x}, []float64{p})
				if !bitsEqF64(got[0], want) {
					t.Errorf("powElemGo(%g, %g) = %g, want %g", x, p, got[0], want)
				}
				if p != 0 && finiteRef(p) {
					continue
				}
				for _, n := range []int{1, 9} { // without and with a scan of the bases
					for name, got := range powBoth(x, p, n) {
						for i, g := range got {
							if !bitsEqF64(g, want) {
								t.Errorf("%s(%g, %g) of %d elements: element %d = %g, want %g", name, x, p, n, i, g, want)
							}
						}
					}
				}
			}
		}
	})
}

// TestPowOverflowClasses pins the overflow/underflow behavior of the SIMD
// path: for positive finite bases, results clearly past the overflow limit
// must come out as +Inf and results clearly past the underflow limit as 0.
// Closer to a limit the class can differ from that of math.Pow.
func TestPowOverflowClasses(t *testing.T) {
	src := []float64{1e300, 1e-300, 2, 0.5, 1e10, 1e-10, 3, 7}
	for _, p := range []float64{3, -3, 100, -100} {
		dst := make([]float64, len(src))
		Pow(dst, src, p)
		for i, x := range src {
			want := math.Pow(x, p)
			switch {
			case math.IsInf(want, 1):
				if !math.IsInf(dst[i], 1) {
					t.Errorf("Pow(%v, %v) = %v, want +Inf", x, p, dst[i])
				}
			case want == 0:
				if dst[i] != 0 {
					t.Errorf("Pow(%v, %v) = %v, want 0", x, p, dst[i])
				}
			default:
				if re := relErrF64(dst[i], want); re > powRelTol64 {
					t.Errorf("Pow(%v, %v) = %v, want %v (relErr %g)", x, p, dst[i], want, re)
				}
			}
		}
	}
}

// TestLogPowParity checks the dispatched ops against the math.* reference over
// a wide finite-positive range, within the documented tolerances. On hosts
// without the SIMD kernels this compares the scalar path against itself.
func TestLogPowParity(t *testing.T) {
	const n = 257
	src := make([]float64, n)
	for i := range src {
		src[i] = math.Ldexp(1+0.5*float64(i%7), (i%200)-100)
	}

	check := func(name string, got []float64, ref func(float64) float64, tol float64) {
		for i := range src {
			want := ref(src[i])
			if re := relErrF64(got[i], want); re > tol {
				t.Errorf("%s[%d](%v) = %v, want %v (relErr %g)", name, i, src[i], got[i], want, re)
			}
		}
	}
	dst := make([]float64, n)
	Log(dst, src)
	check("Log", dst, refLn64, logRelTol64)
	Log2(dst, src)
	check("Log2", dst, refLog2_64, logRelTol64)
	Log10(dst, src)
	check("Log10", dst, refLog10_64, logRelTol64)

	for _, exp := range []float64{0.35, 0.5, 2, -1, 3.7} {
		Pow(dst, src, exp)
		for i := range src {
			want := math.Pow(src[i], exp)
			if re := relErrF64(dst[i], want); re > powRelTol64 {
				t.Errorf("Pow[%d](%v, %v) = %v, want %v (relErr %g)", i, src[i], exp, dst[i], want, re)
			}
		}
	}

	expv := make([]float64, n)
	for i := range expv {
		expv[i] = 0.1 + 0.05*float64(i%13)
	}
	PowElem(dst, src, expv)
	for i := range src {
		want := math.Pow(src[i], expv[i])
		if re := relErrF64(dst[i], want); re > powRelTol64 {
			t.Errorf("PowElem[%d] = %v, want %v (relErr %g)", i, dst[i], want, re)
		}
	}
}

// TestLogPowDispatchParity pins the per-arch dispatch wrappers against the
// pure-Go reference. On SIMD hosts this is the kernel-vs-reference gate; on
// others it compares the reference with itself.
func TestLogPowDispatchParity(t *testing.T) {
	const n = 67 // SIMD body + scalar tail
	src := make([]float64, n)
	for i := range src {
		src[i] = math.Ldexp(1+0.37*float64(i%5), (i%60)-30)
	}
	got := make([]float64, n)
	want := make([]float64, n)

	log64(got, src)
	logGo(want, src)
	for i := range got {
		if re := relErrF64(got[i], want[i]); re > logRelTol64 {
			t.Errorf("log64[%d](%v) = %v, want %v (relErr %g)", i, src[i], got[i], want[i], re)
		}
	}

	log2_64(got, src)
	log2Go(want, src)
	for i := range got {
		if re := relErrF64(got[i], want[i]); re > logRelTol64 {
			t.Errorf("log2_64[%d](%v) = %v, want %v (relErr %g)", i, src[i], got[i], want[i], re)
		}
	}

	log10_64(got, src)
	log10Go(want, src)
	for i := range got {
		if re := relErrF64(got[i], want[i]); re > logRelTol64 {
			t.Errorf("log10_64[%d](%v) = %v, want %v (relErr %g)", i, src[i], got[i], want[i], re)
		}
	}

	pow64(got, src, 0.35)
	powGo(want, src, 0.35)
	for i := range got {
		if re := relErrF64(got[i], want[i]); re > powRelTol64 {
			t.Errorf("pow64[%d](%v, 0.35) = %v, want %v (relErr %g)", i, src[i], got[i], want[i], re)
		}
	}

	expv := make([]float64, n)
	for i := range expv {
		expv[i] = -1.5 + 0.21*float64(i%17)
	}
	powElem64(got, src, expv)
	powElemGo(want, src, expv)
	for i := range got {
		if re := relErrF64(got[i], want[i]); re > powRelTol64 {
			t.Errorf("powElem64[%d](%v, %v) = %v, want %v (relErr %g)", i, src[i], expv[i], got[i], want[i], re)
		}
	}
}

func TestLogPowInPlace(t *testing.T) {
	src := []float64{1, 2, 4, 8, 16, 32, 0.5, 100}
	a := append([]float64(nil), src...)
	LogInPlace(a)
	for i := range src {
		if re := relErrF64(a[i], math.Log(src[i])); re > logRelTol64 {
			t.Errorf("LogInPlace[%d] = %v (relErr %g)", i, a[i], re)
		}
	}
	b := append([]float64(nil), src...)
	PowInPlace(b, 0.5)
	for i := range src {
		if re := relErrF64(b[i], math.Pow(src[i], 0.5)); re > powRelTol64 {
			t.Errorf("PowInPlace[%d] = %v (relErr %g)", i, b[i], re)
		}
	}
}

func TestLogPowClampsLength(t *testing.T) {
	dst := make([]float64, 3)
	Log(dst, []float64{1, math.E, 10, 100, 1000})
	for i, want := range []float64{0, 1, math.Log(10)} {
		if d := math.Abs(dst[i] - want); d > 1e-12 {
			t.Errorf("Log clamp[%d] = %v want %v", i, dst[i], want)
		}
	}
	short := make([]float64, 2)
	Pow(short, []float64{2, 3, 4}, 2)
	for i, want := range []float64{4, 9} {
		if re := relErrF64(short[i], want); re > powRelTol64 {
			t.Errorf("Pow clamp[%d] = %v want %v", i, short[i], want)
		}
	}
}

func TestLogPowAllocFree(t *testing.T) {
	src := make([]float64, 128)
	for i := range src {
		src[i] = float64(i) + 1
	}
	zero := slices.Clone(src)
	zero[50] = 0
	dst := make([]float64, 128)
	exp := make([]float64, 128)
	for i := range exp {
		exp[i] = 0.5
	}
	cases := []struct {
		name string
		fn   func()
	}{
		{"Log", func() { Log(dst, src) }},
		{"Log2", func() { Log2(dst, src) }},
		{"Log10", func() { Log10(dst, src) }},
		{"Pow", func() { Pow(dst, src, 0.35) }},
		{"PowElem", func() { PowElem(dst, src, exp) }},
		{"Pow, zero base", func() { Pow(dst, zero, 0.35) }},
		{"PowElem, zero base", func() { PowElem(dst, zero, exp) }},
		{"LogInPlace", func() { LogInPlace(dst) }},
		{"PowInPlace", func() { PowInPlace(dst, 2) }},
	}
	for _, c := range cases {
		if a := testing.AllocsPerRun(5, c.fn); a != 0 {
			t.Errorf("%s allocated %v times per run, want 0", c.name, a)
		}
	}
}

func BenchmarkLog(b *testing.B) {
	src := make([]float64, 1024)
	for i := range src {
		src[i] = 1e-3 + float64(i)*0.7
	}
	dst := make([]float64, len(src))
	b.ReportAllocs()
	for b.Loop() {
		Log(dst, src)
	}
}

func BenchmarkPow(b *testing.B) {
	src := make([]float64, 1024)
	for i := range src {
		src[i] = 1e-3 + float64(i)*0.7
	}
	zero := slices.Clone(src)
	zero[500] = 0
	dst, exp := make([]float64, len(src)), slices.Repeat([]float64{0.35}, len(src))
	for _, c := range []struct {
		name string
		fn   func()
	}{
		{"Pow", func() { Pow(dst, src, 0.35) }},
		{"Pow/zero", func() { Pow(dst, zero, 0.35) }},
		{"PowElem", func() { PowElem(dst, src, exp) }},
		{"PowElem/zero", func() { PowElem(dst, zero, exp) }},
	} {
		b.Run(c.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				c.fn()
			}
		})
	}
}
