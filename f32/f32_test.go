package f32

import (
	"fmt"
	"math"
	"testing"

	"github.com/tphakala/simd/cpu"
)

func TestDotProduct(t *testing.T) {
	t.Logf("CPU: %s", cpu.Info())

	tests := []struct {
		name string
		a, b []float32
		want float32
	}{
		{"empty", nil, nil, 0},
		{"single", []float32{2}, []float32{3}, 6},
		{"two", []float32{1, 2}, []float32{3, 4}, 11},
		{"four", []float32{1, 2, 3, 4}, []float32{5, 6, 7, 8}, 70},
		{"eight", []float32{1, 2, 3, 4, 5, 6, 7, 8}, []float32{8, 7, 6, 5, 4, 3, 2, 1}, 120},
		{"nine", []float32{1, 2, 3, 4, 5, 6, 7, 8, 9}, []float32{9, 8, 7, 6, 5, 4, 3, 2, 1}, 165},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := DotProduct(tt.a, tt.b)
			if got != tt.want {
				t.Errorf("DotProduct() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestAdd(t *testing.T) {
	a := []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	b := []float32{10, 9, 8, 7, 6, 5, 4, 3, 2, 1}
	dst := make([]float32, len(a))

	Add(dst, a, b)

	for i := range dst {
		if dst[i] != 11 {
			t.Errorf("Add()[%d] = %v, want 11", i, dst[i])
		}
	}
}

func TestMul(t *testing.T) {
	a := []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	b := []float32{2, 2, 2, 2, 2, 2, 2, 2, 2, 2}
	dst := make([]float32, len(a))

	Mul(dst, a, b)

	for i := range dst {
		want := float32(i+1) * 2
		if dst[i] != want {
			t.Errorf("Mul()[%d] = %v, want %v", i, dst[i], want)
		}
	}
}

func TestSum(t *testing.T) {
	a := make([]float32, 100)
	for i := range a {
		a[i] = float32(i + 1)
	}

	got := Sum(a)
	want := float32(5050)
	if got != want {
		t.Errorf("Sum() = %v, want %v", got, want)
	}
}

func TestMinMax(t *testing.T) {
	a := []float32{5, 2, 8, 1, 9, 3, 7, 4, 6, 10}

	if got := Min(a); got != 1 {
		t.Errorf("Min() = %v, want 1", got)
	}
	if got := Max(a); got != 10 {
		t.Errorf("Max() = %v, want 10", got)
	}
}

func TestAbs(t *testing.T) {
	a := []float32{-1, 2, -3, 4, -5, 6, -7, 8, -9, 10}
	dst := make([]float32, len(a))

	Abs(dst, a)

	for i := range dst {
		want := float32(math.Abs(float64(a[i])))
		if dst[i] != want {
			t.Errorf("Abs()[%d] = %v, want %v", i, dst[i], want)
		}
	}
}

func TestAbs_SpecialValues(t *testing.T) {
	posInf := float32(math.Inf(1))
	negInf := float32(math.Inf(-1))
	nan := float32(math.NaN())
	negZero := math.Float32frombits(1 << 31) // -0

	tests := []struct {
		name string
		in   float32
		want float32
	}{
		{"positive_inf", posInf, posInf},
		{"negative_inf", negInf, posInf},
		{"negative_zero", negZero, 0},
		{"positive_zero", 0, 0},
		{"smallest_normal", math.SmallestNonzeroFloat32, math.SmallestNonzeroFloat32},
		{"neg_smallest_normal", -math.SmallestNonzeroFloat32, math.SmallestNonzeroFloat32},
		{"max_float32", math.MaxFloat32, math.MaxFloat32},
		{"neg_max_float32", -math.MaxFloat32, math.MaxFloat32},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dst := make([]float32, 1)
			Abs(dst, []float32{tt.in})
			if math.Float32bits(dst[0]) != math.Float32bits(tt.want) {
				t.Errorf("Abs(%v) = %v (bits: %08x), want %v (bits: %08x)",
					tt.in, dst[0], math.Float32bits(dst[0]), tt.want, math.Float32bits(tt.want))
			}
		})
	}

	// NaN: abs(NaN) should be NaN (sign bit cleared, but still NaN)
	t.Run("nan", func(t *testing.T) {
		dst := make([]float32, 1)
		Abs(dst, []float32{nan})
		if !math.IsNaN(float64(dst[0])) {
			t.Errorf("Abs(NaN) = %v, want NaN", dst[0])
		}
	})

	// Negative NaN: abs(-NaN) should be NaN
	t.Run("negative_nan", func(t *testing.T) {
		negNaN := math.Float32frombits(math.Float32bits(nan) | (1 << 31))
		dst := make([]float32, 1)
		Abs(dst, []float32{negNaN})
		if !math.IsNaN(float64(dst[0])) {
			t.Errorf("Abs(-NaN) = %v, want NaN", dst[0])
		}
		if math.Signbit(float64(dst[0])) {
			t.Errorf("Abs(-NaN) has sign bit set, want positive NaN")
		}
	})
}

func TestFMA(t *testing.T) {
	a := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	b := []float32{2, 2, 2, 2, 2, 2, 2, 2}
	c := []float32{1, 1, 1, 1, 1, 1, 1, 1}
	dst := make([]float32, len(a))

	FMA(dst, a, b, c)

	for i := range dst {
		want := a[i]*b[i] + c[i]
		if dst[i] != want {
			t.Errorf("FMA()[%d] = %v, want %v", i, dst[i], want)
		}
	}
}

func TestClamp(t *testing.T) {
	a := []float32{-5, -2, 0, 5, 10, 15, 20}
	dst := make([]float32, len(a))

	Clamp(dst, a, 0, 10)

	want := []float32{0, 0, 0, 5, 10, 10, 10}
	for i := range dst {
		if dst[i] != want[i] {
			t.Errorf("Clamp()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}
}

// relErrF32 returns the relative error of got vs want, falling back to
// absolute error when want is near zero (where relative error is unstable).
func relErrF32(got, want float32) float64 {
	diff := math.Abs(float64(got - want))
	if math.Abs(float64(want)) > 1e-6 {
		return diff / math.Abs(float64(want))
	}
	return diff
}

// checkSigmoid32 verifies a single Sigmoid output against the reference. It
// rejects NaN/Inf first: ordered comparisons are always false for NaN, so a
// non-finite result would otherwise slip through every range and accuracy
// check unnoticed.
func checkSigmoid32(t *testing.T, x, got float32, i int) {
	t.Helper()
	if math.IsNaN(float64(got)) || math.IsInf(float64(got), 0) {
		t.Errorf("Sigmoid(%v)[%d] = %v, expected a finite value", x, i, got)
		return
	}
	if got < 0 || got > 1 {
		t.Errorf("Sigmoid(%v)[%d] = %v, expected value in range (0, 1)", x, i, got)
	}
	expected := float32(1.0 / (1.0 + math.Exp(-float64(x))))
	if relErr := relErrF32(got, expected); relErr > 1e-4 {
		t.Errorf("Sigmoid(%v)[%d] = %v, want %v (error: %v)", x, i, got, expected, relErr)
	}
	if x == 0 && math.Abs(float64(got-0.5)) > 0.01 {
		t.Errorf("Sigmoid(0)[%d] = %v, expected ~0.5", i, got)
	}
	if x > 10 && got < 0.99 {
		t.Errorf("Sigmoid(%v)[%d] = %v, expected > 0.99", x, i, got)
	}
	if x < -10 && got > 0.01 {
		t.Errorf("Sigmoid(%v)[%d] = %v, expected < 0.01", x, i, got)
	}
}

func TestSigmoid(t *testing.T) {
	testCases := []struct {
		name string
		src  []float32
	}{
		{"zeros", []float32{0, 0, 0, 0, 0, 0, 0, 0}},
		{"ones", []float32{1, 1, 1, 1, 1, 1, 1, 1}},
		{"negative", []float32{-1, -2, -3, -4, -5, -6, -7, -8}},
		{"positive", []float32{1, 2, 3, 4, 5, 6, 7, 8}},
		{"mixed", []float32{-3, -1, 0, 1, 3, -5, 5, -8}},
		{"large_positive", []float32{10, 20, 30}},
		{"large_negative", []float32{-10, -20, -30}},
		{"nine_elements", []float32{-2, -1, 0, 1, 2, 3, 4, 5, 6}},
		{"seventeen", make([]float32, 17)},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			dst := make([]float32, len(tc.src))

			// Fill seventeen test case with sequential values
			if tc.name == "seventeen" {
				for i := range tc.src {
					tc.src[i] = float32(i - 8)
				}
			}

			// Test Sigmoid
			Sigmoid(dst, tc.src)

			// Verify each result (range, finiteness, accuracy, saturation).
			for i, v := range dst {
				checkSigmoid32(t, tc.src[i], v, i)
			}

			// Test SigmoidInPlace
			src2 := make([]float32, len(tc.src))
			copy(src2, tc.src)
			SigmoidInPlace(src2)

			// Verify in-place results match
			for i, v := range src2 {
				// math.Abs(NaN) > tol is false, so guard against a NaN
				// regression that the difference check would miss.
				if math.IsNaN(float64(v)) || math.Abs(float64(v-dst[i])) > 1e-6 {
					t.Errorf("SigmoidInPlace()[%d] = %v, Sigmoid() = %v, expected same", i, v, dst[i])
				}
			}
		})
	}
}

func TestReLU(t *testing.T) {
	src := []float32{-5, -2, -0.5, 0, 0.5, 2, 5}
	dst := make([]float32, len(src))
	want := []float32{0, 0, 0, 0, 0.5, 2, 5}

	ReLU(dst, src)

	for i := range dst {
		if dst[i] != want[i] {
			t.Errorf("ReLU()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}

	// Test in-place
	src2 := append([]float32(nil), src...)
	ReLUInPlace(src2)
	for i := range src2 {
		if src2[i] != want[i] {
			t.Errorf("ReLUInPlace()[%d] = %v, want %v", i, src2[i], want[i])
		}
	}
}

func TestClampScale(t *testing.T) {
	src := []float32{-5, 0, 5, 10, 15, 20}
	dst := make([]float32, len(src))

	// Clamp to [0, 10] then scale by 0.1
	ClampScale(dst, src, 0, 10, 0.1)

	// Expected: (clamp(x, 0, 10) - 0) * 0.1
	want := []float32{0, 0, 0.5, 1.0, 1.0, 1.0}
	for i := range dst {
		if math.Abs(float64(dst[i]-want[i])) > 1e-6 {
			t.Errorf("ClampScale()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}
}

func TestTanh(t *testing.T) {
	// Test cases with various input ranges including extreme values that trigger clamping
	testCases := []struct {
		name string
		src  []float32
	}{
		{"zeros", []float32{0, 0, 0, 0, 0, 0, 0, 0}},
		{"ones", []float32{1, 1, 1, 1, 1, 1, 1, 1}},
		{"negative", []float32{-1, -2, -3, -4, -5, -6, -7, -8}},
		{"positive", []float32{1, 2, 3, 4, 5, 6, 7, 8}},
		{"mixed", []float32{-3, -1, 0, 1, 3, -5, 5, -8}},
		// Extreme values that MUST trigger clamping (clamp range is ±20 for 2x)
		// These values test the FMIN/FMAX instructions
		{"extreme_positive", []float32{15, 20, 50, 100}},
		{"extreme_negative", []float32{-15, -20, -50, -100}},
		{"extreme_mixed", []float32{-100, -50, -20, -10, 0, 10, 20, 50, 100}},
		// Various sizes to test NEON vectorized path and scalar remainder
		{"size_1", []float32{2.5}},
		{"size_3", []float32{-1, 0, 1}},
		{"size_4", []float32{-2, -1, 1, 2}},    // exact NEON width for f32
		{"size_5", []float32{-2, -1, 0, 1, 2}}, // NEON + 1 scalar
		{"size_7", []float32{-3, -2, -1, 0, 1, 2, 3}},
		{"size_9", []float32{-4, -3, -2, -1, 0, 1, 2, 3, 4}},
		{"size_17", make([]float32, 17)},
	}

	// Fill size_17 with values including extremes
	for i := range 17 {
		testCases[len(testCases)-1].src[i] = float32(i-8) * 10 // -80 to +80
	}

	const epsilon = 1e-5 // Acceptable relative error for f32

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			dst := make([]float32, len(tc.src))
			Tanh(dst, tc.src)

			for i, v := range dst {
				// Reject NaN/Inf explicitly: ordered comparisons below are
				// always false for NaN, so a NaN result would otherwise slip
				// through both the range and accuracy checks unnoticed.
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Errorf("Tanh(%v)[%d] = %v, expected a finite value", tc.src[i], i, v)
					continue
				}

				// Verify results are in valid range [-1, 1]
				if v < -1 || v > 1 {
					t.Errorf("Tanh(%v)[%d] = %v, expected value in range [-1, 1]", tc.src[i], i, v)
				}

				// Verify accuracy against math.Tanh
				expected := float32(math.Tanh(float64(tc.src[i])))
				if relErr := relErrF32(v, expected); relErr > epsilon {
					t.Errorf("Tanh(%v)[%d] = %v, want %v (error: %v)", tc.src[i], i, v, expected, relErr)
				}
			}
		})
	}

	// Test in-place operation
	t.Run("in_place", func(t *testing.T) {
		src := []float32{-100, -50, -10, -1, 0, 1, 10, 50, 100}
		dst := make([]float32, len(src))
		Tanh(dst, src)

		inPlace := make([]float32, len(src))
		copy(inPlace, src)
		TanhInPlace(inPlace)

		for i := range dst {
			// math.Abs(NaN) > tol is false, so guard against a NaN regression
			// that the difference check would miss.
			if math.IsNaN(float64(inPlace[i])) || math.Abs(float64(dst[i]-inPlace[i])) > 1e-6 {
				t.Errorf("TanhInPlace()[%d] = %v, Tanh() = %v, expected same", i, inPlace[i], dst[i])
			}
		}
	})
}

// TestTanhAccuracy bounds the relative error of Tanh from the smallest nonzero value to past the clamp and for
// an infinity, and checks that no result is outside [-1, 1] and that a zero keeps its sign.
func TestTanhAccuracy(t *testing.T) {
	const minExp, maxExp, steps = -149, 5, 100 // steps per power of two
	src := make([]float32, 0, 4+2*steps*(maxExp-minExp))
	src = append(src, 0, float32(math.Copysign(0, -1)), float32(math.Inf(1)), float32(math.Inf(-1)))
	for i := range steps * (maxExp - minExp) {
		x := float32(math.Exp2(minExp + float64(i)/steps))
		src = append(src, x, -x)
	}
	dst := make([]float32, len(src))
	Tanh(dst, src)

	for i, x := range src {
		got, want := float64(dst[i]), math.Tanh(float64(x))
		if x == 0 {
			if !bitsEqF32(dst[i], x) {
				t.Errorf("Tanh(%v) = %v, want %v", x, got, want)
			}
			continue
		}
		if relErr := math.Abs(got/want - 1); !(relErr <= 1.5e-6) || math.Abs(got) > 1 { // a NaN fails too
			t.Fatalf("Tanh(%v) = %v, want %v (relErr %v)", x, got, want, relErr)
		}
	}
}

func TestExp(t *testing.T) {
	src := []float32{-2, -1, 0, 1, 2}
	dst := make([]float32, len(src))

	Exp(dst, src)

	// Verify exp(0) = 1
	if math.Abs(float64(dst[2]-1.0)) > 0.01 {
		t.Errorf("Exp(0) = %v, want ~1.0", dst[2])
	}

	// Verify exp is positive
	for i, v := range dst {
		if v <= 0 {
			t.Errorf("Exp()[%d] = %v, expected positive value", i, v)
		}
	}

	// Test in-place
	src2 := append([]float32(nil), src...)
	ExpInPlace(src2)
	for i := range src2 {
		if math.Abs(float64(src2[i]-dst[i])) > 0.01 {
			t.Errorf("ExpInPlace()[%d] = %v, Exp() = %v, expected similar", i, src2[i], dst[i])
		}
	}
}

// TestExpAccuracy checks Exp against math.Exp across the full clamp range,
// exercising both the SIMD body (len >= 8) and the scalar remainder. The
// reference mirrors the pure-Go fallback semantics: inputs are clamped to
// [-88, 88], large-positive results saturate at exp(88), and large-negative
// inputs underflow to 0.
func TestExpAccuracy(t *testing.T) {
	src := []float32{
		-90, -88, -50, -20, -10, -5, -2, -1,
		-0.5, 0, 0.5, 1, 2, 5, 10, 50,
		88, 90, 3.3, -3.3, 7.7, // 21 elements: 2 SIMD blocks + 5 remainder
	}
	dst := make([]float32, len(src))
	Exp(dst, src)

	for i, x := range src {
		got := dst[i]
		if math.IsNaN(float64(got)) || got < 0 {
			t.Errorf("Exp(%v)[%d] = %v, expected a finite non-negative value", x, i, got)
			continue
		}
		var want float32
		switch {
		case x > 88:
			want = float32(math.Exp(88))
		case x < -88:
			want = 0
		default:
			want = float32(math.Exp(float64(x)))
		}
		if relErr := relErrF32(got, want); relErr > 1e-4 {
			t.Errorf("Exp(%v)[%d] = %v, want %v (relErr %v)", x, i, got, want, relErr)
		}
	}
}

// TestNaNGivesNaN checks that a NaN gives a NaN in every lane of a vector and in the loop for single
// elements, and that no other element becomes one.
func TestNaNGivesNaN(t *testing.T) {
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for _, f := range []struct {
			name string
			fn   func(dst, src []float32)
		}{
			{"Sigmoid", Sigmoid}, {"Tanh", Tanh}, {"Exp", Exp}, {"ReLU", ReLU},
			{"Clamp", func(dst, src []float32) { Clamp(dst, src, -1, 1) }},
			{"ClampScale", func(dst, src []float32) { ClampScale(dst, src, -1, 1, 2) }},
			{"Log10Floored", func(dst, src []float32) { Log10Floored(dst, src, 1e-3) }},
		} {
			for n := 1; n <= 17; n++ { // one AVX-512 block and one element more
				for at := range n {
					src, dst := make([]float32, n), make([]float32, n)
					src[at] = float32(math.NaN())
					f.fn(dst, src)
					for i, got := range dst {
						if (got != got) != (i == at) {
							t.Errorf("%s: n=%d, NaN at %d: element %d = %v", f.name, n, at, i, got)
						}
					}
				}
			}
		}
	})
}

// TestExpLengths runs Exp over every length from 1 to 33 so the scalar
// remainder loop is exercised with 1, 2 and 3 trailing elements (the NEON
// body consumes 4 at a time). This guards against remainder-loop bugs that a
// single trailing element would miss, e.g. clobbering hoisted clamp constants.
func TestExpLengths(t *testing.T) {
	for n := 1; n <= 33; n++ {
		src := make([]float32, n)
		dst := make([]float32, n)
		for i := range src {
			// Distinct, non-trivial values across the loop body and remainder.
			src[i] = float32(-6.0 + 0.7*float64(i))
		}
		Exp(dst, src)
		for i, x := range src {
			want := float32(math.Exp(float64(x)))
			if relErr := relErrF32(dst[i], want); relErr > 1e-4 {
				t.Errorf("len=%d Exp(%v)[%d] = %v, want %v (relErr %v)", n, x, i, dst[i], want, relErr)
			}
		}
	}
}

// Benchmarks

func BenchmarkDotProduct_100(b *testing.B) {
	benchmarkDotProduct32(b, 100)
}

func BenchmarkDotProduct_1000(b *testing.B) {
	benchmarkDotProduct32(b, 1000)
}

func BenchmarkDotProduct_10000(b *testing.B) {
	benchmarkDotProduct32(b, 10000)
}

func benchmarkDotProduct32(b *testing.B, n int) {
	b.Helper()
	a := make([]float32, n)
	x := make([]float32, n)
	for i := range a {
		a[i] = float32(i)
		x[i] = float32(n - i)
	}

	b.ResetTimer()
	b.SetBytes(int64(n * 4 * 2))

	var result float32
	for i := 0; i < b.N; i++ {
		result = DotProduct(a, x)
	}
	_ = result
}

func BenchmarkAdd_1000(b *testing.B) {
	a := make([]float32, 1000)
	c := make([]float32, 1000)
	dst := make([]float32, 1000)

	b.SetBytes(1000 * 4 * 3)

	for b.Loop() {
		Add(dst, a, c)
	}
}

func BenchmarkMul_1000(b *testing.B) {
	a := make([]float32, 1000)
	c := make([]float32, 1000)
	dst := make([]float32, 1000)

	b.SetBytes(1000 * 4 * 3)

	for b.Loop() {
		Mul(dst, a, c)
	}
}

func BenchmarkFMA_1000(b *testing.B) {
	a := make([]float32, 1000)
	c := make([]float32, 1000)
	d := make([]float32, 1000)
	dst := make([]float32, 1000)

	b.SetBytes(1000 * 4 * 4)

	for b.Loop() {
		FMA(dst, a, c, d)
	}
}

// Tests for DotProductBatch

func TestDotProductBatch(t *testing.T) {
	tests := []struct {
		name string
		rows [][]float32
		vec  []float32
		want []float32
	}{
		{"empty", nil, nil, nil},
		{"single row", [][]float32{{1, 2, 3}}, []float32{1, 1, 1}, []float32{6}},
		{"two rows", [][]float32{{1, 2}, {3, 4}}, []float32{1, 2}, []float32{5, 11}},
		{"polyphase", [][]float32{{1, 0, 1, 0}, {0, 1, 0, 1}}, []float32{1, 2, 3, 4}, []float32{4, 6}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if len(tt.rows) == 0 {
				return
			}
			results := make([]float32, len(tt.rows))
			DotProductBatch(results, tt.rows, tt.vec)
			for i, want := range tt.want {
				if results[i] != want {
					t.Errorf("DotProductBatch()[%d] = %v, want %v", i, results[i], want)
				}
			}
		})
	}
}

// Tests for ConvolveValid

func TestConvolveValid(t *testing.T) {
	tests := []struct {
		name   string
		signal []float32
		kernel []float32
		want   []float32
	}{
		{"empty kernel", []float32{1, 2, 3}, nil, nil},
		{"kernel longer", []float32{1, 2}, []float32{1, 2, 3}, nil},
		{"single output", []float32{1, 2, 3}, []float32{1, 1, 1}, []float32{6}},
		{"two outputs", []float32{1, 2, 3, 4}, []float32{1, 1, 1}, []float32{6, 9}},
		{"identity", []float32{1, 2, 3, 4, 5}, []float32{1}, []float32{1, 2, 3, 4, 5}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if len(tt.kernel) == 0 || len(tt.signal) < len(tt.kernel) {
				return
			}
			validLen := len(tt.signal) - len(tt.kernel) + 1
			dst := make([]float32, validLen)
			ConvolveValid(dst, tt.signal, tt.kernel)
			for i, want := range tt.want {
				if dst[i] != want {
					t.Errorf("ConvolveValid()[%d] = %v, want %v", i, dst[i], want)
				}
			}
		})
	}
}

// Tests for AccumulateAdd

func TestAccumulateAdd(t *testing.T) {
	tests := []struct {
		name   string
		dst    []float32
		src    []float32
		offset int
		want   []float32
	}{
		{
			"basic",
			[]float32{1, 2, 3, 4, 5},
			[]float32{10, 20},
			1,
			[]float32{1, 12, 23, 4, 5},
		},
		{
			"at start",
			[]float32{1, 2, 3, 4},
			[]float32{10, 20, 30},
			0,
			[]float32{11, 22, 33, 4},
		},
		{
			"at end",
			[]float32{1, 2, 3, 4},
			[]float32{10, 20},
			2,
			[]float32{1, 2, 13, 24},
		},
		{
			"empty src",
			[]float32{1, 2, 3},
			[]float32{},
			0,
			[]float32{1, 2, 3},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dst := make([]float32, len(tt.dst))
			copy(dst, tt.dst)
			AccumulateAdd(dst, tt.src, tt.offset)
			for i := range dst {
				if dst[i] != tt.want[i] {
					t.Errorf("AccumulateAdd()[%d] = %v, want %v", i, dst[i], tt.want[i])
				}
			}
		})
	}
}

func TestAccumulateAdd_Panics(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Errorf("Expected panic for negative offset")
		}
	}()
	dst := make([]float32, 5)
	src := []float32{1, 2}
	AccumulateAdd(dst, src, -1)
}

func TestAccumulateAdd_PanicsOverflow(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Errorf("Expected panic for overflow")
		}
	}()
	dst := make([]float32, 5)
	src := []float32{1, 2, 3}
	AccumulateAdd(dst, src, 4) // 4+3 > 5
}

// Benchmarks for new functions

func BenchmarkDotProductBatch_2x241(b *testing.B) {
	rows := make([][]float32, 2)
	for i := range rows {
		rows[i] = make([]float32, 241)
		for j := range rows[i] {
			rows[i][j] = float32(j + 1)
		}
	}
	vec := make([]float32, 241)
	for i := range vec {
		vec[i] = float32(i + 1)
	}
	results := make([]float32, 2)

	b.SetBytes(2 * 241 * 4 * 2)

	for b.Loop() {
		DotProductBatch(results, rows, vec)
	}
}

func BenchmarkConvolveValid_1000x64(b *testing.B) {
	signal := make([]float32, 1000)
	kernel := make([]float32, 64)
	for i := range signal {
		signal[i] = float32(i)
	}
	for i := range kernel {
		kernel[i] = 1.0 / 64.0
	}
	validLen := len(signal) - len(kernel) + 1
	dst := make([]float32, validLen)

	b.SetBytes(int64(validLen * 64 * 4 * 2))

	for b.Loop() {
		ConvolveValid(dst, signal, kernel)
	}
}

func BenchmarkAccumulateAdd_1000(b *testing.B) {
	dst := make([]float32, 1000)
	src := make([]float32, 500)
	for i := range src {
		src[i] = float32(i)
	}

	b.SetBytes(500 * 4 * 2) // read src, read+write dst

	for b.Loop() {
		// Reset dst for consistent benchmark
		for i := range dst {
			dst[i] = float32(i)
		}
		AccumulateAdd(dst, src, 250)
	}
}

// Tests for Interleave2 and Deinterleave2

func TestInterleave2(t *testing.T) {
	tests := []struct {
		name string
		a    []float32
		b    []float32
		want []float32
	}{
		{"single", []float32{1}, []float32{2}, []float32{1, 2}},
		{"two", []float32{1, 3}, []float32{2, 4}, []float32{1, 2, 3, 4}},
		{"four", []float32{1, 3, 5, 7}, []float32{2, 4, 6, 8}, []float32{1, 2, 3, 4, 5, 6, 7, 8}},
		{"eight", []float32{1, 3, 5, 7, 9, 11, 13, 15}, []float32{2, 4, 6, 8, 10, 12, 14, 16},
			[]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dst := make([]float32, len(tt.a)*2)
			Interleave2(dst, tt.a, tt.b)
			for i, want := range tt.want {
				if dst[i] != want {
					t.Errorf("Interleave2()[%d] = %v, want %v", i, dst[i], want)
				}
			}
		})
	}
}

func TestInterleave2_Large(t *testing.T) {
	sizes := []int{8, 16, 17, 100, 1024, 1025}
	for _, n := range sizes {
		a := make([]float32, n)
		b := make([]float32, n)
		for i := range a {
			a[i] = float32(i * 2)
			b[i] = float32(i*2 + 1)
		}

		dst := make([]float32, n*2)
		Interleave2(dst, a, b)

		for i := range n {
			if dst[i*2] != a[i] {
				t.Errorf("size=%d: Interleave2()[%d] = %v, want %v", n, i*2, dst[i*2], a[i])
			}
			if dst[i*2+1] != b[i] {
				t.Errorf("size=%d: Interleave2()[%d] = %v, want %v", n, i*2+1, dst[i*2+1], b[i])
			}
		}
	}
}

func TestDeinterleave2(t *testing.T) {
	tests := []struct {
		name  string
		src   []float32
		wantA []float32
		wantB []float32
	}{
		{"single", []float32{1, 2}, []float32{1}, []float32{2}},
		{"two", []float32{1, 2, 3, 4}, []float32{1, 3}, []float32{2, 4}},
		{"four", []float32{1, 2, 3, 4, 5, 6, 7, 8}, []float32{1, 3, 5, 7}, []float32{2, 4, 6, 8}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			n := len(tt.src) / 2
			a := make([]float32, n)
			b := make([]float32, n)
			Deinterleave2(a, b, tt.src)
			for i, want := range tt.wantA {
				if a[i] != want {
					t.Errorf("Deinterleave2() a[%d] = %v, want %v", i, a[i], want)
				}
			}
			for i, want := range tt.wantB {
				if b[i] != want {
					t.Errorf("Deinterleave2() b[%d] = %v, want %v", i, b[i], want)
				}
			}
		})
	}
}

func TestDeinterleave2_Large(t *testing.T) {
	sizes := []int{8, 16, 17, 100, 1024, 1025}
	for _, n := range sizes {
		src := make([]float32, n*2)
		for i := range src {
			src[i] = float32(i)
		}

		a := make([]float32, n)
		b := make([]float32, n)
		Deinterleave2(a, b, src)

		for i := range n {
			wantA := float32(i * 2)
			wantB := float32(i*2 + 1)
			if a[i] != wantA {
				t.Errorf("size=%d: Deinterleave2() a[%d] = %v, want %v", n, i, a[i], wantA)
			}
			if b[i] != wantB {
				t.Errorf("size=%d: Deinterleave2() b[%d] = %v, want %v", n, i, b[i], wantB)
			}
		}
	}
}

func TestInterleaveDeinterleaveRoundTrip(t *testing.T) {
	sizes := []int{1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 100}
	for _, n := range sizes {
		a := make([]float32, n)
		b := make([]float32, n)
		for i := range a {
			a[i] = float32(i)
			b[i] = float32(i + 1000)
		}

		interleaved := make([]float32, n*2)
		Interleave2(interleaved, a, b)

		aOut := make([]float32, n)
		bOut := make([]float32, n)
		Deinterleave2(aOut, bOut, interleaved)

		for i := range n {
			if aOut[i] != a[i] {
				t.Errorf("size=%d: round-trip a[%d] = %v, want %v", n, i, aOut[i], a[i])
			}
			if bOut[i] != b[i] {
				t.Errorf("size=%d: round-trip b[%d] = %v, want %v", n, i, bOut[i], b[i])
			}
		}
	}
}

func TestConvolveValidMulti(t *testing.T) {
	tests := []struct {
		name    string
		signal  []float32
		kernels [][]float32
		want    [][]float32
	}{
		{
			"two_kernels_simple",
			[]float32{1, 2, 3, 4, 5},
			[][]float32{{1, 1}, {1, -1}},
			[][]float32{{3, 5, 7, 9}, {-1, -1, -1, -1}},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			kLen := len(tt.kernels[0])
			validLen := len(tt.signal) - kLen + 1
			dsts := make([][]float32, len(tt.kernels))
			for i := range dsts {
				dsts[i] = make([]float32, validLen)
			}

			ConvolveValidMulti(dsts, tt.signal, tt.kernels)

			for k, want := range tt.want {
				for i, v := range want {
					if dsts[k][i] != v {
						t.Errorf("ConvolveValidMulti() dsts[%d][%d] = %v, want %v", k, i, dsts[k][i], v)
					}
				}
			}
		})
	}
}

func BenchmarkInterleave2_1000(b *testing.B) {
	a := make([]float32, 1000)
	c := make([]float32, 1000)
	dst := make([]float32, 2000)
	for i := range a {
		a[i] = float32(i)
		c[i] = float32(i + 1000)
	}

	b.SetBytes(1000 * 4 * 3)

	for b.Loop() {
		Interleave2(dst, a, c)
	}
}

func BenchmarkDeinterleave2_1000(b *testing.B) {
	src := make([]float32, 2000)
	a := make([]float32, 1000)
	c := make([]float32, 1000)
	for i := range src {
		src[i] = float32(i)
	}

	b.SetBytes(1000 * 4 * 3)

	for b.Loop() {
		Deinterleave2(a, c, src)
	}
}

// Tests for new functions

func TestSqrt(t *testing.T) {
	a := []float32{0, 1, 4, 9, 16, 25, 36, 49, 64, 81}
	dst := make([]float32, len(a))
	want := []float32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}

	Sqrt(dst, a)

	for i := range dst {
		if math.Abs(float64(dst[i]-want[i])) > 1e-6 {
			t.Errorf("Sqrt()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}
}

func TestSqrt_Large(t *testing.T) {
	sizes := []int{7, 8, 9, 15, 16, 17, 100}
	for _, n := range sizes {
		a := make([]float32, n)
		dst := make([]float32, n)
		for i := range a {
			a[i] = float32(i * i)
		}

		Sqrt(dst, a)

		for i := range dst {
			want := float32(i)
			if math.Abs(float64(dst[i]-want)) > 1e-5 {
				t.Errorf("size=%d: Sqrt()[%d] = %v, want %v", n, i, dst[i], want)
			}
		}
	}
}

func TestReciprocal(t *testing.T) {
	a := []float32{1, 2, 4, 5, 8, 10, 20, 25}
	dst := make([]float32, len(a))
	want := []float32{1, 0.5, 0.25, 0.2, 0.125, 0.1, 0.05, 0.04}

	Reciprocal(dst, a)

	for i := range dst {
		if math.Abs(float64(dst[i]-want[i])) > 1e-6 {
			t.Errorf("Reciprocal()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}
}

func TestReciprocal_Large(t *testing.T) {
	sizes := []int{7, 8, 9, 15, 16, 17, 100}
	for _, n := range sizes {
		a := make([]float32, n)
		dst := make([]float32, n)
		for i := range a {
			a[i] = float32(i + 1)
		}

		Reciprocal(dst, a)

		for i := range dst {
			want := 1.0 / float32(i+1)
			if math.Abs(float64(dst[i]-want)) > 1e-5 {
				t.Errorf("size=%d: Reciprocal()[%d] = %v, want %v", n, i, dst[i], want)
			}
		}
	}
}

func TestMinIdx(t *testing.T) {
	tests := []struct {
		name string
		a    []float32
		want int
	}{
		{"empty", nil, -1},
		{"single", []float32{5}, 0},
		{"first", []float32{1, 2, 3, 4, 5}, 0},
		{"last", []float32{5, 4, 3, 2, 1}, 4},
		{"middle", []float32{5, 2, 1, 3, 4}, 2},
		{"large", []float32{5, 2, 8, 1, 9, 3, 7, 4, 6, 10}, 3},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := MinIdx(tt.a)
			if got != tt.want {
				t.Errorf("MinIdx() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestMaxIdx(t *testing.T) {
	tests := []struct {
		name string
		a    []float32
		want int
	}{
		{"empty", nil, -1},
		{"single", []float32{5}, 0},
		{"first", []float32{5, 4, 3, 2, 1}, 0},
		{"last", []float32{1, 2, 3, 4, 5}, 4},
		{"middle", []float32{1, 2, 5, 3, 4}, 2},
		{"large", []float32{5, 2, 8, 1, 9, 3, 7, 4, 6, 10}, 9},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := MaxIdx(tt.a)
			if got != tt.want {
				t.Errorf("MaxIdx() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestAddScaled(t *testing.T) {
	dst := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	s := []float32{1, 1, 1, 1, 1, 1, 1, 1}
	alpha := float32(2.0)
	want := []float32{3, 4, 5, 6, 7, 8, 9, 10}

	AddScaled(dst, alpha, s)

	for i := range dst {
		if dst[i] != want[i] {
			t.Errorf("AddScaled()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}
}

func TestAddScaled_Large(t *testing.T) {
	sizes := []int{7, 8, 9, 15, 16, 17, 100}
	for _, n := range sizes {
		dst := make([]float32, n)
		s := make([]float32, n)
		for i := range dst {
			dst[i] = float32(i)
			s[i] = 1.0
		}
		alpha := float32(3.0)

		AddScaled(dst, alpha, s)

		for i := range dst {
			want := float32(i) + 3.0
			if dst[i] != want {
				t.Errorf("size=%d: AddScaled()[%d] = %v, want %v", n, i, dst[i], want)
			}
		}
	}
}

func TestCumulativeSum(t *testing.T) {
	a := []float32{1, 2, 3, 4, 5}
	dst := make([]float32, len(a))
	want := []float32{1, 3, 6, 10, 15}

	CumulativeSum(dst, a)

	for i := range dst {
		if dst[i] != want[i] {
			t.Errorf("CumulativeSum()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}
}

func TestNormalize(t *testing.T) {
	a := []float32{3, 4}
	dst := make([]float32, len(a))

	Normalize(dst, a)

	// Magnitude of (3,4) is 5, so normalized is (0.6, 0.8)
	want := []float32{0.6, 0.8}
	for i := range dst {
		if math.Abs(float64(dst[i]-want[i])) > 1e-6 {
			t.Errorf("Normalize()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}
}

func TestNormalize_ZeroVector(t *testing.T) {
	a := []float32{0, 0, 0}
	dst := make([]float32, len(a))

	Normalize(dst, a)

	// Zero vector should be unchanged
	for i := range dst {
		if dst[i] != 0 {
			t.Errorf("Normalize() of zero vector [%d] = %v, want 0", i, dst[i])
		}
	}
}

func TestMean(t *testing.T) {
	a := []float32{1, 2, 3, 4, 5}
	want := float32(3.0)

	got := Mean(a)
	if got != want {
		t.Errorf("Mean() = %v, want %v", got, want)
	}
}

func TestVariance(t *testing.T) {
	a := []float32{2, 4, 4, 4, 5, 5, 7, 9}
	// Mean = 5, Variance = ((2-5)^2 + (4-5)^2*3 + (5-5)^2*2 + (7-5)^2 + (9-5)^2) / 8 = 4
	want := float32(4.0)

	got := Variance(a)
	if math.Abs(float64(got-want)) > 1e-5 {
		t.Errorf("Variance() = %v, want %v", got, want)
	}
}

func TestStdDev(t *testing.T) {
	a := []float32{2, 4, 4, 4, 5, 5, 7, 9}
	want := float32(2.0)

	got := StdDev(a)
	if math.Abs(float64(got-want)) > 1e-5 {
		t.Errorf("StdDev() = %v, want %v", got, want)
	}
}

// Benchmarks for new functions

func BenchmarkSqrt_1000(b *testing.B) {
	a := make([]float32, 1000)
	dst := make([]float32, 1000)
	for i := range a {
		a[i] = float32(i + 1)
	}

	b.SetBytes(1000 * 4 * 2)

	for b.Loop() {
		Sqrt(dst, a)
	}
}

func BenchmarkReciprocal_1000(b *testing.B) {
	a := make([]float32, 1000)
	dst := make([]float32, 1000)
	for i := range a {
		a[i] = float32(i + 1)
	}

	b.SetBytes(1000 * 4 * 2)

	for b.Loop() {
		Reciprocal(dst, a)
	}
}

func BenchmarkMinIdx_1000(b *testing.B) {
	a := make([]float32, 1000)
	for i := range a {
		a[i] = float32(i)
	}
	a[500] = -1 // minimum in middle

	b.SetBytes(1000 * 4)

	var idx int
	for b.Loop() {
		idx = MinIdx(a)
	}
	_ = idx
}

// BenchmarkAddScaled sweeps sizes rather than pinning one. The old single row
// was n = 1000, which is 0 mod 8 and 0 mod 16, so it never executed the kernel's
// scalar tail and a per-call cost could not be separated from a per-element one
// (#204). 1001 is the ragged partner; 64 and 4096 bracket the cache behaviour.
func BenchmarkAddScaled(b *testing.B) {
	for _, n := range []int{64, 1000, 1001, 4096} {
		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			dst := make([]float32, n)
			s := make([]float32, n)
			for i := range dst {
				dst[i] = float32(i)
				s[i] = 1.0
			}

			b.SetBytes(int64(n * 4 * 3)) // read dst, read s, write dst

			for b.Loop() {
				AddScaled(dst, 2.0, s)
			}
		})
	}
}

func BenchmarkNormalize_1000(b *testing.B) {
	a := make([]float32, 1000)
	dst := make([]float32, 1000)
	for i := range a {
		a[i] = float32(i + 1)
	}

	b.SetBytes(1000 * 4 * 2)

	for b.Loop() {
		Normalize(dst, a)
	}
}

func BenchmarkCumulativeSum_1000(b *testing.B) {
	a := make([]float32, 1000)
	dst := make([]float32, 1000)
	for i := range a {
		a[i] = float32(i + 1)
	}

	b.SetBytes(1000 * 4 * 2)

	for b.Loop() {
		CumulativeSum(dst, a)
	}
}

func BenchmarkMean_1000(b *testing.B) {
	a := make([]float32, 1000)
	for i := range a {
		a[i] = float32(i + 1)
	}

	b.SetBytes(1000 * 4)

	var result float32
	for b.Loop() {
		result = Mean(a)
	}
	_ = result
}

func BenchmarkVariance_1000(b *testing.B) {
	a := make([]float32, 1000)
	for i := range a {
		a[i] = float32(i + 1)
	}

	b.SetBytes(1000 * 4)

	var result float32
	for b.Loop() {
		result = Variance(a)
	}
	_ = result
}

func BenchmarkStdDev_1000(b *testing.B) {
	a := make([]float32, 1000)
	for i := range a {
		a[i] = float32(i + 1)
	}

	b.SetBytes(1000 * 4)

	var result float32
	for b.Loop() {
		result = StdDev(a)
	}
	_ = result
}

func TestEuclideanDistance(t *testing.T) {
	tests := []struct {
		name string
		a, b []float32
		want float32
	}{
		{"empty", nil, nil, 0},
		{"same", []float32{1, 2, 3}, []float32{1, 2, 3}, 0},
		{"2d", []float32{0, 0}, []float32{3, 4}, 5},                              // 3-4-5 triangle
		{"3d", []float32{1, 2, 3}, []float32{4, 6, 8}, float32(math.Sqrt(50))},   // sqrt(9+16+25)
		{"negative", []float32{-1, -2}, []float32{1, 2}, float32(math.Sqrt(20))}, // sqrt(4+16)
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := EuclideanDistance(tt.a, tt.b)
			if math.Abs(float64(got-tt.want)) > 1e-5 {
				t.Errorf("EuclideanDistance() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestEuclideanDistance_Large(t *testing.T) {
	n := 1000
	a := make([]float32, n)
	b := make([]float32, n)
	for i := range a {
		a[i] = float32(i)
		b[i] = float32(i + 1) // diff = 1 for each element
	}

	got := EuclideanDistance(a, b)
	// Each element differs by 1, so sum of squares = n, distance = sqrt(n)
	want := float32(math.Sqrt(float64(n)))
	if math.Abs(float64(got-want)) > 1e-3 {
		t.Errorf("EuclideanDistance large = %v, want %v", got, want)
	}
}

func BenchmarkEuclideanDistance_1000(b *testing.B) {
	a := make([]float32, 1000)
	v := make([]float32, 1000)
	for i := range a {
		a[i] = float32(i)
		v[i] = float32(i + 1)
	}

	b.SetBytes(1000 * 4 * 2)

	var result float32
	for b.Loop() {
		result = EuclideanDistance(a, v)
	}
	_ = result
}

// Edge case tests for empty slices and early returns

func TestInterleave2_Empty(_ *testing.T) {
	var a, b, dst []float32
	Interleave2(dst, a, b)
}

func TestDeinterleave2_Empty(_ *testing.T) {
	var a, b, src []float32
	Deinterleave2(a, b, src)
}

func TestConvolveValidMulti_Empty(_ *testing.T) {
	signal := []float32{1, 2, 3, 4, 5}
	var kernels [][]float32
	var dsts [][]float32
	ConvolveValidMulti(dsts, signal, kernels)
}

func TestConvolveValidMulti_KernelLongerThanSignal(_ *testing.T) {
	signal := []float32{1, 2}
	kernels := [][]float32{{1, 2, 3, 4}}
	dsts := [][]float32{make([]float32, 0)}
	ConvolveValidMulti(dsts, signal, kernels)
}

func TestConvolveValidMulti_MismatchedKernelLengths(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Errorf("Expected panic for mismatched kernel lengths")
		}
	}()
	signal := []float32{1, 2, 3, 4, 5}
	kernels := [][]float32{{1, 1}, {1, 1, 1}}
	dsts := [][]float32{make([]float32, 4), make([]float32, 3)}
	ConvolveValidMulti(dsts, signal, kernels)
}

func TestSqrt_Empty(_ *testing.T) {
	var a, dst []float32
	Sqrt(dst, a)
}

func TestReciprocal_Empty(_ *testing.T) {
	var a, dst []float32
	Reciprocal(dst, a)
}

func TestAddScaled_Empty(_ *testing.T) {
	var dst, s []float32
	AddScaled(dst, 2.0, s)
}

func TestCumulativeSum_Empty(_ *testing.T) {
	var a, dst []float32
	CumulativeSum(dst, a)
}

func TestNormalize_Empty(_ *testing.T) {
	var a, dst []float32
	Normalize(dst, a)
}

func TestMean_Empty(t *testing.T) {
	var a []float32
	got := Mean(a)
	if got != 0 {
		t.Errorf("Mean(empty) = %v, want 0", got)
	}
}

func TestVariance_Empty(t *testing.T) {
	var a []float32
	got := Variance(a)
	if got != 0 {
		t.Errorf("Variance(empty) = %v, want 0", got)
	}
}

func TestVariance_Single(t *testing.T) {
	a := []float32{5}
	got := Variance(a)
	if got != 0 {
		t.Errorf("Variance(single) = %v, want 0", got)
	}
}

func TestConvolveValidMulti_SmallDst(t *testing.T) {
	// Test when dst is smaller than validLen
	signal := []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	kernels := [][]float32{{1, 1}, {1, -1}}
	// validLen would be 9, but we provide smaller dst
	dsts := [][]float32{make([]float32, 3), make([]float32, 3)}

	ConvolveValidMulti(dsts, signal, kernels)

	// Should only fill first 3 elements
	if len(dsts[0]) != 3 {
		t.Errorf("dst[0] length = %d, want 3", len(dsts[0]))
	}
	// Verify values: {1,1} kernel gives sums
	want0 := []float32{3, 5, 7}
	for i, v := range want0 {
		if dsts[0][i] != v {
			t.Errorf("dsts[0][%d] = %v, want %v", i, dsts[0][i], v)
		}
	}
}

func TestConvolveValidMulti_ZeroLengthDst(_ *testing.T) {
	signal := []float32{1, 2, 3, 4, 5}
	kernels := [][]float32{{1, 1}, {1, -1}}
	dsts := [][]float32{make([]float32, 0), make([]float32, 0)}
	ConvolveValidMulti(dsts, signal, kernels)
}

func TestConvolveValidMulti_FewerDstsThanKernels(_ *testing.T) {
	signal := []float32{1, 2, 3, 4, 5}
	kernels := [][]float32{{1, 1}, {1, -1}}
	dsts := [][]float32{make([]float32, 4)}
	ConvolveValidMulti(dsts, signal, kernels)
}

// Tests for CubicInterpDot

// cubicInterpDotRef32 is a reference implementation for testing
func cubicInterpDotRef32(hist, a, b, c, d []float32, x float32) float32 {
	var sum float32
	for i := range hist {
		coef := a[i] + x*(b[i]+x*(c[i]+x*d[i]))
		sum += hist[i] * coef
	}
	return sum
}

func TestCubicInterpDot(t *testing.T) {
	t.Logf("CPU: %s", cpu.Info())

	tests := []struct {
		name string
		n    int
		x    float32
	}{
		{"empty", 0, 0.5},
		{"single", 1, 0.5},
		{"two", 2, 0.5},
		{"three", 3, 0.5},
		{"four", 4, 0.5},          // NEON vector width
		{"five", 5, 0.5},          // NEON + scalar remainder
		{"seven", 7, 0.5},         // Below AVX threshold
		{"eight", 8, 0.5},         // AVX vector width
		{"nine", 9, 0.5},          // AVX + scalar remainder
		{"fifteen", 15, 0.5},      // Below 2x AVX
		{"sixteen", 16, 0.5},      // 2x AVX / AVX-512 vector width
		{"seventeen", 17, 0.5},    // 2x AVX + scalar remainder
		{"thirty_two", 32, 0.5},   // 2x AVX-512
		{"thirty_three", 33, 0.5}, // 2x AVX-512 + remainder
		{"x=0", 16, 0.0},          // Edge case: x=0 means only a[] matters
		{"x=0.999", 16, 0.999},    // Near boundary
		{"x=1", 16, 1.0},          // Edge case
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.n == 0 {
				got := CubicInterpDot(nil, nil, nil, nil, nil, tt.x)
				if got != 0 {
					t.Errorf("CubicInterpDot(empty) = %v, want 0", got)
				}
				return
			}

			hist := make([]float32, tt.n)
			a := make([]float32, tt.n)
			b := make([]float32, tt.n)
			c := make([]float32, tt.n)
			d := make([]float32, tt.n)

			for i := range tt.n {
				hist[i] = float32(i+1) * 0.1
				a[i] = float32(i) * 0.5
				b[i] = float32(i) * 0.3
				c[i] = float32(i) * 0.2
				d[i] = float32(i) * 0.1
			}

			got := CubicInterpDot(hist, a, b, c, d, tt.x)
			want := cubicInterpDotRef32(hist, a, b, c, d, tt.x)

			// Use relative tolerance for floating point comparison
			tol := float32(1e-5)
			if want != 0 {
				tol = float32(math.Abs(float64(want)) * 1e-5)
			}
			if math.Abs(float64(got-want)) > float64(tol) {
				t.Errorf("CubicInterpDot() = %v, want %v, diff = %v", got, want, got-want)
			}
		})
	}
}

func TestCubicInterpDot_Large(t *testing.T) {
	// Test with various sizes typical for audio resampling
	sizes := []int{32, 64, 100, 241, 1000}

	for _, n := range sizes {
		hist := make([]float32, n)
		a := make([]float32, n)
		b := make([]float32, n)
		c := make([]float32, n)
		d := make([]float32, n)

		for i := range n {
			hist[i] = float32(i+1) * 0.01
			a[i] = float32(i) * 0.1
			b[i] = float32(i) * 0.05
			c[i] = float32(i) * 0.02
			d[i] = float32(i) * 0.01
		}

		x := float32(0.75)
		got := CubicInterpDot(hist, a, b, c, d, x)
		want := cubicInterpDotRef32(hist, a, b, c, d, x)

		// Use relative tolerance (float32 has less precision)
		tol := float32(math.Abs(float64(want)) * 1e-4)
		if math.Abs(float64(got-want)) > float64(tol) {
			t.Errorf("CubicInterpDot(n=%d) = %v, want %v, diff = %v", n, got, want, got-want)
		}
	}
}

func TestCubicInterpDot_DifferentLengths(t *testing.T) {
	// Test with slices of different lengths - should use minimum
	hist := []float32{1, 2, 3, 4, 5}
	a := []float32{1, 1, 1, 1, 1, 1, 1}
	b := []float32{0.5, 0.5, 0.5}
	c := []float32{0.1, 0.1, 0.1, 0.1}
	d := []float32{0.01, 0.01, 0.01, 0.01, 0.01, 0.01}

	// Minimum length is 3 (from b)
	n := 3
	x := float32(0.5)
	got := CubicInterpDot(hist, a, b, c, d, x)
	want := cubicInterpDotRef32(hist[:n], a[:n], b[:n], c[:n], d[:n], x)

	if math.Abs(float64(got-want)) > 1e-6 {
		t.Errorf("CubicInterpDot(different lengths) = %v, want %v", got, want)
	}
}

func TestCubicInterpDotUnsafe(t *testing.T) {
	n := 16
	hist := make([]float32, n)
	a := make([]float32, n)
	b := make([]float32, n)
	c := make([]float32, n)
	d := make([]float32, n)

	for i := range n {
		hist[i] = float32(i+1) * 0.1
		a[i] = float32(i) * 0.5
		b[i] = float32(i) * 0.3
		c[i] = float32(i) * 0.2
		d[i] = float32(i) * 0.1
	}

	x := float32(0.5)
	got := CubicInterpDotUnsafe(hist, a, b, c, d, x)
	want := cubicInterpDotRef32(hist, a, b, c, d, x)

	if math.Abs(float64(got-want)) > 1e-5 {
		t.Errorf("CubicInterpDotUnsafe() = %v, want %v", got, want)
	}
}

func BenchmarkCubicInterpDot_64(b *testing.B) {
	benchmarkCubicInterpDot32(b, 64)
}

func BenchmarkCubicInterpDot_241(b *testing.B) {
	benchmarkCubicInterpDot32(b, 241)
}

func BenchmarkCubicInterpDot_1000(b *testing.B) {
	benchmarkCubicInterpDot32(b, 1000)
}

func benchmarkCubicInterpDot32(b *testing.B, n int) {
	b.Helper()
	hist := make([]float32, n)
	a := make([]float32, n)
	coefB := make([]float32, n)
	c := make([]float32, n)
	d := make([]float32, n)

	for i := range n {
		hist[i] = float32(i+1) * 0.01
		a[i] = float32(i) * 0.1
		coefB[i] = float32(i) * 0.05
		c[i] = float32(i) * 0.02
		d[i] = float32(i) * 0.01
	}

	x := float32(0.75)
	b.ResetTimer()
	b.SetBytes(int64(n * 4 * 5)) // 5 slices of float32

	var result float32
	for i := 0; i < b.N; i++ {
		result = CubicInterpDot(hist, a, coefB, c, d, x)
	}
	_ = result
}

// =============================================================================
// Int32ToFloat32Scale Tests
// =============================================================================

func TestInt32ToFloat32Scale(t *testing.T) {
	testCases := []struct {
		name  string
		src   []int32
		scale float32
	}{
		{"empty", nil, 1.0},
		{"single", []int32{32767}, 1.0 / 32768.0},
		{"four", []int32{-32768, -16384, 0, 32767}, 1.0 / 32768.0},
		{"eight", []int32{-32768, -16384, -8192, 0, 8192, 16384, 32767, -1}, 1.0 / 32768.0},
		{"nine", []int32{-32768, -16384, -8192, 0, 8192, 16384, 32767, -1, 100}, 1.0 / 32768.0},
		{"sixteen", make([]int32, 16), 1.0 / 32768.0},
		{"seventeen", make([]int32, 17), 1.0 / 32768.0},
		{"audio_16bit", []int32{-32768, 0, 32767, -16384, 16384, -8192, 8192, 0}, 1.0 / 32768.0},
		{"audio_32bit", []int32{-2147483648, 0, 2147483647, -1073741824, 1073741824}, 1.0 / 2147483648.0},
	}

	// Initialize test data for sized test cases
	for i := range testCases {
		if testCases[i].name == "sixteen" || testCases[i].name == "seventeen" {
			for j := range testCases[i].src {
				testCases[i].src[j] = int32((j - len(testCases[i].src)/2) * 1000)
			}
		}
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			if len(tc.src) == 0 {
				dst := make([]float32, 0)
				Int32ToFloat32Scale(dst, tc.src, tc.scale)
				return
			}

			dst := make([]float32, len(tc.src))
			Int32ToFloat32Scale(dst, tc.src, tc.scale)

			// Verify results
			for i, v := range dst {
				want := float32(tc.src[i]) * tc.scale
				if math.Abs(float64(v-want)) > 1e-6 {
					t.Errorf("Int32ToFloat32Scale()[%d] = %v, want %v", i, v, want)
				}
			}
		})
	}
}

func TestInt32ToFloat32Scale_Large(t *testing.T) {
	// Test with large array that exercises SIMD paths
	sizes := []int{100, 1000, 10000}

	for _, size := range sizes {
		t.Run(fmt.Sprintf("size_%d", size), func(t *testing.T) {
			src := make([]int32, size)
			dst := make([]float32, size)
			scale := float32(1.0 / 32768.0)

			// Fill with test data
			for i := range src {
				src[i] = int32((i%65536 - 32768) * 2)
			}

			Int32ToFloat32Scale(dst, src, scale)

			// Verify results
			for i := range dst {
				want := float32(src[i]) * scale
				if math.Abs(float64(dst[i]-want)) > 1e-5 {
					t.Errorf("Int32ToFloat32Scale()[%d] = %v, want %v", i, dst[i], want)
				}
			}
		})
	}
}

func TestInt32ToFloat32Scale_AudioConversion(t *testing.T) {
	// Test realistic audio conversion scenarios

	t.Run("16bit_audio", func(t *testing.T) {
		// 16-bit signed audio: range [-32768, 32767]
		src := []int32{-32768, -16384, -8192, 0, 8192, 16384, 32767}
		dst := make([]float32, len(src))
		scale := float32(1.0 / 32768.0)

		Int32ToFloat32Scale(dst, src, scale)

		// Verify conversion
		expected := []float32{-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.999969482} // 32767/32768
		for i := range dst {
			if math.Abs(float64(dst[i]-expected[i])) > 1e-5 {
				t.Errorf("16bit[%d]: got %v, want %v", i, dst[i], expected[i])
			}
		}
	})

	t.Run("32bit_audio", func(t *testing.T) {
		// 32-bit signed audio: range [-2147483648, 2147483647]
		src := []int32{-2147483648, 0, 2147483647}
		dst := make([]float32, len(src))
		scale := float32(1.0 / 2147483648.0)

		Int32ToFloat32Scale(dst, src, scale)

		// Verify conversion
		if dst[0] != -1.0 {
			t.Errorf("32bit min: got %v, want -1.0", dst[0])
		}
		if dst[1] != 0.0 {
			t.Errorf("32bit zero: got %v, want 0.0", dst[1])
		}
		// 2147483647/2147483648 ≈ 0.999999999534
		if math.Abs(float64(dst[2]-0.9999999995)) > 1e-6 {
			t.Errorf("32bit max: got %v, want ~0.9999999995", dst[2])
		}
	})
}

func TestInt32ToFloat32ScaleUnsafe(t *testing.T) {
	src := []int32{-32768, 0, 32767, -16384, 16384, -8192, 8192, 0}
	dst := make([]float32, len(src))
	scale := float32(1.0 / 32768.0)

	Int32ToFloat32ScaleUnsafe(dst, src, scale)

	for i := range dst {
		want := float32(src[i]) * scale
		if math.Abs(float64(dst[i]-want)) > 1e-6 {
			t.Errorf("Int32ToFloat32ScaleUnsafe()[%d] = %v, want %v", i, dst[i], want)
		}
	}
}

// =============================================================================
// Int16ToFloat32Scale Tests
// =============================================================================

// int16ToFloat32ScaleRef is the scalar reference: dst[i] = float32(src[i]) * scale.
// int16 values are exactly representable in float32, so a single multiply with
// the same rounding as the SIMD paths makes results bit-identical.
// int16Ramp builds an n-element int16 ramp spanning negative and positive values
// so sized test cases exercise full SIMD blocks plus a scalar remainder.
func int16Ramp(n int) []int16 {
	s := make([]int16, n)
	for i := range s {
		s[i] = int16((i - n/2) * 1000)
	}
	return s
}

// float32Ramp builds an n-element float32 ramp roughly in [-1, 1).
func float32Ramp(n int) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = float32(i-n/2) / float32(n/2+1)
	}
	return s
}

func int16ToFloat32ScaleRef(dst []float32, src []int16, scale float32) {
	n := min(len(dst), len(src))
	for i := range n {
		dst[i] = float32(src[i]) * scale
	}
}

func TestInt16ToFloat32Scale(t *testing.T) {
	testCases := []struct {
		name  string
		src   []int16
		scale float32
	}{
		{"empty", nil, 1.0},
		{"single", []int16{32767}, 1.0 / 32768.0},
		{"four", []int16{-32768, -16384, 0, 32767}, 1.0 / 32768.0},
		{"seven", []int16{-32768, -16384, -8192, 0, 8192, 16384, 32767}, 1.0 / 32768.0},
		{"eight", []int16{-32768, -16384, -8192, 0, 8192, 16384, 32767, -1}, 1.0 / 32768.0},
		{"nine", []int16{-32768, -16384, -8192, 0, 8192, 16384, 32767, -1, 100}, 1.0 / 32768.0},
		{"block16", int16Ramp(16), 1.0 / 32768.0},
		{"block17", int16Ramp(17), 1.0 / 32768.0},
		{"boundaries", []int16{-32768, -1, 0, 1, 32767}, 1.0 / 32768.0},
		{"unit_scale", []int16{-32768, -100, 0, 100, 32767}, 1.0},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			dst := make([]float32, len(tc.src))
			Int16ToFloat32Scale(dst, tc.src, tc.scale)

			want := make([]float32, len(tc.src))
			int16ToFloat32ScaleRef(want, tc.src, tc.scale)

			for i := range dst {
				if dst[i] != want[i] {
					t.Errorf("Int16ToFloat32Scale()[%d] = %v, want %v (src=%d)", i, dst[i], want[i], tc.src[i])
				}
			}
		})
	}
}

func TestInt16ToFloat32Scale_Large(t *testing.T) {
	for _, size := range []int{63, 100, 1000, 10000} {
		t.Run(fmt.Sprintf("size_%d", size), func(t *testing.T) {
			src := make([]int16, size)
			for i := range src {
				src[i] = int16(i%65536 - 32768)
			}
			dst := make([]float32, size)
			want := make([]float32, size)
			scale := float32(1.0 / 32768.0)

			Int16ToFloat32Scale(dst, src, scale)
			int16ToFloat32ScaleRef(want, src, scale)

			for i := range dst {
				if dst[i] != want[i] {
					t.Fatalf("Int16ToFloat32Scale()[%d] = %v, want %v", i, dst[i], want[i])
				}
			}
		})
	}
}

func TestInt16ToFloat32Scale_LengthMismatch(t *testing.T) {
	src := []int16{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	scale := float32(1.0 / 32768.0)

	// dst shorter than src: only len(dst) processed.
	dst := make([]float32, 6)
	Int16ToFloat32Scale(dst, src, scale)
	for i := range dst {
		if want := float32(src[i]) * scale; dst[i] != want {
			t.Errorf("short dst [%d] = %v, want %v", i, dst[i], want)
		}
	}

	// src shorter than dst: only len(src) written, tail untouched.
	dst2 := make([]float32, 12)
	for i := range dst2 {
		dst2[i] = -999
	}
	Int16ToFloat32Scale(dst2, src, scale)
	for i := range src {
		if want := float32(src[i]) * scale; dst2[i] != want {
			t.Errorf("short src [%d] = %v, want %v", i, dst2[i], want)
		}
	}
	for i := len(src); i < len(dst2); i++ {
		if dst2[i] != -999 {
			t.Errorf("tail [%d] was modified: %v", i, dst2[i])
		}
	}
}

func TestInt16ToFloat32ScaleUnsafe(t *testing.T) {
	src := []int16{-32768, 0, 32767, -16384, 16384, -8192, 8192, 0, 1}
	dst := make([]float32, len(src))
	scale := float32(1.0 / 32768.0)

	Int16ToFloat32ScaleUnsafe(dst, src, scale)

	for i := range dst {
		if want := float32(src[i]) * scale; dst[i] != want {
			t.Errorf("Int16ToFloat32ScaleUnsafe()[%d] = %v, want %v", i, dst[i], want)
		}
	}
}

// =============================================================================
// Float32ToInt16Scale Tests
// =============================================================================

// float32ToInt16ScaleRef is the canonical scalar reference that defines the
// semantics every backend (Go fallback, AVX2, NEON) must match bit-for-bit:
//
//	dst[i] = clamp(roundTiesToEven(src[i]*scale), -32768, 32767)
//
// with NaN -> 0, +Inf -> 32767, -Inf -> -32768. These are exactly the results
// of ARM64 FCVTNS + SQXTN.
func float32ToInt16ScaleRef(dst []int16, src []float32, scale float32) {
	n := min(len(dst), len(src))
	for i := range n {
		v := src[i] * scale
		switch {
		case v != v: // NaN
			dst[i] = 0
		case v >= math.MaxInt16: // includes +Inf
			dst[i] = math.MaxInt16
		case v <= math.MinInt16: // includes -Inf
			dst[i] = math.MinInt16
		default:
			dst[i] = int16(math.RoundToEven(float64(v)))
		}
	}
}

func TestFloat32ToInt16Scale(t *testing.T) {
	inf := float32(math.Inf(1))
	nan := float32(math.NaN())
	testCases := []struct {
		name  string
		src   []float32
		scale float32
	}{
		{"empty", nil, 32767.0},
		{"single", []float32{0.5}, 32767.0},
		{"four", []float32{-1.0, -0.5, 0.0, 1.0}, 32767.0},
		{"eight", []float32{-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 0.999}, 32767.0},
		{"nine", []float32{-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 0.999, -0.001}, 32767.0},
		{"block16", float32Ramp(16), 32767.0},
		{"block17", float32Ramp(17), 32767.0},
		// Out-of-range inputs must clamp, not wrap.
		{"overrange", []float32{2.0, -2.0, 1.5, -1.5, 100.0, -100.0, 5e9, -5e9}, 32767.0},
		// Infinities and NaN.
		{"inf_nan", []float32{inf, -inf, nan, 0.5, -0.5, nan, inf, -inf}, 32767.0},
		// Rounding ties-to-even around .5 boundaries (scale 1.0 so src == product).
		{"ties", []float32{0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, -3.5}, 1.0},
		// Exact integer products.
		{"exact", []float32{-32768, -16384, 0, 16384, 32767}, 1.0},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			dst := make([]int16, len(tc.src))
			Float32ToInt16Scale(dst, tc.src, tc.scale)

			want := make([]int16, len(tc.src))
			float32ToInt16ScaleRef(want, tc.src, tc.scale)

			for i := range dst {
				if dst[i] != want[i] {
					t.Errorf("Float32ToInt16Scale()[%d] = %d, want %d (src=%g, prod=%g)",
						i, dst[i], want[i], tc.src[i], tc.src[i]*tc.scale)
				}
			}
		})
	}
}

func TestFloat32ToInt16Scale_Boundaries(t *testing.T) {
	// scale = 32767: -1.0 -> -32767, +1.0 -> +32767 (the documented PCM16 output).
	src := []float32{-1.0, 1.0, 0.0}
	dst := make([]int16, len(src))
	Float32ToInt16Scale(dst, src, 32767.0)
	wantVals := []int16{-32767, 32767, 0}
	for i := range dst {
		if dst[i] != wantVals[i] {
			t.Errorf("[%d] = %d, want %d", i, dst[i], wantVals[i])
		}
	}
}

func TestFloat32ToInt16Scale_NaNInfClamp(t *testing.T) {
	inf := float32(math.Inf(1))
	src := []float32{float32(math.NaN()), inf, -inf, 2.0, -2.0}
	dst := make([]int16, len(src))
	Float32ToInt16Scale(dst, src, 32767.0)
	want := []int16{0, 32767, -32768, 32767, -32768}
	for i := range dst {
		if dst[i] != want[i] {
			t.Errorf("[%d] (src=%g) = %d, want %d", i, src[i], dst[i], want[i])
		}
	}
}

func TestFloat32ToInt16Scale_Large(t *testing.T) {
	for _, size := range []int{63, 100, 1000, 10000} {
		t.Run(fmt.Sprintf("size_%d", size), func(t *testing.T) {
			src := make([]float32, size)
			for i := range src {
				// Sweep [-1.2, 1.2) so some values clamp.
				src[i] = float32(i%2400-1200) / 1000.0
			}
			dst := make([]int16, size)
			want := make([]int16, size)
			Float32ToInt16Scale(dst, src, 32767.0)
			float32ToInt16ScaleRef(want, src, 32767.0)
			for i := range dst {
				if dst[i] != want[i] {
					t.Fatalf("[%d] (src=%g) = %d, want %d", i, src[i], dst[i], want[i])
				}
			}
		})
	}
}

func TestFloat32ToInt16Scale_RoundTrip(t *testing.T) {
	// int16 -> float32 -> int16 must come back within 1 LSB.
	src16 := make([]int16, 0, 65536)
	for v := -32768; v <= 32767; v++ {
		src16 = append(src16, int16(v))
	}
	f := make([]float32, len(src16))
	Int16ToFloat32Scale(f, src16, 1.0/32768.0)
	back := make([]int16, len(src16))
	Float32ToInt16Scale(back, f, 32767.0)
	for i := range src16 {
		d := int(back[i]) - int(src16[i])
		if d < -1 || d > 1 {
			t.Fatalf("round-trip [%d]: %d -> %g -> %d (diff %d)", i, src16[i], f[i], back[i], d)
		}
	}
}

func TestFloat32ToInt16Scale_LengthMismatch(t *testing.T) {
	src := []float32{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0}
	scale := float32(32767.0)

	dst := make([]int16, 6)
	Float32ToInt16Scale(dst, src, scale)
	want := make([]int16, 6)
	float32ToInt16ScaleRef(want, src, scale)
	for i := range dst {
		if dst[i] != want[i] {
			t.Errorf("short dst [%d] = %d, want %d", i, dst[i], want[i])
		}
	}

	dst2 := make([]int16, 12)
	for i := range dst2 {
		dst2[i] = -999
	}
	Float32ToInt16Scale(dst2, src, scale)
	want2 := make([]int16, len(src))
	float32ToInt16ScaleRef(want2, src, scale)
	for i := range src {
		if dst2[i] != want2[i] {
			t.Errorf("short src [%d] = %d, want %d", i, dst2[i], want2[i])
		}
	}
	for i := len(src); i < len(dst2); i++ {
		if dst2[i] != -999 {
			t.Errorf("tail [%d] modified: %d", i, dst2[i])
		}
	}
}

func TestFloat32ToInt16ScaleUnsafe(t *testing.T) {
	src := []float32{-1.0, -0.5, 0.0, 0.5, 1.0, 2.0, -2.0, 0.25, -0.25}
	dst := make([]int16, len(src))
	scale := float32(32767.0)
	Float32ToInt16ScaleUnsafe(dst, src, scale)
	want := make([]int16, len(src))
	float32ToInt16ScaleRef(want, src, scale)
	for i := range dst {
		if dst[i] != want[i] {
			t.Errorf("Float32ToInt16ScaleUnsafe()[%d] = %d, want %d", i, dst[i], want[i])
		}
	}
}

// TestPCM16Conversion_AllocFree asserts the PCM16 conversion primitives operate
// purely on caller-provided buffers (the zero-alloc streaming contract).
func TestPCM16Conversion_AllocFree(t *testing.T) {
	i16 := make([]int16, 1024)
	f := make([]float32, 1024)
	for i := range i16 {
		i16[i] = int16(i%65536 - 32768)
		f[i] = float32(i%2400-1200) / 1000.0
	}
	cases := []struct {
		name string
		fn   func()
	}{
		{"Int16ToFloat32Scale", func() { Int16ToFloat32Scale(f, i16, 1.0/32768.0) }},
		{"Int16ToFloat32ScaleUnsafe", func() { Int16ToFloat32ScaleUnsafe(f, i16, 1.0/32768.0) }},
		{"Float32ToInt16Scale", func() { Float32ToInt16Scale(i16, f, 32767.0) }},
		{"Float32ToInt16ScaleUnsafe", func() { Float32ToInt16ScaleUnsafe(i16, f, 32767.0) }},
	}
	for _, c := range cases {
		if a := testing.AllocsPerRun(50, c.fn); a != 0 {
			t.Errorf("%s allocated %v times per run, want 0", c.name, a)
		}
	}
}

// =============================================================================
// Split-Format Complex Operations Tests
// =============================================================================

// mulComplexRef computes complex multiplication using reference implementation
func mulComplexRef(dstRe, dstIm, aRe, aIm, bRe, bIm []float32) {
	for i := range dstRe {
		dstRe[i] = aRe[i]*bRe[i] - aIm[i]*bIm[i]
		dstIm[i] = aRe[i]*bIm[i] + aIm[i]*bRe[i]
	}
}

// mulConjComplexRef computes multiply-by-conjugate using reference implementation
func mulConjComplexRef(dstRe, dstIm, aRe, aIm, bRe, bIm []float32) {
	for i := range dstRe {
		dstRe[i] = aRe[i]*bRe[i] + aIm[i]*bIm[i]
		dstIm[i] = aIm[i]*bRe[i] - aRe[i]*bIm[i]
	}
}

// absSqComplexRef computes magnitude squared using reference implementation
func absSqComplexRef(dst, aRe, aIm []float32) {
	for i := range dst {
		dst[i] = aRe[i]*aRe[i] + aIm[i]*aIm[i]
	}
}

// complexMulTestCase defines a test case for complex multiplication operations
type complexMulTestCase struct {
	name    string
	fn      func(dstRe, dstIm, aRe, aIm, bRe, bIm []float32)
	emptyFn func()
	ref     func(dstRe, dstIm, aRe, aIm, bRe, bIm []float32)
}

func TestMulComplex(t *testing.T) {
	testComplexMul(t, complexMulTestCase{
		name:    "MulComplex",
		fn:      MulComplex,
		emptyFn: func() { MulComplex(nil, nil, nil, nil, nil, nil) },
		ref:     mulComplexRef,
	})
}

func TestMulConjComplex(t *testing.T) {
	testComplexMul(t, complexMulTestCase{
		name:    "MulConjComplex",
		fn:      MulConjComplex,
		emptyFn: func() { MulConjComplex(nil, nil, nil, nil, nil, nil) },
		ref:     mulConjComplexRef,
	})
}

func testComplexMul(t *testing.T, tc complexMulTestCase) {
	t.Helper()
	sizes := []int{0, 1, 4, 8, 9, 16, 1000}

	for _, n := range sizes {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			if n == 0 {
				tc.emptyFn()
				return
			}

			aRe, aIm := make([]float32, n), make([]float32, n)
			bRe, bIm := make([]float32, n), make([]float32, n)
			dstRe, dstIm := make([]float32, n), make([]float32, n)
			wantRe, wantIm := make([]float32, n), make([]float32, n)

			for i := range n {
				aRe[i], aIm[i] = float32(i+1)*0.1, float32(i+2)*0.2
				bRe[i], bIm[i] = float32(i+3)*0.3, float32(i+4)*0.4
			}

			tc.fn(dstRe, dstIm, aRe, aIm, bRe, bIm)
			tc.ref(wantRe, wantIm, aRe, aIm, bRe, bIm)

			for i := range n {
				reErr := math.Abs(float64(dstRe[i]-wantRe[i])) / (math.Abs(float64(wantRe[i])) + 1e-10)
				imErr := math.Abs(float64(dstIm[i]-wantIm[i])) / (math.Abs(float64(wantIm[i])) + 1e-10)
				if reErr > 1e-6 {
					t.Errorf("Re[%d] = %v, want %v (relErr=%v)", i, dstRe[i], wantRe[i], reErr)
				}
				if imErr > 1e-6 {
					t.Errorf("Im[%d] = %v, want %v (relErr=%v)", i, dstIm[i], wantIm[i], imErr)
				}
			}
		})
	}
}

func TestAbsSqComplex(t *testing.T) {
	testCases := []struct {
		name string
		n    int
	}{
		{"empty", 0},
		{"single", 1},
		{"four", 4},
		{"eight", 8},
		{"nine", 9},
		{"sixteen", 16},
		{"large", 1000},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.n == 0 {
				AbsSqComplex(nil, nil, nil)
				return
			}

			aRe := make([]float32, tc.n)
			aIm := make([]float32, tc.n)
			dst := make([]float32, tc.n)
			want := make([]float32, tc.n)

			for i := range tc.n {
				aRe[i] = float32(i+1) * 0.1
				aIm[i] = float32(i+2) * 0.2
			}

			AbsSqComplex(dst, aRe, aIm)
			absSqComplexRef(want, aRe, aIm)

			for i := range tc.n {
				// Use relative tolerance (1e-6) for FMA vs separate mul+add precision differences
				relErr := math.Abs(float64(dst[i]-want[i])) / (math.Abs(float64(want[i])) + 1e-10)
				if relErr > 1e-6 {
					t.Errorf("AbsSqComplex()[%d] = %v, want %v (relErr=%v)", i, dst[i], want[i], relErr)
				}
			}
		})
	}
}

func TestMulComplex_KnownValues(t *testing.T) {
	// Test with known complex multiplication results
	// (1 + 2i) * (3 + 4i) = (1*3 - 2*4) + (1*4 + 2*3)i = -5 + 10i
	aRe := []float32{1}
	aIm := []float32{2}
	bRe := []float32{3}
	bIm := []float32{4}
	dstRe := make([]float32, 1)
	dstIm := make([]float32, 1)

	MulComplex(dstRe, dstIm, aRe, aIm, bRe, bIm)

	if dstRe[0] != -5 {
		t.Errorf("MulComplex() Re = %v, want -5", dstRe[0])
	}
	if dstIm[0] != 10 {
		t.Errorf("MulComplex() Im = %v, want 10", dstIm[0])
	}
}

func TestMulConjComplex_KnownValues(t *testing.T) {
	// Test with known complex conjugate multiplication results
	// (1 + 2i) * conj(3 + 4i) = (1 + 2i) * (3 - 4i)
	// = (1*3 + 2*4) + (2*3 - 1*4)i = 11 + 2i
	aRe := []float32{1}
	aIm := []float32{2}
	bRe := []float32{3}
	bIm := []float32{4}
	dstRe := make([]float32, 1)
	dstIm := make([]float32, 1)

	MulConjComplex(dstRe, dstIm, aRe, aIm, bRe, bIm)

	if dstRe[0] != 11 {
		t.Errorf("MulConjComplex() Re = %v, want 11", dstRe[0])
	}
	if dstIm[0] != 2 {
		t.Errorf("MulConjComplex() Im = %v, want 2", dstIm[0])
	}
}

func TestAbsSqComplex_KnownValues(t *testing.T) {
	// |3 + 4i|^2 = 3^2 + 4^2 = 25
	aRe := []float32{3}
	aIm := []float32{4}
	dst := make([]float32, 1)

	AbsSqComplex(dst, aRe, aIm)

	if dst[0] != 25 {
		t.Errorf("AbsSqComplex() = %v, want 25", dst[0])
	}
}

// =============================================================================
// Split-Format Complex Benchmarks
// =============================================================================

func BenchmarkMulComplex(b *testing.B) {
	sizes := []int{64, 256, 1024, 4096}

	for _, n := range sizes {
		b.Run(fmt.Sprintf("SIMD_%d", n), func(b *testing.B) {
			aRe := make([]float32, n)
			aIm := make([]float32, n)
			bRe := make([]float32, n)
			bIm := make([]float32, n)
			dstRe := make([]float32, n)
			dstIm := make([]float32, n)

			for i := range n {
				aRe[i] = float32(i) * 0.1
				aIm[i] = float32(i) * 0.2
				bRe[i] = float32(i) * 0.3
				bIm[i] = float32(i) * 0.4
			}

			b.ResetTimer()
			b.SetBytes(int64(n * 4 * 6)) // 6 slices of float32

			for i := 0; i < b.N; i++ {
				MulComplex(dstRe, dstIm, aRe, aIm, bRe, bIm)
			}
		})

		b.Run(fmt.Sprintf("Go_%d", n), func(b *testing.B) {
			aRe := make([]float32, n)
			aIm := make([]float32, n)
			bRe := make([]float32, n)
			bIm := make([]float32, n)
			dstRe := make([]float32, n)
			dstIm := make([]float32, n)

			for i := range n {
				aRe[i] = float32(i) * 0.1
				aIm[i] = float32(i) * 0.2
				bRe[i] = float32(i) * 0.3
				bIm[i] = float32(i) * 0.4
			}

			b.ResetTimer()
			b.SetBytes(int64(n * 4 * 6))

			for i := 0; i < b.N; i++ {
				mulComplex32Go(dstRe, dstIm, aRe, aIm, bRe, bIm)
			}
		})
	}
}

func BenchmarkAbsSqComplex(b *testing.B) {
	sizes := []int{64, 256, 1024, 4096}

	for _, n := range sizes {
		b.Run(fmt.Sprintf("SIMD_%d", n), func(b *testing.B) {
			aRe := make([]float32, n)
			aIm := make([]float32, n)
			dst := make([]float32, n)

			for i := range n {
				aRe[i] = float32(i) * 0.1
				aIm[i] = float32(i) * 0.2
			}

			b.ResetTimer()
			b.SetBytes(int64(n * 4 * 3)) // 3 slices of float32

			for i := 0; i < b.N; i++ {
				AbsSqComplex(dst, aRe, aIm)
			}
		})

		b.Run(fmt.Sprintf("Go_%d", n), func(b *testing.B) {
			aRe := make([]float32, n)
			aIm := make([]float32, n)
			dst := make([]float32, n)

			for i := range n {
				aRe[i] = float32(i) * 0.1
				aIm[i] = float32(i) * 0.2
			}

			b.ResetTimer()
			b.SetBytes(int64(n * 4 * 3))

			for i := 0; i < b.N; i++ {
				absSqComplex32Go(dst, aRe, aIm)
			}
		})
	}
}

// =============================================================================
// FFT BUTTERFLY SIMULATION TESTS
// These tests specifically target bugs that manifest in FFT butterfly operations
// =============================================================================

// complexMulSIMDvsGoHelper tests SIMD vs Go implementations for complex multiplication.
func complexMulSIMDvsGoHelper(t *testing.T, sizes []int,
	simdFn func(dstRe, dstIm, aRe, aIm, bRe, bIm []float32),
	goFn func(dstRe, dstIm, aRe, aIm, bRe, bIm []float32),
) {
	t.Helper()
	for _, n := range sizes {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			aRe, aIm := make([]float32, n), make([]float32, n)
			bRe, bIm := make([]float32, n), make([]float32, n)

			for i := range n {
				angle := 2 * math.Pi * float64(i) / float64(n)
				aRe[i] = float32(math.Cos(angle))
				aIm[i] = float32(math.Sin(angle))
				bRe[i] = float32(math.Cos(2 * angle))
				bIm[i] = float32(math.Sin(2 * angle))
			}

			simdRe, simdIm := make([]float32, n), make([]float32, n)
			simdFn(simdRe, simdIm, aRe, aIm, bRe, bIm)

			goRe, goIm := make([]float32, n), make([]float32, n)
			goFn(goRe, goIm, aRe, aIm, bRe, bIm)

			for i := range n {
				reErr := math.Abs(float64(simdRe[i] - goRe[i]))
				imErr := math.Abs(float64(simdIm[i] - goIm[i]))
				if reErr > 1e-6 {
					t.Errorf("Re[%d]: SIMD=%v, Go=%v, diff=%v", i, simdRe[i], goRe[i], reErr)
				}
				if imErr > 1e-6 {
					t.Errorf("Im[%d]: SIMD=%v, Go=%v, diff=%v", i, simdIm[i], goIm[i], imErr)
				}
			}
		})
	}
}

// TestMulComplex_SIMDvsGo explicitly compares SIMD and pure Go implementations
// to identify bugs that only appear in the SIMD path.
func TestMulComplex_SIMDvsGo(t *testing.T) {
	sizes := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 63, 64, 65, 128, 256, 512, 1024}
	complexMulSIMDvsGoHelper(t, sizes, MulComplex, mulComplex32Go)
}

// TestMulComplex_FFTButterflyPattern simulates the exact access pattern used in
// FFT butterfly operations to identify bugs in strided twiddle factor application.
func TestMulComplex_FFTButterflyPattern(t *testing.T) {
	// Simulate FFT sizes
	fftSizes := []int{8, 16, 32, 64, 128, 256, 512, 1024}

	for _, fftSize := range fftSizes {
		t.Run(fmt.Sprintf("fft=%d", fftSize), func(t *testing.T) {
			// Precompute twiddle factors like an FFT would
			twRe := make([]float32, fftSize/2)
			twIm := make([]float32, fftSize/2)
			for k := range fftSize / 2 {
				angle := -2 * math.Pi * float64(k) / float64(fftSize)
				twRe[k] = float32(math.Cos(angle))
				twIm[k] = float32(math.Sin(angle))
			}

			// Simulate butterfly at different stages
			for stage := 0; (1 << stage) < fftSize; stage++ {
				halfSize := 1 << stage
				fullSize := halfSize * 2
				twStep := fftSize / fullSize

				t.Run(fmt.Sprintf("stage=%d", stage), func(t *testing.T) {
					// Create sample data and butterfly data
					dataRe := make([]float32, halfSize)
					dataIm := make([]float32, halfSize)

					// Gather twiddle factors with stride (this is where bugs can occur)
					gatheredTwRe := make([]float32, halfSize)
					gatheredTwIm := make([]float32, halfSize)

					for k := range halfSize {
						twIdx := k * twStep
						if twIdx >= len(twRe) {
							t.Fatalf("twiddle index %d out of bounds (len=%d) at k=%d, twStep=%d",
								twIdx, len(twRe), k, twStep)
						}
						gatheredTwRe[k] = twRe[twIdx]
						gatheredTwIm[k] = twIm[twIdx]

						// Sample data (use twiddle-like values)
						angle := 2 * math.Pi * float64(k) / float64(halfSize)
						dataRe[k] = float32(math.Cos(angle))
						dataIm[k] = float32(math.Sin(angle))
					}

					// Perform complex multiplication (butterfly core operation)
					simdRe := make([]float32, halfSize)
					simdIm := make([]float32, halfSize)
					MulComplex(simdRe, simdIm, dataRe, dataIm, gatheredTwRe, gatheredTwIm)

					// Compute reference
					refRe := make([]float32, halfSize)
					refIm := make([]float32, halfSize)
					mulComplex32Go(refRe, refIm, dataRe, dataIm, gatheredTwRe, gatheredTwIm)

					// Compare
					for k := range halfSize {
						reErr := math.Abs(float64(simdRe[k] - refRe[k]))
						imErr := math.Abs(float64(simdIm[k] - refIm[k]))
						if reErr > 1e-5 {
							t.Errorf("stage=%d k=%d Re: SIMD=%v, ref=%v, diff=%v",
								stage, k, simdRe[k], refRe[k], reErr)
						}
						if imErr > 1e-5 {
							t.Errorf("stage=%d k=%d Im: SIMD=%v, ref=%v, diff=%v",
								stage, k, simdIm[k], refIm[k], imErr)
						}
					}
				})
			}
		})
	}
}

// TestMulComplex_InPlaceLike tests patterns where inputs and outputs may overlap
// or share underlying memory, which can reveal aliasing bugs.
func TestMulComplex_InPlaceLike(t *testing.T) {
	sizes := []int{8, 16, 32, 64}

	for _, n := range sizes {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			// Create a larger buffer and use overlapping slices
			bufRe := make([]float32, n*2)
			bufIm := make([]float32, n*2)

			// Initialize with test data
			for i := range len(bufRe) {
				bufRe[i] = float32(i + 1)
				bufIm[i] = float32(i + 2)
			}

			// Use first half as input A, second half as input B, first half as output
			aRe := bufRe[:n]
			aIm := bufIm[:n]
			bRe := bufRe[n:]
			bIm := bufIm[n:]

			// Save copies for reference computation
			aReCopy := make([]float32, n)
			aImCopy := make([]float32, n)
			copy(aReCopy, aRe)
			copy(aImCopy, aIm)

			// Compute reference first (before any overwrites)
			refRe := make([]float32, n)
			refIm := make([]float32, n)
			mulComplex32Go(refRe, refIm, aReCopy, aImCopy, bRe, bIm)

			// Compute with SIMD (output overwrites input A)
			MulComplex(aRe, aIm, aReCopy, aImCopy, bRe, bIm)

			// Compare
			for i := range n {
				if math.Abs(float64(aRe[i]-refRe[i])) > 1e-5 {
					t.Errorf("Re[%d]: got=%v, want=%v", i, aRe[i], refRe[i])
				}
				if math.Abs(float64(aIm[i]-refIm[i])) > 1e-5 {
					t.Errorf("Im[%d]: got=%v, want=%v", i, aIm[i], refIm[i])
				}
			}
		})
	}
}

// TestMulComplex_ZeroAndExtreme tests edge cases with zeros and extreme values
// that might reveal numerical issues in SIMD implementations.
func TestMulComplex_ZeroAndExtreme(t *testing.T) {
	testCases := []struct {
		name string
		aRe  []float32
		aIm  []float32
		bRe  []float32
		bIm  []float32
	}{
		{
			"zeros_times_nonzero",
			[]float32{0, 0, 0, 0, 0, 0, 0, 0},
			[]float32{0, 0, 0, 0, 0, 0, 0, 0},
			[]float32{1, 2, 3, 4, 5, 6, 7, 8},
			[]float32{8, 7, 6, 5, 4, 3, 2, 1},
		},
		{
			"nonzero_times_zeros",
			[]float32{1, 2, 3, 4, 5, 6, 7, 8},
			[]float32{8, 7, 6, 5, 4, 3, 2, 1},
			[]float32{0, 0, 0, 0, 0, 0, 0, 0},
			[]float32{0, 0, 0, 0, 0, 0, 0, 0},
		},
		{
			"identity_real",
			[]float32{1, 2, 3, 4, 5, 6, 7, 8},
			[]float32{0, 0, 0, 0, 0, 0, 0, 0},
			[]float32{1, 1, 1, 1, 1, 1, 1, 1},
			[]float32{0, 0, 0, 0, 0, 0, 0, 0},
		},
		{
			"identity_imag",
			[]float32{0, 0, 0, 0, 0, 0, 0, 0},
			[]float32{1, 2, 3, 4, 5, 6, 7, 8},
			[]float32{0, 0, 0, 0, 0, 0, 0, 0},
			[]float32{1, 1, 1, 1, 1, 1, 1, 1},
		},
		{
			"alternating_signs",
			[]float32{1, -1, 1, -1, 1, -1, 1, -1},
			[]float32{-1, 1, -1, 1, -1, 1, -1, 1},
			[]float32{1, 1, 1, 1, 1, 1, 1, 1},
			[]float32{1, 1, 1, 1, 1, 1, 1, 1},
		},
		{
			"unit_circle_quadrants",
			[]float32{1, 0, -1, 0, 1, 0, -1, 0},
			[]float32{0, 1, 0, -1, 0, 1, 0, -1},
			[]float32{0, 1, 0, -1, 0, 1, 0, -1},
			[]float32{1, 0, -1, 0, 1, 0, -1, 0},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			n := len(tc.aRe)

			simdRe := make([]float32, n)
			simdIm := make([]float32, n)
			MulComplex(simdRe, simdIm, tc.aRe, tc.aIm, tc.bRe, tc.bIm)

			refRe := make([]float32, n)
			refIm := make([]float32, n)
			mulComplex32Go(refRe, refIm, tc.aRe, tc.aIm, tc.bRe, tc.bIm)

			for i := range n {
				if math.Abs(float64(simdRe[i]-refRe[i])) > 1e-6 {
					t.Errorf("Re[%d]: SIMD=%v, Go=%v", i, simdRe[i], refRe[i])
				}
				if math.Abs(float64(simdIm[i]-refIm[i])) > 1e-6 {
					t.Errorf("Im[%d]: SIMD=%v, Go=%v", i, simdIm[i], refIm[i])
				}
			}
		})
	}
}

// TestMulComplex_TwiddleGathering tests the exact pattern used when gathering
// twiddle factors with a stride, which is where the FFT butterfly bug occurred.
func TestMulComplex_TwiddleGathering(t *testing.T) {
	// This test simulates what happens in butterflyStageVectorized:
	// for k := 0; k < halfSize; k++ {
	//     twBufRe[k] = twRe[k*twStep]
	//     twBufIm[k] = twIm[k*twStep]
	// }

	n := 256 // Full FFT size
	twRe := make([]float32, n/2)
	twIm := make([]float32, n/2)

	// Initialize twiddle factors
	for k := range n / 2 {
		angle := -2 * math.Pi * float64(k) / float64(n)
		twRe[k] = float32(math.Cos(angle))
		twIm[k] = float32(math.Sin(angle))
	}

	// Test at different stages with different twStep values
	stages := []struct {
		halfSize int
		twStep   int
	}{
		{1, 128}, // stage 0: twStep = 256/2 = 128
		{2, 64},  // stage 1: twStep = 256/4 = 64
		{4, 32},  // stage 2: twStep = 256/8 = 32
		{8, 16},  // stage 3: twStep = 256/16 = 16
		{16, 8},  // stage 4: twStep = 256/32 = 8
		{32, 4},  // stage 5: twStep = 256/64 = 4
		{64, 2},  // stage 6: twStep = 256/128 = 2
		{128, 1}, // stage 7: twStep = 256/256 = 1
	}

	for _, s := range stages {
		t.Run(fmt.Sprintf("halfSize=%d_twStep=%d", s.halfSize, s.twStep), func(t *testing.T) {
			// Gather twiddle factors
			gatheredRe := make([]float32, s.halfSize)
			gatheredIm := make([]float32, s.halfSize)
			for k := range s.halfSize {
				gatheredRe[k] = twRe[k*s.twStep]
				gatheredIm[k] = twIm[k*s.twStep]
			}

			// Create data to multiply
			dataRe := make([]float32, s.halfSize)
			dataIm := make([]float32, s.halfSize)
			for k := range s.halfSize {
				dataRe[k] = float32(k + 1)
				dataIm[k] = float32(k + 2)
			}

			// SIMD computation
			simdRe := make([]float32, s.halfSize)
			simdIm := make([]float32, s.halfSize)
			MulComplex(simdRe, simdIm, dataRe, dataIm, gatheredRe, gatheredIm)

			// Go reference computation
			refRe := make([]float32, s.halfSize)
			refIm := make([]float32, s.halfSize)
			mulComplex32Go(refRe, refIm, dataRe, dataIm, gatheredRe, gatheredIm)

			// Compare - use relative tolerance for larger values
			for k := range s.halfSize {
				reErr := math.Abs(float64(simdRe[k] - refRe[k]))
				imErr := math.Abs(float64(simdIm[k] - refIm[k]))
				// Use relative tolerance for larger values, absolute for small values
				reTol := max(1e-5, math.Abs(float64(refRe[k]))*1e-5)
				imTol := max(1e-5, math.Abs(float64(refIm[k]))*1e-5)
				if reErr > reTol {
					t.Errorf("k=%d Re: SIMD=%v, ref=%v, diff=%v", k, simdRe[k], refRe[k], reErr)
				}
				if imErr > imTol {
					t.Errorf("k=%d Im: SIMD=%v, ref=%v, diff=%v", k, simdIm[k], refIm[k], imErr)
				}
			}
		})
	}
}

// TestAbsSqComplex_SIMDvsGo explicitly compares SIMD and pure Go implementations.
func TestAbsSqComplex_SIMDvsGo(t *testing.T) {
	sizes := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 128, 256}

	for _, n := range sizes {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			aRe := make([]float32, n)
			aIm := make([]float32, n)

			for i := range n {
				angle := 2 * math.Pi * float64(i) / float64(n)
				aRe[i] = float32(math.Cos(angle))
				aIm[i] = float32(math.Sin(angle))
			}

			simdDst := make([]float32, n)
			AbsSqComplex(simdDst, aRe, aIm)

			goDst := make([]float32, n)
			absSqComplex32Go(goDst, aRe, aIm)

			for i := range n {
				err := math.Abs(float64(simdDst[i] - goDst[i]))
				if err > 1e-6 {
					t.Errorf("[%d]: SIMD=%v, Go=%v, diff=%v", i, simdDst[i], goDst[i], err)
				}
			}
		})
	}
}

// TestMulConjComplex_SIMDvsGo explicitly compares SIMD and pure Go implementations.
func TestMulConjComplex_SIMDvsGo(t *testing.T) {
	sizes := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 128, 256}
	complexMulSIMDvsGoHelper(t, sizes, MulConjComplex, mulConjComplex32Go)
}

// fftButterflyStages performs FFT butterfly stages using the provided complex multiplication function.
func fftButterflyStages(dataRe, dataIm, twRe, twIm []float32, n int,
	mulFn func(dstRe, dstIm, aRe, aIm, bRe, bIm []float32),
) {
	for stage := 0; (1 << stage) < n; stage++ {
		halfSize := 1 << stage
		fullSize := halfSize * 2
		twStep := n / fullSize

		for group := 0; group < n; group += fullSize {
			gatheredRe := make([]float32, halfSize)
			gatheredIm := make([]float32, halfSize)
			for k := range halfSize {
				gatheredRe[k] = twRe[k*twStep]
				gatheredIm[k] = twIm[k*twStep]
			}

			topRe := dataRe[group : group+halfSize]
			topIm := dataIm[group : group+halfSize]
			botRe := dataRe[group+halfSize : group+fullSize]
			botIm := dataIm[group+halfSize : group+fullSize]

			tempRe := make([]float32, halfSize)
			tempIm := make([]float32, halfSize)
			mulFn(tempRe, tempIm, botRe, botIm, gatheredRe, gatheredIm)

			for k := range halfSize {
				tr, ti := topRe[k], topIm[k]
				topRe[k] = tr + tempRe[k]
				topIm[k] = ti + tempIm[k]
				botRe[k] = tr - tempRe[k]
				botIm[k] = ti - tempIm[k]
			}
		}
	}
}

// TestMulComplex_FullFFTSimulation performs a complete FFT-like computation
// to ensure SIMD operations work correctly in the full butterfly context.
func TestMulComplex_FullFFTSimulation(t *testing.T) {
	for _, n := range []int{8, 16, 32, 64, 128, 256} {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			dataRe, dataIm := make([]float32, n), make([]float32, n)
			dataRe[0] = 1.0 // Impulse - FFT should give all 1s

			twRe, twIm := make([]float32, n/2), make([]float32, n/2)
			for k := range n / 2 {
				angle := -2 * math.Pi * float64(k) / float64(n)
				twRe[k] = float32(math.Cos(angle))
				twIm[k] = float32(math.Sin(angle))
			}

			dataReGo, dataImGo := make([]float32, n), make([]float32, n)
			copy(dataReGo, dataRe)
			copy(dataImGo, dataIm)

			fftButterflyStages(dataRe, dataIm, twRe, twIm, n, MulComplex)
			fftButterflyStages(dataReGo, dataImGo, twRe, twIm, n, mulComplex32Go)

			for i := range n {
				reErr := math.Abs(float64(dataRe[i] - dataReGo[i]))
				imErr := math.Abs(float64(dataIm[i] - dataImGo[i]))
				if reErr > 1e-4 {
					t.Errorf("bin %d Re: SIMD=%v, Go=%v, diff=%v", i, dataRe[i], dataReGo[i], reErr)
				}
				if imErr > 1e-4 {
					t.Errorf("bin %d Im: SIMD=%v, Go=%v, diff=%v", i, dataIm[i], dataImGo[i], imErr)
				}
			}

			for i := range n {
				if math.Abs(float64(dataRe[i]-1.0)) > 1e-4 {
					t.Errorf("FFT[%d] Re = %v, want 1.0 (impulse response)", i, dataRe[i])
				}
				if math.Abs(float64(dataIm[i])) > 1e-4 {
					t.Errorf("FFT[%d] Im = %v, want 0.0 (impulse response)", i, dataIm[i])
				}
			}
		})
	}
}

// =============================================================================
// BUTTERFLY COMPLEX TESTS
// =============================================================================

// butterflyComplexRef is a reference implementation of the fused butterfly operation.
func butterflyComplexRef(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm []float32) {
	for i := range upperRe {
		// Complex multiply: temp = lower * twiddle
		lr, li := lowerRe[i], lowerIm[i]
		tr, ti := twRe[i], twIm[i]
		tempRe := lr*tr - li*ti
		tempIm := lr*ti + li*tr

		// Butterfly: upper' = upper + temp, lower' = upper - temp
		ur, ui := upperRe[i], upperIm[i]
		upperRe[i] = ur + tempRe
		upperIm[i] = ui + tempIm
		lowerRe[i] = ur - tempRe
		lowerIm[i] = ui - tempIm
	}
}

func TestButterflyComplex(t *testing.T) {
	sizes := []int{0, 1, 4, 8, 9, 16, 17, 31, 32, 33, 63, 64, 65, 128, 256, 512, 1000}

	for _, n := range sizes {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			if n == 0 {
				ButterflyComplex(nil, nil, nil, nil, nil, nil)
				return
			}

			upperRe := make([]float32, n)
			upperIm := make([]float32, n)
			lowerRe := make([]float32, n)
			lowerIm := make([]float32, n)
			twRe := make([]float32, n)
			twIm := make([]float32, n)

			// Reference copies
			upperReRef := make([]float32, n)
			upperImRef := make([]float32, n)
			lowerReRef := make([]float32, n)
			lowerImRef := make([]float32, n)

			// Initialize with test data
			for i := range n {
				angle := 2 * math.Pi * float64(i) / float64(n)
				upperRe[i] = float32(i+1) * 0.1
				upperIm[i] = float32(i+2) * 0.2
				lowerRe[i] = float32(i+3) * 0.3
				lowerIm[i] = float32(i+4) * 0.4
				twRe[i] = float32(math.Cos(angle))
				twIm[i] = float32(math.Sin(angle))
			}

			// Copy for reference
			copy(upperReRef, upperRe)
			copy(upperImRef, upperIm)
			copy(lowerReRef, lowerRe)
			copy(lowerImRef, lowerIm)

			// Apply SIMD version
			ButterflyComplex(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm)

			// Apply reference
			butterflyComplexRef(upperReRef, upperImRef, lowerReRef, lowerImRef, twRe, twIm)

			// Compare results - use relative tolerance for FMA vs separate mul+add precision differences
			for i := range n {
				relTol := func(got, want float32) bool {
					diff := math.Abs(float64(got - want))
					return diff <= 2e-4 || diff <= math.Abs(float64(want))*1e-5
				}
				if !relTol(upperRe[i], upperReRef[i]) {
					t.Errorf("upperRe[%d] = %v, want %v", i, upperRe[i], upperReRef[i])
				}
				if !relTol(upperIm[i], upperImRef[i]) {
					t.Errorf("upperIm[%d] = %v, want %v", i, upperIm[i], upperImRef[i])
				}
				if !relTol(lowerRe[i], lowerReRef[i]) {
					t.Errorf("lowerRe[%d] = %v, want %v", i, lowerRe[i], lowerReRef[i])
				}
				if !relTol(lowerIm[i], lowerImRef[i]) {
					t.Errorf("lowerIm[%d] = %v, want %v", i, lowerIm[i], lowerImRef[i])
				}
			}
		})
	}
}

func TestButterflyComplex_KnownValues(t *testing.T) {
	// Test with known values:
	// upper = 1+2i, lower = 3+4i, twiddle = cos(π/4)+i*sin(π/4) ≈ 0.707+0.707i
	// temp = lower * twiddle = (3+4i) * (0.707+0.707i)
	//      = (3*0.707 - 4*0.707) + (3*0.707 + 4*0.707)i
	//      ≈ -0.707 + 4.95i
	// upper' = upper + temp = (1-0.707) + (2+4.95)i ≈ 0.293 + 6.95i
	// lower' = upper - temp = (1+0.707) + (2-4.95)i ≈ 1.707 - 2.95i
	cos45 := float32(math.Cos(math.Pi / 4))
	sin45 := float32(math.Sin(math.Pi / 4))

	upperRe := []float32{1}
	upperIm := []float32{2}
	lowerRe := []float32{3}
	lowerIm := []float32{4}
	twRe := []float32{cos45}
	twIm := []float32{sin45}

	ButterflyComplex(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm)

	// Expected values computed manually
	tempRe := 3*cos45 - 4*sin45 // ≈ -0.707
	tempIm := 3*sin45 + 4*cos45 // ≈ 4.95
	wantUpperRe := 1 + tempRe   // ≈ 0.293
	wantUpperIm := 2 + tempIm   // ≈ 6.95
	wantLowerRe := 1 - tempRe   // ≈ 1.707
	wantLowerIm := 2 - tempIm   // ≈ -2.95

	if math.Abs(float64(upperRe[0]-wantUpperRe)) > 1e-5 {
		t.Errorf("upperRe = %v, want %v", upperRe[0], wantUpperRe)
	}
	if math.Abs(float64(upperIm[0]-wantUpperIm)) > 1e-5 {
		t.Errorf("upperIm = %v, want %v", upperIm[0], wantUpperIm)
	}
	if math.Abs(float64(lowerRe[0]-wantLowerRe)) > 1e-5 {
		t.Errorf("lowerRe = %v, want %v", lowerRe[0], wantLowerRe)
	}
	if math.Abs(float64(lowerIm[0]-wantLowerIm)) > 1e-5 {
		t.Errorf("lowerIm = %v, want %v", lowerIm[0], wantLowerIm)
	}
}

func TestButterflyComplex_SIMDvsGo(t *testing.T) {
	sizes := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 128, 256, 512, 1024}

	for _, n := range sizes {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			upperRe := make([]float32, n)
			upperIm := make([]float32, n)
			lowerRe := make([]float32, n)
			lowerIm := make([]float32, n)
			twRe := make([]float32, n)
			twIm := make([]float32, n)

			// Go copies
			upperReGo := make([]float32, n)
			upperImGo := make([]float32, n)
			lowerReGo := make([]float32, n)
			lowerImGo := make([]float32, n)

			// Initialize with varied data to catch bugs
			for i := range n {
				angle := 2 * math.Pi * float64(i) / float64(n)
				upperRe[i] = float32(math.Sin(float64(i) * 0.123))
				upperIm[i] = float32(math.Cos(float64(i) * 0.456))
				lowerRe[i] = float32(math.Sin(float64(i) * 0.789))
				lowerIm[i] = float32(math.Cos(float64(i) * 0.012))
				twRe[i] = float32(math.Cos(angle))
				twIm[i] = float32(math.Sin(angle))
			}

			copy(upperReGo, upperRe)
			copy(upperImGo, upperIm)
			copy(lowerReGo, lowerRe)
			copy(lowerImGo, lowerIm)

			// SIMD version
			ButterflyComplex(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm)

			// Pure Go version
			butterflyComplex32Go(upperReGo, upperImGo, lowerReGo, lowerImGo, twRe, twIm)

			// Compare
			for i := range n {
				if math.Abs(float64(upperRe[i]-upperReGo[i])) > 1e-5 {
					t.Errorf("upperRe[%d]: SIMD=%v, Go=%v", i, upperRe[i], upperReGo[i])
				}
				if math.Abs(float64(upperIm[i]-upperImGo[i])) > 1e-5 {
					t.Errorf("upperIm[%d]: SIMD=%v, Go=%v", i, upperIm[i], upperImGo[i])
				}
				if math.Abs(float64(lowerRe[i]-lowerReGo[i])) > 1e-5 {
					t.Errorf("lowerRe[%d]: SIMD=%v, Go=%v", i, lowerRe[i], lowerReGo[i])
				}
				if math.Abs(float64(lowerIm[i]-lowerImGo[i])) > 1e-5 {
					t.Errorf("lowerIm[%d]: SIMD=%v, Go=%v", i, lowerIm[i], lowerImGo[i])
				}
			}
		})
	}
}

func TestButterflyComplex_FFTPattern(t *testing.T) {
	// Test exact FFT butterfly pattern at different stages
	fftSizes := []int{8, 16, 32, 64, 128, 256, 512, 1024}

	for _, fftSize := range fftSizes {
		t.Run(fmt.Sprintf("fft=%d", fftSize), func(t *testing.T) {
			// Precompute twiddle factors
			twRe := make([]float32, fftSize/2)
			twIm := make([]float32, fftSize/2)
			for k := range fftSize / 2 {
				angle := -2 * math.Pi * float64(k) / float64(fftSize)
				twRe[k] = float32(math.Cos(angle))
				twIm[k] = float32(math.Sin(angle))
			}

			// Test at different stages
			for stage := 0; (1 << stage) < fftSize; stage++ {
				halfSize := 1 << stage
				fullSize := halfSize * 2
				twStep := fftSize / fullSize

				t.Run(fmt.Sprintf("stage=%d", stage), func(t *testing.T) {
					// Create test data
					upperRe := make([]float32, halfSize)
					upperIm := make([]float32, halfSize)
					lowerRe := make([]float32, halfSize)
					lowerIm := make([]float32, halfSize)
					gatheredTwRe := make([]float32, halfSize)
					gatheredTwIm := make([]float32, halfSize)

					// Copy data for reference
					upperReRef := make([]float32, halfSize)
					upperImRef := make([]float32, halfSize)
					lowerReRef := make([]float32, halfSize)
					lowerImRef := make([]float32, halfSize)

					for k := range halfSize {
						angle := 2 * math.Pi * float64(k) / float64(halfSize)
						upperRe[k] = float32(math.Cos(angle))
						upperIm[k] = float32(math.Sin(angle))
						lowerRe[k] = float32(math.Sin(angle * 2))
						lowerIm[k] = float32(math.Cos(angle * 2))
						gatheredTwRe[k] = twRe[k*twStep]
						gatheredTwIm[k] = twIm[k*twStep]
					}

					copy(upperReRef, upperRe)
					copy(upperImRef, upperIm)
					copy(lowerReRef, lowerRe)
					copy(lowerImRef, lowerIm)

					// Apply SIMD butterfly
					ButterflyComplex(upperRe, upperIm, lowerRe, lowerIm, gatheredTwRe, gatheredTwIm)

					// Apply reference butterfly
					butterflyComplex32Go(upperReRef, upperImRef, lowerReRef, lowerImRef, gatheredTwRe, gatheredTwIm)

					// Compare
					for k := range halfSize {
						if math.Abs(float64(upperRe[k]-upperReRef[k])) > 1e-5 {
							t.Errorf("stage=%d k=%d upperRe: SIMD=%v, ref=%v", stage, k, upperRe[k], upperReRef[k])
						}
						if math.Abs(float64(upperIm[k]-upperImRef[k])) > 1e-5 {
							t.Errorf("stage=%d k=%d upperIm: SIMD=%v, ref=%v", stage, k, upperIm[k], upperImRef[k])
						}
						if math.Abs(float64(lowerRe[k]-lowerReRef[k])) > 1e-5 {
							t.Errorf("stage=%d k=%d lowerRe: SIMD=%v, ref=%v", stage, k, lowerRe[k], lowerReRef[k])
						}
						if math.Abs(float64(lowerIm[k]-lowerImRef[k])) > 1e-5 {
							t.Errorf("stage=%d k=%d lowerIm: SIMD=%v, ref=%v", stage, k, lowerIm[k], lowerImRef[k])
						}
					}
				})
			}
		})
	}
}

func BenchmarkButterflyComplex(b *testing.B) {
	sizes := []int{64, 128, 256, 512, 1024, 4096}

	benchFn := func(b *testing.B, n int, fn func(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm []float32)) {
		b.Helper()
		upperRe := make([]float32, n)
		upperIm := make([]float32, n)
		lowerRe := make([]float32, n)
		lowerIm := make([]float32, n)
		twRe := make([]float32, n)
		twIm := make([]float32, n)

		for i := range n {
			angle := 2 * math.Pi * float64(i) / float64(n)
			upperRe[i] = float32(i) * 0.1
			upperIm[i] = float32(i) * 0.2
			lowerRe[i] = float32(i) * 0.3
			lowerIm[i] = float32(i) * 0.4
			twRe[i] = float32(math.Cos(angle))
			twIm[i] = float32(math.Sin(angle))
		}

		b.ResetTimer()
		b.SetBytes(int64(n * 4 * 6)) // 6 slices of float32

		for i := 0; i < b.N; i++ {
			fn(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm)
		}
	}

	for _, n := range sizes {
		b.Run(fmt.Sprintf("SIMD_%d", n), func(b *testing.B) {
			benchFn(b, n, ButterflyComplex)
		})
		b.Run(fmt.Sprintf("Go_%d", n), func(b *testing.B) {
			benchFn(b, n, butterflyComplex32Go)
		})
	}
}

// =============================================================================
// REAL FFT UNPACK TESTS
// =============================================================================

// realFFTUnpackRef is a reference implementation of the real FFT unpack operation.
func realFFTUnpackRef(outRe, outIm, zRe, zIm, twRe, twIm []float32, n int) {
	for k := 1; k < n; k++ {
		nk := n - k

		// Load Z[k] and conj(Z[n-k])
		zkRe, zkIm := zRe[k], zIm[k]
		znkRe, znkIm := zRe[nk], -zIm[nk] // Conjugate

		// even = 0.5 * (Z[k] + conj(Z[n-k]))
		evenRe := 0.5 * (zkRe + znkRe)
		evenIm := 0.5 * (zkIm + znkIm)

		// diff = Z[k] - conj(Z[n-k])
		diffRe := zkRe - znkRe
		diffIm := zkIm - znkIm

		// odd = W[k] * (-0.5i) * diff
		wr, wi := twRe[k-1], twIm[k-1]
		oddRe := 0.5 * (wr*diffIm + wi*diffRe)
		oddIm := 0.5 * (wi*diffIm - wr*diffRe)

		// X[k] = even + odd
		outRe[k] = evenRe + oddRe
		outIm[k] = evenIm + oddIm
	}
}

func TestRealFFTUnpack(t *testing.T) {
	// 6 and 7 sit between 5 and 8 to cover the 4-wide NEON overlapping remainder
	// block (#225) at its smallest anchors: n = 6 is the lone-leftover case
	// ((n-1)%4 == 1), n = 7 is (n-1)%4 == 2. Both re-anchor the block at k = n-4
	// and recompute the last bins, so a mis-anchored block shows up here.
	sizes := []int{2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 31, 32, 33, 63, 64, 65, 128, 256, 512, 1000}

	for _, n := range sizes {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			// Allocate arrays
			zRe := make([]float32, n)
			zIm := make([]float32, n)
			twRe := make([]float32, n-1)
			twIm := make([]float32, n-1)
			outRe := make([]float32, n)
			outIm := make([]float32, n)
			outReRef := make([]float32, n)
			outImRef := make([]float32, n)

			// Initialize with test data
			for i := range n {
				zRe[i] = float32(i+1) * 0.1
				zIm[i] = float32(i+2) * 0.2
			}

			// Generate twiddle factors
			for k := 1; k < n; k++ {
				angle := -2 * math.Pi * float64(k) / float64(2*n)
				twRe[k-1] = float32(math.Cos(angle))
				twIm[k-1] = float32(math.Sin(angle))
			}

			// Apply SIMD version
			RealFFTUnpack(outRe, outIm, zRe, zIm, twRe, twIm)

			// Apply reference
			realFFTUnpackRef(outReRef, outImRef, zRe, zIm, twRe, twIm, n)

			// Compare results
			for k := 1; k < n; k++ {
				relTol := func(got, want float32) bool {
					diff := math.Abs(float64(got - want))
					return diff <= 1e-4 || diff <= math.Abs(float64(want))*1e-5
				}
				if !relTol(outRe[k], outReRef[k]) {
					t.Errorf("outRe[%d] = %v, want %v, diff=%v", k, outRe[k], outReRef[k], outRe[k]-outReRef[k])
				}
				if !relTol(outIm[k], outImRef[k]) {
					t.Errorf("outIm[%d] = %v, want %v, diff=%v", k, outIm[k], outImRef[k], outIm[k]-outImRef[k])
				}
			}
		})
	}
}

func TestRealFFTUnpack_EdgeCases(t *testing.T) {
	// Test with n < 2 (should return without doing anything)
	t.Run("n=0", func(_ *testing.T) {
		RealFFTUnpack(nil, nil, nil, nil, nil, nil)
	})

	t.Run("n=1", func(_ *testing.T) {
		outRe := []float32{0}
		outIm := []float32{0}
		zRe := []float32{1}
		zIm := []float32{0}
		// No twiddles needed for n=1
		RealFFTUnpack(outRe, outIm, zRe, zIm, nil, nil)
		// Should return without modifying anything since n < 2
	})
}

func TestRealFFTUnpack_GoVsSIMD(t *testing.T) {
	// Test that Go and SIMD agree within the tolerance below. They are not
	// bit-identical in general: the two paths can make different FMA contraction
	// choices, and which of them fuses depends on GOARCH and on the dispatched
	// CPU tier.
	//
	// 9 through 16 is one full (n-1)%8 cycle, so every AVX remainder length is
	// compared against the reference and not just the empty and maximal ones.
	// This arm goes inert wherever the dispatcher declines SIMD, because it then
	// calls realFFTUnpack32Go on both sides; TestRealFFTUnpack_SignedZero carries
	// the independent oracle that holds on every tier.
	sizes := []int{9, 10, 11, 12, 13, 14, 15, 16, 17, 32, 64, 128, 256, 512}

	for _, n := range sizes {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			zRe := make([]float32, n)
			zIm := make([]float32, n)
			twRe := make([]float32, n-1)
			twIm := make([]float32, n-1)
			outReSIMD := make([]float32, n)
			outImSIMD := make([]float32, n)
			outReGo := make([]float32, n)
			outImGo := make([]float32, n)

			// Use random-ish test data
			for i := range n {
				zRe[i] = float32(math.Sin(float64(i)*0.7)) * 10
				zIm[i] = float32(math.Cos(float64(i)*0.9)) * 10
			}

			for k := 1; k < n; k++ {
				angle := -2 * math.Pi * float64(k) / float64(2*n)
				twRe[k-1] = float32(math.Cos(angle))
				twIm[k-1] = float32(math.Sin(angle))
			}

			// Run both implementations
			RealFFTUnpack(outReSIMD, outImSIMD, zRe, zIm, twRe, twIm)
			realFFTUnpack32Go(outReGo, outImGo, zRe, zIm, twRe, twIm, n)

			// Compare
			for k := 1; k < n; k++ {
				reDiff := math.Abs(float64(outReSIMD[k] - outReGo[k]))
				imDiff := math.Abs(float64(outImSIMD[k] - outImGo[k]))

				// Use relative tolerance for FMA precision differences
				reRef := math.Abs(float64(outReGo[k]))
				imRef := math.Abs(float64(outImGo[k]))
				reTol := max(1e-5, reRef*1e-6)
				imTol := max(1e-5, imRef*1e-6)

				if reDiff > reTol {
					t.Errorf("k=%d outRe: SIMD=%v, Go=%v, diff=%v", k, outReSIMD[k], outReGo[k], reDiff)
				}
				if imDiff > imTol {
					t.Errorf("k=%d outIm: SIMD=%v, Go=%v, diff=%v", k, outImSIMD[k], outImGo[k], imDiff)
				}
			}
		})
	}
}

// TestRealFFTUnpack_AllocFree pins the package convention that every operation
// writes into caller-provided slices and allocates nothing. n = 67 gives
// (n-1)%8 == 2, so the run covers eight full AVX blocks plus the overlapping
// remainder block; remainder handling that allocated would go unnoticed at a
// size where (n-1)%8 is zero and the remainder path is skipped.
func TestRealFFTUnpack_AllocFree(t *testing.T) {
	const n = 67
	zRe := make([]float32, n)
	zIm := make([]float32, n)
	twRe := make([]float32, n-1)
	twIm := make([]float32, n-1)
	outRe := make([]float32, n)
	outIm := make([]float32, n)
	for i := range n {
		zRe[i] = float32(i+1) * 0.1
		zIm[i] = float32(i+2) * 0.2
	}
	for k := 1; k < n; k++ {
		angle := -2 * math.Pi * float64(k) / float64(2*n)
		twRe[k-1] = float32(math.Cos(angle))
		twIm[k-1] = float32(math.Sin(angle))
	}
	fn := func() { RealFFTUnpack(outRe, outIm, zRe, zIm, twRe, twIm) }
	if a := testing.AllocsPerRun(50, fn); a != 0 {
		t.Errorf("RealFFTUnpack allocated %v times per run, want 0", a)
	}
}

func TestRealFFTUnpack_KnownValues(t *testing.T) {
	// Test with known values for a small case
	// n=4: process k=1,2,3
	n := 4
	zRe := []float32{1, 2, 3, 4}
	zIm := []float32{0.1, 0.2, 0.3, 0.4}

	// Twiddles for k=1,2,3: W[k] = exp(-i*2*pi*k/(2*4)) = exp(-i*pi*k/4)
	twRe := []float32{
		float32(math.Cos(-math.Pi / 4)),     // k=1
		float32(math.Cos(-math.Pi / 2)),     // k=2
		float32(math.Cos(-3 * math.Pi / 4)), // k=3
	}
	twIm := []float32{
		float32(math.Sin(-math.Pi / 4)),     // k=1
		float32(math.Sin(-math.Pi / 2)),     // k=2
		float32(math.Sin(-3 * math.Pi / 4)), // k=3
	}

	outRe := make([]float32, n)
	outIm := make([]float32, n)
	outReRef := make([]float32, n)
	outImRef := make([]float32, n)

	RealFFTUnpack(outRe, outIm, zRe, zIm, twRe, twIm)
	realFFTUnpackRef(outReRef, outImRef, zRe, zIm, twRe, twIm, n)

	for k := 1; k < n; k++ {
		if math.Abs(float64(outRe[k]-outReRef[k])) > 1e-5 {
			t.Errorf("k=%d outRe = %v, want %v", k, outRe[k], outReRef[k])
		}
		if math.Abs(float64(outIm[k]-outImRef[k])) > 1e-5 {
			t.Errorf("k=%d outIm = %v, want %v", k, outIm[k], outImRef[k])
		}
	}
}

// realFFTUnpack32Close is the tolerance for TestRealFFTUnpack_OverRead below,
// which compares the dispatched kernel against realFFTUnpackRef. The two differ
// only in how their multiply-adds fuse, so they agree to within float32 rounding
// rather than exactly.
//
// MEASURED by instrumenting this predicate and running the whole f32 suite. On a
// default amd64 build, over its 690 comparisons, the worst absolute difference is
// 1.907e-06 on an AVX+FMA core. A separate run on a NEON Cortex-A76 reached
// 9.537e-07. So realFFTUnpack32AbsTol carries every row at about 52x the worst
// case.
//
// Keep the absolute arm. On that build the worst relative difference, 1.425e-05,
// is above realFFTUnpack32RelTol, so deleting the absolute arm fails
// TestRealFFTUnpack_OverRead/n=64. Exactly one comparison depends on it, and at
// GOAMD64=v3 the Go reference fuses differently and none does, so treat that
// single comparison as the reason rather than any larger count. The relative band
// only takes over above |want| == 10.
const (
	realFFTUnpack32AbsTol = 1e-4
	realFFTUnpack32RelTol = 1e-5
)

func realFFTUnpack32Close(got, want float32) bool {
	// Widen before subtracting. float32(got-want) would round the difference in
	// float32 before it is ever compared, which is the quantity under test.
	diff := math.Abs(float64(got) - float64(want))
	return diff <= realFFTUnpack32AbsTol || diff <= math.Abs(float64(want))*realFFTUnpack32RelTol
}

// TestRealFFTUnpack_OverRead guards the reversed mirror load, mirroring the f64
// test of the same name. The kernel reads Z[n-k] descending against Z[k]
// ascending, so a reverse pointer sized one block too far, or a forward load past
// the end, reads outside [0,n). zRe/zIm are backed by padded arrays whose guard
// bands hold NaN, then sliced to exactly length n, so an out-of-range read pulls
// a NaN into an output lane and reports itself.
//
// What this adds over the other RealFFTUnpack tests is a defined value next to
// the slice and a diagnostic that names the cause. MEASURED: shifting the reverse
// pointer to &zRe[n-7] is caught here AND by TestRealFFTUnpack,
// TestRealFFTUnpack_GoVsSIMD and TestRealFFTUnpack_SignedZero, so this is not the
// only net under that particular mutation. It is the only one that reports the
// over-read as such rather than as a value mismatch.
//
// Three things make the guard band work, and checking only the first two reads as
// thorough. It is non-zero; NaN is not an algebraic identity for the add or the
// multiply in the unpack, so it can never be swallowed; and the pad is two full
// blocks of the widest kernel reachable here, the 8-wide AVX path (f32 has no
// AVX-512 realFFTUnpack kernel, and NEON is 4-wide).
func TestRealFFTUnpack_OverRead(t *testing.T) {
	const pad = 16 // two 8-wide AVX blocks of NaN guard band on each side of z
	// n > realFFTBlock (8) is what dispatches to AVX. 9 to 16 sweeps (n-1)%8
	// through all of 0..7, so the 8-wide AVX path is hit at every remainder length
	// and at its minimum reverse index. n = 5..8 does the same for the 4-wide NEON
	// path: n > 4 is what dispatches to NEON, and that range sweeps (n-1)%4 through
	// 0..3. The larger sizes add multi-iteration reverse walks.
	//
	// This is the test that bounds the overlapping remainder blocks. On amd64 the
	// AVX block (#215) re-anchors at k = n-8 and mirror-reads zRe[1..8] whatever n
	// is, so at n = 9 its forward and mirror windows are the same 8 elements and
	// both sit hard against the ends of z. On arm64 the NEON block (#225)
	// re-anchors at k = n-4 and mirror-reads zRe[1..4], so n = 6..8 puts its
	// windows hard against the ends the same way; a guard band violation on either
	// path shows up here first.
	for _, n := range []int{5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 31, 32, 33, 64, 65} {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			nan := float32(math.NaN())
			zReBack := make([]float32, pad+n+pad)
			zImBack := make([]float32, pad+n+pad)
			for i := range zReBack {
				zReBack[i], zImBack[i] = nan, nan
			}
			zRe := zReBack[pad : pad+n]
			zIm := zImBack[pad : pad+n]
			for i := range n {
				zRe[i] = float32(math.Sin(float64(i)*0.7) * 10)
				zIm[i] = float32(math.Cos(float64(i)*0.9) * 10)
			}
			twRe := make([]float32, n-1)
			twIm := make([]float32, n-1)
			for k := 1; k < n; k++ {
				angle := -2 * math.Pi * float64(k) / float64(2*n)
				twRe[k-1] = float32(math.Cos(angle))
				twIm[k-1] = float32(math.Sin(angle))
			}
			outRe := make([]float32, n)
			outIm := make([]float32, n)
			outReRef := make([]float32, n)
			outImRef := make([]float32, n)

			RealFFTUnpack(outRe, outIm, zRe, zIm, twRe, twIm)
			realFFTUnpackRef(outReRef, outImRef, zRe, zIm, twRe, twIm, n)

			for k := 1; k < n; k++ {
				if math.IsNaN(float64(outRe[k])) || math.IsNaN(float64(outIm[k])) {
					t.Fatalf("k=%d: NaN in output -> kernel over-read the zRe/zIm guard band", k)
				}
				if !realFFTUnpack32Close(outRe[k], outReRef[k]) {
					t.Errorf("k=%d outRe = %v, want %v", k, outRe[k], outReRef[k])
				}
				if !realFFTUnpack32Close(outIm[k], outImRef[k]) {
					t.Errorf("k=%d outIm = %v, want %v", k, outIm[k], outImRef[k])
				}
			}
		})
	}
}

// TestRealFFTUnpack_ShortSlices exercises the length-validation guard. With n
// taken from len(zRe), any operand shorter than required must make the call
// return without writing output or panicking.
//
// Each case shortens exactly one operand, so every clause of the guard is pinned
// on its own. Shortening twRe and twIm together would leave either clause
// deletable, since the other would still catch it.
func TestRealFFTUnpack_ShortSlices(t *testing.T) {
	const n = 16 // above minAVXElements, so a missing guard reaches the AVX kernel
	makeZ := func() ([]float32, []float32) {
		zRe := make([]float32, n)
		zIm := make([]float32, n)
		for i := range n {
			zRe[i], zIm[i] = float32(i+1)*0.1, float32(i+2)*0.2
		}
		return zRe, zIm
	}
	makeTw := func(reLen, imLen int) ([]float32, []float32) {
		twRe := make([]float32, reLen)
		twIm := make([]float32, imLen)
		for k := range twRe {
			twRe[k] = float32(math.Cos(-2 * math.Pi * float64(k+1) / float64(2*n)))
		}
		for k := range twIm {
			twIm[k] = float32(math.Sin(-2 * math.Pi * float64(k+1) / float64(2*n)))
		}
		return twRe, twIm
	}
	// Outputs are prefilled with a sentinel rather than left zero. A zero-filled
	// buffer cannot distinguish "the guard returned without writing" from "the
	// kernel ran and wrote a zero", so the assertion would not catch the case it
	// is named for.
	const sentinel = float32(-1.5)
	makeOut := func(n int) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = sentinel
		}
		return s
	}
	untouched := func(t *testing.T, name string, s []float32) {
		t.Helper()
		for i, v := range s {
			if v != sentinel {
				t.Errorf("%s written at [%d]=%v, want untouched (guard should have returned)", name, i, v)
			}
		}
	}

	cases := []struct {
		name                                         string
		zImLen, outReLen, outImLen, twReLen, twImLen int
	}{
		{"shortZIm", n - 1, n, n, n - 1, n - 1},
		{"shortOutRe", n, n - 1, n, n - 1, n - 1},
		{"shortOutIm", n, n, n - 1, n - 1, n - 1},
		{"shortTwRe", n, n, n, n - 2, n - 1},
		{"shortTwIm", n, n, n, n - 1, n - 2},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			zRe, zImFull := makeZ()
			zIm := zImFull[:c.zImLen]
			twRe, twIm := makeTw(c.twReLen, c.twImLen)
			outRe := makeOut(c.outReLen)
			outIm := makeOut(c.outImLen)
			RealFFTUnpack(outRe, outIm, zRe, zIm, twRe, twIm)
			untouched(t, "outRe", outRe)
			untouched(t, "outIm", outIm)
		})
	}
}

// TestRealFFTUnpack_SignedZero pins the sign of a zero result. Every input is a
// signed zero and every twiddle is +1 or -1, so every intermediate is an exact
// zero and nothing rounds: the comparison can be bit-for-bit. The AVX scalar
// tail used to negate for the conjugate with 0 - x, which returns +0 where -x
// returns -0, so it disagreed with both its own 8-wide body and the Go
// reference on these inputs (#208). #215 then replaced that tail with an
// overlapping 8-wide block, so on AMD64 there is no longer a separate negation
// to drift, and the NEON kernel takes its last bins the same way.
//
// Both comparisons are needed and neither covers the other. Dispatched-vs-Go
// pins the kernel, but wherever the dispatcher declines SIMD it CALLS
// realFFTUnpack32Go, so that arm degenerates to comparing a value with itself.
// Go-vs-realFFTUnpackRef pins the fallback against an independently written
// oracle and holds on every tier. Swapping the first arm to the oracle instead
// of adding the second would just move the blind spot onto the AVX path, where
// realFFTUnpack32Go stops being reachable from RealFFTUnpack.
func TestRealFFTUnpack_SignedZero(t *testing.T) {
	// (n-1)%8 runs 0..7 over 9..16, so the AVX remainder path is exercised at
	// every length it can have; the NEON remainder is (n-1)%4 and this list
	// sweeps that too. 64 and 65 add a size with several full 8-wide blocks ahead
	// of a full remainder and one with no remainder at all.
	sizes := []int{9, 10, 11, 12, 13, 14, 15, 16, 64, 65}

	for _, n := range sizes {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			zRe := make([]float32, n)
			zIm := make([]float32, n)
			twRe := make([]float32, n-1)
			twIm := make([]float32, n-1)
			outRe := make([]float32, n)
			outIm := make([]float32, n)
			outReGo := make([]float32, n)
			outImGo := make([]float32, n)
			outReRef := make([]float32, n)
			outImRef := make([]float32, n)

			// Six independent sign bits. zRe and zIm each get one sign for the low
			// half of the input and one for the high half: a tail element has k in
			// the high half and its mirror index nk = n-k in the low half, so the
			// split lets the sweep drive the two ends of a mirrored pair apart.
			// The two twiddles take one sign each. 64 patterns covers every
			// combination.
			const signBits = 6
			for pat := range 1 << signBits {
				sign := func(bit uint) float64 {
					if pat&(1<<bit) != 0 {
						return -1
					}
					return 1
				}
				half := n / 2
				for i := range n {
					reBit, imBit := uint(0), uint(1)
					if i >= half {
						reBit, imBit = 2, 3
					}
					zRe[i] = float32(math.Copysign(0, sign(reBit)))
					zIm[i] = float32(math.Copysign(0, sign(imBit)))
				}
				for k := 1; k < n; k++ {
					twRe[k-1] = float32(sign(4))
					twIm[k-1] = float32(sign(5))
				}

				RealFFTUnpack(outRe, outIm, zRe, zIm, twRe, twIm)
				realFFTUnpack32Go(outReGo, outImGo, zRe, zIm, twRe, twIm, n)
				realFFTUnpackRef(outReRef, outImRef, zRe, zIm, twRe, twIm, n)

				for k := 1; k < n; k++ {
					if math.Float32bits(outRe[k]) != math.Float32bits(outReGo[k]) {
						t.Errorf("pat=%#02x k=%d: outRe = %v (%#08x), Go = %v (%#08x)",
							pat, k, outRe[k], math.Float32bits(outRe[k]),
							outReGo[k], math.Float32bits(outReGo[k]))
					}
					if math.Float32bits(outIm[k]) != math.Float32bits(outImGo[k]) {
						t.Errorf("pat=%#02x k=%d: outIm = %v (%#08x), Go = %v (%#08x)",
							pat, k, outIm[k], math.Float32bits(outIm[k]),
							outImGo[k], math.Float32bits(outImGo[k]))
					}
					if math.Float32bits(outReGo[k]) != math.Float32bits(outReRef[k]) {
						t.Errorf("pat=%#02x k=%d: Go outRe = %v (%#08x), ref = %v (%#08x)",
							pat, k, outReGo[k], math.Float32bits(outReGo[k]),
							outReRef[k], math.Float32bits(outReRef[k]))
					}
					if math.Float32bits(outImGo[k]) != math.Float32bits(outImRef[k]) {
						t.Errorf("pat=%#02x k=%d: Go outIm = %v (%#08x), ref = %v (%#08x)",
							pat, k, outImGo[k], math.Float32bits(outImGo[k]),
							outImRef[k], math.Float32bits(outImRef[k]))
					}
				}
			}
		})
	}
}

// benchRealFFTUnpack32 runs fn at size n over freshly built inputs. Shared by
// BenchmarkRealFFTUnpack and BenchmarkRealFFTUnpackTail so the two measure the
// same thing at different size ranges.
func benchRealFFTUnpack32(b *testing.B, n int, fn func(outRe, outIm, zRe, zIm, twRe, twIm []float32, n int)) {
	b.Helper()
	zRe := make([]float32, n)
	zIm := make([]float32, n)
	twRe := make([]float32, n-1)
	twIm := make([]float32, n-1)
	outRe := make([]float32, n)
	outIm := make([]float32, n)

	for i := range n {
		zRe[i] = float32(i) * 0.1
		zIm[i] = float32(i) * 0.2
	}
	for k := 1; k < n; k++ {
		angle := -2 * math.Pi * float64(k) / float64(2*n)
		twRe[k-1] = float32(math.Cos(angle))
		twIm[k-1] = float32(math.Sin(angle))
	}

	b.ResetTimer()
	// 6 float32 slices touched (in/out re/im + twiddles), matching the f64
	// helper. This counted 4 before, omitting twRe/twIm, which understated the
	// traffic and made the two packages' MB/s columns incomparable. ns/op is
	// unaffected; only the derived MB/s figures move.
	b.SetBytes(int64(n * 4 * 6))

	for range b.N {
		fn(outRe, outIm, zRe, zIm, twRe, twIm, n)
	}
}

// benchRealFFTUnpack32Dispatched adapts the public entry point, which takes no
// explicit n, to the shared helper's signature.
func benchRealFFTUnpack32Dispatched(outRe, outIm, zRe, zIm, twRe, twIm []float32, _ int) {
	RealFFTUnpack(outRe, outIm, zRe, zIm, twRe, twIm)
}

func BenchmarkRealFFTUnpack(b *testing.B) {
	// 513 sits next to 512 because every power of two in this list has
	// (n-1)%8 == 7, the longest AVX remainder (and (n-1)%4 == 3, the longest NEON
	// remainder). Without a size where the remainder is empty its cost is
	// charged to every row and reads as the kernel's baseline.
	sizes := []int{64, 128, 256, 512, 513, 1024, 4096}

	for _, n := range sizes {
		b.Run(fmt.Sprintf("SIMD_%d", n), func(b *testing.B) {
			benchRealFFTUnpack32(b, n, benchRealFFTUnpack32Dispatched)
		})
		b.Run(fmt.Sprintf("Go_%d", n), func(b *testing.B) {
			benchRealFFTUnpack32(b, n, realFFTUnpack32Go)
		})
	}
}

// BenchmarkRealFFTUnpackTail sweeps full remainder cycles at the smallest
// dispatched sizes, so the per-tail-length cost is visible as a slope across
// adjacent rows. The range starts at n = 5, the first size the 4-wide NEON
// kernel takes (its guard is n > 4), and n = 5..8 is one full (n-1)%4 cycle
// through 0..3. n = 9 is the first size the 8-wide AVX kernel takes (its guard
// is n > realFFTBlock with realFFTBlock == 8), and n = 9..16 is one full
// (n-1)%8 cycle. The shipped size list in BenchmarkRealFFTUnpack holds only the
// empty and maximal remainders and nothing between, which is what makes a change
// in remainder handling hard to read there.
//
// Which kernel a row measures is arch-dependent: on arm64 every row from n = 5
// up dispatches to NEON; on amd64 the SIMD_5..8 rows fall to the Go path (AVX
// needs n > 8), so they read the same as their Go_ siblings there. Reading the
// NEON tail slope wants the arm64 numbers at n = 5..8, the amd64 AVX slope the
// n = 9..16 rows.
func BenchmarkRealFFTUnpackTail(b *testing.B) {
	for n := 5; n <= 16; n++ {
		b.Run(fmt.Sprintf("SIMD_%d", n), func(b *testing.B) {
			benchRealFFTUnpack32(b, n, benchRealFFTUnpack32Dispatched)
		})
		b.Run(fmt.Sprintf("Go_%d", n), func(b *testing.B) {
			benchRealFFTUnpack32(b, n, realFFTUnpack32Go)
		})
	}
}

// ============================================================================
// REVERSE TESTS
// ============================================================================

func TestReverse(t *testing.T) {
	sizes := []int{1, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 128, 256}

	for _, n := range sizes {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			src := make([]float32, n)
			dst := make([]float32, n)
			expected := make([]float32, n)

			// Initialize src with distinct values
			for i := range n {
				src[i] = float32(i + 1)
			}

			// Calculate expected (manual reverse)
			for i := range n {
				expected[i] = src[n-1-i]
			}

			Reverse(dst, src)

			for i := range n {
				if dst[i] != expected[i] {
					t.Errorf("dst[%d] = %v, want %v", i, dst[i], expected[i])
				}
			}
		})
	}
}

func TestReverse_InPlace(t *testing.T) {
	sizes := []int{1, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64}

	for _, n := range sizes {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			data := make([]float32, n)
			expected := make([]float32, n)

			// Initialize with distinct values
			for i := range n {
				data[i] = float32(i + 1)
				expected[i] = float32(n - i)
			}

			// In-place reverse
			Reverse(data, data)

			for i := range n {
				if data[i] != expected[i] {
					t.Errorf("data[%d] = %v, want %v", i, data[i], expected[i])
				}
			}
		})
	}
}

func TestReverse_GoVsSIMD(t *testing.T) {
	sizes := []int{8, 9, 16, 17, 32, 64, 100, 128, 256}

	for _, n := range sizes {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			src := make([]float32, n)
			dstSIMD := make([]float32, n)
			dstGo := make([]float32, n)

			// Initialize with values
			for i := range n {
				src[i] = float32(i)*1.5 + 0.5
			}

			// Run both
			Reverse(dstSIMD, src)
			reverse32Go(dstGo, src)

			for i := range n {
				if dstSIMD[i] != dstGo[i] {
					t.Errorf("i=%d: SIMD=%v, Go=%v", i, dstSIMD[i], dstGo[i])
				}
			}
		})
	}
}

func TestReverse_EdgeCases(t *testing.T) {
	t.Run("empty", func(_ *testing.T) {
		Reverse(nil, nil)
		Reverse([]float32{}, []float32{})
	})

	t.Run("single", func(t *testing.T) {
		src := []float32{42}
		dst := []float32{0}
		Reverse(dst, src)
		if dst[0] != 42 {
			t.Errorf("got %v, want 42", dst[0])
		}
	})
}

func BenchmarkReverse(b *testing.B) {
	sizes := []int{16, 64, 128, 256, 512, 1024, 4096}

	for _, n := range sizes {
		src := make([]float32, n)
		dst := make([]float32, n)
		for i := range n {
			src[i] = float32(i)
		}

		b.Run(fmt.Sprintf("SIMD_%d", n), func(b *testing.B) {
			b.SetBytes(int64(n * 4))
			for i := 0; i < b.N; i++ {
				Reverse(dst, src)
			}
		})

		b.Run(fmt.Sprintf("Go_%d", n), func(b *testing.B) {
			b.SetBytes(int64(n * 4))
			for i := 0; i < b.N; i++ {
				reverse32Go(dst, src)
			}
		})
	}
}

// ============================================================================
// ADD-SUB TESTS
// ============================================================================

func TestAddSub(t *testing.T) {
	sizes := []int{1, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 128, 256}

	for _, n := range sizes {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			a := make([]float32, n)
			b := make([]float32, n)
			sumDst := make([]float32, n)
			diffDst := make([]float32, n)

			// Initialize
			for i := range n {
				a[i] = float32(i) * 2.5
				b[i] = float32(i) * 1.5
			}

			AddSub(sumDst, diffDst, a, b)

			for i := range n {
				expectedSum := a[i] + b[i]
				expectedDiff := a[i] - b[i]
				if sumDst[i] != expectedSum {
					t.Errorf("sumDst[%d] = %v, want %v", i, sumDst[i], expectedSum)
				}
				if diffDst[i] != expectedDiff {
					t.Errorf("diffDst[%d] = %v, want %v", i, diffDst[i], expectedDiff)
				}
			}
		})
	}
}

func TestAddSub_GoVsSIMD(t *testing.T) {
	sizes := []int{8, 9, 16, 17, 32, 64, 100, 128, 256}

	for _, n := range sizes {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			a := make([]float32, n)
			b := make([]float32, n)
			sumSIMD := make([]float32, n)
			diffSIMD := make([]float32, n)
			sumGo := make([]float32, n)
			diffGo := make([]float32, n)

			// Initialize with varying values
			for i := range n {
				a[i] = float32(math.Sin(float64(i)*0.7)) * 100
				b[i] = float32(math.Cos(float64(i)*0.9)) * 100
			}

			// Run both
			AddSub(sumSIMD, diffSIMD, a, b)
			addSub32Go(sumGo, diffGo, a, b)

			for i := range n {
				if math.Abs(float64(sumSIMD[i]-sumGo[i])) > 1e-5 {
					t.Errorf("i=%d sum: SIMD=%v, Go=%v", i, sumSIMD[i], sumGo[i])
				}
				if math.Abs(float64(diffSIMD[i]-diffGo[i])) > 1e-5 {
					t.Errorf("i=%d diff: SIMD=%v, Go=%v", i, diffSIMD[i], diffGo[i])
				}
			}
		})
	}
}

func TestAddSub_EdgeCases(t *testing.T) {
	t.Run("empty", func(_ *testing.T) {
		AddSub(nil, nil, nil, nil)
		AddSub([]float32{}, []float32{}, []float32{}, []float32{})
	})

	t.Run("single", func(t *testing.T) {
		a := []float32{10}
		b := []float32{3}
		sum := []float32{0}
		diff := []float32{0}
		AddSub(sum, diff, a, b)
		if sum[0] != 13 {
			t.Errorf("sum got %v, want 13", sum[0])
		}
		if diff[0] != 7 {
			t.Errorf("diff got %v, want 7", diff[0])
		}
	})
}

func BenchmarkAddSub(b *testing.B) {
	sizes := []int{16, 64, 128, 256, 512, 1024, 4096}

	for _, n := range sizes {
		a := make([]float32, n)
		bb := make([]float32, n)
		sum := make([]float32, n)
		diff := make([]float32, n)

		for i := range n {
			a[i] = float32(i) * 1.5
			bb[i] = float32(i) * 0.5
		}

		b.Run(fmt.Sprintf("SIMD_%d", n), func(b *testing.B) {
			b.SetBytes(int64(n * 4 * 4)) // 2 inputs + 2 outputs
			for i := 0; i < b.N; i++ {
				AddSub(sum, diff, a, bb)
			}
		})

		b.Run(fmt.Sprintf("Go_%d", n), func(b *testing.B) {
			b.SetBytes(int64(n * 4 * 4))
			for i := 0; i < b.N; i++ {
				addSub32Go(sum, diff, a, bb)
			}
		})

		// Compare against separate Add + Sub
		b.Run(fmt.Sprintf("Separate_%d", n), func(b *testing.B) {
			b.SetBytes(int64(n * 4 * 4))
			for i := 0; i < b.N; i++ {
				Add(sum, a, bb)
				Sub(diff, a, bb)
			}
		})
	}
}
