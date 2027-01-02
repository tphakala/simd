package f64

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
		a, b []float64
		want float64
	}{
		{"empty", nil, nil, 0},
		{"single", []float64{2}, []float64{3}, 6},
		{"two", []float64{1, 2}, []float64{3, 4}, 11},
		{"three", []float64{1, 2, 3}, []float64{4, 5, 6}, 32},
		{"four", []float64{1, 2, 3, 4}, []float64{5, 6, 7, 8}, 70},
		{"five", []float64{1, 2, 3, 4, 5}, []float64{6, 7, 8, 9, 10}, 130},
		{"eight", []float64{1, 2, 3, 4, 5, 6, 7, 8}, []float64{8, 7, 6, 5, 4, 3, 2, 1}, 120},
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

func TestDotProduct_Large(t *testing.T) {
	// Test with 277 elements (typical FIR filter size)
	n := 277
	a := make([]float64, n)
	b := make([]float64, n)
	for i := range n {
		a[i] = float64(i + 1)
		b[i] = 1.0
	}

	got := DotProduct(a, b)
	want := float64(n*(n+1)) / 2 // Sum 1..n = n*(n+1)/2
	if math.Abs(got-want) > 1e-10 {
		t.Errorf("DotProduct(large) = %v, want %v", got, want)
	}
}

func TestAdd(t *testing.T) {
	a := []float64{1, 2, 3, 4, 5, 6, 7, 8}
	b := []float64{8, 7, 6, 5, 4, 3, 2, 1}
	dst := make([]float64, len(a))

	Add(dst, a, b)

	for i := range dst {
		if dst[i] != 9 {
			t.Errorf("Add()[%d] = %v, want 9", i, dst[i])
		}
	}
}

func TestSub(t *testing.T) {
	a := []float64{10, 20, 30, 40, 50}
	b := []float64{1, 2, 3, 4, 5}
	dst := make([]float64, len(a))

	Sub(dst, a, b)

	want := []float64{9, 18, 27, 36, 45}
	for i := range dst {
		if dst[i] != want[i] {
			t.Errorf("Sub()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}
}

func TestMul(t *testing.T) {
	a := []float64{1, 2, 3, 4, 5}
	b := []float64{2, 3, 4, 5, 6}
	dst := make([]float64, len(a))

	Mul(dst, a, b)

	want := []float64{2, 6, 12, 20, 30}
	for i := range dst {
		if dst[i] != want[i] {
			t.Errorf("Mul()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}
}

func TestDiv(t *testing.T) {
	a := []float64{10, 20, 30, 40, 50}
	b := []float64{2, 4, 5, 8, 10}
	dst := make([]float64, len(a))

	Div(dst, a, b)

	want := []float64{5, 5, 6, 5, 5}
	for i := range dst {
		if dst[i] != want[i] {
			t.Errorf("Div()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}
}

func TestScale(t *testing.T) {
	a := []float64{1, 2, 3, 4, 5}
	dst := make([]float64, len(a))

	Scale(dst, a, 3.0)

	want := []float64{3, 6, 9, 12, 15}
	for i := range dst {
		if dst[i] != want[i] {
			t.Errorf("Scale()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}
}

func TestSum(t *testing.T) {
	tests := []struct {
		name string
		a    []float64
		want float64
	}{
		{"empty", nil, 0},
		{"single", []float64{5}, 5},
		{"multi", []float64{1, 2, 3, 4, 5}, 15},
		{"large", make100(), 5050},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := Sum(tt.a)
			if got != tt.want {
				t.Errorf("Sum() = %v, want %v", got, tt.want)
			}
		})
	}
}

func make100() []float64 {
	a := make([]float64, 100)
	for i := range a {
		a[i] = float64(i + 1)
	}
	return a
}

func TestMinMax(t *testing.T) {
	a := []float64{5, 2, 8, 1, 9, 3, 7, 4, 6}

	if got := Min(a); got != 1 {
		t.Errorf("Min() = %v, want 1", got)
	}
	if got := Max(a); got != 9 {
		t.Errorf("Max() = %v, want 9", got)
	}
}

func TestAbs(t *testing.T) {
	a := []float64{-1, 2, -3, 4, -5}
	dst := make([]float64, len(a))

	Abs(dst, a)

	want := []float64{1, 2, 3, 4, 5}
	for i := range dst {
		if dst[i] != want[i] {
			t.Errorf("Abs()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}
}

func TestAbs_SpecialValues(t *testing.T) {
	posInf := math.Inf(1)
	negInf := math.Inf(-1)
	nan := math.NaN()
	negZero := math.Float64frombits(1 << 63)

	tests := []struct {
		name string
		in   float64
		want float64
	}{
		{"positive_inf", posInf, posInf},
		{"negative_inf", negInf, posInf},
		{"negative_zero", negZero, 0},
		{"positive_zero", 0, 0},
		{"smallest_normal", math.SmallestNonzeroFloat64, math.SmallestNonzeroFloat64},
		{"neg_smallest_normal", -math.SmallestNonzeroFloat64, math.SmallestNonzeroFloat64},
		{"max_float64", math.MaxFloat64, math.MaxFloat64},
		{"neg_max_float64", -math.MaxFloat64, math.MaxFloat64},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dst := make([]float64, 1)
			Abs(dst, []float64{tt.in})
			if math.Float64bits(dst[0]) != math.Float64bits(tt.want) {
				t.Errorf("Abs(%v) = %v (bits: %016x), want %v (bits: %016x)",
					tt.in, dst[0], math.Float64bits(dst[0]), tt.want, math.Float64bits(tt.want))
			}
		})
	}

	// NaN: abs(NaN) should be NaN (sign bit cleared, but still NaN)
	t.Run("nan", func(t *testing.T) {
		dst := make([]float64, 1)
		Abs(dst, []float64{nan})
		if !math.IsNaN(dst[0]) {
			t.Errorf("Abs(NaN) = %v, want NaN", dst[0])
		}
	})

	// Negative NaN: abs(-NaN) should be NaN
	t.Run("negative_nan", func(t *testing.T) {
		negNaN := math.Float64frombits(math.Float64bits(nan) | (1 << 63))
		dst := make([]float64, 1)
		Abs(dst, []float64{negNaN})
		if !math.IsNaN(dst[0]) {
			t.Errorf("Abs(-NaN) = %v, want NaN", dst[0])
		}
		if math.Signbit(dst[0]) {
			t.Errorf("Abs(-NaN) has sign bit set, want positive NaN")
		}
	})
}

func TestNeg(t *testing.T) {
	a := []float64{1, -2, 3, -4, 5}
	dst := make([]float64, len(a))

	Neg(dst, a)

	want := []float64{-1, 2, -3, 4, -5}
	for i := range dst {
		if dst[i] != want[i] {
			t.Errorf("Neg()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}
}

func TestFMA(t *testing.T) {
	a := []float64{1, 2, 3, 4, 5}
	b := []float64{2, 3, 4, 5, 6}
	c := []float64{1, 1, 1, 1, 1}
	dst := make([]float64, len(a))

	FMA(dst, a, b, c)

	// dst[i] = a[i]*b[i] + c[i]
	want := []float64{3, 7, 13, 21, 31}
	for i := range dst {
		if dst[i] != want[i] {
			t.Errorf("FMA()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}
}

func TestClamp(t *testing.T) {
	a := []float64{-5, 0, 5, 10, 15}
	dst := make([]float64, len(a))

	Clamp(dst, a, 0, 10)

	want := []float64{0, 0, 5, 10, 10}
	for i := range dst {
		if dst[i] != want[i] {
			t.Errorf("Clamp()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}
}

func TestAccumulateAdd(t *testing.T) {
	tests := []struct {
		name   string
		dst    []float64
		src    []float64
		offset int
		want   []float64
	}{
		{
			"basic",
			[]float64{1, 2, 3, 4, 5},
			[]float64{10, 20},
			1,
			[]float64{1, 12, 23, 4, 5},
		},
		{
			"at start",
			[]float64{1, 2, 3, 4},
			[]float64{10, 20, 30},
			0,
			[]float64{11, 22, 33, 4},
		},
		{
			"at end",
			[]float64{1, 2, 3, 4},
			[]float64{10, 20},
			2,
			[]float64{1, 2, 13, 24},
		},
		{
			"empty src",
			[]float64{1, 2, 3},
			[]float64{},
			0,
			[]float64{1, 2, 3},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dst := make([]float64, len(tt.dst))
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
	dst := make([]float64, 5)
	src := []float64{1, 2}
	AccumulateAdd(dst, src, -1)
}

func TestAccumulateAdd_PanicsOverflow(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Errorf("Expected panic for overflow")
		}
	}()
	dst := make([]float64, 5)
	src := []float64{1, 2, 3}
	AccumulateAdd(dst, src, 4) // 4+3 > 5
}

// Benchmarks

func BenchmarkDotProduct_20(b *testing.B) {
	benchmarkDotProduct(b, 20)
}

func BenchmarkDotProduct_80(b *testing.B) {
	benchmarkDotProduct(b, 80)
}

func BenchmarkDotProduct_277(b *testing.B) {
	benchmarkDotProduct(b, 277)
}

func BenchmarkDotProduct_1000(b *testing.B) {
	benchmarkDotProduct(b, 1000)
}

func benchmarkDotProduct(b *testing.B, n int) {
	b.Helper()
	a := make([]float64, n)
	x := make([]float64, n)
	for i := range a {
		a[i] = float64(i)
		x[i] = float64(n - i)
	}

	b.ResetTimer()
	b.SetBytes(int64(n * 8 * 2)) // 2 slices of float64

	var result float64
	for i := 0; i < b.N; i++ {
		result = DotProduct(a, x)
	}
	_ = result
}

func BenchmarkAdd_1000(b *testing.B) {
	a := make([]float64, 1000)
	c := make([]float64, 1000)
	dst := make([]float64, 1000)
	for i := range a {
		a[i] = float64(i)
		c[i] = float64(i)
	}

	b.SetBytes(1000 * 8 * 3)

	for b.Loop() {
		Add(dst, a, c)
	}
}

func BenchmarkMul_1000(b *testing.B) {
	a := make([]float64, 1000)
	c := make([]float64, 1000)
	dst := make([]float64, 1000)
	for i := range a {
		a[i] = float64(i)
		c[i] = float64(i)
	}

	b.SetBytes(1000 * 8 * 3)

	for b.Loop() {
		Mul(dst, a, c)
	}
}

func BenchmarkSum_1000(b *testing.B) {
	a := make([]float64, 1000)
	for i := range a {
		a[i] = float64(i)
	}

	b.SetBytes(1000 * 8)

	var result float64
	for b.Loop() {
		result = Sum(a)
	}
	_ = result
}

func BenchmarkFMA_1000(b *testing.B) {
	a := make([]float64, 1000)
	c := make([]float64, 1000)
	d := make([]float64, 1000)
	dst := make([]float64, 1000)
	for i := range a {
		a[i] = float64(i)
		c[i] = float64(i)
		d[i] = float64(i)
	}

	b.SetBytes(1000 * 8 * 4)

	for b.Loop() {
		FMA(dst, a, c, d)
	}
}

func BenchmarkAccumulateAdd_1000(b *testing.B) {
	dst := make([]float64, 1000)
	src := make([]float64, 500)
	for i := range src {
		src[i] = float64(i)
	}

	b.SetBytes(500 * 8 * 2) // read src, read+write dst

	for b.Loop() {
		// Reset dst for consistent benchmark
		for i := range dst {
			dst[i] = float64(i)
		}
		AccumulateAdd(dst, src, 250)
	}
}

// Tests for MinIdx and MaxIdx

func TestMinIdx(t *testing.T) {
	tests := []struct {
		name string
		a    []float64
		want int
	}{
		{"empty", nil, -1},
		{"single", []float64{5}, 0},
		{"min at start", []float64{1, 2, 3, 4, 5}, 0},
		{"min at end", []float64{5, 4, 3, 2, 1}, 4},
		{"min in middle", []float64{5, 2, 8, 1, 9, 3}, 3},
		{"duplicates", []float64{3, 1, 4, 1, 5}, 1}, // First occurrence
		{"negative", []float64{-1, -5, -3, -2}, 1},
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

func TestMinIdx_Large(t *testing.T) {
	// Test with large slice to exercise SIMD paths
	n := 1000
	a := make([]float64, n)
	for i := range a {
		a[i] = float64(i + 100)
	}
	// Put minimum at position 777
	a[777] = -1.0

	got := MinIdx(a)
	if got != 777 {
		t.Errorf("MinIdx(large) = %v, want 777", got)
	}
}

func TestMaxIdx(t *testing.T) {
	tests := []struct {
		name string
		a    []float64
		want int
	}{
		{"empty", nil, -1},
		{"single", []float64{5}, 0},
		{"max at start", []float64{9, 2, 3, 4, 5}, 0},
		{"max at end", []float64{1, 2, 3, 4, 9}, 4},
		{"max in middle", []float64{5, 2, 8, 1, 3}, 2},
		{"duplicates", []float64{3, 5, 4, 5, 2}, 1}, // First occurrence
		{"negative", []float64{-5, -1, -3, -2}, 1},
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

func TestMaxIdx_Large(t *testing.T) {
	// Test with large slice to exercise SIMD paths
	n := 1000
	a := make([]float64, n)
	for i := range a {
		a[i] = float64(i)
	}
	// Put maximum at position 333
	a[333] = 99999.0

	got := MaxIdx(a)
	if got != 333 {
		t.Errorf("MaxIdx(large) = %v, want 333", got)
	}
}

// Tests for AddScaled

func TestAddScaled(t *testing.T) {
	dst := []float64{1, 2, 3, 4, 5, 6, 7, 8}
	s := []float64{1, 1, 1, 1, 1, 1, 1, 1}
	alpha := 2.0

	// dst[i] += alpha * s[i] = dst[i] + 2*1 = dst[i] + 2
	want := []float64{3, 4, 5, 6, 7, 8, 9, 10}

	AddScaled(dst, alpha, s)

	for i := range dst {
		if dst[i] != want[i] {
			t.Errorf("AddScaled()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}
}

func TestAddScaled_Large(t *testing.T) {
	// Test with large slice to exercise SIMD paths
	n := 1000
	dst := make([]float64, n)
	s := make([]float64, n)
	want := make([]float64, n)

	for i := range n {
		dst[i] = float64(i)
		s[i] = float64(i * 2)
		want[i] = float64(i) + 0.5*float64(i*2) // dst[i] + 0.5 * s[i]
	}

	AddScaled(dst, 0.5, s)

	for i := range dst {
		if math.Abs(dst[i]-want[i]) > 1e-10 {
			t.Errorf("AddScaled_Large()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}
}

func TestAddScaled_Empty(_ *testing.T) {
	// Should not panic on empty slices
	var dst, s []float64
	AddScaled(dst, 2.0, s)
}

func TestAddScaled_DifferentLengths(t *testing.T) {
	dst := []float64{1, 2, 3, 4, 5}
	s := []float64{10, 20, 30} // Shorter
	alpha := 1.0

	AddScaled(dst, alpha, s)

	// Only first 3 elements should be modified
	want := []float64{11, 22, 33, 4, 5}
	for i := range dst {
		if dst[i] != want[i] {
			t.Errorf("AddScaled_DifferentLengths()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}
}

func TestAddScaled_ZeroAlpha(t *testing.T) {
	dst := []float64{1, 2, 3, 4}
	s := []float64{10, 20, 30, 40}

	AddScaled(dst, 0.0, s)

	// dst should be unchanged
	want := []float64{1, 2, 3, 4}
	for i := range dst {
		if dst[i] != want[i] {
			t.Errorf("AddScaled_ZeroAlpha()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}
}

func TestAddScaled_NegativeAlpha(t *testing.T) {
	dst := []float64{10, 20, 30, 40}
	s := []float64{1, 2, 3, 4}

	AddScaled(dst, -2.0, s)

	// dst[i] += -2 * s[i]
	want := []float64{8, 16, 24, 32}
	for i := range dst {
		if dst[i] != want[i] {
			t.Errorf("AddScaled_NegativeAlpha()[%d] = %v, want %v", i, dst[i], want[i])
		}
	}
}

// Benchmarks for new functions

func BenchmarkMinIdx_1000(b *testing.B) {
	a := make([]float64, 1000)
	for i := range a {
		a[i] = float64(i)
	}
	a[500] = -1.0 // Put min in middle

	b.SetBytes(1000 * 8)

	var result int
	for b.Loop() {
		result = MinIdx(a)
	}
	_ = result
}

func BenchmarkMaxIdx_1000(b *testing.B) {
	a := make([]float64, 1000)
	for i := range a {
		a[i] = float64(i)
	}
	a[500] = 99999.0 // Put max in middle

	b.SetBytes(1000 * 8)

	var result int
	for b.Loop() {
		result = MaxIdx(a)
	}
	_ = result
}

// BenchmarkAddScaled sweeps sizes rather than pinning one. The old single row
// was n = 1000, which is 0 mod 4 and 0 mod 8, so it never executed the kernel's
// scalar tail and a per-call cost could not be separated from a per-element one
// (#204). 1001 is the ragged partner; 64 and 4096 bracket the cache behaviour.
func BenchmarkAddScaled(b *testing.B) {
	for _, n := range []int{64, 1000, 1001, 4096} {
		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			dst := make([]float64, n)
			s := make([]float64, n)
			for i := range dst {
				dst[i] = float64(i)
				s[i] = 1.0
			}

			b.SetBytes(int64(n * 8 * 3)) // read dst, read s, write dst

			for b.Loop() {
				AddScaled(dst, 2.0, s)
			}
		})
	}
}

// Tests for CubicInterpDot

// cubicInterpDotRef is a reference implementation for testing
func cubicInterpDotRef64(hist, a, b, c, d []float64, x float64) float64 {
	var sum float64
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
		x    float64
	}{
		{"empty", 0, 0.5},
		{"single", 1, 0.5},
		{"two", 2, 0.5},
		{"three", 3, 0.5},
		{"four", 4, 0.5},       // NEON vector width
		{"five", 5, 0.5},       // NEON + scalar remainder
		{"eight", 8, 0.5},      // AVX vector width
		{"nine", 9, 0.5},       // AVX + scalar remainder
		{"sixteen", 16, 0.5},   // 2x AVX vectors
		{"seventeen", 17, 0.5}, // 2x AVX + scalar remainder
		{"x=0", 16, 0.0},       // Edge case: x=0 means only a[] matters
		{"x=0.999", 16, 0.999}, // Near boundary
		{"x=1", 16, 1.0},       // Edge case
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

			hist := make([]float64, tt.n)
			a := make([]float64, tt.n)
			b := make([]float64, tt.n)
			c := make([]float64, tt.n)
			d := make([]float64, tt.n)

			for i := range tt.n {
				hist[i] = float64(i+1) * 0.1
				a[i] = float64(i) * 0.5
				b[i] = float64(i) * 0.3
				c[i] = float64(i) * 0.2
				d[i] = float64(i) * 0.1
			}

			got := CubicInterpDot(hist, a, b, c, d, tt.x)
			want := cubicInterpDotRef64(hist, a, b, c, d, tt.x)

			// Use relative tolerance for floating point comparison
			tol := 1e-10
			if want != 0 {
				tol = math.Abs(want) * 1e-10
			}
			if math.Abs(got-want) > tol {
				t.Errorf("CubicInterpDot() = %v, want %v, diff = %v", got, want, got-want)
			}
		})
	}
}

func TestCubicInterpDot_Large(t *testing.T) {
	// Test with 64 taps (typical for high-quality audio resampling)
	sizes := []int{32, 64, 100, 241, 1000}

	for _, n := range sizes {
		hist := make([]float64, n)
		a := make([]float64, n)
		b := make([]float64, n)
		c := make([]float64, n)
		d := make([]float64, n)

		for i := range n {
			hist[i] = float64(i+1) * 0.01
			a[i] = float64(i) * 0.1
			b[i] = float64(i) * 0.05
			c[i] = float64(i) * 0.02
			d[i] = float64(i) * 0.01
		}

		x := 0.75
		got := CubicInterpDot(hist, a, b, c, d, x)
		want := cubicInterpDotRef64(hist, a, b, c, d, x)

		// Use relative tolerance
		tol := math.Abs(want) * 1e-9
		if math.Abs(got-want) > tol {
			t.Errorf("CubicInterpDot(n=%d) = %v, want %v, diff = %v", n, got, want, got-want)
		}
	}
}

func TestCubicInterpDot_DifferentLengths(t *testing.T) {
	// Test with slices of different lengths - should use minimum
	hist := []float64{1, 2, 3, 4, 5}
	a := []float64{1, 1, 1, 1, 1, 1, 1}
	b := []float64{0.5, 0.5, 0.5}
	c := []float64{0.1, 0.1, 0.1, 0.1}
	d := []float64{0.01, 0.01, 0.01, 0.01, 0.01, 0.01}

	// Minimum length is 3 (from b)
	n := 3
	x := 0.5
	got := CubicInterpDot(hist, a, b, c, d, x)
	want := cubicInterpDotRef64(hist[:n], a[:n], b[:n], c[:n], d[:n], x)

	if math.Abs(got-want) > 1e-10 {
		t.Errorf("CubicInterpDot(different lengths) = %v, want %v", got, want)
	}
}

func TestCubicInterpDotUnsafe(t *testing.T) {
	n := 16
	hist := make([]float64, n)
	a := make([]float64, n)
	b := make([]float64, n)
	c := make([]float64, n)
	d := make([]float64, n)

	for i := range n {
		hist[i] = float64(i+1) * 0.1
		a[i] = float64(i) * 0.5
		b[i] = float64(i) * 0.3
		c[i] = float64(i) * 0.2
		d[i] = float64(i) * 0.1
	}

	x := 0.5
	got := CubicInterpDotUnsafe(hist, a, b, c, d, x)
	want := cubicInterpDotRef64(hist, a, b, c, d, x)

	if math.Abs(got-want) > 1e-10 {
		t.Errorf("CubicInterpDotUnsafe() = %v, want %v", got, want)
	}
}

func BenchmarkCubicInterpDot_64(b *testing.B) {
	benchmarkCubicInterpDot64(b, 64)
}

func BenchmarkCubicInterpDot_241(b *testing.B) {
	benchmarkCubicInterpDot64(b, 241)
}

func BenchmarkCubicInterpDot_1000(b *testing.B) {
	benchmarkCubicInterpDot64(b, 1000)
}

func benchmarkCubicInterpDot64(b *testing.B, n int) {
	b.Helper()
	hist := make([]float64, n)
	a := make([]float64, n)
	bb := make([]float64, n)
	c := make([]float64, n)
	d := make([]float64, n)

	for i := range n {
		hist[i] = float64(i+1) * 0.01
		a[i] = float64(i) * 0.1
		bb[i] = float64(i) * 0.05
		c[i] = float64(i) * 0.02
		d[i] = float64(i) * 0.01
	}

	x := 0.75
	b.ResetTimer()
	b.SetBytes(int64(n * 8 * 5)) // 5 slices of float64

	var result float64
	for i := 0; i < b.N; i++ {
		result = CubicInterpDot(hist, a, bb, c, d, x)
	}
	_ = result
}

func TestSigmoid(t *testing.T) {
	testCases := []struct {
		name string
		src  []float64
	}{
		{"zeros", []float64{0, 0, 0, 0, 0, 0, 0, 0}},
		{"ones", []float64{1, 1, 1, 1, 1, 1, 1, 1}},
		{"negative", []float64{-1, -2, -3, -4, -5, -6, -7, -8}},
		{"positive", []float64{1, 2, 3, 4, 5, 6, 7, 8}},
		{"mixed", []float64{-3, -1, 0, 1, 3, -5, 5, -8}},
		{"large_positive", []float64{10, 20, 30}},
		{"large_negative", []float64{-10, -20, -30}},
		{"nine_elements", []float64{-2, -1, 0, 1, 2, 3, 4, 5, 6}},
		{"seventeen", make([]float64, 17)},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			dst := make([]float64, len(tc.src))
			Sigmoid(dst, tc.src)

			// Verify all values are in [0,1]
			for i, v := range dst {
				// Reject NaN/Inf explicitly: ordered comparisons are always
				// false for NaN, so a NaN result would otherwise pass silently.
				if math.IsNaN(v) || math.IsInf(v, 0) {
					t.Errorf("sigmoid(%v) = %v, expected a finite value", tc.src[i], v)
					continue
				}
				if v < 0 || v > 1 {
					t.Errorf("sigmoid(%v) = %v, want in range [0,1]", tc.src[i], v)
				}

				// Verify accuracy against the reference sigmoid. Use relative
				// error for values away from zero and absolute error near zero,
				// where the deep tail saturates to a tiny magnitude and relative
				// error stops being meaningful. Mirrors the f64 Tanh assertion.
				expected := 1.0 / (1.0 + math.Exp(-tc.src[i]))
				diff := math.Abs(v - expected)
				var relErr float64
				if math.Abs(expected) > 1e-10 {
					relErr = diff / math.Abs(expected)
				} else {
					relErr = diff
				}
				if relErr > 1e-4 {
					t.Errorf("sigmoid(%v) = %v, want %v (error: %v)", tc.src[i], v, expected, relErr)
				}
			}

			// Verify special values
			if len(tc.src) > 0 && tc.src[0] == 0 {
				want := 0.5
				if math.Abs(dst[0]-want) > 1e-6 {
					t.Errorf("sigmoid(0) = %v, want ~%v", dst[0], want)
				}
			}

			// Test in-place operation consistency
			inPlace := make([]float64, len(tc.src))
			copy(inPlace, tc.src)
			SigmoidInPlace(inPlace)
			for i := range dst {
				// math.Abs(NaN) > tol is false, so guard against a NaN
				// regression that the difference check would miss.
				if math.IsNaN(inPlace[i]) || math.Abs(dst[i]-inPlace[i]) > 1e-10 {
					t.Errorf("SigmoidInPlace mismatch at %d: got %v, want %v", i, inPlace[i], dst[i])
				}
			}
		})
	}
}

func TestReLU(t *testing.T) {
	src := []float64{-5, -2, -0.5, 0, 0.5, 2, 5}
	want := []float64{0, 0, 0, 0, 0.5, 2, 5}
	dst := make([]float64, len(src))

	ReLU(dst, src)
	for i := range dst {
		if dst[i] != want[i] {
			t.Errorf("ReLU at %d: got %v, want %v", i, dst[i], want[i])
		}
	}

	// Test in-place
	inPlace := make([]float64, len(src))
	copy(inPlace, src)
	ReLUInPlace(inPlace)
	for i := range inPlace {
		if inPlace[i] != want[i] {
			t.Errorf("ReLUInPlace at %d: got %v, want %v", i, inPlace[i], want[i])
		}
	}
}

func TestClampScale(t *testing.T) {
	src := []float64{-5, 0, 5, 10, 15}
	dst := make([]float64, len(src))
	minVal := 0.0
	maxVal := 10.0
	scale := 0.1

	ClampScale(dst, src, minVal, maxVal, scale)

	// After clamping to [0,10] and scaling by 0.1:
	// -5 -> 0 -> 0*0.1 = 0
	// 0 -> 0 -> 0*0.1 = 0
	// 5 -> 5 -> 5*0.1 = 0.5
	// 10 -> 10 -> 10*0.1 = 1.0
	// 15 -> 10 -> 10*0.1 = 1.0
	want := []float64{0, 0, 0.5, 1.0, 1.0}

	for i := range dst {
		if math.Abs(dst[i]-want[i]) > 1e-10 {
			t.Errorf("ClampScale at %d: got %v, want %v", i, dst[i], want[i])
		}
	}
}

func TestTanh(t *testing.T) {
	// Test cases with various input ranges including extreme values that trigger clamping
	testCases := []struct {
		name string
		src  []float64
	}{
		{"zeros", []float64{0, 0, 0, 0, 0, 0, 0, 0}},
		{"ones", []float64{1, 1, 1, 1, 1, 1, 1, 1}},
		{"negative", []float64{-1, -2, -3, -4, -5, -6, -7, -8}},
		{"positive", []float64{1, 2, 3, 4, 5, 6, 7, 8}},
		{"mixed", []float64{-3, -1, 0, 1, 3, -5, 5, -8}},
		// Extreme values that MUST trigger clamping (clamp range is ±20 for 2x)
		// These values test the FMIN/FMAX instructions - critical for validating
		// correct instruction encodings (.2D vs .4S)
		{"extreme_positive", []float64{15, 20, 50, 100}},
		{"extreme_negative", []float64{-15, -20, -50, -100}},
		{"extreme_mixed", []float64{-100, -50, -20, -10, 0, 10, 20, 50, 100}},
		// Various sizes to test NEON vectorized path (2-wide for f64) and scalar remainder
		{"size_1", []float64{2.5}},
		{"size_2", []float64{-1, 1}},        // exact NEON width for f64
		{"size_3", []float64{-1, 0, 1}},     // NEON + 1 scalar
		{"size_4", []float64{-2, -1, 1, 2}}, // 2x NEON
		{"size_5", []float64{-2, -1, 0, 1, 2}},
		{"size_7", []float64{-3, -2, -1, 0, 1, 2, 3}},
		{"size_9", []float64{-4, -3, -2, -1, 0, 1, 2, 3, 4}},
		{"size_17", make([]float64, 17)},
	}

	// Fill size_17 with values including extremes
	for i := range 17 {
		testCases[len(testCases)-1].src[i] = float64(i-8) * 10 // -80 to +80
	}

	// Note: The NEON exp polynomial approximation (5-term Horner) provides ~5 significant
	// digits of accuracy. This is sufficient for neural network activation functions.
	// For higher precision, more polynomial terms would be needed.
	const epsilon = 1e-4 // Acceptable relative error for polynomial approximation

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			dst := make([]float64, len(tc.src))
			Tanh(dst, tc.src)

			for i, v := range dst {
				// Reject NaN/Inf explicitly: ordered comparisons below are
				// always false for NaN, so a NaN result would otherwise slip
				// through both the range and accuracy checks unnoticed.
				if math.IsNaN(v) || math.IsInf(v, 0) {
					t.Errorf("Tanh(%v)[%d] = %v, expected a finite value", tc.src[i], i, v)
					continue
				}

				// Verify results are in valid range [-1, 1]
				if v < -1 || v > 1 {
					t.Errorf("Tanh(%v)[%d] = %v, expected value in range [-1, 1]", tc.src[i], i, v)
				}

				// Verify accuracy against math.Tanh
				expected := math.Tanh(tc.src[i])
				diff := math.Abs(v - expected)

				// Use relative error for values away from zero, absolute for near-zero
				var relErr float64
				if math.Abs(expected) > 1e-10 {
					relErr = diff / math.Abs(expected)
				} else {
					relErr = diff
				}

				if relErr > epsilon {
					t.Errorf("Tanh(%v)[%d] = %v, want %v (error: %v)", tc.src[i], i, v, expected, relErr)
				}
			}
		})
	}

	// Test in-place operation
	t.Run("in_place", func(t *testing.T) {
		src := []float64{-100, -50, -10, -1, 0, 1, 10, 50, 100}
		dst := make([]float64, len(src))
		Tanh(dst, src)

		inPlace := make([]float64, len(src))
		copy(inPlace, src)
		TanhInPlace(inPlace)

		for i := range dst {
			// math.Abs(NaN) > tol is false, so guard against a NaN regression
			// that the difference check would miss.
			if math.IsNaN(inPlace[i]) || math.Abs(dst[i]-inPlace[i]) > 1e-10 {
				t.Errorf("TanhInPlace()[%d] = %v, Tanh() = %v, expected same", i, inPlace[i], dst[i])
			}
		}
	})
}

// TestTanhAccuracy bounds the relative error of Tanh from the smallest nonzero value to past the clamp and for
// an infinity, and checks that no result is outside [-1, 1] and that a zero keeps its sign.
func TestTanhAccuracy(t *testing.T) {
	const minExp, maxExp, steps = -1074, 5, 100 // steps per power of two
	src := make([]float64, 0, 4+2*steps*(maxExp-minExp))
	src = append(src, 0, math.Copysign(0, -1), math.Inf(1), math.Inf(-1))
	for i := range steps * (maxExp - minExp) {
		x := math.Exp2(minExp + float64(i)/steps)
		src = append(src, x, -x)
	}
	dst := make([]float64, len(src))
	Tanh(dst, src)

	for i, x := range src {
		got, want := dst[i], math.Tanh(x)
		if x == 0 {
			if !bitsEqF64(got, want) {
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
	src := []float64{-2, -1, 0, 1, 2}
	dst := make([]float64, len(src))

	Exp(dst, src)

	// Verify exp(0) = 1
	if len(dst) > 2 && math.Abs(dst[2]-1.0) > 1e-10 {
		t.Errorf("exp(0) = %v, want 1.0", dst[2])
	}

	// Verify all values are positive
	for i, v := range dst {
		if v <= 0 {
			t.Errorf("exp(%v) = %v, want positive", src[i], v)
		}
	}

	// Test in-place
	inPlace := make([]float64, len(src))
	copy(inPlace, src)
	ExpInPlace(inPlace)
	for i := range dst {
		// math.Abs(NaN) > tol is false, so guard against a NaN regression
		// that the difference check would miss.
		if math.IsNaN(inPlace[i]) || math.Abs(dst[i]-inPlace[i]) > 1e-10 {
			t.Errorf("ExpInPlace mismatch at %d: got %v, want %v", i, inPlace[i], dst[i])
		}
	}
}

// TestExpAccuracy checks Exp against math.Exp across the full clamp range,
// exercising both the SIMD body (len >= 4, two lanes per iteration) and the
// scalar remainder. The reference mirrors the pure-Go fallback semantics:
// inputs are clamped to [-709, 709], large-positive results saturate at
// exp(709), and large-negative inputs underflow to 0. The exp core uses a
// degree-5 polynomial, so the achievable relative error is ~3e-6.
func TestExpAccuracy(t *testing.T) {
	src := []float64{
		-720, -709, -100, -20, -10, -5, -2, -1,
		-0.5, 0, 0.5, 1, 2, 5, 10, 100,
		709, 720, 3.3, -3.3, 7.7, // 21 elements: SIMD body + remainder
	}
	dst := make([]float64, len(src))
	Exp(dst, src)

	for i, x := range src {
		got := dst[i]
		if math.IsNaN(got) || got < 0 {
			t.Errorf("Exp(%v)[%d] = %v, expected a finite non-negative value", x, i, got)
			continue
		}
		var want float64
		switch {
		case x > 709:
			want = math.Exp(709)
		case x < -709:
			want = 0
		default:
			want = math.Exp(x)
		}
		diff := math.Abs(got - want)
		relErr := diff
		if math.Abs(want) > 1e-12 {
			relErr = diff / math.Abs(want)
		}
		if relErr > 1e-5 {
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
			fn   func(dst, src []float64)
		}{
			{"Sigmoid", Sigmoid}, {"Tanh", Tanh}, {"Exp", Exp}, {"ReLU", ReLU},
			{"Clamp", func(dst, src []float64) { Clamp(dst, src, -1, 1) }},
			{"ClampScale", func(dst, src []float64) { ClampScale(dst, src, -1, 1, 2) }},
			{"Log10Floored", func(dst, src []float64) { Log10Floored(dst, src, 1e-3) }},
		} {
			for n := 1; n <= 9; n++ { // one AVX-512 block and one element more
				for at := range n {
					src, dst := make([]float64, n), make([]float64, n)
					src[at] = math.NaN()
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
// remainder loop is exercised alongside the SIMD body (the AVX body consumes
// 4 elements at a time, the NEON body 2, for float64).
func TestExpLengths(t *testing.T) {
	for n := 1; n <= 33; n++ {
		src := make([]float64, n)
		dst := make([]float64, n)
		for i := range src {
			src[i] = -6.0 + 0.7*float64(i)
		}
		Exp(dst, src)
		for i, x := range src {
			want := math.Exp(x)
			diff := math.Abs(dst[i] - want)
			relErr := diff
			if math.Abs(want) > 1e-12 {
				relErr = diff / math.Abs(want)
			}
			if relErr > 1e-5 {
				t.Errorf("len=%d Exp(%v)[%d] = %v, want %v (relErr %v)", n, x, i, dst[i], want, relErr)
			}
		}
	}
}

// TestSigmoidAccuracy sweeps a fine grid through the SIMD body plus the
// tail/clamp regions, asserting tight accuracy against the reference
// 1/(1+exp(-x)). It locks in the accurate exp-based kernel that replaced the
// old fast rational approximation 0.5+0.5*x/(1+|x|) (issue #33), whose error
// reached several percent in the mid-range.
func TestSigmoidAccuracy(t *testing.T) {
	// Dense grid (-30..30 step 0.25 = 241 points) across the active transition
	// region, plus the 7 boundary/clamp values appended below.
	src := make([]float64, 0, 248)
	for x := -30.0; x <= 30.0; x += 0.25 {
		src = append(src, x)
	}
	// Boundary and beyond-clamp values (z = -x is clamped to ±709).
	src = append(src, -720, -709, -100, 0, 100, 709, 720)
	dst := make([]float64, len(src))
	Sigmoid(dst, src)

	for i, x := range src {
		got := dst[i]
		if math.IsNaN(got) || math.IsInf(got, 0) || got < 0 || got > 1 {
			t.Errorf("Sigmoid(%v)[%d] = %v, want a finite value in [0,1]", x, i, got)
			continue
		}
		want := 1.0 / (1.0 + math.Exp(-x))
		diff := math.Abs(got - want)
		relErr := diff
		if math.Abs(want) > 1e-12 {
			relErr = diff / math.Abs(want)
		}
		if relErr > 1e-5 {
			t.Errorf("Sigmoid(%v)[%d] = %v, want %v (relErr %v)", x, i, got, want, relErr)
		}
	}
}

// TestSigmoidLengths runs Sigmoid over every length from 1 to 33 so the scalar
// remainder loop is exercised alongside the SIMD body (the AVX body consumes
// 4 elements at a time, the NEON body 2, for float64).
func TestSigmoidLengths(t *testing.T) {
	for n := 1; n <= 33; n++ {
		src := make([]float64, n)
		dst := make([]float64, n)
		for i := range src {
			src[i] = -6.0 + 0.7*float64(i)
		}
		Sigmoid(dst, src)
		for i, x := range src {
			want := 1.0 / (1.0 + math.Exp(-x))
			diff := math.Abs(dst[i] - want)
			relErr := diff
			if math.Abs(want) > 1e-12 {
				relErr = diff / math.Abs(want)
			}
			if relErr > 1e-5 {
				t.Errorf("len=%d Sigmoid(%v)[%d] = %v, want %v (relErr %v)", n, x, i, dst[i], want, relErr)
			}
		}
	}
}
