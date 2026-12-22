package f64

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

// int32MulPath is one implementation of Int32ToFloat64Mul that a test can call directly.
type int32MulPath struct {
	name string
	fn   func(dst []float64, src []int32, b []float64)
}

// checkInt32ToFloat64Mul compares every path with the formula, bit for bit, into a
// separate dst and with dst on top of b. A NaN only has to be a NaN.
func checkInt32ToFloat64Mul(t *testing.T, src []int32, b []float64) {
	t.Helper()
	const sentinel = 12345.5
	n := len(src)
	paths := append([]int32MulPath{
		{"Int32ToFloat64Mul", Int32ToFloat64Mul}, {"Go", int32ToFloat64MulGo},
	}, int32MulPaths()...)
	for _, p := range paths {
		dst, inPlace := make([]float64, n+1), make([]float64, n+1)
		copy(inPlace, b)
		dst[n], inPlace[n] = sentinel, sentinel
		p.fn(dst[:n], src, b)
		p.fn(inPlace[:n], src, inPlace[:n])
		for i := range n {
			want := float64(src[i]) * b[i]
			if !bitsEqF64(dst[i], want) || !bitsEqF64(inPlace[i], want) {
				t.Fatalf("%s: n=%d i=%d: %d * %v = %v, in place %v, want %v", p.name, n, i, src[i], b[i], dst[i], inPlace[i], want)
			}
		}
		if dst[n] != sentinel || inPlace[n] != sentinel {
			t.Fatalf("%s: n=%d: wrote past len(dst)", p.name, n)
		}
	}
}

// TestInt32ToFloat64MulMatchesFormula covers every tail length with arbitrary bits, and
// each edge sample times each edge factor in every lane.
func TestInt32ToFloat64MulMatchesFormula(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x132F, 64))
	for n := range 70 {
		src, b := make([]int32, n), make([]float64, n)
		for i := range src {
			src[i], b[i] = int32(rng.Uint32()), math.Float64frombits(rng.Uint64())
		}
		checkInt32ToFloat64Mul(t, src, b)
	}
	samples := []int32{math.MinInt32, math.MinInt32 + 1, -(1<<24 + 1), -1, 0, 1, 1<<24 + 1, math.MaxInt32}
	factors := []float64{
		0, math.Copysign(0, -1), 1, -1.0 / 3, math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64,
		0x1p-1022, math.MaxFloat64, math.Inf(1), math.Inf(-1), math.NaN(),
	}
	n := len(samples) * len(factors)
	src, b := make([]int32, n+8), make([]float64, n+8)
	for i := range src {
		src[i], b[i] = samples[i%len(samples)], factors[i%len(factors)] // the two lengths have no common factor
	}
	for lane := range 8 {
		checkInt32ToFloat64Mul(t, src[lane:lane+n], b[lane:lane+n])
	}
}

// TestInt32ToFloat64MulShortestLength covers the length rule: the shortest slice decides,
// and nothing after that element is written.
func TestInt32ToFloat64MulShortestLength(t *testing.T) {
	const long, short = 40, 17
	for _, tc := range []struct{ dst, src, b, want int }{
		{short, long, long, short}, {long, short, long, short}, {long, long, short, short}, {0, long, long, 0}, {long, 0, long, 0}, {long, long, 0, 0},
	} {
		dst, src, b := make([]float64, tc.dst), make([]int32, tc.src), make([]float64, tc.b)
		for i := range dst {
			dst[i] = -1
		}
		for i := range src {
			src[i] = 3
		}
		for i := range b {
			b[i] = 0.5
		}
		Int32ToFloat64Mul(dst, src, b)
		for i, got := range dst {
			want := -1.0
			if i < tc.want {
				want = 1.5
			}
			if got != want {
				t.Fatalf("lengths %d, %d, %d: dst[%d] = %v, want %v", tc.dst, tc.src, tc.b, i, got, want)
			}
		}
	}
}

// TestInt32ToFloat64MulAllocs declares the arrays inside the measured closure: a function
// variable in the dispatch would move them to the heap (#326).
func TestInt32ToFloat64MulAllocs(t *testing.T) {
	if n := testing.AllocsPerRun(100, func() {
		var dst, b [64]float64
		var src [64]int32
		Int32ToFloat64Mul(dst[:], src[:], b[:])
		Int32ToFloat64Mul(dst[:3], src[:], b[:])
	}); n != 0 {
		t.Errorf("%v allocs per run, want 0", n)
	}
}

func BenchmarkInt32ToFloat64Mul(b *testing.B) {
	for _, n := range []int{8, 16, 64, 256, 4096} {
		dst, src, factor := make([]float64, n), make([]int32, n), make([]float64, n)
		for i := range src {
			src[i], factor[i] = int32(i*77777), 1/float64(i+1)
		}
		b.Run(fmt.Sprintf("SIMD_%d", n), func(b *testing.B) {
			b.SetBytes(int64(n * 4))
			for b.Loop() {
				Int32ToFloat64Mul(dst, src, factor)
			}
		})
		b.Run(fmt.Sprintf("Go_%d", n), func(b *testing.B) {
			b.SetBytes(int64(n * 4))
			for b.Loop() {
				int32ToFloat64MulGo(dst, src, factor)
			}
		})
	}
}
