//go:build arm64

package c64

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

// mulRef and mulConjRef round every product before the sum. The conversions keep the compiler from
// fusing the two, which it does in mulGo on arm64.
func mulRef(a, b complex64) complex64 {
	ar, ai, br, bi := real(a), imag(a), real(b), imag(b)
	return complex(float32(ar*br)-float32(ai*bi), float32(ar*bi)+float32(ai*br))
}

func mulConjRef(a, b complex64) complex64 {
	ar, ai, br, bi := real(a), imag(a), real(b), imag(b)
	return complex(float32(ar*br)+float32(ai*bi), float32(ai*br)-float32(ar*bi))
}

// dotRef adds the products up in four sums, one per lane, and joins them pairwise like the kernels. The
// elements that do not fill a vector come last, one by one.
func dotRef(a, b []complex64, mul func(a, b complex64) complex64) complex64 {
	var lanes [4]complex64
	n := len(a) &^ 3
	for i := range n {
		lanes[i%4] += mul(a[i], b[i])
	}
	sum := (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
	for i := n; i < len(a); i++ {
		sum += mul(a[i], b[i])
	}
	return sum
}

// checkBits reports two values that differ in a bit. It prints the bits, because %v shows neither the
// sign nor the payload of a NaN.
func checkBits(t *testing.T, got, want complex64, format string, args ...any) {
	t.Helper()
	if !aliasEqC64(got, want) {
		t.Errorf("%s: got (%#08x, %#08x), want (%#08x, %#08x)", fmt.Sprintf(format, args...),
			math.Float32bits(real(got)), math.Float32bits(imag(got)),
			math.Float32bits(real(want)), math.Float32bits(imag(want)))
	}
}

// TestNEONParity asserts that the kernels of each NEON tier return every bit of a scalar loop without
// fused operations, so that all arm64 cores agree. The inputs have a NaN or infinities, but not both:
// with NaNs of two kinds in one element, the one that comes out depends on the order of the operands.
func TestNEONParity(t *testing.T) {
	nan := math.Float32frombits(0xFFC00123) // negative, so that a flipped sign shows
	inputs := map[string][]float32{
		"finite": nil,
		"nan":    {nan},
		"special": {
			0, float32(math.Copysign(0, -1)), float32(math.Inf(1)), float32(math.Inf(-1)), math.MaxFloat32, -math.MaxFloat32,
			math.SmallestNonzeroFloat32, -math.SmallestNonzeroFloat32, 1, -1,
		},
	}
	each := func(f func(a, b complex64) complex64) func(dst, a, b []complex64) {
		return func(dst, a, b []complex64) {
			for i := range dst {
				dst[i] = f(a[i], b[i])
			}
		}
	}
	// reals stores the results of f as real parts.
	reals := func(f func(dst []float32, a []complex64)) func(dst, a, b []complex64) {
		return func(dst, a, _ []complex64) {
			r := make([]float32, len(dst))
			f(r, a)
			for i := range dst {
				dst[i] = complex(r[i], 0)
			}
		}
	}
	absSqRef := func(a complex64) float32 {
		return float32(real(a)*real(a)) + float32(imag(a)*imag(a))
	}
	ops := []struct {
		name      string
		got, want func(dst, a, b []complex64)
	}{
		{"Mul", Mul, each(mulRef)},
		{"MulConj", MulConj, each(mulConjRef)},
		{"Scale", func(dst, a, b []complex64) { Scale(dst, a, b[len(dst)]) },
			func(dst, a, b []complex64) {
				for i := range dst {
					dst[i] = mulRef(a[i], b[len(dst)])
				}
			}},
		{"Add", Add, addGo},
		{"Sub", Sub, subGo},
		{"Conj", func(dst, a, _ []complex64) { Conj(dst, a) }, func(dst, a, _ []complex64) { conjGo(dst, a) }},
		{"AbsSq", reals(AbsSq), each(func(a, _ complex64) complex64 { return complex(absSqRef(a), 0) })},
		{"Abs", reals(Abs), each(func(a, _ complex64) complex64 { return complex(float32(math.Sqrt(float64(absSqRef(a)))), 0) })},
		{"FromReal", func(dst, a, _ []complex64) {
			src := make([]float32, len(dst))
			for i := range src {
				src[i] = real(a[i])
			}
			FromReal(dst, src)
		}, each(func(a, _ complex64) complex64 { return complex(real(a), 0) })},
	}
	forTiers(t, func(t *testing.T) {
		t.Helper()
		if !hasNEON {
			t.Skip("the Go loops fuse")
		}
		for name, values := range inputs {
			r := rand.New(rand.NewPCG(463, 0))
			value := func() float32 {
				if len(values) > 0 && r.IntN(4) == 0 {
					return values[r.IntN(len(values))]
				}
				return float32(r.NormFloat64())
			}
			for n := range 70 {
				a, b := make([]complex64, n+1), make([]complex64, n+1)
				for i := range a {
					a[i], b[i] = complex(value(), value()), complex(value(), value())
				}
				for _, op := range ops {
					got, want := make([]complex64, n), make([]complex64, n)
					op.got(got, a, b)
					op.want(want, a, b)
					for i := range want {
						checkBits(t, got[i], want[i], "%s of %d elements, %s, index %d", op.name, n, name, i)
					}
				}
				checkBits(t, DotProduct(a, b), dotRef(a, b, mulRef), "DotProduct of %d elements, %s", len(a), name)
				checkBits(t, DotProductConj(a, b), dotRef(a, b, mulConjRef), "DotProductConj of %d elements, %s", len(a), name)
			}
		}
	})
}
