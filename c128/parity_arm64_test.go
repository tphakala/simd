//go:build arm64

package c128

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

// mulRef and mulConjRef round every product before the sum. The conversions keep the compiler from
// fusing the two, which it does in mulGo on arm64.
func mulRef(a, b complex128) complex128 {
	ar, ai, br, bi := real(a), imag(a), real(b), imag(b)
	return complex(float64(ar*br)-float64(ai*bi), float64(ar*bi)+float64(ai*br))
}

func mulConjRef(a, b complex128) complex128 {
	ar, ai, br, bi := real(a), imag(a), real(b), imag(b)
	return complex(float64(ar*br)+float64(ai*bi), float64(ai*br)-float64(ar*bi))
}

// dotRef adds the products of the even and of the odd elements up on their own, like the kernels.
func dotRef(a, b []complex128, mul func(a, b complex128) complex128) complex128 {
	var even, odd complex128
	n := len(a) &^ 1
	for i := 0; i < n; i += 2 {
		even += mul(a[i], b[i])
		odd += mul(a[i+1], b[i+1])
	}
	sum := even + odd
	if n < len(a) {
		sum += mul(a[n], b[n])
	}
	return sum
}

// checkBits reports two values that differ in a bit. It prints the bits, because %v shows neither the
// sign nor the payload of a NaN.
func checkBits(t *testing.T, got, want complex128, format string, args ...any) {
	t.Helper()
	if !aliasEqC128(got, want) {
		t.Errorf("%s: got (%#016x, %#016x), want (%#016x, %#016x)", fmt.Sprintf(format, args...),
			math.Float64bits(real(got)), math.Float64bits(imag(got)),
			math.Float64bits(real(want)), math.Float64bits(imag(want)))
	}
}

// TestNEONParity asserts that the kernels of each NEON tier return every bit of a scalar loop without
// fused operations, so that all arm64 cores agree. The inputs have a NaN or infinities, but not both:
// with NaNs of two kinds in one element, the one that comes out depends on the order of the operands.
func TestNEONParity(t *testing.T) {
	nan := math.Float64frombits(0xFFF8000000000123) // negative, so that a flipped sign shows
	inputs := map[string][]float64{
		"finite": nil,
		"nan":    {nan},
		"special": {
			0, math.Copysign(0, -1), math.Inf(1), math.Inf(-1), math.MaxFloat64, -math.MaxFloat64,
			math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64, 1, -1,
		},
	}
	each := func(f func(a, b complex128) complex128) func(dst, a, b []complex128) {
		return func(dst, a, b []complex128) {
			for i := range dst {
				dst[i] = f(a[i], b[i])
			}
		}
	}
	// reals stores the results of f as real parts.
	reals := func(f func(dst []float64, a []complex128)) func(dst, a, b []complex128) {
		return func(dst, a, _ []complex128) {
			r := make([]float64, len(dst))
			f(r, a)
			for i := range dst {
				dst[i] = complex(r[i], 0)
			}
		}
	}
	absSqRef := func(a complex128) float64 {
		return float64(real(a)*real(a)) + float64(imag(a)*imag(a))
	}
	ops := []struct {
		name      string
		got, want func(dst, a, b []complex128)
	}{
		{"Mul", Mul, each(mulRef)},
		{"MulConj", MulConj, each(mulConjRef)},
		{"Scale", func(dst, a, b []complex128) { Scale(dst, a, b[len(dst)]) },
			func(dst, a, b []complex128) {
				for i := range dst {
					dst[i] = mulRef(a[i], b[len(dst)])
				}
			}},
		{"Add", Add, addGo},
		{"Sub", Sub, subGo},
		{"Conj", func(dst, a, _ []complex128) { Conj(dst, a) }, func(dst, a, _ []complex128) { conjGo(dst, a) }},
		{"AbsSq", reals(AbsSq), each(func(a, _ complex128) complex128 { return complex(absSqRef(a), 0) })},
		{"Abs", reals(Abs), each(func(a, _ complex128) complex128 { return complex(math.Sqrt(absSqRef(a)), 0) })},
		{"FromReal", func(dst, a, _ []complex128) {
			src := make([]float64, len(dst))
			for i := range src {
				src[i] = real(a[i])
			}
			FromReal(dst, src)
		}, each(func(a, _ complex128) complex128 { return complex(real(a), 0) })},
	}
	forTiers(t, func(t *testing.T) {
		t.Helper()
		if !hasNEON {
			t.Skip("the Go loops fuse")
		}
		for name, values := range inputs {
			r := rand.New(rand.NewPCG(457, 0))
			value := func() float64 {
				if len(values) > 0 && r.IntN(4) == 0 {
					return values[r.IntN(len(values))]
				}
				return r.NormFloat64()
			}
			for n := range 70 {
				a, b := make([]complex128, n+1), make([]complex128, n+1)
				for i := range a {
					a[i], b[i] = complex(value(), value()), complex(value(), value())
				}
				for _, op := range ops {
					got, want := make([]complex128, n), make([]complex128, n)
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
