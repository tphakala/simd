//go:build (linux || darwin) && (amd64 || arm64)

package f64

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/tphakala/simd/cpu"
	"github.com/tphakala/simd/internal/memtest"
)

// powVector returns the number of elements from which on Pow and PowElem use the kernels on this CPU.
// It does not ask logSIMDOK, so that a wrong gate is noticed.
func powVector(t *testing.T) int {
	t.Helper()
	switch {
	case cpu.X86.AVX2 && cpu.X86.FMA:
		return 4
	case cpu.ARM64.NEON:
		return 2
	}
	t.Skip("no kernel for this CPU")
	return 0
}

// TestPowKernelLengths checks that the pow kernels stay inside a slice of any length and give an
// element the same bits in each, and that Pow and PowElem use them from one vector of elements on,
// and math.Pow below that.
func TestPowKernelLengths(t *testing.T) {
	vector := powVector(t)
	const maxN, p = 40, float64(0.4)
	rng := rand.New(rand.NewPCG(331, 2))
	base, exps := make([]float64, maxN), make([]float64, maxN)
	kernel, ref := make([]float64, maxN), make([]float64, maxN)
	for i := range base {
		exps[i] = p
		for kernel[i] == ref[i] { // until the kernel and math.Pow differ
			base[i] = math.Exp(4*rng.Float64() - 2)
			powSIMD64(kernel[i:i+1], base[i:i+1], p)
			ref[i] = math.Pow(base[i], p)
		}
	}
	for _, side := range memtest.Sides {
		srcs, es, dsts := memtest.Guarded[float64](t, side, maxN), memtest.Guarded[float64](t, side, maxN), memtest.Guarded[float64](t, side, maxN)
		for n := 1; n <= maxN; n++ {
			src, e, dst := memtest.Touching(srcs, side, n), memtest.Touching(es, side, n), memtest.Touching(dsts, side, n)
			copy(src, base)
			copy(e, exps)
			public := kernel
			if n < vector {
				public = ref
			}
			for _, c := range []struct {
				name string
				fn   func()
				want []float64
			}{
				{"powSIMD64", func() { powSIMD64(dst, src, p) }, kernel},
				{"powElemSIMD64", func() { powElemSIMD64(dst, src, e) }, kernel},
				{"Pow", func() { Pow(dst, src, p) }, public},
				{"PowElem", func() { PowElem(dst, src, e) }, public},
			} {
				clear(dst)
				c.fn()
				for i := range dst {
					if dst[i] != c.want[i] {
						t.Fatalf("%s: n=%d element %d = %v, want %v", c.name, n, i, dst[i], c.want[i])
					}
				}
			}
		}
	}
}

// TestPowScansMatchPredicates checks that the vector scans accept and reject what the test of one
// element does, for each class of float64 at each place of the slice, which touches a guard page on
// one side and then on the other. No other test sees a scan that rejects too much: the results stay
// the same and only take longer.
func TestPowScansMatchPredicates(t *testing.T) {
	const maxN = 11 // two AVX2 passes and a last block that overlaps them
	vector := powVector(t)
	for _, k := range []struct {
		name string
		scan func(a []float64) bool
		ok   func(x float64) bool
	}{{"posFinite", posFiniteSIMD64, posFinite64}, {"allFinite", allFiniteSIMD64, finite64}} {
		for _, side := range memtest.Sides {
			mem := memtest.Guarded[float64](t, side, maxN)
			for n := vector; n <= maxN; n++ {
				s := memtest.Touching(mem, side, n)
				for i := range s {
					s[i] = 1
				}
				for i := range s {
					for _, bits := range []uint64{
						0, 1, 0x00000000ffffffff, 0x000fffffffffffff, 0x0010000000000000, 0x7fefffffffffffff, 0x7ff0000000000000,
						0x7ff0000000000001, 0x7ff8000000000000, 0x7fffffffffffffff, 0x8000000000000000, 0x8000000000000001,
						0xbff0000000000000, 0xffefffffffffffff, 0xfff0000000000000, 0xfff8000000000000, 0xffffffffffffffff,
					} {
						s[i] = math.Float64frombits(bits)
						if got, want := k.scan(s), k.ok(s[i]); got != want {
							t.Errorf("%s: n=%d, %#016x at %d: got %v, want %v", k.name, n, bits, i, got, want)
						}
					}
					s[i] = 1
				}
			}
		}
	}
}
