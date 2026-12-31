//go:build (linux || darwin) && (amd64 || arm64)

package f32

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/tphakala/simd/cpu"
	"github.com/tphakala/simd/internal/memtest"
)

// powVector returns the number of elements from which on Pow and PowElem use the kernels on this CPU.
// It does not ask logSIMDOK32, so that a wrong gate is noticed.
func powVector(t *testing.T) int {
	t.Helper()
	switch {
	case cpu.X86.AVX2 && cpu.X86.FMA:
		return 8
	case cpu.ARM64.NEON:
		return 4
	}
	t.Skip("no kernel for this CPU")
	return 0
}

// TestPowKernelLengths checks that the pow kernels stay inside a slice of any length and give an
// element the same bits in each, and that Pow and PowElem use them from one vector of elements on,
// and math.Pow below that.
func TestPowKernelLengths(t *testing.T) {
	vector := powVector(t)
	const maxN, p = 40, float32(0.4)
	rng := rand.New(rand.NewPCG(331, 2))
	base, exps := make([]float32, maxN), make([]float32, maxN)
	kernel, ref := make([]float32, maxN), make([]float32, maxN)
	for i := range base {
		exps[i] = p
		for kernel[i] == ref[i] { // until the kernel and math.Pow differ
			base[i] = float32(math.Exp(4*rng.Float64() - 2))
			powSIMD32(kernel[i:i+1], base[i:i+1], p)
			ref[i] = float32(math.Pow(float64(base[i]), float64(p)))
		}
	}
	for _, side := range memtest.Sides {
		srcs, es, dsts := memtest.Guarded[float32](t, side, maxN), memtest.Guarded[float32](t, side, maxN), memtest.Guarded[float32](t, side, maxN)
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
				want []float32
			}{
				{"powSIMD32", func() { powSIMD32(dst, src, p) }, kernel},
				{"powElemSIMD32", func() { powElemSIMD32(dst, src, e) }, kernel},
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
// element does, for each class of float32 at each place of the slice, which touches a guard page on
// one side and then on the other. No other test sees a scan that rejects too much: the results stay
// the same and only take longer.
func TestPowScansMatchPredicates(t *testing.T) {
	const maxN = 21 // two AVX2 passes and a last block that overlaps them
	vector := powVector(t)
	for _, k := range []struct {
		name string
		scan func(a []float32) bool
		ok   func(x float32) bool
	}{{"posFinite", posFiniteSIMD32, posFinite32}, {"allFinite", allFiniteSIMD32, finite32}} {
		for _, side := range memtest.Sides {
			mem := memtest.Guarded[float32](t, side, maxN)
			for n := vector; n <= maxN; n++ {
				s := memtest.Touching(mem, side, n)
				for i := range s {
					s[i] = 1
				}
				for i := range s {
					for _, bits := range []uint32{
						0, 1, 0x007fffff, 0x00800000, 0x7f7fffff, 0x7f800000, 0x7f800001, 0x7fc00000, 0x7fffffff,
						0x80000000, 0x80000001, 0xbf800000, 0xff7fffff, 0xff800000, 0xffc00000, 0xffffffff,
					} {
						s[i] = math.Float32frombits(bits)
						if got, want := k.scan(s), k.ok(s[i]); got != want {
							t.Errorf("%s: n=%d, %#08x at %d: got %v, want %v", k.name, n, bits, i, got, want)
						}
					}
					s[i] = 1
				}
			}
		}
	}
}
