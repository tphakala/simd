package f32

import (
	"encoding/binary"
	"errors"
	"fmt"
	"hash/fnv"
	"math"
	"math/big"
	"testing"

	"github.com/tphakala/simd/cpu"
)

var realFFTSizes = []int{128, 256, 512, 1024, 2048, 4096, 8192}

// realFFTTestPlan returns a plan of n samples for kernels of the given vector width.
func realFFTTestPlan(tb testing.TB, n, lanes int) *RealFFT {
	tb.Helper()
	p, err := newRealFFT(n, lanes)
	if err != nil {
		tb.Fatalf("newRealFFT(%d, %d): %v", n, lanes, err)
	}
	return p
}

// realFFTKernelPlans returns one plan per kernel tier that this CPU runs, by lane count. On
// amd64 with AVX2 that is the SSE2 tier as well. It is empty where only the portable form runs.
func realFFTKernelPlans(tb testing.TB, n int) map[int]*RealFFT {
	tb.Helper()
	plans := map[int]*RealFFT{}
	for _, lanes := range []int{4, 8} {
		if lanes <= realFFTLanes() {
			plans[lanes] = realFFTTestPlan(tb, n, lanes)
		}
	}
	return plans
}

// realFFTDiff names the first bin in which got and want differ by bits, any NaN being equal
// to any other, or returns "".
func realFFTDiff(gotRe, gotIm, wantRe, wantIm []float32) string {
	for _, part := range []struct {
		name      string
		got, want []float32
	}{{"re", gotRe, wantRe}, {"im", gotIm, wantIm}} {
		for k, want := range part.want {
			if !bitsEqF32(part.got[k], want) {
				return fmt.Sprintf("%s[%d] = %x, want %x", part.name, k, part.got[k], want)
			}
		}
	}
	return ""
}

func TestNewRealFFT_Sizes(t *testing.T) {
	for _, n := range realFFTSizes {
		if p, err := NewRealFFT(n); err != nil || p == nil {
			t.Errorf("NewRealFFT(%d) = %v, %v", n, p, err)
		}
	}
	for _, n := range []int{-8, 0, 64, 100, 1000, 16384} {
		if p, err := NewRealFFT(n); !errors.Is(err, ErrRealFFTSize) || p != nil {
			t.Errorf("NewRealFFT(%d) = %v, %v, want ErrRealFFTSize", n, p, err)
		}
	}
}

// TestRealFFT_LanesMatchCPU pins the choice of the tier: a slower one gives the same bits.
func TestRealFFT_LanesMatchCPU(t *testing.T) {
	want := 1
	switch {
	case cpu.X86.AVX2:
		want = 8
	case cpu.X86.SSE2, cpu.ARM64.NEON:
		want = 4
	}
	p, err := NewRealFFT(minRealFFT)
	if err != nil {
		t.Fatal(err)
	}
	if p.lanes != want {
		t.Errorf("lanes = %d, want %d on %s", p.lanes, want, cpu.Info())
	}
}

// exactOctant returns cos(2 pi k/m) and sin(2 pi k/m) for k = 0..m/8, each rounded once from
// a value that is accurate to far more than 100 bits.
func exactOctant(t *testing.T, m int) (cos, sin []float32) {
	t.Helper()
	const prec = 200
	num := func() *big.Float { return new(big.Float).SetPrec(prec) }
	x, _, err := big.ParseFloat("3.1415926535897932384626433832795028841971693993751058209749445923078164062862090", 10, prec, big.ToNearestEven)
	if err != nil {
		t.Fatal(err)
	}
	x.Quo(x, num().SetInt64(int64(m/2)))

	// The Taylor terms x^j/j! go to the cosine for even j and to the sine for odd j.
	step := [2]*big.Float{num(), num()}
	term := num().SetInt64(1)
	for j := range 60 {
		if j&2 == 0 {
			step[j&1].Add(step[j&1], term)
		} else {
			step[j&1].Sub(step[j&1], term)
		}
		term.Mul(term, x)
		term.Quo(term, num().SetInt64(int64(j+1)))
	}

	c, s := num().SetInt64(1), num()
	for range m/8 + 1 {
		c32, _ := c.Float32()
		s32, _ := s.Float32()
		cos, sin = append(cos, c32), append(sin, s32)
		nc := num().Sub(num().Mul(c, step[0]), num().Mul(s, step[1]))
		s = num().Add(num().Mul(c, step[1]), num().Mul(s, step[0]))
		c = nc
	}
	return cos, sin
}

// TestRealFFT_Twiddles checks both parts of every W(m)^k by bits, so an exact zero is +0.
func TestRealFFT_Twiddles(t *testing.T) {
	cos, sin := exactOctant(t, maxRealFFT)
	// exact returns cos(2 pi k/maxRealFFT) by symmetry.
	exact := func(k int) float32 {
		const quarter, half = maxRealFFT / 4, maxRealFFT / 2
		k %= maxRealFFT
		k = min(k, maxRealFFT-k)
		neg := k > quarter
		k = min(k, half-k)
		var c float32
		if k <= maxRealFFT/8 {
			c = cos[k]
		} else {
			c = sin[quarter-k]
		}
		if neg {
			c = -c
		}
		return c
	}
	for m := 16; m <= maxRealFFT; m *= 2 {
		table := cosTable(m)
		for k := range m {
			for _, at := range []int{k, k + m/4} { // the real part and the imaginary part
				got, want := table[at%m], exact(at*(maxRealFFT/m))
				if math.Float32bits(got) != math.Float32bits(want) {
					t.Fatalf("cosTable(%d)[%d] = %x, want %x", m, at%m, got, want)
				}
			}
		}
	}
}

// TestRealFFT_GoMatchesDFT compares the portable form with the defining sum in float64.
func TestRealFFT_GoMatchesDFT(t *testing.T) {
	// The fixed noise gives 137.3 dB or more at every length. Twiddles that are all one
	// ulp too large in magnitude give less than 135 dB from n = 256 up.
	const minSNR = 136
	for _, n := range realFFTSizes {
		p := realFFTTestPlan(t, n, 1)
		src := realFFTInputs(n)[0].src
		re, im := make([]float32, n/2+1), make([]float32, n/2+1)
		cos := make([]float64, n)
		for i := range cos {
			cos[i] = math.Cos(2 * math.Pi * float64(i) / float64(n))
		}
		for _, window := range [][]float32{nil, realFFTWindow(n)} {
			p.Forward(re, im, src, window)
			var signal, noise float64
			for k := 0; k <= n/2; k += n/512 | 1 { // an odd step covers odd bins as well
				var wantRe, wantIm float64
				for m, v := range src {
					x := float64(v)
					if window != nil {
						x *= float64(window[m])
					}
					wantRe += x * cos[k*m%n]
					wantIm += x * cos[(k*m+n/4)%n] // -sin x = cos(x + pi/2)
				}
				dr, di := float64(re[k])-wantRe, float64(im[k])-wantIm
				signal += wantRe*wantRe + wantIm*wantIm
				noise += dr*dr + di*di
			}
			if snr := 10 * math.Log10(signal/noise); !(snr >= minSNR) {
				t.Errorf("n=%d window=%t: %.2f dB from the DFT, want at least %d", n, window != nil, snr, minSNR)
			}
		}
	}
}

// TestRealFFT_GoldenBits pins the bits of the portable form, and through
// TestRealFFT_PathsMatchGo those of every kernel. The values come from an independent
// implementation of the documented operation order. A different hash with unchanged input
// signals means that the transform is wrong, never that the value here needs an update.
func TestRealFFT_GoldenBits(t *testing.T) {
	golden := map[int]uint64{
		128:  0xa79a4dc21a2d7fa2,
		256:  0xe7293200eacfd6fb,
		512:  0x7bb8c8f08f1aa2b2,
		1024: 0x94db66f43bafbecf,
		2048: 0x334ed2aa5e0d6d45,
		4096: 0x45ce8cf4a66b04dd,
		8192: 0xbb093a9f73f8dd05,
	}
	const canonicalNaN = 0x7FC00000
	nan := float32(math.NaN())
	for _, n := range realFFTSizes {
		p := realFFTTestPlan(t, n, 1)
		re, im := make([]float32, n/2+1), make([]float32, n/2+1)
		inputs := realFFTInputs(n)
		h := fnv.New64a()
		var buf []byte
		for _, window := range [][]float32{nil, realFFTWindow(n)} {
			for _, in := range inputs {
				for i := range re {
					re[i], im[i] = nan, nan // a fresh slice would hide a missing store of zero
				}
				p.Forward(re, im, in.src, window)
				buf = buf[:0]
				for _, part := range [][]float32{re, im} {
					for _, v := range part {
						b := math.Float32bits(v)
						if v != v { // a NaN
							b = canonicalNaN
						}
						buf = binary.LittleEndian.AppendUint32(buf, b)
					}
				}
				h.Write(buf)
			}
		}
		if got := h.Sum64(); got != golden[n] {
			t.Errorf("n=%d: hash %#x, want %#x", n, got, golden[n])
		}
	}
}

// TestRealFFT_PathsMatchGo compares every kernel tier with the portable form by bits. One plan
// takes all the signals, NaN and infinity included, so nothing may carry over between calls.
func TestRealFFT_PathsMatchGo(t *testing.T) {
	const sentinel = 12345
	nan := float32(math.NaN())
	// Every slice starts one element into its array, so none is aligned to 16 bytes, and
	// has one more element behind it.
	around := func(n int, edge float32) []float32 {
		s := make([]float32, n+2)
		s[0], s[n+1] = edge, edge
		return s
	}
	for _, n := range realFFTSizes {
		bins := n/2 + 1
		ref := realFFTTestPlan(t, n, 1)
		wantRe, wantIm := make([]float32, bins), make([]float32, bins)
		re, im := around(bins, sentinel), around(bins, sentinel)
		src, win := around(n, nan), around(n, nan)
		copy(win[1:], realFFTWindow(n))
		plans := realFFTKernelPlans(t, n)
		for _, in := range realFFTInputs(n) {
			copy(src[1:], in.src)
			for _, window := range [][]float32{nil, win[1:]} {
				ref.Forward(wantRe, wantIm, src[1:], window)
				for lanes, p := range plans {
					for i := range re {
						re[i], im[i] = sentinel, sentinel
					}
					p.Forward(re[1:], im[1:], src[1:], window)
					if diff := realFFTDiff(re[1:], im[1:], wantRe, wantIm); diff != "" {
						t.Fatalf("n=%d lanes=%d %s window=%t: %s", n, lanes, in.name, window != nil, diff)
					}
					if re[0] != sentinel || re[bins+1] != sentinel || im[0] != sentinel || im[bins+1] != sentinel {
						t.Fatalf("n=%d lanes=%d: wrote outside re[:n/2+1] or im[:n/2+1]", n, lanes)
					}
				}
			}
		}
	}
}

func TestRealFFT_RejectsShortSlices(t *testing.T) {
	const n, bins = 256, 129
	p, err := NewRealFFT(n)
	if err != nil {
		t.Fatal(err)
	}
	// All slices have spare capacity, which must not count as length.
	s := func(length int) []float32 { return make([]float32, length, 2*n) }
	for _, tc := range []struct {
		name                string
		re, im, src, window []float32
	}{
		{"re", s(bins - 1), s(bins), s(n), nil},
		{"im", s(bins), s(bins - 1), s(n), nil},
		{"src", s(bins), s(bins), s(n - 1), nil},
		{"window", s(bins), s(bins), s(n), s(n - 1)},
		{"empty window", s(bins), s(bins), s(n), s(0)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Error("Forward did not panic")
				}
			}()
			p.Forward(tc.re, tc.im, tc.src, tc.window)
		})
	}
}

func TestRealFFT_CallerArraysStayOnStack(t *testing.T) {
	const n = 1024
	p, err := NewRealFFT(n)
	if err != nil {
		t.Fatal(err)
	}
	for _, windowed := range []bool{false, true} {
		if allocs := testing.AllocsPerRun(10, func() {
			var re, im [n/2 + 1]float32
			var src, win [n]float32
			var window []float32
			if windowed {
				window = win[:]
			}
			p.Forward(re[:], im[:], src[:], window)
		}); allocs != 0 {
			t.Errorf("window=%t: %v allocations per call, want 0", windowed, allocs)
		}
	}
}

func FuzzRealFFT(f *testing.F) {
	f.Add(uint8(0), []byte{0, 0, 0x80, 0x3f})
	f.Add(uint8(3), []byte{0, 0, 0, 0x80, 0xff, 0xff, 0x7f, 0x7f, 1, 0, 0, 0, 0, 0, 0, 0})
	f.Add(uint8(4), []byte{0, 0, 0x80, 0x7f, 0, 0, 0xc0, 0x7f, 0xcd, 0xcc, 0x4c, 0x3e})
	// Up to 2048, the first length with two middle passes and with more than one vector per
	// inner loop of an 8-lane pass.
	sizes := realFFTSizes[:5]
	refs, plans := make([]*RealFFT, len(sizes)), make([]map[int]*RealFFT, len(sizes))
	for i, n := range sizes {
		refs[i], plans[i] = realFFTTestPlan(f, n, 1), realFFTKernelPlans(f, n)
	}
	f.Fuzz(func(t *testing.T, size uint8, raw []byte) {
		v := f32sBits(raw)
		if len(v) == 0 {
			return
		}
		at := int(size) % len(sizes)
		n := sizes[at]
		src, window := make([]float32, n), make([]float32, n)
		for i := range n {
			src[i], window[i] = v[i%len(v)], v[len(v)-1-i%len(v)]
		}
		wantRe, wantIm := make([]float32, n/2+1), make([]float32, n/2+1)
		re, im := make([]float32, n/2+1), make([]float32, n/2+1)
		refs[at].Forward(wantRe, wantIm, src, window)
		for lanes, p := range plans[at] {
			p.Forward(re, im, src, window)
			if diff := realFFTDiff(re, im, wantRe, wantIm); diff != "" {
				t.Fatalf("n=%d lanes=%d: %s", n, lanes, diff)
			}
		}
	})
}

func BenchmarkRealFFT(b *testing.B) {
	for _, n := range realFFTSizes {
		p, err := NewRealFFT(n)
		if err != nil {
			b.Fatal(err)
		}
		src := realFFTInputs(n)[0].src
		re, im := make([]float32, n/2+1), make([]float32, n/2+1)
		for _, bc := range []struct {
			name   string
			window []float32
		}{{"window", realFFTWindow(n)}, {"nil", nil}} {
			b.Run(fmt.Sprintf("n=%d/%s", n, bc.name), func(b *testing.B) {
				b.ReportAllocs()
				b.SetBytes(int64(4 * n))
				for b.Loop() {
					p.Forward(re, im, src, bc.window)
				}
			})
		}
	}
}
