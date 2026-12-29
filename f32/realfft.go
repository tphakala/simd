package f32

import (
	"errors"
	"math"
)

// ErrRealFFTSize is returned by NewRealFFT when n is not a power of two in
// [128, 8192].
var ErrRealFFTSize = errors.New("f32: real FFT size must be a power of two in [128, 8192]")

// Range of transform lengths. The kernels need at least 128: the first pass of a
// shorter transform has fewer butterflies than an 8-lane vector holds. They have no
// upper limit of their own; TestRealFFT_Twiddles proves the tables up to the maximum.
const (
	minRealFFT = 128
	maxRealFFT = 8192
)

const (
	realFFTRadix8 = 8
	realFFTRadix4 = 4

	// realFFTGroup is the number of twiddle vectors one radix-8 butterfly takes:
	// re and im for each of the seven products.
	realFFTGroup = 2 * (realFFTRadix8 - 1)

	// realFFTMaxLanes is the widest vector a kernel uses, in float32 lanes.
	realFFTMaxLanes = 8

	// realFFTPad separates the real from the imaginary half of the split-layout
	// scratch. Its first element is Z[N], which realFFTSplit loads and does not use.
	realFFTPad = realFFTMaxLanes

	// realFFTGap keeps the two scratch buffers off the same offset within a 4 KiB
	// page, where loads from one would wait for stores to the other.
	realFFTGap = 16
)

// realFFTLaneOrder8 is the order in which an 8-lane first pass takes eight
// consecutive butterflies: the one VSHUFPS leaves when it separates the real from the
// imaginary parts within each 128-bit half.
var realFFTLaneOrder8 = [realFFTMaxLanes]int{0, 1, 4, 5, 2, 3, 6, 7}

// RealFFT computes the forward FFT of n real samples with the same result bits on every
// CPU and architecture.
//
// It returns the unnormalized X[k], the sum over m = 0..n-1 of x[m]*exp(-2 pi i k m/n), for
// k = 0..n/2, where x is the input times the window. The AVX2, SSE2, NEON and pure Go paths
// agree bit for bit in every value that is not a NaN, and in which values are NaN; the sign
// and payload of a NaN are not specified.
//
// A plan holds scratch, so one plan must not run two transforms at the same time; use one
// plan per goroutine. Plans from separate NewRealFFT calls share no state, but a copy of a
// RealFFT value shares the scratch of the original.
//
// # Operation order
//
// The order of operations is part of the API, so other code can reproduce the bits. Every
// operator below is one float32 operation, rounded to nearest even with gradual underflow
// (no flush to zero), and every product is rounded before it is added. In Go a product that
// feeds an addition or subtraction needs an explicit float32 conversion for that. The
// operands of + and * may be swapped, a-b may be a+(-b), and a twiddle component may be
// negated with the + and - of its products exchanged. No other rewriting keeps the bits; in
// particular -(a-b) is not b-a.
//
// N = n/2, and W(M) = exp(-2 pi i/M).
//
//  1. Input, for m = 0..N-1: z[m] = (src[2m]*window[2m], src[2m+1]*window[2m+1]), or the
//     samples themselves without a window, which gives the bits of a window of ones.
//  2. Radix-8 passes, from in = z and s = 1. While N/s >= 8, with l = N/(8s), for
//     i = 0..l-1 and k = 0..s-1: y = DFT8(in[k+s*i], in[k+s*(i+l)], ..., in[k+s*(i+7l)]),
//     then out[k+s*8i] = y[0] and out[k+s*(8i+q)] = y[q] * W(8l)^(i*q) for q = 1..7. The
//     output is the input of the next pass, and s becomes 8s. The power is one twiddle of
//     step 9, not a product of rounded values. The product is the full one of step 6 also
//     where the twiddle is 1, -1, i or -i, except that a pass with l = 1 has no products.
//  3. If N/s is then 4 or 2, one more pass without products, for k = 0..s-1:
//     out[k+s*q] = DFT4(in[k], in[k+s], in[k+2s], in[k+3s])[q] for q = 0..3, or
//     (out[k], out[k+s]) = (in[k]+in[k+s], in[k]-in[k+s]). So n = 1024 (N = 512) is
//     8, 8, 8 and n = 256 (N = 128) is 8, 8, 2.
//  4. DFT4(x0, x1, x2, x3): a = x0+x2, b = x0-x2, c = x1+x3, d = x1-x3; y0 = a+c,
//     y1 = (b.re+d.im, b.im-d.re), y2 = a-c, y3 = (b.re-d.im, b.im+d.re).
//  5. DFT8(x): e = DFT4(x0, x2, x4, x6), o = DFT4(x1, x3, x5, x7), and h is the float32
//     nearest to sqrt(1/2); p = ((o1.re+o1.im)*h, (o1.im-o1.re)*h),
//     r = ((o3.im-o3.re)*h, (o3.re+o3.im)*h); y0, y4 = e0+o0, e0-o0; y1, y5 = e1+p, e1-p;
//     y2 = (e2.re+o2.im, e2.im-o2.re), y6 = (e2.re-o2.im, e2.im+o2.re);
//     y3 = (e3.re+r.re, e3.im-r.im), y7 = (e3.re-r.re, e3.im+r.im).
//  6. Complex product x*w: (x.re*w.re - x.im*w.im, x.re*w.im + x.im*w.re).
//  7. Split, for k = 1..N/2-1 with a = Z[k] and b = Z[N-k], Z being the output of the last
//     pass: E = (a.re+b.re, a.im-b.im), O = (a.im+b.im, b.re-a.re), T = O * W(n)^k;
//     re[k] = (E.re+T.re)*0.5, im[k] = (E.im+T.im)*0.5, re[N-k] = (E.re-T.re)*0.5,
//     im[N-k] = (T.im-E.im)*0.5. The 0.5 is applied once, to the rounded sum or difference.
//     Either may overflow although the bin is representable; the bin is then not finite.
//  8. Bins 0, N/2 and N do not go through step 7 and have no factor 0.5:
//     re[0] = Z[0].re+Z[0].im, re[N] = Z[0].re-Z[0].im, im[0] = im[N] = +0,
//     re[N/2] = Z[N/2].re, and im[N/2] is Z[N/2].im with its sign bit flipped. So for an
//     input of +0 every output is +0 except im[N/2], which is -0.
//  9. W(M)^k is the float32 pair nearest to the exact cos(2 pi k/M) and -sin(2 pi k/M).
//     Where the exact value is zero (re at k mod M = M/4 and 3M/4, im at k mod M = 0 and
//     M/2) the twiddle is +0, not the rounded result of a library sine or cosine.
type RealFFT struct {
	n     int
	lanes int // vector width the tables and the scratch are laid out for

	// tw holds the twiddles of the radix-8 passes in the order the passes read
	// them: groups of seven (re, im) vector pairs for q = 1..7. A group serves
	// lanes butterflies of the first pass, one per lane, and one butterfly index i
	// of a later pass, the same value in every lane.
	tw []float32

	// twSplit holds W(n)^k for k = 0..n/4-1 as vectors of re followed by vectors of im.
	twSplit []float32

	ones []float32 // the rectangular window
	a, b []float32 // scratch
}

// NewRealFFT returns a plan for transforms of n samples. n must be a power of two in
// [128, 8192]; otherwise ErrRealFFTSize is returned.
func NewRealFFT(n int) (*RealFFT, error) { return newRealFFT(n, realFFTLanes()) }

// newRealFFT builds a plan for kernels of the given vector width.
func newRealFFT(n, lanes int) (*RealFFT, error) {
	if n < minRealFFT || n > maxRealFFT || n&(n-1) != 0 {
		return nil, ErrRealFFTSize
	}
	c := n >> 1 // complex points
	p := &RealFFT{n: n, lanes: lanes, ones: make([]float32, n)}
	for i := range p.ones {
		p.ones[i] = 1
	}

	cos := cosTable(n)
	p.tw = make([]float32, 0, n<<1) // enough for every n and width
	p.twSplit = make([]float32, 0, c)
	for i := 0; i < c/realFFTRadix8; i += lanes {
		for q := 1; q < realFFTRadix8; q++ {
			p.tw = appendTwiddles(p.tw, cos, lanes, c, func(lane int) int {
				if lanes == realFFTMaxLanes {
					lane = realFFTLaneOrder8[lane]
				}
				return (i + lane) * q
			})
		}
	}
	for m := c / realFFTRadix8; m > realFFTRadix8; m /= realFFTRadix8 {
		for i := range m / realFFTRadix8 {
			for q := 1; q < realFFTRadix8; q++ {
				p.tw = appendTwiddles(p.tw, cos, lanes, m, func(int) int { return i * q })
			}
		}
	}
	for k := 0; k < c/2; k += lanes {
		p.twSplit = appendTwiddles(p.twSplit, cos, lanes, n, func(lane int) int { return k + lane })
	}

	size := n + reImStride*realFFTPad
	buf := make([]float32, 2*size+realFFTGap)
	p.a, p.b = buf[:size:size], buf[size+realFFTGap:]
	return p, nil
}

// appendTwiddles appends one vector of real and one of imaginary parts of W(m)^e(lane),
// read from the cosTable of a multiple of m.
func appendTwiddles(t, cos []float32, lanes, m int, e func(lane int) int) []float32 {
	step, mask := len(cos)/m, len(cos)-1
	for lane := range lanes {
		t = append(t, cos[e(lane)*step&mask])
	}
	for lane := range lanes {
		t = append(t, cos[(e(lane)*step+len(cos)>>2)&mask]) // -sin x = cos(x + pi/2)
	}
	return t
}

// cosTable returns the float32 nearest to cos(2 pi k/n) for k = 0..n-1, for a power of two
// n >= 8. Computing the first octant and mirroring it keeps the float64 error near one ulp,
// far below the distance of any of these values from a float32 rounding tie, so the result
// does not depend on the architecture's math.Cos and math.Sin. An exact zero is +0.
func cosTable(n int) []float32 {
	t := make([]float32, n)
	half := n >> 1
	quarter := half >> 1
	for k := range quarter {
		var x float64
		if k <= quarter-k {
			x = math.Cos(2 * math.Pi * float64(k) / float64(n))
		} else {
			x = math.Sin(2 * math.Pi * float64(quarter-k) / float64(n))
		}
		c := float32(x)
		t[k], t[half-k], t[half+k], t[(n-k)&(n-1)] = c, -c, -c, c
	}
	return t // the exact zeros, at quarter and half+quarter, were never written
}

// Forward writes bins 0 to n/2 of the transform of src[:n], multiplied by window[:n], to
// re[:n/2+1] and im[:n/2+1]. A nil window is rectangular. Forward panics if re or im holds
// fewer than n/2+1 values, or if src, or a window that is not nil, holds fewer than n; an
// empty window that is not nil is too short. Elements beyond those lengths are not read or
// written. re and im must not overlap each other, src or window. Forward does not allocate.
func (p *RealFFT) Forward(re, im, src, window []float32) {
	n, c := p.n, p.n>>1
	if len(re) <= c || len(im) <= c {
		panic("f32.RealFFT.Forward: re and im must hold n/2+1 values")
	}
	if len(src) < n {
		panic("f32.RealFFT.Forward: src must hold n samples")
	}
	if window == nil {
		window = p.ones
	} else if len(window) < n {
		panic("f32.RealFFT.Forward: window must be nil or hold n values")
	}
	re, im, src, window = re[:c+1], im[:c+1], src[:n], window[:n]

	in, out, tw := p.a, p.b, p.tw
	m := c / realFFTRadix8 // N/s
	realFFTFirst(in, src, window, tw, m, p.lanes)
	tw = tw[realFFTGroup*m:]
	s := realFFTRadix8
	for ; m > realFFTRadix8; m /= realFFTRadix8 {
		l := m / realFFTRadix8
		realFFTPass(out, in, tw, s, l, p.lanes)
		tw = tw[realFFTGroup*p.lanes*l:]
		in, out = out, in
		s *= realFFTRadix8
	}

	zRe, zIm := out[:c+1], out[c+realFFTPad:n+realFFTPad+1]
	zRe[c] = 0 // Z[N] is loaded and not used, but a subnormal left there would cost time
	realFFTLast(zRe, zIm, in, s, m, p.lanes)
	realFFTSplit(re, im, zRe, zIm, p.twSplit, p.lanes)
	re[0], im[0] = zRe[0]+zIm[0], 0
	re[c], im[c] = zRe[0]-zIm[0], 0
	re[c/2], im[c/2] = zRe[c/2], -zIm[c/2]
}
