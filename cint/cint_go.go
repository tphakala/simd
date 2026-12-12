package cint

import "math/bits"

// Pure-Go reference implementations.
//
// These are the source of truth for behavior: every SIMD kernel is validated
// for bit-exact parity against the functions here. They are compiled on every
// architecture and used directly as the fallback when no SIMD path applies.
//
// The complex data is interleaved int32, [r0,i0,r1,i1,...], and the twiddle is
// interleaved Q15 int16, [r0,i0,r1,i1,...]. sMul is the truncating Q15 multiply
// S_MUL; every add and subtract wraps in int32 (two's complement, no
// saturation), matching the SIMD lanes exactly across the full int32 range.

// sMulShift is the Q15 fixed-point position: the 64-bit product of an int32
// sample and an int16 Q15 coefficient is arithmetically shifted right by 15 to
// land the result back in int32 range.
const sMulShift = 15

// sMul is the truncating fixed-point multiply S_MUL(x, c) = int32(int64(x) *
// int64(c) >> 15). The exact product fits int64 (|x| <= 2^31, |c| <= 2^15, so
// |product| <= 2^46), the shift is an arithmetic (sign-preserving) right shift that
// truncates toward -inf with NO rounding constant, and the int32() cast wraps rather
// than saturates: x = MinInt32, c = MinInt16 gives 2^46 >> 15 = 2^31, which wraps to
// MinInt32. It is the integer MULT16_32_Q15 of libopus, matching go-opus
// fixed_generic.go bit for bit.
//
// Where int is 32 bits wide the compiler builds the 64-bit product from three
// multiplies, so those targets split x instead. With x = 2^16*h + l, h signed and
// l unsigned, the result is 2*h*c + (l*c >> 15). That is exact: 2^16*h*c is a
// multiple of 2^15, so only l*c loses bits to the shift, and |l*c| < 2^31.
func sMul(x int32, c int16) int32 {
	if is32Bit {
		const half = 16 // bits in each half of x
		return ((x>>half)*int32(c))<<1 + ((x&(1<<half-1))*int32(c))>>sMulShift
	}
	return int32(int64(x) * int64(c) >> sMulShift)
}

// is32Bit reports whether int is 32 bits wide (arm, 386). It is a constant, so
// each target compiles only its own form of sMul.
const is32Bit = bits.UintSize == 32

// addGo writes the wrapping flat int32 add dst[j] = a[j] + b[j] over every lane.
// Complex addition is a lanewise real add on the interleaved layout, so the flat
// int32 sum over the lanes is the complex sum; the add wraps in int32 (modulo
// 2^32), matching a VPADDD or ADD .4S lane. dst may be empty; the len-0 guard
// protects the len(dst)-1 BCE hints.
func addGo(dst, a, b []int32) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	_ = b[len(dst)-1]
	for i := range dst {
		dst[i] = a[i] + b[i]
	}
}

// subGo writes the wrapping flat int32 sub dst[j] = a[j] - b[j] over every lane,
// the complex difference on the interleaved layout. The subtract wraps in int32,
// matching a VPSUBD or SUB .4S lane. dst may be empty; the len-0 guard protects
// the len(dst)-1 BCE hints.
func subGo(dst, a, b []int32) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	_ = b[len(dst)-1]
	for i := range dst {
		dst[i] = a[i] - b[i]
	}
}

// mulByScalarGo scales every int32 lane in place by the Q15 scalar s:
// a[j] = S_MUL(a[j], s). It is the flat ScaleQ15 over the interleaved layout, so
// both the real and imaginary part of each complex sample are scaled. The
// truncating Q15 arithmetic and the int32 wrap are exactly sMul's. It spells out
// the 64-bit product rather than calling sMul, whose 32-bit form is 15% slower in
// this loop on ARM1176.
func mulByScalarGo(a []int32, s int16) {
	for i := range a {
		a[i] = int32(int64(a[i]) * int64(s) >> sMulShift)
	}
}

// mulGo writes the C_MUL complex multiply of a by the twiddle tw, over whole
// complex pairs of the interleaved layout:
//
//	dst[2k]   = S_MUL(ar, br) - S_MUL(ai, bi)   // real
//	dst[2k+1] = S_MUL(ar, bi) + S_MUL(ai, br)   // imag
//
// where ar,ai = a[2k],a[2k+1] and br,bi = tw[2k],tw[2k+1]. Each S_MUL is
// truncated to int32 before the wrapping int32 add/subtract, matching the SIMD
// lanes. The k+1 < n loop bound processes only whole pairs, so a trailing
// half-complex (odd length) is never read. dst may alias a exactly: both a lanes
// of a pair are read into locals before either dst lane is stored, so the
// in-place update is well defined pair by pair.
func mulGo(dst, a []int32, tw []int16) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = a[n-1]
	_ = tw[n-1]
	for k := 0; k+1 < n; k += 2 {
		ar, ai := a[k], a[k+1]
		br, bi := tw[k], tw[k+1]
		dst[k] = sMul(ar, br) - sMul(ai, bi)
		dst[k+1] = sMul(ar, bi) + sMul(ai, br)
	}
}

// mulConjGo writes the C_MUL complex multiply of a by the conjugated twiddle
// conj(tw), over whole complex pairs:
//
//	dst[2k]   = S_MUL(ar, br) + S_MUL(ai, bi)   // real
//	dst[2k+1] = S_MUL(ai, br) - S_MUL(ar, bi)   // imag
//
// Same truncating Q15 arithmetic, int32 wrap and in-place-alias discipline as
// mulGo; only the two combine signs differ (the conjugate negates bi).
func mulConjGo(dst, a []int32, tw []int16) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = a[n-1]
	_ = tw[n-1]
	for k := 0; k+1 < n; k += 2 {
		ar, ai := a[k], a[k+1]
		br, bi := tw[k], tw[k+1]
		dst[k] = sMul(ar, br) + sMul(ai, bi)
		dst[k+1] = sMul(ai, br) - sMul(ar, bi)
	}
}

// Q15 constants of the FFT stages. The two fifth roots of unity are ya and yb.
const (
	fftSin3     = -28378 // -sin(2*pi/3)
	fftYaR      = 10126  // cos(2*pi/5)
	fftYaI      = -31164 // -sin(2*pi/5)
	fftYbR      = -26510 // cos(4*pi/5)
	fftYbI      = -19261 // -sin(4*pi/5)
	fftSqrtHalf = 23170  // sqrt(1/2)
)

// cpx is one complex value. Its methods wrap in int32, like every operation here.
type cpx struct{ r, i int32 }

func (a cpx) add(b cpx) cpx { return cpx{a.r + b.r, a.i + b.i} }
func (a cpx) sub(b cpx) cpx { return cpx{a.r - b.r, a.i - b.i} }

// mulRe and mulIm are the two parts of the C_MUL of mulGo. One function for both is past
// the inline budget where int is 32 bits wide, and the calls cost up to a quarter of the
// speed of a stage on ARM1176.
func mulRe(ar, ai int32, br, bi int16) int32 { return sMul(ar, br) - sMul(ai, bi) }
func mulIm(ar, ai int32, br, bi int16) int32 { return sMul(ar, bi) + sMul(ai, br) }

// scale is S_MUL by c on both parts.
func (a cpx) scale(c int16) cpx { return cpx{sMul(a.r, c), sMul(a.i, c)} }

// addJ and subJ return a + j*b and a - j*b.
func (a cpx) addJ(b cpx) cpx { return cpx{a.r - b.i, a.i + b.r} }
func (a cpx) subJ(b cpx) cpx { return cpx{a.r + b.i, a.i - b.r} }

// The stages below are in place. x holds whole blocks, at least one; tw holds radix-1
// runs of m complex twiddles and m is at least 1. The public functions see to that. The
// runs are sliced before the inner loop: computing each index from m is up to a quarter
// slower.

// butterfly4x1Go is the radix-4 stage with m = 1: unit twiddles, no multiply.
func butterfly4x1Go(x []int32) {
	for ; len(x) >= lanes4x1; x = x[lanes4x1:] {
		a, b, c, d := cpx{x[0], x[1]}, cpx{x[2], x[3]}, cpx{x[4], x[5]}, cpx{x[6], x[7]}
		sum, diff := a.add(c), a.sub(c)
		t, u := b.add(d), b.sub(d)
		f0, f1, f2, f3 := sum.add(t), diff.subJ(u), sum.sub(t), diff.addJ(u)
		x[0], x[1] = f0.r, f0.i
		x[2], x[3] = f1.r, f1.i
		x[4], x[5] = f2.r, f2.i
		x[6], x[7] = f3.r, f3.i
	}
}

// butterfly2x4Go is the radix-2 stage with m = 4. The two odd columns add or subtract
// the parts first and multiply once; the minus sign is inside the last product, where it
// changes the truncation.
func butterfly2x4Go(x []int32) {
	for ; len(x) >= lanes2x4; x = x[lanes2x4:] {
		b1, b2, b3 := cpx{x[10], x[11]}, cpx{x[12], x[13]}, cpx{x[14], x[15]}
		t := [...]cpx{
			{x[8], x[9]},
			{sMul(b1.r+b1.i, fftSqrtHalf), sMul(b1.i-b1.r, fftSqrtHalf)},
			{b2.i, -b2.r},
			{sMul(b3.i-b3.r, fftSqrtHalf), sMul(-(b3.r + b3.i), fftSqrtHalf)},
		}
		lo, hi := x[:lanes2x4/2], x[lanes2x4/2:lanes2x4]
		for k, t := range t {
			a := cpx{lo[2*k], lo[2*k+1]}
			p, q := a.add(t), a.sub(t)
			lo[2*k], lo[2*k+1] = p.r, p.i
			hi[2*k], hi[2*k+1] = q.r, q.i
		}
	}
}

// butterfly3Go is the radix-3 stage.
func butterfly3Go(x []int32, tw []int16, m int) {
	n := lanesPerComplex * m
	w1, w2 := tw[:n], tw[n:][:n]
	for ; len(x) >= radix3*n; x = x[radix3*n:] {
		x0, x1, x2 := x[:n], x[n:][:n], x[2*n:][:n]
		for k := 0; k+1 < n; k += 2 {
			a := cpx{x0[k], x0[k+1]}
			s1 := cpx{mulRe(x1[k], x1[k+1], w1[k], w1[k+1]), mulIm(x1[k], x1[k+1], w1[k], w1[k+1])}
			s2 := cpx{mulRe(x2[k], x2[k+1], w2[k], w2[k+1]), mulIm(x2[k], x2[k+1], w2[k], w2[k+1])}
			sum := s1.add(s2)
			d := s1.sub(s2).scale(fftSin3)
			h := cpx{a.r - sum.r>>1, a.i - sum.i>>1}
			f0, f1, f2 := a.add(sum), h.addJ(d), h.subJ(d)
			x0[k], x0[k+1] = f0.r, f0.i
			x1[k], x1[k+1] = f1.r, f1.i
			x2[k], x2[k+1] = f2.r, f2.i
		}
	}
}

// butterfly4Go is the radix-4 stage.
func butterfly4Go(x []int32, tw []int16, m int) {
	n := lanesPerComplex * m
	w1, w2, w3 := tw[:n], tw[n:][:n], tw[2*n:][:n]
	for ; len(x) >= radix4*n; x = x[radix4*n:] {
		x0, x1, x2, x3 := x[:n], x[n:][:n], x[2*n:][:n], x[3*n:][:n]
		for k := 0; k+1 < n; k += 2 {
			a := cpx{x0[k], x0[k+1]}
			s1 := cpx{mulRe(x1[k], x1[k+1], w1[k], w1[k+1]), mulIm(x1[k], x1[k+1], w1[k], w1[k+1])}
			s2 := cpx{mulRe(x2[k], x2[k+1], w2[k], w2[k+1]), mulIm(x2[k], x2[k+1], w2[k], w2[k+1])}
			s3 := cpx{mulRe(x3[k], x3[k+1], w3[k], w3[k+1]), mulIm(x3[k], x3[k+1], w3[k], w3[k+1])}
			sum, diff := a.add(s2), a.sub(s2)
			t, u := s1.add(s3), s1.sub(s3)
			f0, f1, f2, f3 := sum.add(t), diff.subJ(u), sum.sub(t), diff.addJ(u)
			x0[k], x0[k+1] = f0.r, f0.i
			x1[k], x1[k+1] = f1.r, f1.i
			x2[k], x2[k+1] = f2.r, f2.i
			x3[k], x3[k+1] = f3.r, f3.i
		}
	}
}

// butterfly5Go is the radix-5 stage. libopus negates one of its sums; here the sign is
// part of the last add or subtract, which is the same because they wrap.
func butterfly5Go(x []int32, tw []int16, m int) {
	n := lanesPerComplex * m
	w1, w2, w3, w4 := tw[:n], tw[n:][:n], tw[2*n:][:n], tw[3*n:][:n]
	for ; len(x) >= radix5*n; x = x[radix5*n:] {
		x0, x1, x2, x3, x4 := x[:n], x[n:][:n], x[2*n:][:n], x[3*n:][:n], x[4*n:][:n]
		for k := 0; k+1 < n; k += 2 {
			a := cpx{x0[k], x0[k+1]}
			s1 := cpx{mulRe(x1[k], x1[k+1], w1[k], w1[k+1]), mulIm(x1[k], x1[k+1], w1[k], w1[k+1])}
			s2 := cpx{mulRe(x2[k], x2[k+1], w2[k], w2[k+1]), mulIm(x2[k], x2[k+1], w2[k], w2[k+1])}
			s3 := cpx{mulRe(x3[k], x3[k+1], w3[k], w3[k+1]), mulIm(x3[k], x3[k+1], w3[k], w3[k+1])}
			s4 := cpx{mulRe(x4[k], x4[k+1], w4[k], w4[k+1]), mulIm(x4[k], x4[k+1], w4[k], w4[k+1])}
			sum14, diff14 := s1.add(s4), s1.sub(s4)
			sum23, diff23 := s2.add(s3), s2.sub(s3)

			p := a.add(sum14.scale(fftYaR)).add(sum23.scale(fftYbR))
			q := a.add(sum14.scale(fftYbR)).add(sum23.scale(fftYaR))
			g := diff14.scale(fftYaI).add(diff23.scale(fftYbI))
			h := diff23.scale(fftYaI).sub(diff14.scale(fftYbI))

			f0, f1, f2, f3, f4 := a.add(sum14).add(sum23), p.addJ(g), q.subJ(h), q.addJ(h), p.subJ(g)
			x0[k], x0[k+1] = f0.r, f0.i
			x1[k], x1[k+1] = f1.r, f1.i
			x2[k], x2[k+1] = f2.r, f2.i
			x3[k], x3[k+1] = f3.r, f3.i
			x4[k], x4[k+1] = f4.r, f4.i
		}
	}
}

// The MDCT rotations. The public functions check the arguments and pass slices of exact
// length. The two pre-rotations start at column k, so that they can finish what a kernel
// left: the columns after its last whole group, or an index out of range, where the store
// panics. Indices that run along are up to 1.4 times faster than ones computed from k.

// scaleShift is the shift of S_MUL2, the product by the scale of the forward pre-rotation.
const scaleShift = 16

// mdctPreRotateGo is the forward pre-rotation. The shift leaves every value within 2^30,
// so the negations for the peak do not wrap.
func mdctPreRotateGo(dst, a []int32, tw, perm []int16, scale int16, k int) (peak int32) {
	a, tw = a[lanesPerComplex*k:], tw[lanesPerComplex*k:]
	for _, r := range perm[k:] {
		if len(a) < lanesPerComplex || len(tw) < lanesPerComplex {
			break // never taken, it stands in for the bounds checks
		}
		re := int32(int64(mulRe(a[0], a[1], tw[0], tw[1])) * int64(scale) >> scaleShift)
		im := int32(int64(mulIm(a[0], a[1], tw[0], tw[1])) * int64(scale) >> scaleShift)
		i := lanesPerComplex * int(r)
		dst[i], dst[i+1] = re, im
		peak = max(peak, re, -re, im, -im)
		a, tw = a[lanesPerComplex:], tw[lanesPerComplex:]
	}
	return peak
}

// imdctPreRotateGo is the inverse pre-rotation.
func imdctPreRotateGo(dst, a []int32, tw, perm []int16, stride, shift, k int) {
	s := uint(shift) & maxRotateShift
	step := lanesPerComplex * stride
	p, q := k*step, (len(tw)-1)*stride-k*step
	tw = tw[lanesPerComplex*k:]
	for _, r := range perm[k:] {
		if len(tw) < lanesPerComplex {
			break // never taken, see mdctPreRotateGo
		}
		re, im := a[p]<<s, a[q]<<s
		i := lanesPerComplex * int(r)
		dst[i], dst[i+1] = mulRe(re, im, tw[0], tw[1]), mulIm(re, im, tw[0], tw[1])
		tw = tw[lanesPerComplex:]
		p, q = p+step, q-step
	}
}

// postRotateGo is the post-rotation of both directions. p takes -re w and q takes im w.
// They start at the two ends of dst and the inverse swaps them. The minus sign is applied
// before the rounding: -(x rounded) is not (-x rounded).
func postRotateGo(dst, a []int32, tw []int16, stride, shift int, inverse bool) {
	s := uint(shift) & maxRotateShift
	bias := int32(1) << s >> 1 // -2^30 for a shift of 31
	p, q, step := 0, (len(tw)-1)*stride, lanesPerComplex*stride
	if inverse {
		p, q, step = q, p, -step
	}
	for len(tw) >= lanesPerComplex && len(a) >= lanesPerComplex {
		re, im := mulRe(a[0], a[1], tw[0], tw[1]), mulIm(a[0], a[1], tw[0], tw[1])
		dst[p], dst[q] = (bias-re)>>s, (bias+im)>>s
		a, tw = a[lanesPerComplex:], tw[lanesPerComplex:]
		p, q = p+step, q-step
	}
}
