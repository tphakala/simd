// Package cint provides SIMD-accelerated fixed-point complex arithmetic on
// interleaved int32 slices, the integer FFT butterfly kernels of libopus
// kiss_fft, its complete FFT stages, and the rotations before and after the FFT of an MDCT.
//
// # Data model
//
// Complex data is a []int32 of length 2*N laid out interleaved as
// [r0,i0,r1,i1,...], one int32 per real or imaginary part. A twiddle factor is a
// []int16 of length 2*N in Q15, laid out the same interleaved way. This matches
// the C kiss_fft_cpx arrays libopus operates on.
//
// # Fixed-point semantics
//
// The scalar multiply is S_MUL(x, c) = int32(int64(x) * int64(c) >> 15): a
// TRUNCATING Q15 multiply (an arithmetic right shift, NO rounding constant),
// exactly the integer MULT16_32_Q15 of libopus. Every add and subtract wraps in
// int32 (two's complement, no saturation). The result is always that of the full
// product, which never overflows 64 bits (|int32 * int16| <= 2^46), so only the
// final int32 cast wraps: the extreme MinInt32 * MinInt16 = 2^46 shifts to 2^31
// and wraps to MinInt32. The SIMD and pure-Go paths are bit-identical across the
// full int32 range; there is no relaxed tier.
//
// # Length handling
//
// The FFT stages take one slice of data and run on whole blocks, and the MDCT rotations
// panic on a slice that is too short; their sections below have the details. Every other
// function clamps to n = min of the applicable slice lengths and then masks
// n down to a whole number of complex pairs (an even lane count, n &^= 1). This
// is not a claimed precondition the caller must meet: a mismatched or odd-length
// slice is not an error, it simply bounds the work to the leading whole complex
// pairs both (or all) slices cover, and a trailing lone real lane is left
// untouched. Masking to even also guarantees Mul and MulConj never read the
// second half a[2k+1] / tw[2k+1] of a pair the slice does not fully contain.
// Empty inputs write nothing.
//
// # FFT stages
//
// Butterfly4x1, Butterfly2x4, Butterfly3, Butterfly4 and Butterfly5 each run one whole
// stage of a forward mixed-radix FFT in place, bit-exact with kf_bfly2 to kf_bfly5 of the
// fixed-point libopus. For radix 4 with m = 1 that is Butterfly4x1: kf_bfly4 multiplies
// by nothing there, while Butterfly4 multiplies by its table for every m.
//
// A stage of radix p and run length m works on blocks of p*m complex values. The block is
// p consecutive runs of m, and column k, the k-th value of each run, goes through one
// p-point butterfly. tw holds p-1 consecutive runs of m complex twiddles for runs 1 to
// p-1 of the block, run r being W^(r*k) for k = 0 to m-1 with W = exp(-2*pi*j/(p*m)), and
// every block uses the same table. Both counts follow from the lengths:
//
//	m      = len(tw) / (2*(p-1))
//	blocks = len(x) / (2*p*m)
//
// Up to 2*(p-1)-1 values past the last whole column of tw are ignored; more than that
// change m. A partial block at the end of x is left untouched. The call is a no-op when tw
// is too short for one column and when x is shorter than the one block that tw stands for.
// Butterfly4x1 (m = 1) and Butterfly2x4 (m = 4) have fixed run lengths and twiddles, and
// take x alone.
//
// A transform runs its stages from the shortest runs to the longest: the first has m = 1,
// each next one the product of the radices before it. 480 points take
//
//	cint.Butterfly4x1(x)      // m = 1
//	cint.Butterfly2x4(x)      // m = 4
//	cint.Butterfly4(x, tw8)   // m = 8
//	cint.Butterfly3(x, tw32)  // m = 32
//	cint.Butterfly5(x, tw96)  // m = 96
//
// and the output is in natural order when the caller has put the input in digit-reversed
// order first. No stage scales its output, so a caller that needs headroom shifts the
// data down before a stage, with ShiftRight or ShiftRightRound of package i32.
//
// On amd64 and arm64 Butterfly3, Butterfly4 and Butterfly5 have SIMD kernels for an m that
// is a multiple of 4, and on arm64 for a tw without -32768. With any other m or tw
// these three run in Go, with the same result.
//
// # MDCT rotations
//
// MDCTPreRotate and MDCTPostRotate are the loops before and after the FFT in the
// fixed-point clt_mdct_forward of libopus, IMDCTPreRotate and IMDCTPostRotate those in
// clt_mdct_backward, bit-exact. N = len(tw)/2 is the number of complex values of that FFT,
// and n = 2*N the number of real values on the other side. tw holds one complex Q15 value
// per k. From the split table of libopus it is
//
//	tw[2*k], tw[2*k+1] = trig[k], trig[N+k]
//
// libopus runs the inverse on a forward FFT by swapping real and imaginary parts. The
// formulas of the inverse functions have that swap worked in, so their complex data is in
// the order of the arrays in memory and goes to the stages above as it is.
//
// tw fixes the geometry. Half of the values are mirrored, at n-1-2*k, so a smaller n would
// move them, and a slice that is too short for tw makes the call panic instead of bounding
// it. A longer one is fine, and an odd value at the end of tw is ignored. If N is 0, the
// call does nothing, but a stride or shift out of range panics all the same. n values at a
// stride need (n-1)*stride + 1 elements, not n*stride: sub-block b of an interleaved
// buffer is buf[b:].
//
// PSHR32(x, shift) is the rounding shift (x + (int32(1)<<shift)>>1) >> shift, where the add
// wraps. A shift of 31 makes the bias -2^30, as in GainQ31 of package i32.
//
// On amd64 and arm64 the rotations have SIMD kernels for a stride of 1, and on arm64 for a
// tw without -32768. The pre-rotations leave the last N%4 columns to Go, and a
// post-rotation runs in Go if N is not a multiple of 4. The result is the same.
//
// # Aliasing
//
// In the MDCT rotations dst must not overlap a at all.
//
// Mul, MulConj and MulByScalar may be used fully in place: dst may alias a
// exactly, element for element (and MulByScalar is defined in place). Each SIMD
// block reads its whole complex block of inputs into registers before storing any
// output lane, so an exact overlay is well defined block by block. dst must not
// otherwise overlap a at a shifted offset: a SIMD load pulls a block ahead of the
// stores, so a shifted overlay could clobber input lanes a later iteration has
// not yet read. Add and Sub write dst from separate a and b; pass a dst that does
// not shift-overlap either input.
//
// # Guarantees
//
// All functions are zero-allocation (they write into caller-provided slices or
// in place) and safe for concurrent use on non-overlapping slices.
package cint

// Add writes the wrapping complex sum dst[k] = a[k] + b[k] over the leading whole
// complex pairs of dst, a and b. Complex addition is a lanewise real add on the
// interleaved layout, so this is the flat int32 add over n = (min of the three
// lengths) masked to an even lane count; each add wraps in int32 rather than
// saturating. Any lane past n, including a trailing lone real, is left untouched.
func Add(dst, a, b []int32) {
	n := min(len(dst), len(a), len(b)) &^ 1
	if n == 0 {
		return
	}
	addCint(dst[:n], a[:n], b[:n])
}

// Sub writes the wrapping complex difference dst[k] = a[k] - b[k] over the
// leading whole complex pairs of dst, a and b, the flat int32 subtract over the
// even-masked min length. Each subtract wraps in int32. Any lane past n is left
// untouched.
func Sub(dst, a, b []int32) {
	n := min(len(dst), len(a), len(b)) &^ 1
	if n == 0 {
		return
	}
	subCint(dst[:n], a[:n], b[:n])
}

// MulByScalar scales the complex data a in place by the Q15 scalar s:
// a[j] = S_MUL(a[j], s) for every int32 lane, scaling both the real and the
// imaginary part of each complex sample. It is the integer MULT16_32_Q15 applied
// flat over the interleaved layout, truncating and wrapping in int32. The length
// is masked to a whole number of complex pairs, so a trailing lone real lane in
// an odd-length slice is left unscaled.
func MulByScalar(a []int32, s int16) {
	n := len(a) &^ 1
	if n == 0 {
		return
	}
	mulByScalarCint(a[:n], s)
}

// Mul writes the C_MUL complex multiply of a by the twiddle tw:
//
//	dst[2k]   = S_MUL(ar, br) - S_MUL(ai, bi)   // real
//	dst[2k+1] = S_MUL(ar, bi) + S_MUL(ai, br)   // imag
//
// with ar,ai = a[2k],a[2k+1] and br,bi = tw[2k],tw[2k+1]. It runs over n = (min
// of len(dst), len(a), len(tw)) masked to a whole number of complex pairs; a
// trailing half-complex is never read or written. Each S_MUL truncates to int32
// before the wrapping int32 combine. dst may alias a exactly for an in-place
// transform; see the package doc on aliasing.
func Mul(dst, a []int32, tw []int16) {
	n := min(len(dst), len(a), len(tw)) &^ 1
	if n == 0 {
		return
	}
	mulCint(dst[:n], a[:n], tw[:n])
}

// MulConj writes the C_MUL complex multiply of a by the conjugated twiddle
// conj(tw):
//
//	dst[2k]   = S_MUL(ar, br) + S_MUL(ai, bi)   // real
//	dst[2k+1] = S_MUL(ai, br) - S_MUL(ar, bi)   // imag
//
// the correlation counterpart of Mul (the conjugate negates the twiddle
// imaginary part). Same even-masked length handling, truncating Q15 arithmetic,
// int32 wrap and in-place-alias support as Mul.
func MulConj(dst, a []int32, tw []int16) {
	n := min(len(dst), len(a), len(tw)) &^ 1
	if n == 0 {
		return
	}
	mulConjCint(dst[:n], a[:n], tw[:n])
}
