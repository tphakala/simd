package i16

// Pure-Go reference implementations.
//
// These are the source of truth for behavior: every SIMD kernel is validated
// for bit-exact parity against the functions here. They are compiled on every
// architecture and used directly as the fallback when no SIMD path applies.

func interleave2Go(dst, a, b []int16) {
	for i := range a {
		dst[i*2] = a[i]
		dst[i*2+1] = b[i]
	}
}

func deinterleave2Go(a, b, src []int16) {
	for i := range a {
		a[i] = src[i*2]
		b[i] = src[i*2+1]
	}
}

// dotGo computes the widening int16 dot product, accumulating each int32
// product into an int32 running sum with two's-complement wraparound. It
// clamps to min(len(a), len(b)) itself so the unsafe entry point can hand it
// mismatched slices, and it is the bit-exact source of truth the SIMD Dot
// kernels are validated against.
//
// Wrapping (rather than saturating) accumulation is the contract: wrapping
// addition is associative and commutative modulo 2^32, so the SIMD lane
// grouping and horizontal reduction produce bit-identical results to this
// sequential loop for every input, including forced overflow.
func dotGo(a, b []int16) int32 {
	var s int32
	for i := range min(len(a), len(b)) {
		s += int32(a[i]) * int32(b[i])
	}
	return s
}

// xcorrLagBlock is the number of lags the xcorr4 kernels evaluate per call. Four
// is the libopus xcorr_kernel shape: it is the point where each x load is
// amortised across enough accumulators to hide the multiply-accumulate latency,
// while still fitting the lag accumulators in registers.
//
// This is NOT a tunable. Every xcorr4 kernel, the Go one included, hardcodes
// four accumulators, y offsets and dst stores. Changing this constant compiles
// cleanly and then breaks at runtime: raising it leaves dst words unwritten, and
// lowering it makes the assembly write past the dst slice it is handed. Moving
// it means rewriting every xcorr4 kernel.
const xcorrLagBlock = 4

// xcorrLags returns the number of lags whose full window fits in y, which is
// what XCorr computes. Lags past this point would read off the end of y, so
// they are not computed and dst is left untouched there.
func xcorrLags(dst []int32, x, y []int16) int {
	if len(x) == 0 || len(y) < len(x) {
		return 0
	}
	return min(len(dst), len(y)-len(x)+1)
}

// xcorrGo is the pure-Go XCorr: the live path on architectures without a kernel
// and below the SIMD thresholds, and the reference the SIMD kernels are
// validated against. It evaluates four lags per pass over x, as they do, and
// finishes the remainder with dotGo.
func xcorrGo(dst []int32, x, y []int16) {
	m := xcorrLags(dst, x, y)
	k := 0
	for ; k+xcorrLagBlock <= m; k += xcorrLagBlock {
		xcorr4Go(dst[k:k+xcorrLagBlock], x, xcorrWindow(x, y, k))
	}
	for ; k < m; k++ {
		dst[k] = dotGo(x, y[k:])
	}
}

// xcorr4Go writes the dot products of x against y[0:], y[1:], y[2:] and y[3:] to
// dst[0:4]. y must hold len(x)+3 elements, the window xcorrWindow returns.
//
// The loop is deliberately not unrolled. Unrolling by four to avoid the y0..y2
// shift, as libopus does, measured slower on the 32-bit targets this path
// matters most on: 25% on a Cortex-A53 and 17% on 386 (240 samples, 64 lags).
func xcorr4Go(dst []int32, x, y []int16) {
	var s0, s1, s2, s3 int32
	y0, y1, y2 := int32(y[0]), int32(y[1]), int32(y[2])
	next := y[3 : 3+len(x)] // same length as x, so next[j] needs no bounds check
	for j, v := range x {
		xj, y3 := int32(v), int32(next[j])
		s0 += xj * y0
		s1 += xj * y1
		s2 += xj * y2
		s3 += xj * y3
		y0, y1, y2 = y1, y2, y3
	}
	dst[0], dst[1], dst[2], dst[3] = s0, s1, s2, s3
}

// Q15 fixed-point rounding constants: the Q15 product of a and b is
// (a*b + q15Round) >> q15Shift. q15Round is half the divisor, so the shift
// rounds to nearest instead of truncating toward negative infinity; this is
// the libopus MULT16_16_P15 form, not the truncating MULT16_16_Q15.
const (
	q15Round = 1 << 14
	q15Shift = 15
)

// mulQ15Go is the bit-exact source of truth for the MulQ15 kernels. The int16
// conversion keeps the low 16 bits, so the one product outside int16 range,
// (-32768 * -32768) -> +32768, wraps to -32768 rather than saturating; both
// SIMD paths reproduce that wrap exactly (SMULL/RSHRN on NEON, VPMULHRSW
// on AVX2).
func mulQ15Go(dst, a, b []int16) {
	for i := range dst {
		dst[i] = int16((int32(a[i])*int32(b[i]) + q15Round) >> q15Shift)
	}
}

// absGo writes the wrapping absolute value: int16 negation wraps in Go, so
// abs(-32768) stays -32768, exactly what a 16-bit ABS/VPABSW lane computes.
func absGo(dst, a []int16) {
	for i := range dst {
		if a[i] < 0 {
			dst[i] = -a[i]
		} else {
			dst[i] = a[i]
		}
	}
}

// maxAbsGo returns max_i |a[i]| as int. |-32768| = 32768 does not fit int16,
// hence the int accumulator and return. It is the bit-exact source of truth
// for the MaxAbs kernels.
func maxAbsGo(a []int16) int {
	m := 0
	for _, v := range a {
		av := int(v)
		if av < 0 {
			av = -av
		}
		m = max(m, av)
	}
	return m
}

// sumGo widens each int16 to int32 and accumulates into an int32 running sum
// with two's-complement wraparound. It is the bit-exact source of truth for the
// Sum kernels.
//
// Wrapping (rather than saturating) accumulation is the contract, exactly as for
// dotGo: wrapping addition is associative and commutative modulo 2^32, so the
// SIMD lane grouping and horizontal reduction produce bit-identical results to
// this sequential loop for every input, including forced overflow.
func sumGo(a []int16) int32 {
	var s int32
	for _, v := range a {
		s += int32(v)
	}
	return s
}

// minMaxGo returns the signed minimum and maximum of a. Both fit int16 for every
// input (min and max of int16 values are themselves int16), so no widening is
// needed, unlike maxAbsGo. It indexes a[0], so the public wrapper guards the
// empty case; it is the bit-exact source of truth for the MinMax kernels.
func minMaxGo(a []int16) (minVal, maxVal int16) {
	lo, hi := a[0], a[0]
	for _, v := range a[1:] {
		if v < lo {
			lo = v
		}
		if v > hi {
			hi = v
		}
	}
	return lo, hi
}

// xcorrWindow returns the y window the 4-lag kernel may read for the block at
// lag k: lag k+3 reaches y[k+3+len(x)-1], so the block needs len(x)+3 elements
// from y[k]. That is in bounds precisely when k+xcorrLagBlock <= m, which is
// the loop condition every dispatcher uses, so the slice cannot panic.
//
// The per-arch dispatchers each inline their own block loop rather than sharing
// one driver parameterised by the kernel. That looks like needless duplication
// and is not: passing the kernel as a func value makes the call indirect, and
// escape analysis cannot see through an indirect call, so it must assume the
// slices escape. That defeats the //go:noescape on the kernels and propagates
// out to XCorr itself, forcing every CALLER to heap-allocate its dst, x and y.
// Direct calls keep the whole path allocation-free. Do not "simplify" the
// dispatchers back into a shared higher-order driver.
func xcorrWindow(x, y []int16, k int) []int16 {
	return y[k : k+len(x)+xcorrLagBlock-1]
}
