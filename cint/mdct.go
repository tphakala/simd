package cint

import "math/bits"

// maxRotateShift is the largest shift of the rotations.
const maxRotateShift = 31

// MDCTPreRotate runs the pre-rotation of a forward MDCT with N = len(tw)/2 complex
// values. The package doc gives the layout of tw and what all rotations have in common.
// For k = 0 to N-1 in order:
//
//	w = a[k] * tw[k]                  // the C_MUL of [Mul]
//	dst[perm[k]] = w * scale >> 16    // each part
//
// a and dst count in complex values here. The product by the scale is 64 bits wide and
// truncated toward -inf, the S_MUL2 of libopus. It returns the largest absolute value it
// has stored among the real and the imaginary parts, 0 if all are 0 or N is 0. libopus
// starts its maxval at 1, which makes it the larger of 1 and this value.
//
// The indices in perm must be in [0, N). Any other index panics, after the values before
// it have been stored, and never stores outside dst[:2*N]. MDCTPreRotate also panics if
// dst or a is shorter than 2*N, or perm shorter than N. dst must not overlap a.
func MDCTPreRotate(dst, a []int32, tw, perm []int16, scale int16) int32 {
	n := len(tw) &^ 1
	if n == 0 {
		return 0
	}
	if len(dst) < n || len(a) < n || len(perm) < n/lanesPerComplex {
		panic("cint.MDCTPreRotate: dst, a or perm is too short for tw")
	}
	return mdctPreRotateCint(dst[:n], a[:n], tw[:n], perm[:n/lanesPerComplex], scale)
}

// MDCTPostRotate runs the post-rotation of a forward MDCT with N = len(tw)/2 complex
// values in a, and writes n = 2*N real ones to dst, stride elements apart. The package doc
// gives the layout of tw and what all rotations have in common. For k = 0 to N-1:
//
//	w = a[k] * tw[k]    // the C_MUL of [Mul], a counts in complex values
//	dst[2*k*stride]       = PSHR32(-re w, shift)
//	dst[(n-1-2*k)*stride] = PSHR32(im w, shift)
//
// The elements between those are left alone. MDCTPostRotate panics if stride is not
// positive, shift is not in [0, 31], a is shorter than n, or dst is shorter than
// (n-1)*stride + 1. dst must not overlap a.
func MDCTPostRotate(dst, a []int32, tw []int16, stride, shift int) {
	checkStrideShift("MDCTPostRotate", stride, shift)
	n := len(tw) &^ 1
	if n == 0 {
		return
	}
	if len(a) < n || !holdsStrided(dst, n, stride) {
		panic("cint.MDCTPostRotate: dst or a is too short for tw")
	}
	postRotateCint(dst[:(n-1)*stride+1], a[:n], tw[:n], stride, shift, false)
}

// IMDCTPreRotate runs the pre-rotation of an inverse MDCT on n = 2*N real values of a,
// stride elements apart, and writes N = len(tw)/2 complex ones to dst. The package doc
// gives the layout of tw and what all rotations have in common. For k = 0 to N-1 in order:
//
//	z = (a[2*k*stride] + j*a[(n-1-2*k)*stride]) << shift    // each part, wraps
//	dst[perm[k]] = z * tw[k]    // the C_MUL of [Mul], dst counts in complex values
//
// The indices in perm must be in [0, N). Any other index panics, after the values before
// it have been stored, and never stores outside dst[:n]. IMDCTPreRotate also panics if
// stride is not positive, shift is not in [0, 31], dst is shorter than n, a is shorter
// than (n-1)*stride + 1, or perm is shorter than N. dst must not overlap a.
func IMDCTPreRotate(dst, a []int32, tw, perm []int16, stride, shift int) {
	checkStrideShift("IMDCTPreRotate", stride, shift)
	n := len(tw) &^ 1
	if n == 0 {
		return
	}
	if len(dst) < n || !holdsStrided(a, n, stride) || len(perm) < n/lanesPerComplex {
		panic("cint.IMDCTPreRotate: dst, a or perm is too short for tw")
	}
	imdctPreRotateCint(dst[:n], a[:(n-1)*stride+1], tw[:n], perm[:n/lanesPerComplex], stride, shift)
}

// IMDCTPostRotate runs the post-rotation of an inverse MDCT with N = len(tw)/2 complex
// values in a, and writes n = 2*N real ones to dst. The package doc gives the layout of tw
// and what all rotations have in common. For k = 0 to N-1:
//
//	w = a[k] * tw[k]    // the C_MUL of [Mul], a counts in complex values
//	dst[2*k]     = PSHR32(im w, shift)
//	dst[n-1-2*k] = PSHR32(-re w, shift)
//
// It panics if shift is not in [0, 31], or if dst or a is shorter than n. dst must not
// overlap a.
func IMDCTPostRotate(dst, a []int32, tw []int16, shift int) {
	checkStrideShift("IMDCTPostRotate", 1, shift)
	n := len(tw) &^ 1
	if n == 0 {
		return
	}
	if len(dst) < n || len(a) < n {
		panic("cint.IMDCTPostRotate: dst or a is too short for tw")
	}
	postRotateCint(dst[:n], a[:n], tw[:n], 1, shift, true)
}

func checkStrideShift(op string, stride, shift int) {
	if stride < 1 {
		panic("cint." + op + ": stride must be positive")
	}
	if shift < 0 || shift > maxRotateShift {
		panic("cint." + op + ": shift must be in [0, 31]")
	}
}

// holdsStrided reports whether x has room for n values at the given stride. The product
// can be wider than an int; a division would avoid that too, but takes 150 ns on ARM1176.
// The callers compare lengths and do not rely on a slice expression to panic, as that
// checks the capacity.
func holdsStrided(x []int32, n, stride int) bool {
	hi, last := bits.Mul(uint(n-1), uint(stride))
	return hi == 0 && last < uint(len(x))
}
