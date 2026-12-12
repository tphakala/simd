//go:build linux && arm.6

package cint

import "github.com/tphakala/simd/cpu"

// hasARMv6 is set on every build this file is part of unless SIMD_DISABLE clears
// it. The operations without a kernel here are in cint_other.go.
var hasARMv6 = cpu.ARM.ARMv6

// minARMv6Mul is the lane count (two per complex) from which the kernel is used. On
// ARM1176 it is 1.3x ahead of mulGo at 4 lanes; a Cortex-A72 in 32-bit mode breaks
// even at 6.
const minARMv6Mul = 4

// bytesPerComplex is the size of one complex value of the data.
const bytesPerComplex = 8

func mulCint(dst, a []int32, tw []int16) {
	if hasARMv6 && len(dst) >= minARMv6Mul {
		mulARMv6(dst, a, tw)
		return
	}
	mulGo(dst, a, tw)
}

func butterfly4x1Cint(x []int32) {
	if hasARMv6 {
		butterfly4x1ARMv6(x)
		return
	}
	butterfly4x1Go(x)
}

func butterfly2x4Cint(x []int32) {
	if hasARMv6 {
		butterfly2x4ARMv6(x)
		return
	}
	butterfly2x4Go(x)
}

func butterfly3Cint(x []int32, tw []int16, m int) {
	if hasARMv6 {
		butterfly3ARMv6(x, tw, m)
		return
	}
	butterfly3Go(x, tw, m)
}

func butterfly4Cint(x []int32, tw []int16, m int) {
	if hasARMv6 {
		butterfly4ARMv6(x, tw, m)
		return
	}
	butterfly4Go(x, tw, m)
}

func butterfly5Cint(x []int32, tw []int16, m int) {
	if hasARMv6 {
		butterfly5ARMv6(x, tw, m)
		return
	}
	butterfly5Go(x, tw, m)
}

func mdctPreRotateCint(dst, a []int32, tw, perm []int16, scale int16) int32 {
	done, peak := 0, int32(0)
	if hasARMv6 {
		done, peak = mdctPreRotateARMv6(dst, a, tw, perm, scale)
	}
	return max(peak, mdctPreRotateGo(dst, a, tw, perm, scale, done))
}

func imdctPreRotateCint(dst, a []int32, tw, perm []int16, stride, shift int) {
	done := 0
	if hasARMv6 {
		done = imdctPreRotateARMv6(&dst[0], &a[0], &a[len(a)-1], tw, perm, bytesPerComplex*stride, shift)
	}
	imdctPreRotateGo(dst, a, tw, perm, stride, shift, done)
}

func postRotateCint(dst, a []int32, tw []int16, stride, shift int, inverse bool) {
	if !hasARMv6 {
		postRotateGo(dst, a, tw, stride, shift, inverse)
		return
	}
	p, q, step := &dst[0], &dst[len(dst)-1], bytesPerComplex*stride
	if inverse {
		p, q, step = q, p, -step
	}
	postRotateARMv6(p, q, &a[0], tw, step, shift)
}

//go:noescape
func mulARMv6(dst, a []int32, tw []int16)

// The kernels of the FFT stages take whole blocks of x, at least one, and tw as whole
// runs of m, for any m of 1 or more. There is no threshold: from one block with m = 4 they
// are ahead of Go on ARM1176, Cortex-A53 and Cortex-A72. A single block of
// butterfly4x1ARMv6, four complex values, is the exception, about 20 ns at most behind Go
// on the two Cortex cores.

//go:noescape
func butterfly4x1ARMv6(x []int32)

//go:noescape
func butterfly2x4ARMv6(x []int32)

//go:noescape
func butterfly3ARMv6(x []int32, tw []int16, m int)

//go:noescape
func butterfly4ARMv6(x []int32, tw []int16, m int)

//go:noescape
func butterfly5ARMv6(x []int32, tw []int16, m int)

// The kernels of the MDCT rotations take one column per pass, so any number of columns
// from 1, and any stride. The two with a mirrored index get pointers to the two ends of
// the strided slice, which therefore has to have its exact length, and a step in bytes.
// The pre-rotations stop at the first index out of range. They return the number of
// columns they stored, and the forward one the peak of those; Go goes on from there. There
// is no threshold: on ARM1176, Cortex-A53 and Cortex-A72 they are level with Go or ahead
// from two columns, and within 5 ns of it for one.

//go:noescape
func mdctPreRotateARMv6(dst, a []int32, tw, perm []int16, scale int16) (done int, peak int32)

//go:noescape
func imdctPreRotateARMv6(dst, p, q *int32, tw, perm []int16, step, shift int) (done int)

//go:noescape
func postRotateARMv6(p, q, a *int32, tw []int16, step, shift int)
