//go:build arm64

package cint

import "github.com/tphakala/simd/cpu"

// hasNEON gates the SIMD kernels. Every kernel does integer ALU work on NEON
// vectors, so it checks the CPU feature explicitly and falls back to the pure-Go
// reference otherwise.
//
// Dispatch is a direct CPU-flag switch, not an init-time function-pointer table:
// a pointer table defeats //go:noescape and forces the slice arguments to the
// heap, so every call would allocate. The explicit branch keeps the operations
// zero-allocation.
var hasNEON = cpu.ARM64.NEON

// Tier thresholds: the smallest vector block of each kernel. Add and Sub step 4 int32
// (one .4S register) per block. MulByScalar loops over 8 and has one block of 4 after
// the loop, so it gates at 4 too. Mul and MulConj deinterleave 4 complex (8 int32) of
// a per block via LD2 and store with ST2, so they gate at 8. Each of the five is
// correct at any length (it falls through to a scalar tail), so these are
// performance cuts, never a safety requirement, and are independent literals so
// retuning one cannot move another.
const (
	minNEONAdd         = 4
	minNEONSub         = 4
	minNEONMulByScalar = 4
	minNEONMul         = 8
	minNEONMulConj     = 8
)

// minNEONRotate is one group of columns, the unit in which the pre-rotation kernels work.
// On a Cortex-A76 the forward one is ahead of Go from there on, scan included. The
// inverse one takes 3 ns longer than Go for 4 columns and is ahead from 8.
const minNEONRotate = 4

func addCint(dst, a, b []int32) {
	if hasNEON && len(dst) >= minNEONAdd {
		addNEON(dst, a, b)
		return
	}
	addGo(dst, a, b)
}

func subCint(dst, a, b []int32) {
	if hasNEON && len(dst) >= minNEONSub {
		subNEON(dst, a, b)
		return
	}
	subGo(dst, a, b)
}

func mulByScalarCint(a []int32, s int16) {
	if hasNEON && len(a) >= minNEONMulByScalar {
		mulByScalarNEON(a, s)
		return
	}
	mulByScalarGo(a, s)
}

func mulCint(dst, a []int32, tw []int16) {
	if hasNEON && len(dst) >= minNEONMul {
		mulNEON(dst, a, tw)
		return
	}
	mulGo(dst, a, tw)
}

func mulConjCint(dst, a []int32, tw []int16) {
	if hasNEON && len(dst) >= minNEONMulConj {
		mulConjNEON(dst, a, tw)
		return
	}
	mulConjGo(dst, a, tw)
}

func butterfly4x1Cint(x []int32) {
	if hasNEON {
		butterfly4x1NEON(x)
		return
	}
	butterfly4x1Go(x)
}

func butterfly2x4Cint(x []int32) {
	if hasNEON {
		butterfly2x4NEON(x)
		return
	}
	butterfly2x4Go(x)
}

func butterfly3Cint(x []int32, tw []int16, m int) {
	if hasNEON && m&3 == 0 && !hasMinInt16NEON(tw) {
		butterfly3NEON(x, tw, m)
		return
	}
	butterfly3Go(x, tw, m)
}

func butterfly4Cint(x []int32, tw []int16, m int) {
	if hasNEON && m&3 == 0 && !hasMinInt16NEON(tw) {
		butterfly4NEON(x, tw, m)
		return
	}
	butterfly4Go(x, tw, m)
}

func butterfly5Cint(x []int32, tw []int16, m int) {
	if hasNEON && m&3 == 0 && !hasMinInt16NEON(tw) {
		butterfly5NEON(x, tw, m)
		return
	}
	butterfly5Go(x, tw, m)
}

func mdctPreRotateCint(dst, a []int32, tw, perm []int16, scale int16) int32 {
	done, peak := 0, int32(0)
	if hasNEON && len(perm) >= minNEONRotate && !hasMinInt16NEON(tw) {
		done, peak = mdctPreRotateNEON(dst, a, tw, perm, scale)
	}
	return max(peak, mdctPreRotateGo(dst, a, tw, perm, scale, done))
}

func imdctPreRotateCint(dst, a []int32, tw, perm []int16, stride, shift int) {
	done := 0
	if hasNEON && stride == 1 && len(perm) >= minNEONRotate && !hasMinInt16NEON(tw) {
		done = imdctPreRotateNEON(dst, a, tw, perm, shift)
	}
	imdctPreRotateGo(dst, a, tw, perm, stride, shift, done)
}

func postRotateCint(dst, a []int32, tw []int16, stride, shift int, inverse bool) {
	if hasNEON && stride == 1 && len(tw)&7 == 0 && !hasMinInt16NEON(tw) {
		postRotateNEON(dst, a, tw, shift, inverse)
		return
	}
	postRotateGo(dst, a, tw, stride, shift, inverse)
}

//go:noescape
func addNEON(dst, a, b []int32)

//go:noescape
func subNEON(dst, a, b []int32)

//go:noescape
func mulByScalarNEON(a []int32, s int16)

//go:noescape
func mulNEON(dst, a []int32, tw []int16)

//go:noescape
func mulConjNEON(dst, a []int32, tw []int16)

// hasMinInt16NEON reports whether tw holds a -32768, the one twiddle the kernels of the
// FFT stages and the MDCT rotations cannot multiply by. It looks at whole blocks of eight
// elements, needs at least one, and does not see elements past the last one. That covers
// every twiddle a kernel multiplies by, as the kernels take whole groups of four columns
// and leave the rest to Go.
//
//go:noescape
func hasMinInt16NEON(tw []int16) bool

// The kernels of the FFT stages take whole blocks of x, at least one, and tw as whole
// runs of m. The three that have twiddles need m to be a multiple of 4, as they have no
// scalar tail, and a tw without -32768: they multiply with SQDMULH, which saturates where
// S_MUL wraps when that twiddle meets MinInt32. Every other call runs in Go. There is no
// threshold, because they are ahead of Go from one block with m = 4, scan included.

//go:noescape
func butterfly4x1NEON(x []int32)

//go:noescape
func butterfly2x4NEON(x []int32)

//go:noescape
func butterfly3NEON(x []int32, tw []int16, m int)

//go:noescape
func butterfly4NEON(x []int32, tw []int16, m int)

//go:noescape
func butterfly5NEON(x []int32, tw []int16, m int)

// The kernels of the MDCT rotations take exact slices at stride 1 and at least four
// columns. Like the stages they must not get a tw with -32768. The pre-rotations stop after
// the last whole group of four columns, or before the first group that has an index out of
// range. They return the number of columns they stored, and the forward one the peak of
// those; Go does the rest. The post-rotation takes whole groups alone, as it works from
// both ends.

//go:noescape
func mdctPreRotateNEON(dst, a []int32, tw, perm []int16, scale int16) (done int, peak int32)

//go:noescape
func imdctPreRotateNEON(dst, a []int32, tw, perm []int16, shift int) (done int)

//go:noescape
func postRotateNEON(dst, a []int32, tw []int16, shift int, inverse bool)
