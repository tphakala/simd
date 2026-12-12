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

// Tier thresholds: one vector block each. Add, Sub and MulByScalar step 4 int32
// (one .4S register) per block, so they gate at 4. Mul and MulConj deinterleave 4
// complex (8 int32) per block via LD2/ST2, so they gate at 8. Each of the five is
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
// FFT stages cannot multiply by. It looks at whole blocks of eight elements, needs at
// least one, and does not see elements past the last one. Whole runs with m a multiple
// of 4 are always whole blocks.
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
