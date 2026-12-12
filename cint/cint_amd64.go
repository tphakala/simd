//go:build amd64

package cint

import "github.com/tphakala/simd/cpu"

// hasAVX2 gates the SIMD kernels. Every kernel does integer ALU work on 256-bit
// lanes (VPADDD / VPSUBD / VPMULDQ / VPSRLQ / VPSLLQ / VPBLENDD / VPMOVSXWD),
// which requires AVX2, so this checks the CPU feature explicitly rather than
// relying on length alone and falls back to the pure-Go reference otherwise.
//
// Dispatch is a direct CPU-flag switch, not an init-time function-pointer table:
// a pointer table defeats //go:noescape and forces the slice arguments to the
// heap, so every call would allocate. The explicit branch keeps the operations
// zero-allocation.
var hasAVX2 = cpu.X86.AVX2

// Tier thresholds: the minimum lane count at which the AVX2 kernel is worth its
// setup over the scalar loop, one 8-lane (256-bit) block each. Add, Sub and
// MulByScalar step 8 int32 per block; Mul and MulConj step 8 int32 (4 complex)
// per block, so all five gate at 8. Each of the five is correct at any length (it
// falls through to a scalar tail), so these are performance cuts, never a safety
// requirement. They are independent literals so retuning one cannot move another.
const (
	minAVX2Add         = 8
	minAVX2Sub         = 8
	minAVX2MulByScalar = 8
	minAVX2Mul         = 8
	minAVX2MulConj     = 8
)

// minAVX2Rotate is one group of columns, the unit in which the pre-rotation kernels work.
// They are ahead of Go from there on.
const minAVX2Rotate = 4

func addCint(dst, a, b []int32) {
	if hasAVX2 && len(dst) >= minAVX2Add {
		addAVX2(dst, a, b)
		return
	}
	addGo(dst, a, b)
}

func subCint(dst, a, b []int32) {
	if hasAVX2 && len(dst) >= minAVX2Sub {
		subAVX2(dst, a, b)
		return
	}
	subGo(dst, a, b)
}

func mulByScalarCint(a []int32, s int16) {
	if hasAVX2 && len(a) >= minAVX2MulByScalar {
		mulByScalarAVX2(a, s)
		return
	}
	mulByScalarGo(a, s)
}

func mulCint(dst, a []int32, tw []int16) {
	if hasAVX2 && len(dst) >= minAVX2Mul {
		mulAVX2(dst, a, tw)
		return
	}
	mulGo(dst, a, tw)
}

func mulConjCint(dst, a []int32, tw []int16) {
	if hasAVX2 && len(dst) >= minAVX2MulConj {
		mulConjAVX2(dst, a, tw)
		return
	}
	mulConjGo(dst, a, tw)
}

func butterfly4x1Cint(x []int32) {
	if hasAVX2 {
		butterfly4x1AVX2(x)
		return
	}
	butterfly4x1Go(x)
}

func butterfly2x4Cint(x []int32) {
	if hasAVX2 {
		butterfly2x4AVX2(x)
		return
	}
	butterfly2x4Go(x)
}

func butterfly3Cint(x []int32, tw []int16, m int) {
	if hasAVX2 && m&3 == 0 {
		butterfly3AVX2(x, tw, m)
		return
	}
	butterfly3Go(x, tw, m)
}

func butterfly4Cint(x []int32, tw []int16, m int) {
	if hasAVX2 && m&3 == 0 {
		butterfly4AVX2(x, tw, m)
		return
	}
	butterfly4Go(x, tw, m)
}

func butterfly5Cint(x []int32, tw []int16, m int) {
	if hasAVX2 && m&3 == 0 {
		butterfly5AVX2(x, tw, m)
		return
	}
	butterfly5Go(x, tw, m)
}

func mdctPreRotateCint(dst, a []int32, tw, perm []int16, scale int16) int32 {
	done, peak := 0, int32(0)
	if hasAVX2 && len(perm) >= minAVX2Rotate {
		done, peak = mdctPreRotateAVX2(dst, a, tw, perm, scale)
	}
	return max(peak, mdctPreRotateGo(dst, a, tw, perm, scale, done))
}

func imdctPreRotateCint(dst, a []int32, tw, perm []int16, stride, shift int) {
	done := 0
	if hasAVX2 && stride == 1 && len(perm) >= minAVX2Rotate {
		done = imdctPreRotateAVX2(dst, a, tw, perm, shift)
	}
	imdctPreRotateGo(dst, a, tw, perm, stride, shift, done)
}

func postRotateCint(dst, a []int32, tw []int16, stride, shift int, inverse bool) {
	if hasAVX2 && stride == 1 && len(tw)&7 == 0 {
		postRotateAVX2(dst, a, tw, shift, inverse)
		return
	}
	postRotateGo(dst, a, tw, stride, shift, inverse)
}

//go:noescape
func addAVX2(dst, a, b []int32)

//go:noescape
func subAVX2(dst, a, b []int32)

//go:noescape
func mulByScalarAVX2(a []int32, s int16)

//go:noescape
func mulAVX2(dst, a []int32, tw []int16)

//go:noescape
func mulConjAVX2(dst, a []int32, tw []int16)

// The kernels of the FFT stages take whole blocks of x, at least one, and tw as whole
// runs of m. The three that have twiddles need m to be a multiple of 4: they have no scalar
// tail, so any other m runs in Go. Nothing else is asked for, because they are ahead of
// Go from one block with m = 4.

//go:noescape
func butterfly4x1AVX2(x []int32)

//go:noescape
func butterfly2x4AVX2(x []int32)

//go:noescape
func butterfly3AVX2(x []int32, tw []int16, m int)

//go:noescape
func butterfly4AVX2(x []int32, tw []int16, m int)

//go:noescape
func butterfly5AVX2(x []int32, tw []int16, m int)

// The kernels of the MDCT rotations take exact slices at stride 1 and at least four
// columns. The pre-rotations stop after the last whole group of four columns, or before the
// first group that has an index out of range. They return the number of columns they
// stored, and the forward one the peak of those; Go does the rest. The post-rotation takes
// whole groups alone, as it works from both ends.

//go:noescape
func mdctPreRotateAVX2(dst, a []int32, tw, perm []int16, scale int16) (done int, peak int32)

//go:noescape
func imdctPreRotateAVX2(dst, a []int32, tw, perm []int16, shift int) (done int)

//go:noescape
func postRotateAVX2(dst, a []int32, tw []int16, shift int, inverse bool)
