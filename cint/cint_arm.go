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
