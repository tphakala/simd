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

//go:noescape
func mulARMv6(dst, a []int32, tw []int16)
