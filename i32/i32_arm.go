//go:build linux && arm.6

package i32

import "github.com/tphakala/simd/cpu"

// hasARMv6 is set on every build this file is part of unless SIMD_DISABLE clears
// it. The operations without a kernel here are in i32_other.go.
var hasARMv6 = cpu.ARM.ARMv6

// minARMv6ScaleQ31 is the length from which the kernel wins on ARM1176: 1.2x at 4
// elements, 1.4x at 8. A Cortex-A72 in 32-bit mode breaks even at 12.
const minARMv6ScaleQ31 = 4

func scaleQ31I32(dst, a []int32, k int32) {
	if hasARMv6 && len(dst) >= minARMv6ScaleQ31 {
		scaleQ31ARMv6(dst, a, k)
		return
	}
	scaleQ31Go(dst, a, k)
}

//go:noescape
func scaleQ31ARMv6(dst, a []int32, k int32)
