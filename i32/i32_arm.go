//go:build linux && arm.6

package i32

import "github.com/tphakala/simd/cpu"

// hasARMv6 is set on every build this file is part of unless SIMD_DISABLE clears
// it. The operations without a kernel here are in i32_other.go.
var hasARMv6 = cpu.ARM.ARMv6

// Dispatch thresholds, set for ARM1176 (Raspberry Pi Zero W), the core these kernels
// are for. The figures compare a call with the same call with the kernels turned off,
// and "A72" is a Cortex-A72 in 32-bit mode. The kernels are correct at any length, so
// these are performance cuts only.
const (
	minARMv6ScaleQ31   = 4  // 1.2x ahead at 4; even on A72 at 7
	minARMv6GainQ31    = 8  // 1.4x ahead at 8, 1.2x for a gain below -0.5; on A72 5% behind at 8, ahead from 12
	minARMv6Dot        = 4  // 1.2x ahead at 4; on A72 up to 24 ns behind, even at 14
	minARMv6ShiftRight = 12 // 1.04x ahead at 12, 2% to 5% behind at 8 to 11; on A72 up to 31 ns behind, even at 32
)

func scaleQ31I32(dst, a []int32, k int32) {
	if hasARMv6 && len(dst) >= minARMv6ScaleQ31 {
		scaleQ31ARMv6(dst, a, k)
		return
	}
	scaleQ31Go(dst, a, k)
}

func gainQ31I32(dst, a []int32, gain int32, preShift, postShift int) {
	if hasARMv6 && len(dst) >= minARMv6GainQ31 {
		gainQ31ARMv6(dst, a, gain, preShift, postShift)
		return
	}
	gainQ31Go(dst, a, gain, preShift, postShift)
}

func dotI32(a, b []int32) int64 {
	if hasARMv6 && len(a) >= minARMv6Dot {
		return dotARMv6(a, b)
	}
	return dotGo(a, b)
}

func shiftRightI32(dst, a []int32, bias int32, shift int) {
	if hasARMv6 && len(dst) >= minARMv6ShiftRight {
		shiftRightARMv6(dst, a, bias, shift)
		return
	}
	shiftRightGo(dst, a, bias, shift)
}

// maxAbsI32 has no length threshold: on ARM1176 calling the kernel from here is faster
// than calling maxAbsGo at every length measured, from 1 up. On a Cortex-A72 in 32-bit
// mode it loses up to 16 ns below 7 elements.
func maxAbsI32(a []int32) int32 {
	if hasARMv6 {
		return maxAbsARMv6(a)
	}
	return maxAbsGo(a)
}

//go:noescape
func scaleQ31ARMv6(dst, a []int32, k int32)

//go:noescape
func gainQ31ARMv6(dst, a []int32, gain int32, preShift, postShift int)

//go:noescape
func dotARMv6(a, b []int32) int64

//go:noescape
func shiftRightARMv6(dst, a []int32, bias int32, shift int)

//go:noescape
func maxAbsARMv6(a []int32) int32
