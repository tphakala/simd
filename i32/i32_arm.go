//go:build linux && arm.6

package i32

import "github.com/tphakala/simd/cpu"

// hasARMv6 is set on every build this file is part of unless SIMD_DISABLE clears it. The
// kernels test it themselves, see GO_UNLESS_ARMV6 in i32_arm.s. The operations without a
// kernel here are in i32_other.go.
var hasARMv6 = cpu.ARM.ARMv6

//go:noescape
func scaleQ31I32(dst, a []int32, k int32)

//go:noescape
func gainQ31I32(dst, a []int32, gain int32, preShift, postShift int)

//go:noescape
func dotI32(a, b []int32) int64

//go:noescape
func sumAbsShiftedI32(a []int32, shift int) int32

//go:noescape
func sumSqShiftedQ31I32(a []int32, shift int) int32

//go:noescape
func firSymValidQ15I32(dst, x []int32, center int16, pairs []int16)

//go:noescape
func shiftRightI32(dst, a []int32, bias int32, shift int)

//go:noescape
func maxAbsI32(a []int32) int32

//go:noescape
func shiftLeftI32(dst, a []int32, shift int)
