//go:build linux && arm.6

package i16

import "github.com/tphakala/simd/cpu"

// The build tag keeps these kernels out of GOARM=5 builds, which may run on a core
// without SMLAD, and off the ports that do not run on a Linux kernel: they load pairs
// of int16 from addresses that are only 2-byte aligned, which an operating system can
// set up to trap and which has been checked on Linux only. The operations without a
// kernel here are in i16_other.go.
var hasARMv6 = cpu.ARM.ARMv6

// Dispatch thresholds, set for ARM1176 (Raspberry Pi Zero W), the core these kernels
// are for. Called directly there, the dot kernel is 2x ahead of dotGo at 8 elements,
// where its block loop starts, and 1.2x to 1.3x at 4 to 7; the xcorr kernel is 1.7x
// ahead at 4. On a Cortex-A72 in 32-bit mode a DotProduct call breaks even with a
// pure-Go build at 24. The kernels are correct at any length, so these are performance
// cuts only.
//
// A DotProductShifted call on ARM1176 is 1.06x ahead of the same call with the kernels
// turned off at 4 and 1.2x at 8. On the Cortex-A72 it is up to 30 ns behind and breaks
// even at 20.
const (
	minARMv6Dot        = 8
	minARMv6DotShifted = 4
	minARMv6XCorr      = 4
)

func dotI16(a, b []int16) int32 {
	if hasARMv6 && min(len(a), len(b)) >= minARMv6Dot {
		return dotARMv6(a, b)
	}
	return dotGo(a, b)
}

func dotShiftedI16(a, b []int16, shift int) int32 {
	if hasARMv6 && len(a) >= minARMv6DotShifted {
		return dotShiftedARMv6(a, b, shift)
	}
	return dotShiftedGo(a, b, shift)
}

// xcorrI16 spells out its block loop for the reason given at xcorrWindow: passing
// the kernel to a shared driver would make every caller's slices escape.
func xcorrI16(dst []int32, x, y []int16) {
	if !hasARMv6 || len(x) < minARMv6XCorr {
		xcorrGo(dst, x, y)
		return
	}
	m := xcorrLags(dst, x, y)
	k := 0
	for ; k+xcorrLagBlock <= m; k += xcorrLagBlock {
		xcorr4ARMv6(dst[k:k+xcorrLagBlock], x, xcorrWindow(x, y, k))
	}
	for ; k < m; k++ {
		dst[k] = dotI16(x, y[k:k+len(x)])
	}
}

// maxAbsI16 has no length threshold: on ARM1176 calling the kernel from here is at least
// as fast as calling maxAbsGo at every length measured, from 1 up. On a Cortex-A72 in
// 32-bit mode it loses up to 4 ns at 4 and 5 elements.
func maxAbsI16(a []int16) int {
	if hasARMv6 {
		return maxAbsARMv6(a)
	}
	return maxAbsGo(a)
}

//go:noescape
func dotARMv6(a, b []int16) int32

//go:noescape
func dotShiftedARMv6(a, b []int16, shift int) int32

//go:noescape
func xcorr4ARMv6(dst []int32, x, y []int16)

//go:noescape
func maxAbsARMv6(a []int16) int
