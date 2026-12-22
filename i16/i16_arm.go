//go:build linux && arm.6

package i16

import "github.com/tphakala/simd/cpu"

// The build tag keeps these kernels out of GOARM=5 builds, which may run on a core
// without SMLAD, and off the ports that do not run on a Linux kernel: they load pairs
// of int16 from addresses that are only 2-byte aligned, which an operating system can
// set up to trap and which has been checked on Linux only. The operations without a
// kernel here are in i16_other.go.
//
// The kernels test this flag themselves, see GO_UNLESS_ARMV6 in i16_arm.s.
var hasARMv6 = cpu.ARM.ARMv6

//go:noescape
func dotI16(a, b []int16) int32

//go:noescape
func dotShiftedI16(a, b []int16, shift int) int32

//go:noescape
func xcorrI16(dst []int32, x, y []int16)

// xcorrRest computes the lags before the first whole block of four. xcorrI16 jumps to it with
// the arguments it was given.
func xcorrRest(dst []int32, x, y []int16) {
	for k := range xcorrLags(dst, x, y) & (xcorrLagBlock - 1) {
		dst[k] = dotI16(x, y[k:])
	}
}

// xcorrMaxLags is the most lags that one call of xcorrI16 computes. The runtime cannot stop a
// goroutine that runs assembly, so the length of one call is how long a garbage collection may
// have to wait.
const xcorrMaxLags = 256

// xcorrLong splits a call for more than xcorrMaxLags lags. xcorrI16 jumps to it with the
// arguments it was given.
func xcorrLong(dst []int32, x, y []int16) {
	for m := xcorrLags(dst, x, y); m > 0; {
		n := min(m, xcorrMaxLags)
		xcorrPart(dst[:n], x, y)
		dst, y, m = dst[n:], y[n:], m-n
	}
}

// xcorrPart is not inlined because the runtime stops a goroutine at the stack check of a Go
// function.
//
//go:noinline
func xcorrPart(dst []int32, x, y []int16) { xcorrI16(dst, x, y) }

//go:noescape
func maxAbsI16(a []int16) int
