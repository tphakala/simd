//go:build !amd64 && !arm64 && !(linux && arm.6)

package i16

// The operations i16_arm.go has kernels for, on targets with no assembly at all.

func dotI16(a, b []int16) int32          { return dotGo(a, b) }
func xcorrI16(dst []int32, x, y []int16) { xcorrGo(dst, x, y) }
func maxAbsI16(a []int16) int            { return maxAbsGo(a) }

func dotShiftedI16(a, b []int16, shift int) int32 { return dotShiftedGo(a, b, shift) }
