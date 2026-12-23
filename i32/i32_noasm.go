//go:build !amd64 && !arm64 && !(linux && arm.6)

package i32

// The operations i32_arm.go has kernels for, on targets with no assembly at all.

func scaleQ31I32(dst, a []int32, k int32) { scaleQ31Go(dst, a, k) }

func gainQ31I32(dst, a []int32, gain int32, preShift, postShift int) {
	gainQ31Go(dst, a, gain, preShift, postShift)
}

func maxAbsI32(a []int32) int32 { return maxAbsGo(a) }

func dotI32(a, b []int32) int64 { return dotGo(a, b) }

func sumAbsShiftedI32(a []int32, shift int) int32 { return sumAbsShiftedGo(a, shift) }

func sumSqShiftedQ31I32(a []int32, shift int) int32 { return sumSqShiftedQ31Go(a, shift) }

func firSymValidQ15I32(dst, x []int32, center int16, pairs []int16) {
	firSymValidQ15Go(dst, x, center, pairs)
}

func shiftRightI32(dst, a []int32, bias int32, shift int) { shiftRightGo(dst, a, bias, shift) }

func shiftLeftI32(dst, a []int32, shift int) { shiftLeftGo(dst, a, shift) }
