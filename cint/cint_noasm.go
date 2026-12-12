//go:build !amd64 && !arm64 && !(linux && arm.6)

package cint

// The operations cint_arm.go has kernels for, on targets with no assembly at all.

func mulCint(dst, a []int32, tw []int16) { mulGo(dst, a, tw) }

func butterfly4x1Cint(x []int32)                  { butterfly4x1Go(x) }
func butterfly2x4Cint(x []int32)                  { butterfly2x4Go(x) }
func butterfly3Cint(x []int32, tw []int16, m int) { butterfly3Go(x, tw, m) }
func butterfly4Cint(x []int32, tw []int16, m int) { butterfly4Go(x, tw, m) }
func butterfly5Cint(x []int32, tw []int16, m int) { butterfly5Go(x, tw, m) }

func mdctPreRotateCint(dst, a []int32, tw, perm []int16, scale int16) int32 {
	return mdctPreRotateGo(dst, a, tw, perm, scale, 0)
}

func imdctPreRotateCint(dst, a []int32, tw, perm []int16, stride, shift int) {
	imdctPreRotateGo(dst, a, tw, perm, stride, shift, 0)
}

func postRotateCint(dst, a []int32, tw []int16, stride, shift int, inverse bool) {
	postRotateGo(dst, a, tw, stride, shift, inverse)
}
