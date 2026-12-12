//go:build !amd64 && !arm64 && !(linux && arm.6)

package i32

// The operation i32_arm.go has a kernel for, on targets with no assembly at all.

func scaleQ31I32(dst, a []int32, k int32) { scaleQ31Go(dst, a, k) }
