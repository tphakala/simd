//go:build !amd64 && !arm64 && !(linux && arm.6)

package cint

// The operation cint_arm.go has a kernel for, on targets with no assembly at all.

func mulCint(dst, a []int32, tw []int16) { mulGo(dst, a, tw) }
