//go:build linux && arm.6

package cint

import "github.com/tphakala/simd/cpu"

// hasARMv6 is set on every build this file is part of unless SIMD_DISABLE clears it. The
// kernel tests it itself, see GO_UNLESS_ARMV6 in cint_arm.s. The operations without a
// kernel here are in cint_other.go.
var hasARMv6 = cpu.ARM.ARMv6

//go:noescape
func mulCint(dst, a []int32, tw []int16)
