//go:build linux && arm.6

package cpu

import "os"

func init() {
	// Nothing to detect: a GOARM=6 build already assumes the ARMv6 instructions the
	// kernels use. The flag exists so that SIMD_DISABLE can clear it.
	ARM.ARMv6 = true
	applyDisable(&ARM, os.Getenv("SIMD_DISABLE"))
}

func cpuInfo() string {
	if ARM.ARMv6 {
		return "ARMv6 SIMD"
	}
	return "Generic (no SIMD)"
}
