//go:build amd64

package f64

// quantPow34Kernels lists the kernels, each called directly so the portable
// loop is tested next to the one the public API dispatches to.
func quantPow34Kernels() []quantPow34Kernel {
	return []quantPow34Kernel{{"go", quantizePow34BandsGo}, {"sse2", quantizePow34BandsSSE2}}
}
