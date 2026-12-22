//go:build amd64

package f64

import "github.com/tphakala/simd/cpu"

// int32MulPaths returns the kernels, without the length thresholds in front of them.
func int32MulPaths() []int32MulPath {
	var paths []int32MulPath
	if cpu.X86.AVX {
		paths = append(paths, int32MulPath{"AVX", int32ToFloat64MulAVX})
	}
	if cpu.X86.SSE2 {
		paths = append(paths, int32MulPath{"SSE2", int32ToFloat64MulSSE2})
	}
	return paths
}
