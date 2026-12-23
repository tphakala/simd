//go:build amd64

package f64

import "github.com/tphakala/simd/cpu"

// autocorrPaths returns the kernel path without the length threshold in front of it.
func autocorrPaths() []autocorrPath {
	if cpu.X86.AVX {
		return []autocorrPath{{"AVX", autocorrelateAVX}}
	}
	return nil
}
