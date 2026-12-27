//go:build amd64

package f64

import "github.com/tphakala/simd/cpu"

// vecMatPaths lists the VecMat implementations that can be called directly on
// this host. Every tier with AVX runs the same AVX kernels.
func vecMatPaths() []vecMatPath {
	paths := []vecMatPath{{"Go", vecMatGo, 1}}
	if cpu.X86.AVX {
		paths = append(paths, vecMatPath{"AVX", vecMatAVX, vecMatBlock4})
	}
	return paths
}
