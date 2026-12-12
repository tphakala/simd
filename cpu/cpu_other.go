//go:build !amd64 && !arm64 && !(linux && arm.6)

package cpu

func cpuInfo() string {
	return "Generic (no SIMD)"
}
