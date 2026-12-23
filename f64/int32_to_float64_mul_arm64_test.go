//go:build arm64

package f64

// int32MulPaths returns the kernel, without the length threshold in front of it.
func int32MulPaths() []int32MulPath {
	if hasNEON {
		return []int32MulPath{{"NEON", int32ToFloat64MulNEON}}
	}
	return nil
}
