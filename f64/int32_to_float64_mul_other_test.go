//go:build !amd64 && !arm64

package f64

// int32MulPaths returns no kernel: this target has only the reference.
func int32MulPaths() []int32MulPath { return nil }
