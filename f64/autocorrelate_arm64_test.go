//go:build arm64

package f64

// autocorrPaths returns the kernel path without the length threshold in front of it.
func autocorrPaths() []autocorrPath {
	if hasNEON {
		return []autocorrPath{{"NEON", autocorrelateNEON}}
	}
	return nil
}
