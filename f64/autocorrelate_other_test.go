//go:build !amd64 && !arm64

package f64

// autocorrPaths returns no kernel path: this target has only the reference.
func autocorrPaths() []autocorrPath {
	return nil
}
