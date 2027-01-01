package simd

import (
	"path/filepath"
	"slices"
	"testing"

	"github.com/tphakala/simd/asmcheck"
)

// TestKernelDispatch asserts that every amd64 and arm64 kernel runs only behind a test of the CPU
// features it needs, and that every one can run. On a CPU that has the features no other test notices a
// missing one, and only TestRoutes notices a kernel that never runs: the kernels give the same results as
// the Go loops.
func TestKernelDispatch(t *testing.T) {
	for _, goarch := range []string{"amd64", "arm64"} {
		var dirs []string
		for _, file := range findAsm(t, "_"+goarch+".s") {
			dirs = append(dirs, filepath.Dir(file))
		}
		for _, dir := range slices.Compact(dirs) {
			issues, err := asmcheck.CheckDispatch(dir, "linux", goarch)
			if err != nil {
				t.Errorf("%s: %v", goarch, err)
			}
			for _, issue := range issues {
				t.Errorf("%s: %s", issue.Pos, issue.Message)
			}
		}
	}
}
