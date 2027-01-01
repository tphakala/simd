package simd

import (
	"go/ast"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// TestRoutesAreComplete asserts that the route test of a package calls every exported function that can reach
// a kernel, and names every kernel. Without that nobody notices a new function or kernel that runs from a
// larger size than it should. A function that reaches a kernel by name only has no row, and a comment in the
// file names it and says why. The InPlace and Unsafe forms share the code of their function, and
// steptest.Check says why the AVX-512 kernels are left out. Methods are not seen.
func TestRoutesAreComplete(t *testing.T) {
	for _, goarch := range []string{"amd64", "arm64"} {
		var dirs []string
		for _, file := range findAsm(t, "_"+goarch+".s") {
			dirs = append(dirs, filepath.Dir(file))
		}
		for _, dir := range slices.Compact(dirs) {
			pf := parseBuildPackage(t, dir, "linux", goarch)
			file := filepath.Join(dir, "route_test.go")
			src, _ := os.ReadFile(file) // a missing file has no routes
			named := regexp.MustCompile(`\w+`).FindAllString(string(src), -1)
			for name, fn := range pf.funcs {
				needed := fn.Body == nil && !strings.HasSuffix(name, "AVX512")
				if ast.IsExported(name) && !strings.HasSuffix(name, "InPlace") && !strings.HasSuffix(name, "Unsafe") {
					for used := range reachableFrom(pf, name) {
						needed = needed || pf.funcs[used].Body == nil
					}
				}
				if needed && !slices.Contains(named, name) {
					t.Errorf("%s has no route for %s", file, name)
				}
			}
		}
	}
}
