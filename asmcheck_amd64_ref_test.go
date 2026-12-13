package simd

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/tphakala/simd/asmcheck"
)

// TestAmd64KernelIsDispatched asserts that every amd64 kernel is referenced from
// its package's *_amd64.go files. The kernels are bit-identical to the Go loops,
// so a dispatcher that stops calling one runs its Go path and no parity test
// notices (#338). Whether the reference sits behind the right feature gate is the
// job of the AVX, AVX2 and FMA checks; an SSE2 kernel has no such check.
//
// Two boundaries: a reference inside a function nothing calls still counts (the
// unused linter is disabled), and a reference only from a method or a
// package-level var initializer is not seen.
func TestAmd64KernelIsDispatched(t *testing.T) {
	parsed := map[string]*pkgFuncs{}
	checked := 0
	for _, file := range findAmd64Asm(t) {
		src, err := os.ReadFile(file)
		if err != nil {
			t.Fatalf("read %s: %v", file, err)
		}
		kernels := asmcheck.ScanX86Source(string(src))
		if len(kernels) == 0 {
			t.Errorf("%s: no kernel found, so no dispatch could be checked", file)
			continue
		}
		pkgDir := filepath.Dir(file)
		pf := parsed[pkgDir]
		if pf == nil {
			pf = parseAmd64Package(t, pkgDir)
			parsed[pkgDir] = pf
		}
		for _, k := range kernels {
			checked++
			if !referenced(k.Name, pf) {
				t.Errorf("%s: nothing in %s/*_amd64.go references kernel %s, so the public "+
					"op runs its Go path and bit-identical output hides it. Dispatch the "+
					"kernel or delete it.", file, pkgDir, k.Name)
			}
		}
	}
	if checked == 0 {
		t.Error("no amd64 kernel found in any assembly file, so this test checked nothing")
	}
}

// referenced reports whether any function in pf other than the kernel's own
// declaration refers to name.
func referenced(name string, pf *pkgFuncs) bool {
	for fname, fn := range pf.funcs {
		if fname != name && fn.Body != nil && len(referencePaths(fn, name)) > 0 {
			return true
		}
	}
	return false
}
