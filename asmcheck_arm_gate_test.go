package simd

import (
	"os"
	"path/filepath"
	"regexp"
	"testing"
)

// armKernelText matches the TEXT line of an assembly function and captures its name.
var armKernelText = regexp.MustCompile(`(?m)^TEXT\s+·(\w+)\(SB\)`)

// armv6GateIdents are the identifiers that establish the ARMv6 tier. A package cache
// such as `var hasARMv6 = cpu.ARM.ARMv6` is resolved to its initializer.
var armv6GateIdents = map[string]bool{"ARMv6": true}

// TestArmKernelDispatchRequiresARMv6 asserts that the Go code of a package dispatches
// each of its ARMv6 kernels, and only from a branch that requires cpu.ARM.ARMv6. The
// kernels are bit-identical to the Go loops, so no parity test fails when a dispatcher
// runs the Go loop in place of a kernel, or runs a kernel that SIMD_DISABLE turned off.
//
// The branch has to be in the function that holds the reference. The amd64 checks also
// accept a gate at every call site, but they see only the parsed files: dotI16 is
// called from the gated part of xcorrI16 there, and from dot.go, which is not parsed.
func TestArmKernelDispatchRequiresARMv6(t *testing.T) {
	for _, file := range findAsm(t, "_arm.s") {
		src, err := os.ReadFile(file)
		if err != nil {
			t.Fatalf("read %s: %v", file, err)
		}
		kernels := armKernelText.FindAllStringSubmatch(string(src), -1)
		if len(kernels) == 0 {
			t.Errorf("%s: no TEXT line found, so no dispatch could be checked", file)
			continue
		}
		pkgDir := filepath.Dir(file)
		pf := parseArchPackage(t, pkgDir, "_arm.go")
		for _, k := range kernels {
			refs := 0
			for _, name := range sortedFuncNames(pf.funcs) {
				fn := pf.funcs[name]
				if fn.Body == nil {
					continue
				}
				for _, path := range referencePaths(fn, k[1]) {
					refs++
					if !dominatedByGate(path, bindParams(pf, name), armv6GateIdents) {
						t.Errorf("%s: %s.%s runs kernel %s outside a branch that requires cpu.ARM.ARMv6",
							file, pkgDir, name, k[1])
					}
				}
			}
			if refs == 0 {
				t.Errorf("%s: nothing in %s/*_arm.go runs kernel %s", file, pkgDir, k[1])
			}
		}
	}
}
