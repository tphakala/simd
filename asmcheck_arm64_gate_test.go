package simd

import (
	"go/build"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// armKernelText matches the TEXT line of an assembly function and captures its name.
var armKernelText = regexp.MustCompile(`(?m)^TEXT\s+·(\w+)\(SB\)`)

// neonGateIdents are the identifiers that establish the NEON tier on arm64. A
// package cache such as `var hasNEON = cpu.ARM64.NEON` is resolved to its
// initializer. clearNEON in cpu/cpu.go clears every one of them, so each
// implies that SIMD_DISABLE left NEON on. This check does not tell an FP16 or
// DOTPROD kernel from a plain NEON one: a hasNEON gate passes for both.
var neonGateIdents = map[string]bool{
	"NEON": true, "FP16": true, "PMULL": true, "DOTPROD": true, "SVE": true, "SVE2": true,
}

// TestArm64KernelDispatchRequiresNEON asserts that the Go code of a package
// dispatches each of its arm64 kernels, and only from code that requires NEON:
// a branch whose condition requires it, or a function every call site of which
// does. The kernels are bit-identical to the Go loops, so no parity test fails
// when a dispatcher runs the Go loop in place of a kernel, or runs a kernel that
// SIMD_DISABLE=neon turned off (#338).
//
// The package is parsed as linux/arm64 builds it, generic files included. A
// call-site gate is only sound when every call site is seen: dotI16 is called
// from the gated part of xcorrI16 in i16_arm64.go and from dot.go.
func TestArm64KernelDispatchRequiresNEON(t *testing.T) {
	parsed := map[string]*pkgFuncs{}
	for _, file := range findAsm(t, "_arm64.s") {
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
		pf := parsed[pkgDir]
		if pf == nil {
			pf = parseBuildPackage(t, pkgDir, "linux", "arm64")
			parsed[pkgDir] = pf
		}
		for _, k := range kernels {
			ungated, refs := ungatedDispatches(k[1], pf, neonGateIdents)
			for _, name := range ungated {
				t.Errorf("%s: %s.%s runs kernel %s outside a branch that requires NEON, "+
					"and not every call site of %s requires it either", file, pkgDir, name, k[1], name)
			}
			if refs == 0 {
				t.Errorf("%s: nothing in the linux/arm64 build of %s runs kernel %s", file, pkgDir, k[1])
			}
		}
	}
}

// parseBuildPackage parses every non-test Go file in dir that the go command
// builds for goos/goarch without cgo or extra tags. toolTags are the tags the go
// command derives from settings such as GOARM, for example arm.6. A second init
// function is kept under a distinct key, so no body is dropped.
func parseBuildPackage(t *testing.T, dir, goos, goarch string, toolTags ...string) *pkgFuncs {
	t.Helper()
	ctx := build.Default
	ctx.GOOS, ctx.GOARCH = goos, goarch
	ctx.BuildTags, ctx.ToolTags = nil, toolTags
	ctx.CgoEnabled = false
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("read %s: %v", dir, err)
	}
	var paths []string
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		ok, merr := ctx.MatchFile(dir, name)
		if merr != nil {
			t.Fatalf("match %s: %v", filepath.Join(dir, name), merr)
		}
		if ok {
			paths = append(paths, filepath.Join(dir, name))
		}
	}
	if len(paths) == 0 {
		t.Fatalf("no Go file in %s builds for %s/%s, so no dispatch could be checked", dir, goos, goarch)
	}
	return parseFiles(t, paths)
}
