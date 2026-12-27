//go:build !race

package simd

// The verdicts of these tests do not depend on the host, and a race build only repeats them
// with a cold build cache.

import (
	"os"
	"os/exec"
	"path"
	"slices"
	"strings"
	"testing"
)

// compilerNotes returns what the compiler says about inlining and escapes in the given
// packages when it builds them for linux/goarch.
func compilerNotes(t *testing.T, goarch string, pkgs ...string) string {
	t.Helper()
	return runGo(t, goarch, append([]string{"build", "-gcflags=-m"}, pkgs...)...)
}

// runGo returns what the go command prints when it runs with args for linux/target. A target is a
// GOARCH, and for arm one with a GOARM of its own, as in arm/7.
func runGo(t *testing.T, target string, args ...string) string {
	t.Helper()
	goarch, goarm, ok := strings.Cut(target, "/")
	if !ok {
		goarm = "6"
	}
	goTool, err := exec.LookPath("go")
	if err != nil || os.Getenv("SIMD_TEST_EMULATED") == "1" {
		t.Skip("needs the go command, which is slow under emulation")
	}
	cmd := exec.CommandContext(t.Context(), goTool, args...)
	cmd.Env = append(os.Environ(), "GOOS=linux", "GOARCH="+goarch, "GOARM="+goarm, "CGO_ENABLED=0")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("%v: %v\n%s", cmd, err, out)
	}
	return string(out)
}

// TestPublicFunctionsInline asserts that the public functions of cint, i16 and i32 that inline
// on both amd64 and 32-bit ARM keep doing so, which saves a stack frame in front of the
// dispatcher or the ARMv6 kernel. Several of them cost 79 or 80 of the 80 the inliner allows:
// one more statement adds the frame to every call, and no other test fails. A new Go release
// that changes the costs can fail it too, for the same reason.
//
// The i32 functions for PCM bytes are checked on amd64 only. They have no kernel on 32-bit ARM,
// where the compiler may inline the Go loop into the public function, and that one then costs
// too much to inline itself.
//
// f32.DotProduct stands for the packages whose dispatchers are too large to inline.
func TestPublicFunctionsInline(t *testing.T) {
	want := map[string][]string{
		"cint": {"MulByScalar"},
		"i16":  {"Abs", "DotProduct", "DotProductUnsafe", "MaxAbs", "MinMax", "Sum", "XCorr"},
		"i32": {
			"Abs", "Butterfly", "Clamp", "DotProduct", "MaxAbs", "MinMax", "ScaleQ15", "ScaleQ31", "ShiftLeft", "Sum",
			"SumAbsShifted", "SumSqShiftedQ31",
		},
	}
	// The functions cost the same on arm64 as on amd64.
	for _, goarch := range []string{"amd64", "arm"} {
		for pkg, funcs := range want {
			checkInlines(t, goarch, pkg, funcs...)
		}
	}
	checkInlines(t, "amd64", "f32", "DotProduct")
	checkInlines(t, "amd64", "i32",
		"Deinterleave2Int16LE", "Deinterleave2Int24LE", "Interleave2Int16LE", "Interleave2Int24LE",
		"PackInt16LE", "PackInt16LESaturate", "PackInt24LE", "UnpackInt16LE", "UnpackInt24LE")
}

// checkInlines fails for each of funcs that the compiler does not inline.
func checkInlines(t *testing.T, goarch, pkg string, funcs ...string) {
	t.Helper()
	notes := compilerNotes(t, goarch, "./"+pkg)
	for _, fn := range funcs {
		if !strings.Contains(notes, ": can inline "+fn+"\n") {
			t.Errorf("%s: %s.%s does not inline any more, see go build -gcflags=-m=2 ./%s", goarch, pkg, fn, pkg)
		}
	}
}

// TestArgumentsDoNotEscape asserts that no function of a package with assembly keeps a slice or a
// pointer it is given, so a caller can pass a buffer on its stack without an allocation. A
// call through a function value breaks that for every argument (#326), and so does a kernel declared
// without //go:noescape. No test that counts allocations sees it if its buffer is on the heap
// anyway.
//
// The Go functions behind the kernels count too, not only the exported ones. The //go:noescape
// of an ARMv6 kernel speaks for its Go reference, which gets the same slices with the kernels
// turned off, without the compiler knowing.
func TestArgumentsDoNotEscape(t *testing.T) {
	var pkgs []string
	for _, file := range findAsm(t, ".s") {
		if pkg := "./" + path.Dir(file); !slices.Contains(pkgs, pkg) {
			pkgs = append(pkgs, pkg)
		}
	}
	for _, goarch := range []string{"amd64", "arm64", "386", "arm"} {
		notes := compilerNotes(t, goarch, pkgs...)
		if !strings.Contains(notes, "leaking param") {
			// Every target has some, for a slice that a function returns.
			t.Errorf("%s: no note about a leaking parameter, so the check below cannot see one", goarch)
		}
		for note := range strings.Lines(notes) {
			// "to result" is a slice that the function returns to its caller.
			if !strings.Contains(note, "leaking param") || strings.Contains(note, " to result ") {
				continue
			}
			// The 64-bit atomics of a 32-bit target let the receiver of pow34BoundCache.get
			// escape. The only one is a package variable.
			if (goarch == "386" || goarch == "arm") && strings.HasSuffix(note, ": leaking param: c\n") &&
				strings.Contains(note, "f64_go.go:") {
				continue
			}
			t.Errorf("%s: %s", goarch, strings.TrimSpace(note))
		}
	}
}
