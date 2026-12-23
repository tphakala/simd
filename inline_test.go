//go:build !race

package simd

// The verdicts of these tests do not depend on the host, and a race build only repeats them
// with a cold build cache.

import (
	"os"
	"os/exec"
	"path/filepath"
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
	checkInlines(t, "amd64", "i32",
		"Deinterleave2Int16LE", "Deinterleave2Int24LE", "Interleave2Int16LE", "Interleave2Int24LE",
		"PackInt16LE", "PackInt24LE", "UnpackInt16LE", "UnpackInt24LE")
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

// TestArmReferencesDoNotEscape asserts that no function of the packages with ARMv6 kernels
// keeps a slice it is given. A kernel is declared //go:noescape, so its callers may pass
// slices of stack memory, and with the kernels turned off those slices reach the Go
// reference without the compiler knowing.
func TestArmReferencesDoNotEscape(t *testing.T) {
	files := findAsm(t, "_arm.s")
	pkgs := make([]string, len(files))
	for i, file := range files {
		pkgs[i] = "./" + filepath.Dir(file)
	}
	for note := range strings.Lines(compilerNotes(t, "arm", pkgs...)) {
		// "to result" is a slice that the function returns to its caller.
		if strings.Contains(note, "leaking param") && !strings.Contains(note, " to result ") {
			t.Error(strings.TrimSpace(note))
		}
	}
}
