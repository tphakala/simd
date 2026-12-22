//go:build !race

package simd

// The verdicts of these tests do not depend on the host, and a race build only repeats them
// with a cold build cache.

import (
	"bytes"
	"os"
	"os/exec"
	"strings"
	"testing"
)

// compilerNotes returns what the compiler says about inlining and escapes in the given
// packages when it builds them for linux/goarch.
func compilerNotes(t *testing.T, goarch string, pkgs ...string) []byte {
	t.Helper()
	goTool, err := exec.LookPath("go")
	if err != nil || os.Getenv("SIMD_TEST_EMULATED") == "1" {
		t.Skip("needs the go command, which is slow under emulation")
	}
	cmd := exec.CommandContext(t.Context(), goTool, append([]string{"build", "-gcflags=-m"}, pkgs...)...)
	cmd.Env = append(os.Environ(), "GOOS=linux", "GOARCH="+goarch, "GOARM=6", "CGO_ENABLED=0")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("%v: %v\n%s", cmd, err, out)
	}
	return out
}

// TestPublicFunctionsInline asserts that the compiler inlines the public functions that are
// small enough for it, so a call goes straight to the dispatcher or, on 32-bit ARM, to the
// kernel. Several of them cost 79 or 80 of the 80 the inliner allows: one more statement adds
// a stack frame to every call, and no other test fails. A new Go release that changes the
// costs can fail it too, for the same reason.
func TestPublicFunctionsInline(t *testing.T) {
	want := map[string][]string{
		"i16": {"DotProduct", "MaxAbs", "XCorr"},
		"i32": {"DotProduct", "MaxAbs", "ScaleQ31", "SumSqShiftedQ31"},
	}
	// The functions are in files that every target builds, so one 64-bit target is enough.
	for _, goarch := range []string{"amd64", "arm"} {
		for pkg, funcs := range want {
			notes := compilerNotes(t, goarch, "./"+pkg)
			for _, fn := range funcs {
				if !bytes.Contains(notes, []byte(": can inline "+fn+"\n")) {
					t.Errorf("%s: %s.%s does not inline any more, see go build -gcflags=-m=2 ./%s", goarch, pkg, fn, pkg)
				}
			}
		}
	}
}

// TestArmReferencesDoNotEscape asserts that no function of the packages with ARMv6 kernels
// keeps a slice it is given. A kernel is declared //go:noescape, so its callers may pass
// slices of stack memory, and with the kernels turned off those slices reach the Go
// reference without the compiler knowing.
func TestArmReferencesDoNotEscape(t *testing.T) {
	for note := range strings.Lines(string(compilerNotes(t, "arm", "./cint", "./i16", "./i32"))) {
		// "to result" is a slice that the function returns to its caller.
		if strings.Contains(note, "leaking param") && !strings.Contains(note, " to result ") {
			t.Error(strings.TrimSpace(note))
		}
	}
}
