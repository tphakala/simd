package cpu

import (
	"os"
	"runtime"
	"testing"
)

// TestBaseline fails when the detection finds less than the CPU must have. All tests would then run the Go
// code and pass. With SIMD_REQUIRE_ROUTES=1 the runner also needs the tiers that TestRoutes is there for.
func TestBaseline(t *testing.T) {
	if os.Getenv("SIMD_DISABLE") != "" {
		t.Skip("SIMD_DISABLE is set")
	}
	required := os.Getenv("SIMD_REQUIRE_ROUTES") == "1"
	switch runtime.GOARCH {
	case "amd64":
		if !X86.SSE2 || required && (!X86.AVX2 || !X86.FMA || !X86.F16C || !X86.SSE41 || !X86.PCLMULQDQ) {
			t.Errorf("%s: %+v", Info(), X86)
		}
	case "arm64":
		if !ARM64.NEON || required && (!ARM64.DOTPROD || !ARM64.FP16 || !ARM64.PMULL) {
			t.Errorf("%s: %+v", Info(), ARM64)
		}
	}
}
