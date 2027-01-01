//go:build !linux || !(amd64 || arm64) || race

package steptest

import (
	"os"
	"testing"
)

// Check skips the test, because this build cannot run a call in single steps.
func Check(t *testing.T, _, _, _ string, _ func(n int)) {
	t.Helper()
	if os.Getenv("SIMD_REQUIRE_ROUTES") == "1" {
		t.Fatal("SIMD_REQUIRE_ROUTES is set, but this build cannot run a call in single steps")
	}
	t.Skip("runs on linux/amd64 and linux/arm64 without the race detector")
}
