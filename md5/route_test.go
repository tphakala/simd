//go:build arm64

package md5

import (
	"testing"

	"github.com/tphakala/simd/internal/aliastest"
	"github.com/tphakala/simd/internal/steptest"
)

func TestRoutes(t *testing.T) {
	p, d := make([]byte, 256), new(digest)
	aliastest.ForGate(t, &hasNEON, "NEON", func(t *testing.T) {
		t.Helper()
		steptest.Check(t, "Write", "", "NEON 64 blocksAsm", func(n int) { d.Reset(); _, _ = d.Write(p[:n]) })
	})
}
