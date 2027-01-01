//go:build amd64 || arm64

package crc

import (
	"testing"

	"github.com/tphakala/simd/internal/steptest"
)

func TestRoutes(t *testing.T) {
	p := make([]byte, 1024)
	forTiers(t, func(t *testing.T) {
		t.Helper()
		steptest.Check(t, "Update16", "FoldISA 896 foldWords crc16FoldBlocks, FoldISA 64 crc16FoldBlocks, Go 896 foldWords", "PMULL 512 foldWords crc16FoldBlocks, PMULL 64 crc16FoldBlocks, Go 512 foldWords", func(n int) { Update16(0, p[:n]) })
		steptest.Check(t, "Checksum16", "FoldISA 896 foldWords crc16FoldBlocks, FoldISA 64 crc16FoldBlocks, Go 896 foldWords", "PMULL 512 foldWords crc16FoldBlocks, PMULL 64 crc16FoldBlocks, Go 512 foldWords", func(n int) { Checksum16(p[:n]) })
	})
}
