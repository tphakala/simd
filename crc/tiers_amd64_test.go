package crc

import (
	"testing"

	"github.com/tphakala/simd/internal/aliastest"
)

func forTiers(t *testing.T, run func(t *testing.T)) {
	t.Helper()
	aliastest.ForGate(t, &hasFoldISA, "FoldISA", run)
}
