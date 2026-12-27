package i8

import "testing"

// TestDotProductEveryTier repeats the parity tests of the dot products, which have more than one
// kernel, on every tier the host can take. A host with the best kernel then runs the others too.
func TestDotProductEveryTier(t *testing.T) {
	forTiers(t, func(t *testing.T) {
		t.Helper()
		t.Run("DotProduct", TestDotProduct)
		t.Run("DotProductBatch", TestDotProductBatch)
	})
}
