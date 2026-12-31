//go:build linux || darwin

package md5

import (
	"bytes"
	"crypto/md5"
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestWrite_StaysInBounds puts p right before an unmapped page. A kernel that loads the words of the
// next block early faults behind the last one, although it does not use them and the hash comes out
// right.
func TestWrite_StaysInBounds(t *testing.T) {
	const maxN = 3 * md5.BlockSize
	buf := memtest.BeforeGuard[byte](t, maxN)
	copy(buf, testData(maxN))
	for n := range maxN + 1 {
		p := memtest.Touching(buf, memtest.Before, n)
		h := New()
		h.Write(p)
		if got, want := h.Sum(nil), md5.Sum(p); !bytes.Equal(got, want[:]) {
			t.Fatalf("n=%d: Sum = %x, want %x", n, got, want)
		}
	}
}
