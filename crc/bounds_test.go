//go:build linux || darwin

package crc

import (
	"math/rand"
	"testing"

	"github.com/tphakala/simd/internal/memtest"
)

// TestUpdate16_StaysInBounds puts p right before an unmapped page, so a kernel that loads
// past the end of p faults, also when it drops the value and the CRC comes out right. The
// lengths cover every tail of 0 to 15 bytes, without a kernel and behind 4 to 9 blocks.
func TestUpdate16_StaysInBounds(t *testing.T) {
	const maxN, start = 10*blockBytes - 1, 0xFFFF
	buf := memtest.BeforeGuard[byte](t, maxN)
	rand.New(rand.NewSource(3)).Read(buf)
	for n := range maxN + 1 {
		p := memtest.Touching(buf, memtest.Before, n)
		if got, want := Update16(start, p), refUpdate16(start, p); got != want {
			t.Fatalf("n=%d: Update16(%#04x) = %#04x, want %#04x", n, start, got, want)
		}
	}
}
