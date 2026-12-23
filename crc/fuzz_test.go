package crc

import "testing"

// FuzzUpdate16 is a differential fuzz target: the dispatched Update16 (which folds
// with PCLMULQDQ/PMULL when available) must agree bit-for-bit with the pure-Go scalar
// reference for every start value and input length, with p cut in two at any point, the
// ends included. The classic bug class here is the tail/remainder handling around the
// minFoldBytes = 64 folding threshold, so the seeds bracket 63/64/65 and 127/128 in
// addition to the empty and tiny inputs. Seeds run under plain `go test`;
// `go test -fuzz=FuzzUpdate16` widens the length and byte-pattern space. Checksum16 is
// Update16 from 0.
func FuzzUpdate16(f *testing.F) {
	// Lengths bracketing the fold threshold and the 16-byte fold stride.
	for _, n := range []int{0, 1, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 79, 80, 127, 128, 129, 256} {
		b := make([]byte, n)
		for i := range b {
			b[i] = byte(i*31 + 7)
		}
		f.Add(uint16(0), uint16(n), b)
		f.Add(uint16(0xFFFF), uint16(n/2), b)
	}
	f.Add(uint16(0x800D), uint16(1), []byte("The quick brown fox jumps over the lazy dog"))

	f.Fuzz(func(t *testing.T, start, cut uint16, p []byte) {
		n := min(int(cut), len(p))
		got, want := Update16(Update16(start, p[:n]), p[n:]), update16Go(start, p)
		if got != want {
			t.Fatalf("Update16(0x%04x) over %d and %d bytes = 0x%04x, reference = 0x%04x", start, n, len(p)-n, got, want)
		}
	})
}
