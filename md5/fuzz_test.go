package md5

import (
	"bytes"
	"crypto/md5"
	"slices"
	"testing"
)

// FuzzWrite writes p in pieces of the given size and compares the hash with the one of crypto/md5
// after every piece. Then it does the same with all of p at once after a Reset. The pieces of 1 byte
// reach every fill level of the buffer and every length of the padding.
func FuzzWrite(f *testing.F) {
	for _, piece := range []uint16{1, 64, 129} {
		f.Add(piece, testData(300))
	}
	f.Add(uint16(1<<15+1), testData(2<<16+100)) // more than two calls of the kernel in one Write
	f.Fuzz(func(t *testing.T, piece uint16, p []byte) {
		h, ref := New(), md5.New()
		check := func(p []byte) {
			ref.Write(p)
			if n, err := h.Write(p); n != len(p) || err != nil {
				t.Fatalf("Write of %d bytes = %d, %v", len(p), n, err)
			}
			prefix := []byte("prefix")
			if got, want := h.Sum(prefix), ref.Sum(prefix); !bytes.Equal(got, want) {
				t.Fatalf("after a piece of %d bytes: Sum = %x, want %x", len(p), got, want)
			}
		}
		for part := range slices.Chunk(p, max(int(piece), 1)) {
			check(part)
		}
		h.Reset()
		ref.Reset()
		check(p)
	})
}
