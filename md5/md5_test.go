package md5

import (
	"crypto/md5"
	"encoding"
	"fmt"
	"hash"
	"math/rand"
	"testing"
)

// testData returns n random bytes, the same in every run.
func testData(n int) []byte {
	p := make([]byte, n)
	rand.New(rand.NewSource(3)).Read(p)
	return p
}

// TestWriteAndSum_ZeroAlloc fails when the copies that Sum pads move to the heap.
func TestWriteAndSum_ZeroAlloc(t *testing.T) {
	h, p, sum := New(), testData(200), make([]byte, 0, md5.Size)
	if n := testing.AllocsPerRun(100, func() {
		h.Write(p)
		h.Sum(sum)
	}); n != 0 {
		t.Errorf("Write and Sum allocated %v times per run, want 0", n)
	}
}

// TestNew_OnlyHashMethods fails when a type assertion works on some architectures only. The hash of
// crypto/md5 has these methods and the one for arm64 does not.
func TestNew_OnlyHashMethods(t *testing.T) {
	h := New()
	if _, ok := h.(hash.Cloner); ok {
		t.Error("New returns a hash.Cloner")
	}
	if _, ok := h.(encoding.BinaryMarshaler); ok {
		t.Error("New returns an encoding.BinaryMarshaler")
	}
}

// BenchmarkWrite compares New with crypto/md5.
func BenchmarkWrite(b *testing.B) {
	for _, n := range []int{64, 1024, 16384} {
		p := testData(n)
		for _, c := range []struct {
			name string
			h    hash.Hash
		}{{"simd", New()}, {"std", md5.New()}} {
			b.Run(fmt.Sprintf("%d/%s", n, c.name), func(b *testing.B) {
				b.SetBytes(int64(n))
				for b.Loop() {
					c.h.Write(p)
				}
			})
		}
	}
}
