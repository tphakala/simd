package crc

import (
	"math/rand"
	"strconv"
	"testing"
)

// refUpdate16 is an independent bit-at-a-time CRC-16 reference (FLAC poly
// 0x8005, MSB-first, no reflection) that starts at c, used as the oracle for
// parity. It is deliberately the simplest possible implementation.
func refUpdate16(c uint16, p []byte) uint16 {
	const poly = 0x8005
	for _, b := range p {
		c ^= uint16(b) << 8
		for range 8 {
			if c&0x8000 != 0 {
				c = (c << 1) ^ poly
			} else {
				c <<= 1
			}
		}
	}
	return c
}

// TestChecksum16CheckVector pins the standard CRC-16/UMTS check value.
func TestChecksum16CheckVector(t *testing.T) {
	if got := Checksum16([]byte("123456789")); got != 0xFEE8 {
		t.Fatalf("Checksum16(\"123456789\") = %#04x, want 0xFEE8", got)
	}
}

// TestUpdate16CheckVectors pins the standard check values of the CRC-16s that differ
// from CRC-16/UMTS only in init.
func TestUpdate16CheckVectors(t *testing.T) {
	for _, c := range []struct {
		name       string
		init, want uint16
	}{
		{"CRC-16/CMS", 0xFFFF, 0xAEE7},
		{"CRC-16/DDS-110", 0x800D, 0x9ECF},
	} {
		if got := Update16(c.init, []byte("123456789")); got != c.want {
			t.Errorf("%s: Update16(%#04x, \"123456789\") = %#04x, want %#04x", c.name, c.init, got, c.want)
		}
	}
}

// TestUpdate16ParityScalarReference checks Update16, from 0 (which is Checksum16) and
// from another value, against the independent bit-at-a-time reference across lengths
// that straddle the 16-byte fold stride, both fold thresholds, the windows of foldWords,
// and odd tails.
func TestUpdate16ParityScalarReference(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for n := range minWordFoldBytes + 2*windowBytes + 1 {
		buf := make([]byte, n)
		r.Read(buf)
		for _, start := range []uint16{0, uint16(r.Uint32())} {
			if got, want := Update16(start, buf), refUpdate16(start, buf); got != want {
				t.Fatalf("n=%d: Update16(%#04x)=%#04x want %#04x", n, start, got, want)
			}
		}
	}
}

// TestChecksum16ParityLargeBuffers exercises foldWords on multi-KB buffers
// with assorted tail lengths.
func TestChecksum16ParityLargeBuffers(t *testing.T) {
	r := rand.New(rand.NewSource(42))
	for _, n := range []int{1024, 4096, 4097, 4111, 8192, 16384, 16385, 65535} {
		buf := make([]byte, n)
		for i := range buf {
			buf[i] = byte(r.Intn(256))
		}
		if got, want := Checksum16(buf), refUpdate16(0, buf); got != want {
			t.Fatalf("n=%d: Checksum16=%#04x want %#04x", n, got, want)
		}
	}
}

// TestChecksum16AllByteValues guards against a folded byte being mistreated by
// a buffer that walks every byte value at the fold boundary.
func TestChecksum16AllByteValues(t *testing.T) {
	buf := make([]byte, 256)
	for i := range buf {
		buf[i] = byte(i)
	}
	for n := 0; n <= 256; n++ {
		if got, want := Checksum16(buf[:n]), refUpdate16(0, buf[:n]); got != want {
			t.Fatalf("n=%d: Checksum16=%#04x want %#04x", n, got, want)
		}
	}
}

// TestChecksum16ZeroAlloc asserts the hot path allocates nothing.
func TestChecksum16ZeroAlloc(t *testing.T) {
	buf := make([]byte, 16384)
	for i := range buf {
		buf[i] = byte(i)
	}
	if n := testing.AllocsPerRun(100, func() { _ = Update16(Checksum16(buf), buf) }); n != 0 {
		t.Fatalf("Checksum16 and Update16 allocated %v times per run, want 0", n)
	}
}

func BenchmarkChecksum16(b *testing.B) {
	buf := make([]byte, 16384)
	for i := range buf {
		buf[i] = byte(i)
	}
	b.SetBytes(int64(len(buf)))
	for b.Loop() {
		_ = Checksum16(buf)
	}
}

// BenchmarkChecksum16Scalar measures the slice-by-16 table loop directly, as the
// baseline for the folds.
func BenchmarkChecksum16Scalar(b *testing.B) {
	buf := make([]byte, 16384)
	for i := range buf {
		buf[i] = byte(i)
	}
	b.SetBytes(int64(len(buf)))
	for b.Loop() {
		_ = update16Go(0, buf)
	}
}

func BenchmarkChecksum16Sizes(b *testing.B) {
	for _, n := range []int{32, 48, 64, 96, 128, 256, minWordFoldBytes - 1, minWordFoldBytes,
		minWordFoldBytes + windowBytes - 1, 2048, 4096, 8192} {
		buf := make([]byte, n)
		for i := range buf {
			buf[i] = byte(i)
		}
		b.Run(strconv.Itoa(n), func(b *testing.B) {
			b.SetBytes(int64(n))
			for b.Loop() {
				_ = Checksum16(buf)
			}
		})
	}
}
