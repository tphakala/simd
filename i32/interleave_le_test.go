package i32

import (
	"bytes"
	"math"
	"slices"
	"testing"
)

// packMono and unpackMono give the functions for one channel the signature of those for two.
// They ignore b.
func packMono(fn func(dst []byte, a []int32)) func(dst []byte, a, b []int32) {
	return func(dst []byte, a, _ []int32) { fn(dst, a) }
}

func unpackMono(fn func(dst []int32, src []byte)) func(a, b []int32, src []byte) {
	return func(a, _ []int32, src []byte) { fn(a, src) }
}

// interleave2LEOps lists the functions that write bytes, width being the bytes per sample.
var interleave2LEOps = []struct {
	name            string
	channels, width int
	fn              func(dst []byte, a, b []int32)
}{
	{"PackInt16LE", 1, 2, packMono(PackInt16LE)},
	{"PackInt24LE", 1, 3, packMono(PackInt24LE)},
	{"Interleave2Int16LE", 2, 2, Interleave2Int16LE},
	{"Interleave2Int24LE", 2, 3, Interleave2Int24LE},
}

// unpackLEOps lists the functions that read them.
var unpackLEOps = []struct {
	name            string
	channels, width int
	fn              func(a, b []int32, src []byte)
}{
	{"UnpackInt16LE", 1, 2, unpackMono(UnpackInt16LE)},
	{"UnpackInt24LE", 1, 3, unpackMono(UnpackInt24LE)},
	{"Deinterleave2Int16LE", 2, 2, Deinterleave2Int16LE},
	{"Deinterleave2Int24LE", 2, 3, Deinterleave2Int24LE},
}

// interleave2LEMax covers two passes of the longest loop with every remainder.
const interleave2LEMax = 2*32 + 31

// interleave2LEOracle builds the frames one byte at a time.
func interleave2LEOracle(channels, width int, a, b []int32) []byte {
	out := make([]byte, 0, channels*width*len(a))
	for i := range a {
		for _, v := range []int32{a[i], b[i]}[:channels] {
			for k := range width {
				out = append(out, byte(v>>(8*k)))
			}
		}
	}
	return out
}

// unpackLEOracle builds each value from its bytes and subtracts 2^bits from the negative ones.
// It leaves b alone when there is one channel.
func unpackLEOracle(channels, width int, a, b []int32, src []byte) {
	for i := range a {
		for c, dst := range [][]int32{a, b}[:channels] {
			var v int32
			for k := range width {
				v += int32(src[width*(channels*i+c)+k]) << (8 * k)
			}
			if v >= 1<<(8*width-1) {
				v -= 1 << (8 * width)
			}
			dst[i] = v
		}
	}
}

// interleave2LEInput returns n values, every third one a limit of int32, int16 or int24 or
// the value next to it.
func interleave2LEInput(n int, seed uint32) []int32 {
	edges := [...]int32{
		math.MinInt32, math.MaxInt32, -1, 0, math.MinInt16, math.MaxInt16, math.MinInt16 - 1,
		math.MaxInt16 + 1, -1 << 23, 1<<23 - 1, -1<<23 - 1, 1 << 23,
	}
	s := genI32(n, seed)
	for i := int(seed) % 3; i < n; i += 3 {
		s[i] = edges[i/3%len(edges)]
	}
	return s
}

// TestInterleave2LE checks every length up to interleave2LEMax at 32 consecutive byte offsets
// of dst. One of the slices is the shortest, and dst ends with every possible part of a
// frame. The bytes around the frames have to keep their value.
func TestInterleave2LE(t *testing.T) {
	const sentinel, margin = 0xA5, 64
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for _, op := range interleave2LEOps {
			frame := op.channels * op.width
			for n := range interleave2LEMax + 1 {
				a, b := interleave2LEInput(n+2, 101), interleave2LEInput(n+2, 102)
				packed := interleave2LEOracle(op.channels, op.width, a[:n], b[:n])
				for off := range 32 {
					start, part := margin+off, off%frame
					for _, c := range []struct {
						shortest     string
						a, b, frames int
					}{{"dst", n + 1, n + 2, n}, {"a", n, n + 1, n + 1}, {"b", n + 2, n, n + 1}} {
						if op.channels == 1 && c.shortest == "b" {
							continue
						}
						buf := bytes.Repeat([]byte{sentinel}, start+frame*(n+2)+margin)
						want := bytes.Clone(buf)
						copy(want[start:], packed)
						op.fn(buf[start:start+frame*c.frames+part], a[:c.a], b[:c.b])
						if !bytes.Equal(buf, want) {
							t.Fatalf("%s n=%d off=%d, %s is the shortest:\n got %x\nwant %x", op.name, n, off, c.shortest, buf[start:], want[start:])
						}
					}
				}
			}
		}
	})
}

// unpackLEInput returns n samples of the given width as bytes. Every third sample is the
// smallest or the largest one or a neighbour of zero.
func unpackLEInput(n, width int) []byte {
	top := int32(1) << (8*width - 1)
	edges := [...]int32{-top, top - 1, -1, 0, 1}
	v := genI32(n, 103)
	for i := 0; i < n; i += 3 {
		v[i] = edges[i/3%len(edges)]
	}
	return interleave2LEOracle(1, width, v, v)
}

// TestUnpackLE is TestInterleave2LE in the other direction: the offsets and the partial frames are
// those of src, and the elements after the last one read have to keep their value.
func TestUnpackLE(t *testing.T) {
	const sentinel, margin = 0x5A5A5A5A, 8
	forTiers(t, func(t *testing.T) {
		t.Helper()
		a, b := make([]int32, interleave2LEMax+2+margin), make([]int32, interleave2LEMax+2+margin)
		wantA, wantB := slices.Clone(a), slices.Clone(b)
		for _, op := range unpackLEOps {
			frame := op.channels * op.width
			for n := range interleave2LEMax + 1 {
				bytesIn := unpackLEInput(op.channels*(n+2), op.width)
				for off := range 32 {
					src := append(make([]byte, off, off+len(bytesIn)), bytesIn...)[off:]
					for _, c := range []struct {
						shortest     string
						a, b, frames int
					}{{"src", n + 1, n + 2, n}, {"a", n, n + 1, n + 1}, {"b", n + 2, n, n + 1}} {
						if op.channels == 1 && c.shortest == "b" {
							continue
						}
						for i := range a {
							a[i], b[i], wantA[i], wantB[i] = sentinel, sentinel, sentinel, sentinel
						}
						unpackLEOracle(op.channels, op.width, wantA[:n], wantB[:n], src)
						op.fn(a[:c.a], b[:c.b], src[:frame*c.frames+off%frame])
						if !slices.Equal(a, wantA) || !slices.Equal(b, wantB) {
							t.Fatalf("%s n=%d off=%d, %s is the shortest:\n got %x %x\nwant %x %x", op.name, n, off, c.shortest, a, b, wantA, wantB)
						}
					}
				}
			}
		}
	})
}

// TestInterleave2LE_AllocFree declares the buffers INSIDE the measured closure, see
// TestSum_AllocFree.
func TestInterleave2LE_AllocFree(t *testing.T) {
	if n := testing.AllocsPerRun(50, func() {
		var a, b [100]int32
		var buf [600]byte
		Interleave2Int16LE(buf[:], a[:], b[:])
		Interleave2Int24LE(buf[:], a[:], b[:])
		PackInt16LE(buf[:], a[:])
		PackInt24LE(buf[:], a[:])
		UnpackInt16LE(a[:], buf[:])
		UnpackInt24LE(a[:], buf[:])
		Deinterleave2Int16LE(a[:], b[:], buf[:])
		Deinterleave2Int24LE(a[:], b[:], buf[:])
	}); n != 0 {
		t.Errorf("the PCM byte functions force %v caller allocations per run, want 0", n)
	}
}

// checkInterleave2LEShort calls kernels with fewer frames than their 8-frame block, which the
// dispatcher never does. They have to return without a store.
func checkInterleave2LEShort(t *testing.T, kernels ...func(dst []byte, a, b []int32)) {
	t.Helper()
	const margin, frame = 64, 6
	a, b := genI32(8, 107), genI32(8, 108)
	untouched := bytes.Repeat([]byte{0xA5}, margin+8*frame+margin)
	for i, kernel := range kernels {
		for n := range 8 {
			buf := bytes.Clone(untouched)
			kernel(buf[margin:margin+frame*n], a[:n], b[:n])
			if !bytes.Equal(buf, untouched) {
				t.Errorf("kernel %d with %d frames writes %x", i, n, buf)
			}
		}
	}
}

// checkUnpackLEShort is checkInterleave2LEShort for the kernels that read bytes.
func checkUnpackLEShort(t *testing.T, kernels ...func(a, b []int32, src []byte)) {
	t.Helper()
	const margin, frame = 16, 6
	src := bytes.Repeat([]byte{0xA5}, frame*8)
	untouched := genI32(margin+8+margin, 109)
	for i, kernel := range kernels {
		for n := range 8 {
			a, b := slices.Clone(untouched), slices.Clone(untouched)
			kernel(a[margin:margin+n], b[margin:margin+n], src[:frame*n])
			if !slices.Equal(a, untouched) || !slices.Equal(b, untouched) {
				t.Errorf("kernel %d with %d frames writes %x %x", i, n, a, b)
			}
		}
	}
}
