package i32

import (
	"bytes"
	"math"
	"testing"
)

// interleave2LEOps lists both widths with their bytes per frame.
var interleave2LEOps = []struct {
	name  string
	frame int
	fn    func(dst []byte, a, b []int32)
}{
	{"Interleave2Int16LE", 4, Interleave2Int16LE},
	{"Interleave2Int24LE", 6, Interleave2Int24LE},
}

// interleave2LEMax covers two passes of the longest loop with every remainder.
const interleave2LEMax = 2*16 + 15

// interleave2LEOracle builds the frames one byte at a time.
func interleave2LEOracle(frame int, a, b []int32) []byte {
	out := make([]byte, 0, frame*len(a))
	for i := range a {
		for _, v := range [2]int32{a[i], b[i]} {
			for k := range frame / 2 {
				out = append(out, byte(v>>(8*k)))
			}
		}
	}
	return out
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
// of dst. One of the three slices is the shortest, and dst ends with every possible part of a
// frame. The bytes around the frames have to keep their value.
func TestInterleave2LE(t *testing.T) {
	const sentinel, margin = 0xA5, 64
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for _, op := range interleave2LEOps {
			for n := range interleave2LEMax + 1 {
				a, b := interleave2LEInput(n+2, 101), interleave2LEInput(n+2, 102)
				packed := interleave2LEOracle(op.frame, a[:n], b[:n])
				for off := range 32 {
					start, part := margin+off, off%op.frame
					for _, c := range []struct {
						shortest     string
						a, b, frames int
					}{{"dst", n + 1, n + 2, n}, {"a", n, n + 1, n + 1}, {"b", n + 2, n, n + 1}} {
						buf := bytes.Repeat([]byte{sentinel}, start+op.frame*(n+2)+margin)
						want := bytes.Clone(buf)
						copy(want[start:], packed)
						op.fn(buf[start:start+op.frame*c.frames+part], a[:c.a], b[:c.b])
						if !bytes.Equal(buf, want) {
							t.Fatalf("%s n=%d off=%d, %s is the shortest:\n got %x\nwant %x", op.name, n, off, c.shortest, buf[start:], want[start:])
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
		var dst [600]byte
		Interleave2Int16LE(dst[:], a[:], b[:])
		Interleave2Int24LE(dst[:], a[:], b[:])
	}); n != 0 {
		t.Errorf("the packed interleaves force %v caller allocations per run, want 0", n)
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
