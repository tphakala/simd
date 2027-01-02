package i32

import (
	"bytes"
	"fmt"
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

// packLEOp is a function that writes bytes, width being the bytes per sample. sample is what it does
// to a value before it drops the upper bits.
type packLEOp struct {
	name            string
	channels, width int
	sample          func(v int32) int32
	fn              func(dst []byte, a, b []int32)
}

// want returns the frames that op makes of a and b.
func (op packLEOp) want(a, b []int32) []byte {
	a, b = slices.Clone(a), slices.Clone(b)
	for i := range a {
		a[i], b[i] = op.sample(a[i]), op.sample(b[i])
	}
	return packLEOracle(op.channels, op.width, a, b)
}

func keepSample(v int32) int32 { return v }

// packLEOps lists the functions that write bytes. The ones that take a shift are there with one of
// 9; TestPackLE_Shifts has the others.
var packLEOps = append(saturateOps(9),
	packLEOp{"PackInt16LE", 1, 2, keepSample, packMono(PackInt16LE)},
	packLEOp{"PackInt24LE", 1, 3, keepSample, packMono(PackInt24LE)},
	packLEOp{"Interleave2Int16LE", 2, 2, keepSample, Interleave2Int16LE},
	packLEOp{"Interleave2Int24LE", 2, 3, keepSample, Interleave2Int24LE},
)

// saturateOps returns the functions that take a shift, bound to one.
func saturateOps(shift int) []packLEOp {
	sample := func(v int32) int32 { return shiftRoundSat16Oracle(v, shift) }
	return []packLEOp{
		{
			fmt.Sprintf("PackInt16LESaturate by %d", shift), 1, 2, sample,
			func(dst []byte, a, _ []int32) { PackInt16LESaturate(dst, a, shift) },
		},
		{
			fmt.Sprintf("Interleave2Int16LESaturate by %d", shift), 2, 2, sample,
			func(dst []byte, a, b []int32) { Interleave2Int16LESaturate(dst, a, b, shift) },
		},
	}
}

// shiftRoundSat16Oracle computes floor((2*v + 2^shift) / 2^(shift+1)), which is v / 2^shift with
// ties rounded up, in int64, where nothing overflows, and limits it afterwards.
func shiftRoundSat16Oracle(v int32, shift int) int32 {
	q := (2*int64(v) + 1<<shift) >> (shift + 1)
	return int32(max(min(q, math.MaxInt16), math.MinInt16))
}

// shiftRoundSat16Edges returns the values at which the result for shift changes in a way that a
// wrong kernel misses, each one with its two neighbours: the ends of int32, where a sum with the
// bias overflows, the ties around 0, and the ties and the exact values at both limits of int16.
func shiftRoundSat16Edges(shift int) []int32 {
	unit := int64(1) << shift
	var edges []int32
	for _, v := range []int64{
		math.MinInt32, math.MaxInt32, 0, unit / 2, -unit / 2, 3 * unit / 2, -3 * unit / 2,
		math.MaxInt16 * unit, math.MaxInt16*unit + unit/2, math.MinInt16 * unit, math.MinInt16*unit + unit/2,
	} {
		for d := int64(-1); d <= 1; d++ {
			if x := v + d; x >= math.MinInt32 && x <= math.MaxInt32 {
				edges = append(edges, int32(x))
			}
		}
	}
	return edges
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

// pcmMaxFrames covers two passes of the longest loop with every remainder.
const pcmMaxFrames = 2*32 + 31

// packLEOracle builds the frames one byte at a time.
func packLEOracle(channels, width int, a, b []int32) []byte {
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

// packLEInput returns n values, every third one a limit of int32, int16 or int24 or
// the value next to it.
func packLEInput(n int, seed uint32) []int32 {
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

// TestPackLE checks every length up to pcmMaxFrames at 8 consecutive byte offsets of dst.
// One of the slices is the shortest, and dst ends with every possible part of a frame. The
// bytes around the frames have to keep their value.
func TestPackLE(t *testing.T) {
	const sentinel, margin = 0xA5, 64
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for _, op := range packLEOps {
			frame := op.channels * op.width
			for n := range pcmMaxFrames + 1 {
				a, b := packLEInput(n+2, 101), packLEInput(n+2, 102)
				packed := op.want(a[:n], b[:n])
				for off := range 8 {
					start, part := margin+off, off%frame
					for _, c := range []struct {
						shortest     string
						a, b, frames int
					}{{"dst", n + 1, n + 2, n}, {"a", n, n + 1, n + 1}, {"b", n + 2, n, n + 1}}[:op.channels+1] {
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

// TestPackLE_Shifts checks every shift at the values where rounding or a limit can go wrong. The
// second channel starts at another edge, so a kernel that mixes the channels up shows.
func TestPackLE_Shifts(t *testing.T) {
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for shift := range gainShiftMax + 1 {
			a := shiftRoundSat16Edges(shift)
			b := slices.Concat(a[5:], a[:5])
			for _, op := range saturateOps(shift) {
				frame := op.channels * op.width
				for _, frames := range []int{len(a), 7} { // 7 at a time: less than a block
					got := make([]byte, frame*len(a))
					for i := 0; i < len(a); i += frames {
						end := min(i+frames, len(a))
						op.fn(got[frame*i:frame*end], a[i:end], b[i:end])
					}
					if want := op.want(a, b); !bytes.Equal(got, want) {
						t.Errorf("%s of %d and %d, %d frames at a time:\n got %x\nwant %x", op.name, a, b, frames, got, want)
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
	return packLEOracle(1, width, v, v)
}

// TestUnpackLE is TestPackLE in the other direction: the offsets and the partial frames are
// those of src, and the elements after the last one read have to keep their value.
func TestUnpackLE(t *testing.T) {
	const sentinel, margin = 0x5A5A5A5A, 8
	forTiers(t, func(t *testing.T) {
		t.Helper()
		for _, op := range unpackLEOps {
			frame := op.channels * op.width
			for n := range pcmMaxFrames + 1 {
				bytesIn := unpackLEInput(op.channels*(n+2), op.width)
				untouched := slices.Repeat([]int32{sentinel}, n+2+margin)
				a, b := slices.Clone(untouched), slices.Clone(untouched)
				wantA, wantB := slices.Clone(untouched), slices.Clone(untouched)
				unpackLEOracle(op.channels, op.width, wantA[:n], wantB[:n], bytesIn)
				for off := range 8 {
					src := append(make([]byte, off, off+len(bytesIn)), bytesIn...)[off:]
					for _, c := range []struct {
						shortest     string
						a, b, frames int
					}{{"src", n + 1, n + 2, n}, {"a", n, n + 1, n + 1}, {"b", n + 2, n, n + 1}}[:op.channels+1] {
						copy(a, untouched)
						copy(b, untouched)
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

// TestPCM_AllocFree declares the buffers INSIDE the measured closure, see
// TestSum_AllocFree.
func TestPCM_AllocFree(t *testing.T) {
	if n := testing.AllocsPerRun(50, func() {
		var a, b [100]int32
		var buf [600]byte
		Interleave2Int16LE(buf[:], a[:], b[:])
		Interleave2Int24LE(buf[:], a[:], b[:])
		PackInt16LE(buf[:], a[:])
		PackInt24LE(buf[:], a[:])
		Interleave2Int16LESaturate(buf[:], a[:], b[:], 9)
		PackInt16LESaturate(buf[:], a[:], 9)
		UnpackInt16LE(a[:], buf[:])
		UnpackInt24LE(a[:], buf[:])
		Deinterleave2Int16LE(a[:], b[:], buf[:])
		Deinterleave2Int24LE(a[:], b[:], buf[:])
	}); n != 0 {
		t.Errorf("the PCM byte functions force %v caller allocations per run, want 0", n)
	}
}

// checkPackLEShort calls kernels with fewer frames than they start at, which the dispatcher never does.
// They have to return without a store.
func checkPackLEShort(t *testing.T, least int, kernels ...func(dst []byte, a, b []int32)) {
	t.Helper()
	const margin, frame = 64, 6
	a, b := genI32(8, 107), genI32(8, 108)
	untouched := bytes.Repeat([]byte{0xA5}, margin+8*frame+margin)
	for i, kernel := range kernels {
		for n := range least {
			buf := bytes.Clone(untouched)
			kernel(buf[margin:margin+frame*n], a[:n], b[:n])
			if !bytes.Equal(buf, untouched) {
				t.Errorf("kernel %d with %d frames writes %x", i, n, buf)
			}
		}
	}
}

// checkUnpackLEShort is checkPackLEShort for the kernels that read bytes.
func checkUnpackLEShort(t *testing.T, least int, kernels ...func(a, b []int32, src []byte)) {
	t.Helper()
	const margin, frame = 16, 6
	src := bytes.Repeat([]byte{0xA5}, frame*8)
	untouched := genI32(margin+8+margin, 109)
	for i, kernel := range kernels {
		for n := range least {
			a, b := slices.Clone(untouched), slices.Clone(untouched)
			kernel(a[margin:margin+n], b[margin:margin+n], src[:frame*n])
			if !slices.Equal(a, untouched) || !slices.Equal(b, untouched) {
				t.Errorf("kernel %d with %d frames writes %x %x", i, n, a, b)
			}
		}
	}
}
