package i32

import (
	"bytes"
	"encoding/binary"
	"slices"
	"testing"
)

// Differential fuzz targets for the i32 primitives. Every i32 kernel is
// bit-exact against its pure-Go reference by construction (integer arithmetic
// has no accumulation-order or rounding freedom), so each target asserts exact
// equality. The high-value bug class is tail/remainder handling at arbitrary
// lengths around the 8/16-lane unrolls and the SIMD dispatch thresholds; the
// seeds bracket those boundaries and the fuzzer widens the length space. Seeds
// run under plain `go test`; `go test -fuzz=FuzzXxx` explores further.

// i32sFromBits reinterprets raw bytes as little-endian int32s, one per 4-byte
// chunk. This organically reaches the full int32 range including MinInt32/
// MaxInt32, where the sign bit and wraparound are most likely to be mishandled.
func i32sFromBits(raw []byte) []int32 {
	out := make([]int32, len(raw)/4)
	for i := range out {
		out[i] = int32(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return out
}

// addLenSeeds seeds raw byte buffers whose int32 element counts (bytes ÷ 4)
// cover 0 through ~70, hitting every remainder around the 8/16-lane unrolls,
// plus a couple of larger blocks.
func addLenSeeds(f *testing.F) {
	f.Helper()
	lens := []int{0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 33, 47, 48, 63, 64, 65, 70, 128, 257}
	for _, n := range lens {
		raw := make([]byte, n*4)
		for i := range raw {
			raw[i] = byte(i*37 + 11)
		}
		f.Add(raw)
	}
}

func equalI32(t *testing.T, op string, got, want []int32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length got %d want %d", op, len(got), len(want))
	}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("%s: index %d got %d want %d (len=%d)", op, i, got[i], want[i], len(got))
		}
	}
}

func FuzzI32Add(f *testing.F) {
	addLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := i32sFromBits(raw)
		h := len(v) / 2
		a, b := v[:h], v[h:2*h]
		got := make([]int32, h)
		want := make([]int32, h)
		Add(got, a, b)
		addGo(want, a, b)
		equalI32(t, "Add", got, want)

		Sub(got, a, b)
		subGo(want, a, b)
		equalI32(t, "Sub", got, want)
	})
}

// FuzzI32MinMaxClamp takes the two bounds of Clamp from the input and passes them in both orders,
// because minVal may be above maxVal.
func FuzzI32MinMaxClamp(f *testing.F) {
	addLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		res := i32sFromBits(raw)
		if len(res) == 0 {
			return
		}
		gotMin, gotMax := MinMax(res)
		wantMin, wantMax := minMaxGo(res)
		if gotMin != wantMin || gotMax != wantMax {
			t.Fatalf("MinMax got (%d,%d) want (%d,%d) (len=%d)", gotMin, gotMax, wantMin, wantMax, len(res))
		}
		first, last := res[0], res[len(res)-1]
		got, want := make([]int32, len(res)), make([]int32, len(res))
		for _, c := range [][2]int32{{first, last}, {last, first}} {
			for i, v := range res {
				want[i] = clampOracle(v, c[0], c[1])
			}
			Clamp(got, res, c[0], c[1])
			equalI32(t, "Clamp", got, want)
		}
	})
}

// FuzzI32SumAbs differentially fuzzes the wrapping Sum reduction and the
// wrapping Abs map. Sum is checked against the reference and an int64 oracle
// so a fault in sumGo itself cannot hide by agreeing with the kernels; Abs is
// checked for parity, which includes the MinInt32 wrap whenever the raw bytes
// produce it.
func FuzzI32SumAbs(f *testing.F) {
	addLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		a := i32sFromBits(raw)
		got := Sum(a)
		if want := sumGo(a); got != want {
			t.Fatalf("Sum = %d, want %d (reference, len=%d)", got, want, len(a))
		}
		if want := sumOracle(a); got != want {
			t.Fatalf("Sum = %d, want %d (int64 oracle, len=%d)", got, want, len(a))
		}
		dst := make([]int32, len(a))
		ref := make([]int32, len(a))
		Abs(dst, a)
		absGo(ref, a)
		equalI32(t, "Abs", dst, ref)
	})
}

// FuzzI32DotShift differentially fuzzes DotProduct against its arbitrary-precision
// oracle and the three shifts against theirs, with the shift taken from the first byte.
func FuzzI32DotShift(f *testing.F) {
	addLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := i32sFromBits(raw)
		if len(v) == 0 {
			return
		}
		h := len(v) / 2
		if got, want := DotProduct(v[:h], v[h:]), dotOracle(v[:h], v[h:]); got != want {
			t.Fatalf("DotProduct = %d, want %d (len=%d)", got, want, h)
		}
		shift := int(raw[0]) & gainShiftMax
		got, want := make([]int32, len(v)), make([]int32, len(v))
		for _, op := range shiftOps {
			for i, x := range v {
				want[i] = op.oracle(x, shift)
			}
			op.fn(got, v, shift)
			equalI32(t, op.name, got, want)
		}
	})
}

// FuzzI32Interleave compares Interleave2 and Deinterleave2 with their references. The
// interleaved slice has one more element than its pairs need, and each channel one more sample,
// so that a pair count that is rounded up shows.
func FuzzI32Interleave(f *testing.F) {
	const sentinel = 0x5A5A5A5A
	addLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := i32sFromBits(raw)
		h := len(v) / 2
		a, b := slices.Concat(v[:h], []int32{1}), slices.Concat(v[h:2*h], []int32{1})
		dst, dstRef := make([]int32, 2*h+1), make([]int32, 2*h+1)
		dst[2*h], dstRef[2*h] = sentinel, sentinel
		Interleave2(dst, a, b)
		interleave2Go(dstRef, a[:h], b[:h])
		equalI32(t, "Interleave2", dst, dstRef)

		da, db := make([]int32, h+1), make([]int32, h+1)
		daRef, dbRef := make([]int32, h+1), make([]int32, h+1)
		da[h], db[h], daRef[h], dbRef[h] = sentinel, sentinel, sentinel, sentinel
		dst[2*h] = 1 // the odd element, if copied, must not look like the sentinel
		Deinterleave2(da, db, dst)
		deinterleave2Go(daRef[:h], dbRef[:h], dstRef[:2*h])
		equalI32(t, "Deinterleave2.a", da, daRef)
		equalI32(t, "Deinterleave2.b", db, dbRef)
	})
}

// FuzzI32PackLE compares the functions that write PCM bytes with the byte oracle, the ones that
// take a shift also with the one from the first byte. dst has one more byte than its frames need,
// which has to keep its value, and a and b one more sample.
func FuzzI32PackLE(f *testing.F) {
	addLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := i32sFromBits(raw)
		h := len(v) / 2
		a, b := slices.Concat(v[:h], []int32{1}), slices.Concat(v[h:2*h], []int32{1})
		ops := packLEOps
		if len(raw) > 0 {
			ops = slices.Concat(ops, saturateOps(int(raw[0])&gainShiftMax))
		}
		for _, op := range ops {
			want := append(op.want(a[:h], b[:h]), 0xA5)
			got := make([]byte, len(want))
			got[len(got)-1] = 0xA5
			op.fn(got, a, b)
			if !bytes.Equal(got, want) {
				t.Fatalf("%s (len=%d):\n got %x\nwant %x", op.name, h, got, want)
			}
		}
	})
}

// FuzzI32WindowOverlapAdd takes both blocks and the window from the input, in this order. dst has one
// more element, which has to keep its value.
func FuzzI32WindowOverlapAdd(f *testing.F) {
	addLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := i32sFromBits(raw)
		n := len(v) / 4
		a, b, w := v[:n], v[n:2*n], v[2*n:4*n]
		want := append(windowOracle(a, b, w), 1)
		got := make([]int32, 2*n+1)
		got[2*n] = 1
		WindowOverlapAddQ31(got, a, b, w)
		equalI32(t, "WindowOverlapAddQ31", got, want)
	})
}

// FuzzI32UnpackLE compares the functions that read PCM bytes with the byte oracle. raw can end
// with a part of a frame, which they have to ignore: the slices have one more element than raw
// has frames, and it has to keep its value.
func FuzzI32UnpackLE(f *testing.F) {
	const sentinel = 0x5A5A5A5A
	addLenSeeds(f)
	f.Add(make([]byte, 35)) // ends with a part of a frame for every function
	f.Fuzz(func(t *testing.T, raw []byte) {
		for _, op := range unpackLEOps {
			n := len(raw) / (op.channels * op.width)
			gotA, gotB := make([]int32, n+1), make([]int32, n+1)
			wantA, wantB := make([]int32, n+1), make([]int32, n+1)
			gotA[n], gotB[n], wantA[n], wantB[n] = sentinel, sentinel, sentinel, sentinel
			op.fn(gotA, gotB, raw)
			unpackLEOracle(op.channels, op.width, wantA[:n], wantB[:n], raw)
			equalI32(t, op.name+".a", gotA, wantA)
			equalI32(t, op.name+".b", gotB, wantB)
		}
	})
}
