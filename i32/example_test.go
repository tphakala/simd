package i32_test

import (
	"fmt"
	"math"

	"github.com/tphakala/simd/i32"
)

func ExampleInterleave2() {
	left := []int32{1, 2, 3}
	right := []int32{-1, -2, -3}
	stereo := make([]int32, len(left)*2)

	i32.Interleave2(stereo, left, right)
	fmt.Println(stereo)
	// Output: [1 -1 2 -2 3 -3]
}

func ExampleDeinterleave2() {
	stereo := []int32{1, -1, 2, -2, 3, -3}
	left := make([]int32, len(stereo)/2)
	right := make([]int32, len(stereo)/2)

	i32.Deinterleave2(left, right, stereo)
	fmt.Println(left, right)
	// Output: [1 2 3] [-1 -2 -3]
}

// ExampleInterleave2Int16LE packs 16-bit samples. Bits above the 16th are dropped, as in the
// last sample.
func ExampleInterleave2Int16LE() {
	left := []int32{1, -2}
	right := []int32{0x1234, 0x7F5678}
	pcm := make([]byte, 4*len(left))

	i32.Interleave2Int16LE(pcm, left, right)
	fmt.Printf("% x\n", pcm)
	// Output: 01 00 34 12 fe ff 78 56
}

func ExampleInterleave2Int24LE() {
	left := []int32{1, -2}
	right := []int32{0x123456, 0x7F000000}
	pcm := make([]byte, 6*len(left))

	i32.Interleave2Int24LE(pcm, left, right)
	fmt.Printf("% x\n", pcm)
	// Output: 01 00 00 56 34 12 fe ff ff 00 00 00
}

// ExampleDeinterleave2Int24LE reads the frames with sign extension.
func ExampleDeinterleave2Int24LE() {
	pcm := []byte{0x01, 0x00, 0x00, 0x56, 0x34, 0x12, 0xfe, 0xff, 0xff, 0x00, 0x00, 0x80}
	left := make([]int32, len(pcm)/6)
	right := make([]int32, len(pcm)/6)

	i32.Deinterleave2Int24LE(left, right, pcm)
	fmt.Println(left, right)
	// Output: [1 -2] [1193046 -8388608]
}

// ExamplePackInt16LE packs one channel and reads it back. The last sample does not fit 16 bits
// and wraps.
func ExamplePackInt16LE() {
	pcm := make([]byte, 6)
	i32.PackInt16LE(pcm, []int32{1, -2, 0x18000})
	fmt.Printf("% x\n", pcm)

	back := make([]int32, 3)
	i32.UnpackInt16LE(back, pcm)
	fmt.Println(back)
	// Output:
	// 01 00 fe ff 00 80
	// [1 -2 -32768]
}

// ExamplePackInt16LESaturate divides samples with 9 fraction bits by 2^9. The tie at 1.5 rounds up,
// and the last sample is above the int16 range.
func ExamplePackInt16LESaturate() {
	pcm := make([]byte, 6)
	i32.PackInt16LESaturate(pcm, []int32{768, -512, 1 << 30}, 9)

	back := make([]int32, 3)
	i32.UnpackInt16LE(back, pcm)
	fmt.Println(back)
	// Output: [2 -1 32767]
}

// ExampleWindowOverlapAddQ31 joins the halves a and b under a window that rises from 0 to 1. The
// second half of dst is mirrored: its last element comes from a[0] and b[1] as well.
func ExampleWindowOverlapAddQ31() {
	const one = 1<<31 - 1
	a, b := []int32{100, 200}, []int32{300, 400}
	w := []int32{0, one / 2, one / 2, one}
	dst := make([]int32, len(w))

	i32.WindowOverlapAddQ31(dst, a, b, w)
	fmt.Println(dst)
	// Output: [100 -50 250 400]
}

// ExampleSub shows the element-wise difference dst[i] = a[i] - b[i].
func ExampleSub() {
	a := []int32{10, 20, 30}
	b := []int32{1, 2, 3}
	dst := make([]int32, len(a))

	i32.Sub(dst, a, b)
	fmt.Println(dst)
	// Output: [9 18 27]
}

// ExampleSum shows the wrapping int32 total of a slice.
func ExampleSum() {
	a := []int32{5, -3, 10, 2}

	fmt.Println(i32.Sum(a))
	// Output: 14
}

// ExampleAbs shows the wrapping absolute value: |MinInt32| does not fit
// int32, so that one input wraps in place.
func ExampleAbs() {
	a := []int32{-5, 3, math.MinInt32}
	dst := make([]int32, len(a))

	i32.Abs(dst, a)
	fmt.Println(dst)
	// Output: [5 3 -2147483648]
}

// ExampleMinMax shows the signed min/max reduction over a slice.
func ExampleMinMax() {
	res := []int32{3, -7, 0, 42, -1}

	minVal, maxVal := i32.MinMax(res)
	fmt.Println(minVal, maxVal)
	// Output: -7 42
}

// ExampleSumAbsShifted shows that the shift comes before the absolute value: -5 >> 1 is -3,
// because an arithmetic shift rounds toward minus infinity.
func ExampleSumAbsShifted() {
	a := []int32{5, -5, 8, -8}

	fmt.Println(i32.SumAbsShifted(a, 1))
	// Output: 13
}

// ExampleClamp also shows bounds in the wrong order: every element becomes maxVal.
func ExampleClamp() {
	a := []int32{-900, -5, 0, 5, 900}
	dst := make([]int32, len(a))

	i32.Clamp(dst, a, -100, 100)
	fmt.Println(dst)
	i32.Clamp(dst, a, 1, -1)
	fmt.Println(dst)
	// Output:
	// [-100 -5 0 5 100]
	// [-1 -1 -1 -1 -1]
}
