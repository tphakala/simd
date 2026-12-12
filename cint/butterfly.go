package cint

// lanesPerComplex is the number of values, real and imaginary, of one complex sample.
const lanesPerComplex = 2

// The radices of the stages.
const (
	radix3 = 3
	radix4 = 4
	radix5 = 5
)

// Lanes of one block in the two stages with fixed twiddles.
const (
	lanes4x1 = 8  // 4 runs of 1 complex
	lanes2x4 = 16 // 2 runs of 4 complex
)

// Butterfly4x1 runs the first stage of a forward FFT in place: radix 4 on blocks of four
// consecutive complex values a, b, c, d. Its twiddles are exactly 1, so nothing is
// multiplied:
//
//	x[0] = (a + c) + (b + d)
//	x[1] = (a - c) - j*(b - d)
//	x[2] = (a + c) - (b + d)
//	x[3] = (a - c) + j*(b - d)
//
// Every add and subtract wraps in int32. It runs over the len(x)/8 whole blocks and
// leaves the lanes past them untouched. It is the m = 1 case of kf_bfly4 in libopus.
// [Butterfly4] with a table of 32767 is not the same operation, because 32767 is not 1
// in Q15.
func Butterfly4x1(x []int32) {
	if n := len(x) / lanes4x1 * lanes4x1; n > 0 {
		butterfly4x1Cint(x[:n])
	}
}

// Butterfly2x4 runs a radix-2 stage with runs of m = 4 in place, the one that follows
// [Butterfly4x1] when the largest power of two in the transform length is 8, 32, 128 and
// so on, as for 120 and 480 points. For 16, 64 and so on, as for 240 points, [Butterfly4]
// follows instead. A block is eight complex values, a[0..3] and then b[0..3], and with the
// eighth roots of unity W^k = exp(-2*pi*j*k/8) as twiddles:
//
//	a'[k] = a[k] + b[k]*W^k
//	b'[k] = a[k] - b[k]*W^k
//
// The products with W^1 and W^3 are formed as libopus forms them in kf_bfly2, with one
// multiply per part after a wrapping add or subtract (c = 23170, sqrt(1/2) in Q15):
//
//	b*W^1 = S_MUL(br + bi, c), S_MUL(bi - br, c)
//	b*W^2 = bi, -br
//	b*W^3 = S_MUL(bi - br, c), S_MUL(-(bi + br), c)
//
// A general stage with these twiddles in a table rounds differently. It runs over the
// len(x)/16 whole blocks and leaves the lanes past them untouched.
func Butterfly2x4(x []int32) {
	if n := len(x) / lanes2x4 * lanes2x4; n > 0 {
		butterfly2x4Cint(x[:n])
	}
}

// Butterfly3 runs one radix-3 stage of a forward FFT in place. The package doc gives the
// layout of x and tw and how m follows from len(tw). For every column k of every block,
// with a from run 0 and s1, s2 from runs 1 and 2 after the multiply by their twiddles
// (the C_MUL of [Mul]):
//
//	s3 = s1 + s2
//	d  = S_MUL(s1 - s2, -28378)   // each part, -sin(2*pi/3) in Q15
//	h  = a - (s3 >> 1)            // each part
//
//	x0 = a + s3
//	x1 = h + j*d
//	x2 = h - j*d
//
// Every add and subtract wraps in int32. It is kf_bfly3 of the fixed-point libopus.
func Butterfly3(x []int32, tw []int16) {
	if x, tw, m := stageShape(x, tw, radix3); len(x) > 0 {
		butterfly3Cint(x, tw, m)
	}
}

// Butterfly4 runs one radix-4 stage of a forward FFT in place. The package doc gives the
// layout of x and tw and how m follows from len(tw). For every column k of every block,
// with a from run 0 and s1, s2, s3 from runs 1 to 3 after the multiply by their twiddles
// (the C_MUL of [Mul]):
//
//	x0 = (a + s2) + (s1 + s3)
//	x1 = (a - s2) - j*(s1 - s3)
//	x2 = (a + s2) - (s1 + s3)
//	x3 = (a - s2) + j*(s1 - s3)
//
// Every add and subtract wraps in int32. It is the general case of kf_bfly4 in the
// fixed-point libopus; [Butterfly4x1] is the case without twiddles.
func Butterfly4(x []int32, tw []int16) {
	if x, tw, m := stageShape(x, tw, radix4); len(x) > 0 {
		butterfly4Cint(x, tw, m)
	}
}

// Butterfly5 runs one radix-5 stage of a forward FFT in place. The package doc gives the
// layout of x and tw and how m follows from len(tw). For every column k of every block,
// with a from run 0 and s1 to s4 from runs 1 to 4 after the multiply by their twiddles
// (the C_MUL of [Mul]), and with ya = (10126, -31164) and yb = (-26510, -19261), which
// are exp(-2*pi*j/5) and exp(-4*pi*j/5) in Q15:
//
//	p = a + S_MUL(s1 + s4, ya.r) + S_MUL(s2 + s3, yb.r)
//	q = a + S_MUL(s1 + s4, yb.r) + S_MUL(s2 + s3, ya.r)
//	g = S_MUL(s1 - s4, ya.i) + S_MUL(s2 - s3, yb.i)
//	h = S_MUL(s2 - s3, ya.i) - S_MUL(s1 - s4, yb.i)
//
//	x0 = a + (s1 + s4) + (s2 + s3)
//	x1 = p + j*g
//	x2 = q - j*h
//	x3 = q + j*h
//	x4 = p - j*g
//
// S_MUL applies to each part on its own, and every add and subtract wraps in int32. It is
// kf_bfly5 of the fixed-point libopus.
func Butterfly5(x []int32, tw []int16) {
	if x, tw, m := stageShape(x, tw, radix5); len(x) > 0 {
		butterfly5Cint(x, tw, m)
	}
}

// stageShape trims a stage to the whole blocks of x and the whole runs of tw. blocks is
// empty when there is nothing to do, also when tw is too short for one column.
func stageShape(x []int32, tw []int16, radix int) (blocks []int32, runs []int16, m int) {
	column := lanesPerComplex * (radix - 1) // values of tw that one column takes
	m = len(tw) / column
	if m == 0 {
		return nil, nil, 0
	}
	block := lanesPerComplex * radix * m
	return x[:len(x)/block*block], tw[:column*m], m
}
