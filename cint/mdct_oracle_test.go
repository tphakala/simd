/* Copyright (c) 2007-2008 CSIRO
   Copyright (c) 2007-2008 Xiph.Org Foundation
   Written by Jean-Marc Valin */
/*
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
   OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

package cint

import "math/big"

// The oracle of the MDCT rotations. These functions are Go transcriptions of celt/mdct.c
// in libopus, whose copyright and licence are above: the pre- and post-rotation loops of
// clt_mdct_forward_c and clt_mdct_backward_c in the fixed-point build. They keep the split
// trig table, the moving pointers (indices here) and the swap of real and imaginary parts
// in the inverse, and share nothing with the Go reference. The pre-rotations run
// len(bitrev) columns, so a test that cuts bitrev short gets the state after the first
// columns. maxval starts at 0 as the API has it, not at 1.

func addOvflw(a, b int32) int32 { return int32(int64(a) + int64(b)) }
func subOvflw(a, b int32) int32 { return int32(int64(a) - int64(b)) }

// sMul2 is S_MUL2, the product of a sample and the scale shifted right by 16.
func sMul2(x int32, c int16) int32 {
	p := new(big.Int).Mul(big.NewInt(int64(x)), big.NewInt(int64(c)))
	return int32(p.Rsh(p, 16).Int64())
}

func pshr32(x int32, shift int) int32 { return addOvflw(x, int32(1)<<shift>>1) >> shift }

func cltForwardPreRotate(f2, f []int32, trig, bitrev []int16, scale int16) (maxval int32) {
	n4 := len(trig) / 2
	yp := 0
	for i, rev := range bitrev {
		t0, t1 := trig[i], trig[n4+i]
		re, im := f[yp], f[yp+1]
		yp += 2
		yr := sMul2(subOvflw(sMulBig(re, t0), sMulBig(im, t1)), scale)
		yi := sMul2(addOvflw(sMulBig(im, t0), sMulBig(re, t1)), scale)
		maxval = max(maxval, yr, -yr, yi, -yi)
		f2[2*int(rev)], f2[2*int(rev)+1] = yr, yi
	}
	return maxval
}

func cltForwardPostRotate(out, f2 []int32, trig []int16, stride, headroom int) {
	n4 := len(trig) / 2
	yp1, yp2 := 0, stride*(2*n4-1)
	for i := range n4 {
		fpR, fpI := f2[2*i], f2[2*i+1]
		t0, t1 := trig[i], trig[n4+i]
		out[yp1] = pshr32(subOvflw(sMulBig(fpI, t1), sMulBig(fpR, t0)), headroom)
		out[yp2] = pshr32(addOvflw(sMulBig(fpR, t1), sMulBig(fpI, t0)), headroom)
		yp1 += 2 * stride
		yp2 -= 2 * stride
	}
}

func cltBackwardPreRotate(out, in []int32, trig, bitrev []int16, stride, preShift int) {
	n4 := len(trig) / 2
	xp1, xp2 := 0, stride*(2*n4-1)
	for i, rev := range bitrev {
		x1, x2 := in[xp1]<<preShift, in[xp2]<<preShift
		out[2*int(rev)+1] = addOvflw(sMulBig(x2, trig[i]), sMulBig(x1, trig[n4+i]))
		out[2*int(rev)] = subOvflw(sMulBig(x1, trig[i]), sMulBig(x2, trig[n4+i]))
		xp1 += 2 * stride
		xp2 -= 2 * stride
	}
}

// cltBackwardPostRotate works in place and from both ends, as the C code does. The middle
// pair of an odd n4 is computed twice.
func cltBackwardPostRotate(out []int32, trig []int16, postShift int) {
	n2 := len(trig)
	n4 := n2 / 2
	yp0, yp1 := 0, n2-2
	for i := range (n4 + 1) / 2 {
		re, im := out[yp0+1], out[yp0]
		t0, t1 := trig[i], trig[n4+i]
		yr := pshr32(addOvflw(sMulBig(re, t0), sMulBig(im, t1)), postShift)
		yi := pshr32(subOvflw(sMulBig(re, t1), sMulBig(im, t0)), postShift)
		re, im = out[yp1+1], out[yp1]
		out[yp0], out[yp1+1] = yr, yi

		t0, t1 = trig[n4-i-1], trig[n2-i-1]
		yr = pshr32(addOvflw(sMulBig(re, t0), sMulBig(im, t1)), postShift)
		yi = pshr32(subOvflw(sMulBig(re, t1), sMulBig(im, t0)), postShift)
		out[yp1], out[yp0+1] = yr, yi
		yp0 += 2
		yp1 -= 2
	}
}
