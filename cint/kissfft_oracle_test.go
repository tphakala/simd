/*Copyright (c) 2003-2004, Mark Borgerding
  Lots of modifications by Jean-Marc Valin
  Copyright (c) 2005-2007, Xiph.Org Foundation
  Copyright (c) 2008,      Xiph.Org Foundation, CSIRO

  All rights reserved.

  Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions are met:

    * Redistributions of source code must retain the above copyright notice,
       this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright notice,
       this list of conditions and the following disclaimer in the
       documentation and/or other materials provided with the distribution.

  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
  ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
  LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
  CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
  SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
  INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
  CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
  ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
  POSSIBILITY OF SUCH DAMAGE.*/

// The functions below are Go transcriptions of celt/kiss_fft.c of libopus.

package cint

// The oracle: kf_bfly2, kf_bfly3, kf_bfly4 and kf_bfly5 of the fixed-point libopus
// kiss_fft, forward direction, transcribed with their scratch arrays and their strided
// twiddle table. They share nothing with the Go reference but the type of the data.

type kissCpx struct{ r, i int32 }

type kissTwiddle struct{ r, i int16 }

func kissAdd(a, b kissCpx) kissCpx {
	return kissCpx{int32(int64(a.r) + int64(b.r)), int32(int64(a.i) + int64(b.i))}
}

func kissSub(a, b kissCpx) kissCpx {
	return kissCpx{int32(int64(a.r) - int64(b.r)), int32(int64(a.i) - int64(b.i))}
}

func kissMul(a kissCpx, b kissTwiddle) kissCpx {
	re, im := mulOracle(a.r, a.i, b.r, b.i)
	return kissCpx{re, im}
}

// kissBfly2 is the m = 4 case, the only one the codec uses.
func kissBfly2(fout []kissCpx, _ []kissTwiddle, _, _, n int) {
	const tw = 23170
	for ; n > 0; n-- {
		f2 := fout[4:]
		t := f2[0]
		f2[0] = kissSub(fout[0], t)
		fout[0] = kissAdd(fout[0], t)

		t.r = sMulBig(int32(int64(f2[1].r)+int64(f2[1].i)), tw)
		t.i = sMulBig(int32(int64(f2[1].i)-int64(f2[1].r)), tw)
		f2[1] = kissSub(fout[1], t)
		fout[1] = kissAdd(fout[1], t)

		t.r = f2[2].i
		t.i = int32(-int64(f2[2].r))
		f2[2] = kissSub(fout[2], t)
		fout[2] = kissAdd(fout[2], t)

		t.r = sMulBig(int32(int64(f2[3].i)-int64(f2[3].r)), tw)
		t.i = sMulBig(int32(-(int64(f2[3].i) + int64(f2[3].r))), tw)
		f2[3] = kissSub(fout[3], t)
		fout[3] = kissAdd(fout[3], t)

		fout = fout[8:]
	}
}

func kissBfly3(fout []kissCpx, table []kissTwiddle, fstride, m, n int) {
	const epi3i = -28378
	var scratch [4]kissCpx
	for i := range n {
		f := fout[i*3*m:]
		tw1, tw2 := 0, 0
		for k := range m {
			scratch[1] = kissMul(f[m+k], table[tw1])
			scratch[2] = kissMul(f[2*m+k], table[tw2])
			scratch[3] = kissAdd(scratch[1], scratch[2])
			scratch[0] = kissSub(scratch[1], scratch[2])
			tw1 += fstride
			tw2 += fstride * 2
			f[m+k] = kissSub(f[k], kissCpx{scratch[3].r >> 1, scratch[3].i >> 1})
			scratch[0] = kissCpx{sMulBig(scratch[0].r, epi3i), sMulBig(scratch[0].i, epi3i)}
			f[k] = kissAdd(f[k], scratch[3])
			f[2*m+k].r = int32(int64(f[m+k].r) + int64(scratch[0].i))
			f[2*m+k].i = int32(int64(f[m+k].i) - int64(scratch[0].r))
			f[m+k].r = int32(int64(f[m+k].r) - int64(scratch[0].i))
			f[m+k].i = int32(int64(f[m+k].i) + int64(scratch[0].r))
		}
	}
}

// kissBfly4x1 is the m = 1 case of kf_bfly4, which multiplies by no twiddle.
func kissBfly4x1(fout []kissCpx, _ []kissTwiddle, _, _, n int) {
	for ; n > 0; n-- {
		scratch0 := kissSub(fout[0], fout[2])
		fout[0] = kissAdd(fout[0], fout[2])
		scratch1 := kissAdd(fout[1], fout[3])
		fout[2] = kissSub(fout[0], scratch1)
		fout[0] = kissAdd(fout[0], scratch1)
		scratch1 = kissSub(fout[1], fout[3])
		fout[1].r = int32(int64(scratch0.r) + int64(scratch1.i))
		fout[1].i = int32(int64(scratch0.i) - int64(scratch1.r))
		fout[3].r = int32(int64(scratch0.r) - int64(scratch1.i))
		fout[3].i = int32(int64(scratch0.i) + int64(scratch1.r))
		fout = fout[4:]
	}
}

func kissBfly4(fout []kissCpx, table []kissTwiddle, fstride, m, n int) {
	var scratch [6]kissCpx
	m2, m3 := 2*m, 3*m
	for i := range n {
		f := fout[i*4*m:]
		tw1, tw2, tw3 := 0, 0, 0
		for j := range m {
			scratch[0] = kissMul(f[m+j], table[tw1])
			scratch[1] = kissMul(f[m2+j], table[tw2])
			scratch[2] = kissMul(f[m3+j], table[tw3])
			scratch[5] = kissSub(f[j], scratch[1])
			f[j] = kissAdd(f[j], scratch[1])
			scratch[3] = kissAdd(scratch[0], scratch[2])
			scratch[4] = kissSub(scratch[0], scratch[2])
			f[m2+j] = kissSub(f[j], scratch[3])
			tw1 += fstride
			tw2 += fstride * 2
			tw3 += fstride * 3
			f[j] = kissAdd(f[j], scratch[3])
			f[m+j].r = int32(int64(scratch[5].r) + int64(scratch[4].i))
			f[m+j].i = int32(int64(scratch[5].i) - int64(scratch[4].r))
			f[m3+j].r = int32(int64(scratch[5].r) - int64(scratch[4].i))
			f[m3+j].i = int32(int64(scratch[5].i) + int64(scratch[4].r))
		}
	}
}

func kissBfly5(fout []kissCpx, table []kissTwiddle, fstride, m, n int) {
	ya, yb := kissTwiddle{10126, -31164}, kissTwiddle{-26510, -19261}
	var scratch [13]kissCpx
	for i := range n {
		f0 := fout[i*5*m:]
		f1, f2, f3, f4 := f0[m:], f0[2*m:], f0[3*m:], f0[4*m:]
		for u := range m {
			scratch[0] = f0[u]
			scratch[1] = kissMul(f1[u], table[u*fstride])
			scratch[2] = kissMul(f2[u], table[2*u*fstride])
			scratch[3] = kissMul(f3[u], table[3*u*fstride])
			scratch[4] = kissMul(f4[u], table[4*u*fstride])
			scratch[7] = kissAdd(scratch[1], scratch[4])
			scratch[10] = kissSub(scratch[1], scratch[4])
			scratch[8] = kissAdd(scratch[2], scratch[3])
			scratch[9] = kissSub(scratch[2], scratch[3])
			f0[u] = kissAdd(f0[u], kissAdd(scratch[7], scratch[8]))

			scratch[5] = kissAdd(scratch[0], kissAdd(
				kissCpx{sMulBig(scratch[7].r, ya.r), sMulBig(scratch[7].i, ya.r)},
				kissCpx{sMulBig(scratch[8].r, yb.r), sMulBig(scratch[8].i, yb.r)}))
			scratch[6].r = int32(int64(sMulBig(scratch[10].i, ya.i)) + int64(sMulBig(scratch[9].i, yb.i)))
			scratch[6].i = int32(-(int64(sMulBig(scratch[10].r, ya.i)) + int64(sMulBig(scratch[9].r, yb.i))))
			f1[u] = kissSub(scratch[5], scratch[6])
			f4[u] = kissAdd(scratch[5], scratch[6])

			scratch[11] = kissAdd(scratch[0], kissAdd(
				kissCpx{sMulBig(scratch[7].r, yb.r), sMulBig(scratch[7].i, yb.r)},
				kissCpx{sMulBig(scratch[8].r, ya.r), sMulBig(scratch[8].i, ya.r)}))
			scratch[12].r = int32(int64(sMulBig(scratch[9].i, ya.i)) - int64(sMulBig(scratch[10].i, yb.i)))
			scratch[12].i = int32(int64(sMulBig(scratch[10].r, yb.i)) - int64(sMulBig(scratch[9].r, ya.i)))
			f2[u] = kissAdd(scratch[11], scratch[12])
			f3[u] = kissSub(scratch[11], scratch[12])
		}
	}
}
