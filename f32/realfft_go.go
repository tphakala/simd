package f32

// realFFTSqrtHalf is the float32 nearest to sqrt(1/2).
const realFFTSqrtHalf = float32(0x1.6a09e6p-1)

// realFFTDFT4 is step 4 on re, im pairs.
//
//nolint:gocritic // Eight scalar results stay in registers; an array would go through memory.
func realFFTDFT4(x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i float32) (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i float32) {
	ar, ai, br, bi := x0r+x2r, x0i+x2i, x0r-x2r, x0i-x2i
	cr, ci, dr, di := x1r+x3r, x1i+x3i, x1r-x3r, x1i-x3i
	return ar + cr, ai + ci, br + di, bi - dr, ar - cr, ai - ci, br - di, bi + dr
}

// realFFTDFT8 replaces eight points, stored as re, im pairs, by their DFT.
func realFFTDFT8(x *[16]float32) {
	e0r, e0i, e1r, e1i, e2r, e2i, e3r, e3i := realFFTDFT4(x[0], x[1], x[4], x[5], x[8], x[9], x[12], x[13])
	o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i := realFFTDFT4(x[2], x[3], x[6], x[7], x[10], x[11], x[14], x[15])
	pr, pi := float32((o1r+o1i)*realFFTSqrtHalf), float32((o1i-o1r)*realFFTSqrtHalf)
	rr, ri := float32((o3i-o3r)*realFFTSqrtHalf), float32((o3r+o3i)*realFFTSqrtHalf)
	x[0], x[1], x[8], x[9] = e0r+o0r, e0i+o0i, e0r-o0r, e0i-o0i
	x[2], x[3], x[10], x[11] = e1r+pr, e1i+pi, e1r-pr, e1i-pi
	x[4], x[5], x[12], x[13] = e2r+o2i, e2i-o2r, e2r-o2i, e2i+o2r
	x[6], x[7], x[14], x[15] = e3r+rr, e3i-ri, e3r-rr, e3i+ri
}

// realFFTStoreGo stores y[q] * tw[q] at every s-th point of out; y[0] has no product.
func realFFTStoreGo(out []float32, tw *[realFFTGroup]float32, y *[16]float32, s int) {
	out[0], out[1] = y[0], y[1]
	at := reImStride * s
	for q := 0; q < realFFTGroup; q += 2 {
		xr, xi, wr, wi := y[q+2], y[q+3], tw[q], tw[q+1]
		o := out[at : at+2 : at+2]
		o[0] = float32(xr*wr) - float32(xi*wi)
		o[1] = float32(xr*wi) + float32(xi*wr)
		at += reImStride * s
	}
}

func realFFTFirstGo(out, src, window, tw []float32, l int) {
	var x [16]float32
	for i := range l {
		at := reImStride * i
		for j := 0; j < len(x); j += 2 {
			v, w := src[at:at+2:at+2], window[at:at+2:at+2]
			x[j], x[j+1] = float32(v[0]*w[0]), float32(v[1]*w[1])
			at += reImStride * l
		}
		realFFTDFT8(&x)
		realFFTStoreGo(out[2*realFFTRadix8*i:], (*[realFFTGroup]float32)(tw[realFFTGroup*i:]), &x, 1)
	}
}

func realFFTPassGo(out, in, tw []float32, s, l int) {
	var x [16]float32
	for i := range l {
		w := (*[realFFTGroup]float32)(tw[realFFTGroup*i:])
		for k := range s {
			at := reImStride * (k + s*i)
			for j := 0; j < len(x); j += 2 {
				v := in[at : at+2 : at+2]
				x[j], x[j+1] = v[0], v[1]
				at += reImStride * s * l
			}
			realFFTDFT8(&x)
			realFFTStoreGo(out[2*(k+realFFTRadix8*s*i):], w, &x, s)
		}
	}
}

func realFFTLastGo(outRe, outIm, in []float32, s, radix int) {
	var x [16]float32
	for k := range s {
		for j := range radix {
			at := reImStride * (k + s*j)
			x[2*j], x[2*j+1] = in[at], in[at+1]
		}
		switch radix {
		case realFFTRadix8:
			realFFTDFT8(&x)
		case realFFTRadix4:
			x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7] =
				realFFTDFT4(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7])
		default:
			x[0], x[1], x[2], x[3] = x[0]+x[2], x[1]+x[3], x[0]-x[2], x[1]-x[3]
		}
		for q := range radix {
			outRe[k+s*q], outIm[k+s*q] = x[2*q], x[2*q+1]
		}
	}
}

func realFFTSplitGo(re, im, zRe, zIm, tw []float32) {
	c := len(re) - 1
	for k := 1; k < c/2; k++ {
		ar, ai, br, bi := zRe[k], zIm[k], zRe[c-k], zIm[c-k]
		er, ei, or, oi := ar+br, ai-bi, ai+bi, br-ar
		wr, wi := tw[2*k], tw[2*k+1]
		tr := float32(or*wr) - float32(oi*wi)
		ti := float32(or*wi) + float32(oi*wr)
		re[k], im[k] = (er+tr)*rfftHalf, (ei+ti)*rfftHalf
		re[c-k], im[c-k] = (er-tr)*rfftHalf, (ti-ei)*rfftHalf
	}
}
