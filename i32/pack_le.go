package i32

// Bytes per sample in the packed formats.
const (
	sampleInt16LE = 2
	sampleInt24LE = 3
)

// PackInt16LE writes the low 16 bits of a[i] to dst[2*i:], little-endian, for i in [0, n),
// n = min(len(a), len(dst)/2). The upper 16 bits are dropped whatever they are: a value outside
// the int16 range wraps, it does not saturate. The byte order is the same on every
// architecture. Nothing from dst[2*n] on is written. dst needs no alignment and must not
// overlap a.
func PackInt16LE(dst []byte, a []int32) {
	n := min(len(dst)/sampleInt16LE, len(a))
	if n == 0 {
		return
	}
	packInt16LEI32(dst[:n*sampleInt16LE], a[:n])
}

// PackInt24LE writes the low 24 bits of a[i] to dst[3*i:], little-endian, for i in [0, n),
// n = min(len(a), len(dst)/3). It drops the upper 8 bits as [PackInt16LE] drops the upper 16.
// The rules for the byte order, the rest of dst, alignment and overlap are the same too.
func PackInt24LE(dst []byte, a []int32) {
	n := min(len(dst)/sampleInt24LE, len(a))
	if n == 0 {
		return
	}
	packInt24LEI32(dst[:n*sampleInt24LE], a[:n])
}

// UnpackInt16LE sets dst[i] to the little-endian int16 at src[2*i:], sign-extended, for i in
// [0, n), n = min(len(dst), len(src)/2). It is the inverse of [PackInt16LE] for values in the
// int16 range. An odd byte at the end of src is ignored. src needs no alignment and must not
// overlap dst.
func UnpackInt16LE(dst []int32, src []byte) {
	n := min(len(dst), len(src)/sampleInt16LE)
	if n == 0 {
		return
	}
	unpackInt16LEI32(dst[:n], src[:n*sampleInt16LE])
}

// UnpackInt24LE sets dst[i] to the little-endian 24-bit integer at src[3*i:], sign-extended,
// for i in [0, n), n = min(len(dst), len(src)/3). It is the inverse of [PackInt24LE] for values
// in the 24-bit range. A partial sample at the end of src is ignored. The rules for alignment
// and overlap are those of [UnpackInt16LE].
func UnpackInt24LE(dst []int32, src []byte) {
	n := min(len(dst), len(src)/sampleInt24LE)
	if n == 0 {
		return
	}
	unpackInt24LEI32(dst[:n], src[:n*sampleInt24LE])
}
