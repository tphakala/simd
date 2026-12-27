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
	packInt16LEI32(dst, a[:min(len(dst)/sampleInt16LE, len(a))])
}

// PackInt24LE writes the low 24 bits of a[i] to dst[3*i:], little-endian, for i in [0, n),
// n = min(len(a), len(dst)/3). It drops the upper 8 bits as [PackInt16LE] drops the upper 16.
// The rules for the byte order, the rest of dst, alignment and overlap are the same too.
func PackInt24LE(dst []byte, a []int32) {
	packInt24LEI32(dst, a[:min(len(dst)/sampleInt24LE, len(a))])
}

// UnpackInt16LE sets dst[i] to the little-endian int16 at src[2*i:], sign-extended, for i in
// [0, n), n = min(len(dst), len(src)/2). It is the inverse of [PackInt16LE] for values in the
// int16 range. An odd byte at the end of src is ignored. src needs no alignment and must not
// overlap dst.
func UnpackInt16LE(dst []int32, src []byte) {
	unpackInt16LEI32(dst[:min(len(dst), len(src)/sampleInt16LE)], src)
}

// UnpackInt24LE sets dst[i] to the little-endian 24-bit integer at src[3*i:], sign-extended,
// for i in [0, n), n = min(len(dst), len(src)/3). It is the inverse of [PackInt24LE] for values
// in the 24-bit range. A partial sample at the end of src is ignored. The rules for alignment
// and overlap are those of [UnpackInt16LE].
func UnpackInt24LE(dst []int32, src []byte) {
	unpackInt24LEI32(dst[:min(len(dst), len(src)/sampleInt24LE)], src)
}

// PackInt16LESaturate rounds a[i] / 2^shift to the nearest integer, a tie toward plus infinity,
// limits it to the int16 range and writes it to dst[2*i:], little-endian, for i in [0, n),
// n = min(len(a), len(dst)/2). This is
//
//	min(max((a[i] + bias) >> shift, -32768), 32767)
//
// with bias = 1<<(shift-1), or 0 at a shift of 0, and a sum that does not overflow, unlike the
// one of [ShiftRightRound]. [PackInt16LE] is the form without a shift that wraps.
//
// shift must be in [0, 31]; PackInt16LESaturate panics otherwise. The rules for the byte order,
// the rest of dst, alignment and overlap are those of [PackInt16LE].
func PackInt16LESaturate(dst []byte, a []int32, shift int) {
	if uint(shift) > gainShiftMax {
		panic("i32.PackInt16LESaturate: shift must be in [0, 31]")
	}
	packInt16LESaturateI32(dst, a[:min(len(dst)/sampleInt16LE, len(a))], shift)
}
