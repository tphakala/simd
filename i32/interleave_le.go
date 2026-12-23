package i32

// Bytes per frame, one sample of each channel, in the packed two-channel formats.
const (
	frameInt16LE = interleave2Channels * sampleInt16LE
	frameInt24LE = interleave2Channels * sampleInt24LE
)

// Interleave2Int16LE writes the low 16 bits of a[i] and then those of b[i] to dst[4*i:], both
// little-endian, for i in [0, n), n = min(len(a), len(b), len(dst)/4). This packs two channels
// into interleaved 16-bit PCM.
//
// The upper 16 bits are dropped whatever they are: a value outside the int16 range wraps, it
// does not saturate. The byte order is the same on every architecture. Nothing from dst[4*n]
// on is written, so a partial frame at the end of dst keeps its bytes.
//
// dst needs no alignment. It must not overlap a or b.
func Interleave2Int16LE(dst []byte, a, b []int32) {
	n := min(len(dst)/frameInt16LE, len(a), len(b))
	if n == 0 {
		return
	}
	interleave2Int16LEI32(dst[:n*frameInt16LE], a[:n], b[:n])
}

// Interleave2Int24LE writes the low 24 bits of a[i] and then those of b[i] to dst[6*i:], both
// little-endian, for i in [0, n), n = min(len(a), len(b), len(dst)/6). This packs two channels
// into interleaved 24-bit PCM, three bytes per sample.
//
// It drops the upper 8 bits as [Interleave2Int16LE] drops the upper 16. The rules for the byte
// order, a partial frame, alignment and overlap are the same too.
func Interleave2Int24LE(dst []byte, a, b []int32) {
	n := min(len(dst)/frameInt24LE, len(a), len(b))
	if n == 0 {
		return
	}
	interleave2Int24LEI32(dst[:n*frameInt24LE], a[:n], b[:n])
}

// Deinterleave2Int16LE sets a[i] and b[i] to the two little-endian int16 values at src[4*i:],
// sign-extended, for i in [0, n), n = min(len(a), len(b), len(src)/4). It is the inverse of
// [Interleave2Int16LE] for values in the int16 range. A partial frame at the end of src is
// ignored. src needs no alignment. a, b and src must not overlap.
func Deinterleave2Int16LE(a, b []int32, src []byte) {
	n := min(len(src)/frameInt16LE, len(a), len(b))
	if n == 0 {
		return
	}
	deinterleave2Int16LEI32(a[:n], b[:n], src[:n*frameInt16LE])
}

// Deinterleave2Int24LE sets a[i] and b[i] to the two little-endian 24-bit integers at src[6*i:],
// sign-extended, for i in [0, n), n = min(len(a), len(b), len(src)/6). It is the inverse of
// [Interleave2Int24LE] for values in the 24-bit range. The other rules are those of
// [Deinterleave2Int16LE].
func Deinterleave2Int24LE(a, b []int32, src []byte) {
	n := min(len(src)/frameInt24LE, len(a), len(b))
	if n == 0 {
		return
	}
	deinterleave2Int24LEI32(a[:n], b[:n], src[:n*frameInt24LE])
}
