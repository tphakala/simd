// Package crc provides fast cyclic redundancy checks.
//
// Checksum16 computes a CRC-16 over the generator polynomial x^16+x^15+x^2+1 =
// 0x8005 with init 0, MSB-first and no input/output reflection. The 0x8005
// polynomial is shared by many CRC-16 variants (ARC, Modbus, USB, and others,
// which differ in reflection, init, and xorout); this MSB-first, unreflected
// parameterization is the one a FLAC encoder computes over every coded frame,
// but it is not FLAC-specific. Update16 continues such a CRC over more data, and
// covers the variants that differ from it only in init.
//
// Both fold a long buffer in pure Go, one machine word at a time and with nothing but
// XORs, because the polynomial has so few terms. The end of it, and all of a shorter
// buffer, goes through a carry-less-multiply kernel (PCLMULQDQ on amd64, PMULL on arm64),
// or through a slice-by-16 table loop where there is no such kernel and for less than 64
// bytes.
//
// All functions are bit-identical to the scalar reference and allocation-free.
//
// Thread Safety: All functions are safe for concurrent use.
//
// # Aliasing
//
// The functions read their input byte slice and return a scalar; they write no
// output slice, so aliasing does not apply.
package crc

import (
	"encoding/binary"
	"math/bits"
)

// poly16 is the CRC-16 generator polynomial x^16+x^15+x^2+1 (0x8005) without its
// implicit x^16 term (the full 17-bit form is 0x18005).
const poly16 = 0x8005

const (
	// bitsPerByte is the MSB-first byte stride: folding one byte into the CRC
	// shifts the 16-bit register left by one byte and indexes on the byte that
	// falls out of the top.
	bitsPerByte = 8
	// blockBytes is the carry-less-multiply fold stride and the width of the
	// 128-bit accumulator in bytes.
	blockBytes = 16

	is32Bit = bits.UintSize == 32
	// wordBytes is the size of a word in foldWords, the native one.
	wordBytes = bits.UintSize / bitsPerByte
	// windowBytes is the size of the 16 words that foldWords folds a word into.
	windowBytes = 16 * wordBytes
)

// Fold constants for the carry-less-multiply kernels. Folding a 128-bit
// accumulator forward by one 16-byte block computes acc*x^128 mod P, which
// splits into the two 64-bit halves of acc multiplied (carry-less) by:
//
//	crc16K1 = x^192 mod P  (applied to the high half, bits 127..64)
//	crc16K2 = x^128 mod P  (applied to the low half,  bits  63..0)
//
// Both reduce to degree < 16, so each carry-less product stays below 80 bits.
// The assembly kernels embed these same literals; crc_model_test.go asserts
// they equal x^192 mod P and x^128 mod P so the two never drift apart.
const (
	crc16K1 = 0x1666 // x^192 mod 0x18005
	crc16K2 = 0x0106 // x^128 mod 0x18005
)

var (
	table16  [256]uint16
	table16x [16][256]uint16
)

func init() {
	for i := range 256 {
		c := uint16(i) << bitsPerByte
		for range bitsPerByte {
			if c&0x8000 != 0 {
				c = (c << 1) ^ poly16
			} else {
				c <<= 1
			}
		}
		table16[i] = c
	}

	// Slice-by-16 derived tables: table16x[0] == table16; table16x[n][b] is the
	// CRC-16 of byte b followed by n zero bytes, so sixteen input bytes fold in
	// one step. MSB-first, no reflection, matching the tail loop of update16Go.
	for b := range 256 {
		table16x[0][b] = table16[b]
	}
	for n := 1; n < 16; n++ {
		for b := range 256 {
			prev := table16x[n-1][b]
			table16x[n][b] = (prev << bitsPerByte) ^ table16[byte(prev>>bitsPerByte)]
		}
	}
}

// Checksum16 returns the CRC-16 of p (polynomial 0x8005, init 0, MSB-first,
// no reflection). It is bit-identical to a byte-at-a-time reference loop and
// allocation-free.
func Checksum16(p []byte) uint16 {
	return update16(0, p)
}

// Update16 adds p to a running CRC-16. If crc is the Checksum16 of some bytes, the
// result is the Checksum16 of those bytes followed by p, so data can be checked in
// pieces of any size. Started at another value, it computes the CRC-16s that differ
// from Checksum16 only in init, such as CRC-16/CMS (init 0xFFFF). It is bit-identical
// to a byte-at-a-time reference loop and allocation-free.
func Update16(crc uint16, p []byte) uint16 {
	return update16(crc, p)
}

// word returns the first word of b. The fold only XORs words, so any byte order will do,
// and little-endian is the native one of nearly every CPU.
func word(b []byte) uint {
	if is32Bit {
		return uint(binary.LittleEndian.Uint32(b))
	}
	return uint(binary.LittleEndian.Uint64(b))
}

// xorWord XORs v into the first word of b.
func xorWord(b []byte, v uint) {
	if is32Bit {
		binary.LittleEndian.PutUint32(b, uint32(word(b)^v))
	} else {
		binary.LittleEndian.PutUint64(b, uint64(word(b)^v))
	}
}

// foldWords adds p, which must have at least windowBytes bytes, to the running CRC c.
// It folds all but the last one to two windows, which it leaves to update16. That is why
// minWordFoldBytes must be at least 2*windowBytes: the two would call each other forever.
//
// It needs no multiplication, because the polynomial P = x^16+x^15+x^2+1 has few terms.
// Squaring over GF(2) only doubles the exponents, so for words of n = 2^k bits
//
//	P^n = x^(16*n) + x^(15*n) + x^(2*n) + 1
//
// is a multiple of P, and x^(16*n) is congruent to the sum of the other three terms. So
// the CRC stays the same when a word is dropped and XORed into the words 1, 14 and 16
// places after it.
func foldWords(c uint16, p []byte) uint16 {
	// t0 to t15 are the last 16 words with all that was XORed into them, the oldest first.
	// c starts in t0, which is XORed into the first word only. Each line takes the word
	// before it last, so that only one XOR has to wait for it.
	var t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15 uint
	t0 := uint(bits.ReverseBytes16(c))
	for ; len(p) >= 2*windowBytes; p = p[windowBytes:] {
		w := (*[windowBytes]byte)(p)
		t0 = word(w[:]) ^ t0 ^ t2 ^ t15
		t1 = word(w[wordBytes:]) ^ t1 ^ t3 ^ t0
		t2 = word(w[2*wordBytes:]) ^ t2 ^ t4 ^ t1
		t3 = word(w[3*wordBytes:]) ^ t3 ^ t5 ^ t2
		t4 = word(w[4*wordBytes:]) ^ t4 ^ t6 ^ t3
		t5 = word(w[5*wordBytes:]) ^ t5 ^ t7 ^ t4
		t6 = word(w[6*wordBytes:]) ^ t6 ^ t8 ^ t5
		t7 = word(w[7*wordBytes:]) ^ t7 ^ t9 ^ t6
		t8 = word(w[8*wordBytes:]) ^ t8 ^ t10 ^ t7
		t9 = word(w[9*wordBytes:]) ^ t9 ^ t11 ^ t8
		t10 = word(w[10*wordBytes:]) ^ t10 ^ t12 ^ t9
		t11 = word(w[11*wordBytes:]) ^ t11 ^ t13 ^ t10
		t12 = word(w[12*wordBytes:]) ^ t12 ^ t14 ^ t11
		t13 = word(w[13*wordBytes:]) ^ t13 ^ t15 ^ t12
		t14 = word(w[14*wordBytes:]) ^ t14 ^ t0 ^ t13
		t15 = word(w[15*wordBytes:]) ^ t15 ^ t1 ^ t14
	}

	// The rest has a full window, which takes all that the 16 words before it leave.
	var buf [2 * windowBytes]byte
	n := copy(buf[:], p)
	xorWord(buf[:], t0^t2^t15)
	xorWord(buf[wordBytes:], t1^t3)
	xorWord(buf[2*wordBytes:], t2^t4)
	xorWord(buf[3*wordBytes:], t3^t5)
	xorWord(buf[4*wordBytes:], t4^t6)
	xorWord(buf[5*wordBytes:], t5^t7)
	xorWord(buf[6*wordBytes:], t6^t8)
	xorWord(buf[7*wordBytes:], t7^t9)
	xorWord(buf[8*wordBytes:], t8^t10)
	xorWord(buf[9*wordBytes:], t9^t11)
	xorWord(buf[10*wordBytes:], t10^t12)
	xorWord(buf[11*wordBytes:], t11^t13)
	xorWord(buf[12*wordBytes:], t12^t14)
	xorWord(buf[13*wordBytes:], t13^t15)
	xorWord(buf[14*wordBytes:], t14)
	xorWord(buf[15*wordBytes:], t15)
	return update16(0, buf[:n])
}

// update16Go is the slice-by-16 table loop. It takes a short p where there is no
// SIMD kernel to use, and after a SIMD fold the accumulator and the bytes left over.
func update16Go(c uint16, p []byte) uint16 {
	for len(p) >= blockBytes {
		c = table16x[15][byte(c>>bitsPerByte)^p[0]] ^
			table16x[14][byte(c)^p[1]] ^
			table16x[13][p[2]] ^
			table16x[12][p[3]] ^
			table16x[11][p[4]] ^
			table16x[10][p[5]] ^
			table16x[9][p[6]] ^
			table16x[8][p[7]] ^
			table16x[7][p[8]] ^
			table16x[6][p[9]] ^
			table16x[5][p[10]] ^
			table16x[4][p[11]] ^
			table16x[3][p[12]] ^
			table16x[2][p[13]] ^
			table16x[1][p[14]] ^
			table16x[0][p[15]]
		p = p[16:]
	}
	for _, b := range p {
		c = (c << bitsPerByte) ^ table16[byte(c>>bitsPerByte)^b]
	}
	return c
}

// foldStart returns the accumulator for a fold of p that starts at the running CRC c. It
// is the first block of p, which must have one, with c XORed into the first 16 bits: a
// CRC that starts at c equals one that starts at 0 over data changed that way.
func foldStart(c uint16, p []byte) [2]uint64 {
	return [2]uint64{
		binary.BigEndian.Uint64(p[0:8]) ^ uint64(c)<<48,
		binary.BigEndian.Uint64(p[8:blockBytes]),
	}
}

// foldEnd returns the running CRC at the end of a fold. The 128-bit accumulator
// (accHi:accLo, most-significant byte first) is congruent modulo the CRC polynomial
// to all the blocks that went into it, so the CRC of its 16 bytes is theirs. It takes
// the halves one by one because copying the array would load 16 bytes at once right
// after the kernel stored them in two parts, which stalls on amd64.
func foldEnd(accHi, accLo uint64) uint16 {
	var b [blockBytes]byte
	binary.BigEndian.PutUint64(b[0:8], accHi)
	binary.BigEndian.PutUint64(b[8:blockBytes], accLo)
	return update16Go(0, b[:])
}
