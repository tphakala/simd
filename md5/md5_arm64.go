//go:build arm64

package md5

import (
	"crypto/fips140"
	"crypto/md5"
	"encoding/binary"
	"errors"
	"hash"
	"math/bits"
	"slices"

	"github.com/tphakala/simd/cpu"
)

const (
	// maxPart is the most that one call of the kernel takes, because the runtime cannot stop a
	// goroutine in it. A Cortex-A53 needs about 0.3 ms for this many bytes.
	maxPart = 1 << 16
	// lengthOffset is where the length of the message, in bits, starts in the last block.
	lengthOffset = md5.BlockSize - 8
	bitsPerByte  = 8

	errFIPS = "md5: use of MD5 is not allowed in FIPS 140-only mode"
)

// hasNEON is false only when SIMD_DISABLE turns the kernel off. The kernel itself uses no NEON.
var hasNEON = cpu.ARM64.NEON

// digest is a running MD5.
type digest struct {
	state [4]uint32
	// size counts the bytes written. The last size%md5.BlockSize of them wait at the start of buf
	// for the rest of their block.
	size uint64
	buf  [md5.BlockSize]byte
}

func newHash() hash.Hash {
	d := new(digest)
	d.Reset()
	return d
}

func (d *digest) Size() int      { return md5.Size }
func (d *digest) BlockSize() int { return md5.BlockSize }

func (d *digest) Reset() {
	d.state = [4]uint32{0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476}
	d.size = 0
}

func (d *digest) Write(p []byte) (int, error) {
	if fips140.Enforced() {
		return 0, errors.New(errFIPS)
	}
	n, held := len(p), int(d.size%md5.BlockSize)
	d.size += uint64(n)
	if held > 0 {
		c := copy(d.buf[held:], p)
		if held+c < md5.BlockSize {
			return n, nil
		}
		blocks(&d.state, d.buf[:])
		p = p[c:]
	}
	for len(p) >= md5.BlockSize {
		part := min(len(p), maxPart) &^ (md5.BlockSize - 1)
		blocks(&d.state, p[:part])
		p = p[part:]
	}
	copy(d.buf[:], p)
	return n, nil
}

// Sum pads a copy of the state, so that the caller can go on writing.
func (d *digest) Sum(b []byte) []byte {
	if fips140.Enforced() {
		panic(errFIPS)
	}
	state, last := d.state, d.buf
	held := d.size % md5.BlockSize
	last[held] = 0x80
	clear(last[held+1:])
	if held >= lengthOffset { // the length needs a block of its own
		blocks(&state, last[:])
		clear(last[:])
	}
	binary.LittleEndian.PutUint64(last[lengthOffset:], d.size*bitsPerByte)
	blocks(&state, last[:])
	b = slices.Grow(b, md5.Size)
	for _, v := range state {
		b = binary.LittleEndian.AppendUint32(b, v)
	}
	return b
}

// blocks adds the blocks of p to state. The length of p must be a multiple of md5.BlockSize, and
// not 0. The runtime can stop a long Write here, at the stack check that go:noinline keeps.
//
//go:noinline
func blocks(state *[4]uint32, p []byte) {
	if hasNEON {
		blocksAsm(state, p)
		return
	}
	blocksGo(state, p)
}

//go:noescape
func blocksAsm(state *[4]uint32, p []byte)

// sines are the constants T[1] to T[64] of RFC 1321, floor(2^32 * abs(sin(i))). The kernel also
// loads the entry behind them and does not use it.
var sines = [65]uint32{
	0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
	0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
	0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
	0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
	0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
	0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
	0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
	0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
}

// rotations has one line for each round.
var rotations = [4][4]int{{7, 12, 17, 22}, {5, 9, 14, 20}, {4, 11, 16, 23}, {6, 10, 15, 21}}

// blocksGo is the Go reference of blocksAsm. It runs when SIMD_DISABLE turns the kernel off.
//
//nolint:mnd // the numbers are those of RFC 1321
func blocksGo(state *[4]uint32, p []byte) {
	for ; len(p) >= md5.BlockSize; p = p[md5.BlockSize:] {
		a, b, c, d := state[0], state[1], state[2], state[3]
		for i := range 64 {
			f, word := b&c|^b&d, i
			switch i / 16 {
			case 1:
				f, word = b&d|c&^d, 5*i+1
			case 2:
				f, word = b^c^d, 3*i+5
			case 3:
				f, word = c^(b|^d), 7*i
			}
			a += f + sines[i] + binary.LittleEndian.Uint32(p[word%16*4:])
			a, b, c, d = d, b+bits.RotateLeft32(a, rotations[i/16][i%4]), b, c
		}
		state[0] += a
		state[1] += b
		state[2] += c
		state[3] += d
	}
}
