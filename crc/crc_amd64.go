//go:build amd64

package crc

import "github.com/tphakala/simd/cpu"

// minFoldBytes is the smallest input routed through the PCLMULQDQ fold. Below it
// the scalar slice-by-16 loop wins, because the fold pays a fixed scalar
// reduction over the 16 accumulator bytes regardless of input length. Tuned from
// the benchmarks.
const minFoldBytes = 64

// minWordFoldBytes is the smallest input that goes to foldWords instead. From here up
// foldWords beats the PCLMULQDQ fold at every length on an i7-1260P. Just below it the
// winner depends on the length.
const minWordFoldBytes = 896

// hasFoldISA reports whether every instruction crc16FoldBlocks uses is present,
// which is more than its name suggests. The kernel folds with PCLMULQDQ, but it
// also byte-swaps with PSHUFB (SSSE3) and moves the accumulator halves with
// PINSRQ/PEXTRQ (SSE4.1), and PCLMULQDQ implies neither: they are separate CPUID
// bits, exactly as FMA3 is separate from AVX (#201).
//
// No shipping part has PCLMULQDQ without SSE4.1 (Westmere onward, Bulldozer
// onward and Jaguar onward all carry both), so this is a latent mismatch rather
// than an observed fault. Stating the real requirement costs one CPUID read at
// init and removes the need to know that history to audit the guard. SSE4.1
// implies SSSE3, so testing it covers PSHUFB too.
var hasFoldISA = cpu.X86.PCLMULQDQ && cpu.X86.SSE41

// foldSupported reports whether the carry-less-multiply kernel is active.
func foldSupported() bool { return hasFoldISA }

// update16 gives a long p to foldWords. It folds every full block of a shorter one with
// PCLMULQDQ when that is available and p is long enough, and leaves the rest to the scalar
// path.
func update16(c uint16, p []byte) uint16 {
	if len(p) >= minWordFoldBytes {
		return foldWords(c, p)
	}
	if hasFoldISA && len(p) >= minFoldBytes {
		acc := foldStart(c, p)
		crc16FoldBlocks(&acc, p[blockBytes:])
		c, p = foldEnd(acc[0], acc[1]), p[len(p)&^(blockBytes-1):]
	}
	return update16Go(c, p)
}

//go:noescape
func crc16FoldBlocks(acc *[2]uint64, p []byte)
