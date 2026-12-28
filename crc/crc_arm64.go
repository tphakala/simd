//go:build arm64

package crc

import "github.com/tphakala/simd/cpu"

// minFoldBytes is the smallest input routed through the PMULL fold. Below it the
// scalar slice-by-16 loop wins, because the fold pays a fixed scalar reduction
// over the 16 accumulator bytes regardless of input length.
const minFoldBytes = 64

// minWordFoldBytes is the smallest input that goes to foldWords instead. From here up
// foldWords beats the PMULL fold at every length on a Cortex-A76. Without PMULL it would
// beat the table loop from fewer bytes.
const minWordFoldBytes = 512

var hasPMULL = cpu.ARM64.PMULL

// foldSupported reports whether the carry-less-multiply kernel is active.
func foldSupported() bool { return hasPMULL }

// update16 gives a long p to foldWords. It folds every full block of a shorter one with
// PMULL when that is available and p is long enough, and leaves the rest to the scalar path.
func update16(c uint16, p []byte) uint16 {
	if len(p) >= minWordFoldBytes {
		return foldWords(c, p)
	}
	if hasPMULL && len(p) >= minFoldBytes {
		acc := foldStart(c, p)
		crc16FoldBlocks(&acc, p[blockBytes:])
		c, p = foldEnd(acc[0], acc[1]), p[len(p)&^(blockBytes-1):]
	}
	return update16Go(c, p)
}

//go:noescape
func crc16FoldBlocks(acc *[2]uint64, p []byte)
