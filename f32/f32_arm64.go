//go:build arm64

package f32

import (
	"math"
	"unsafe"

	"github.com/tphakala/simd/cpu"
)

var (
	hasNEON = cpu.ARM64.NEON
)

func dotProduct(a, b []float32) float32 {
	if hasNEON && len(a) >= 4 {
		return dotProductNEON(a, b)
	}
	return dotProductGo(a, b)
}

func add(dst, a, b []float32) {
	if hasNEON && len(dst) >= 4 {
		addNEON(dst, a, b)
		return
	}
	addGo(dst, a, b)
}

func sub(dst, a, b []float32) {
	if hasNEON && len(dst) >= 4 {
		subNEON(dst, a, b)
		return
	}
	subGo(dst, a, b)
}

func mul(dst, a, b []float32) {
	if hasNEON && len(dst) >= 4 {
		mulNEON(dst, a, b)
		return
	}
	mulGo(dst, a, b)
}

func div(dst, a, b []float32) {
	if hasNEON && len(dst) >= 4 {
		divNEON(dst, a, b)
		return
	}
	divGo(dst, a, b)
}

func scale(dst, a []float32, s float32) {
	if hasNEON && len(dst) >= 4 {
		scaleNEON(dst, a, s)
		return
	}
	scaleGo(dst, a, s)
}

func addScalar(dst, a []float32, s float32) {
	if hasNEON && len(dst) >= 4 {
		addScalarNEON(dst, a, s)
		return
	}
	addScalarGo(dst, a, s)
}

func sum(a []float32) float32 {
	if hasNEON && len(a) >= 4 {
		return sumNEON(a)
	}
	return sumGo(a)
}

func min32(a []float32) float32 {
	if hasNEON && len(a) >= 4 {
		return minNEON(a)
	}
	return minGo(a)
}

func max32(a []float32) float32 {
	if hasNEON && len(a) >= 4 {
		return maxNEON(a)
	}
	return maxGo(a)
}

func maxAbs32(a []float32) float32 {
	if hasNEON && len(a) >= 4 {
		return maxAbsNEON(a)
	}
	return maxAbsGo(a)
}

func abs32(dst, a []float32) {
	if hasNEON && len(dst) >= 4 {
		absNEON(dst, a)
		return
	}
	absGo(dst, a)
}

func neg32(dst, a []float32) {
	if hasNEON && len(dst) >= 4 {
		negNEON(dst, a)
		return
	}
	negGo(dst, a)
}

func copySign32(dst, mag, sign []float32) {
	if hasNEON && len(dst) >= 4 {
		copySignNEON(dst, mag, sign)
		return
	}
	copySign32Go(dst, mag, sign)
}

func subFromScalar32(dst, a []float32, s float32) {
	// Compose using already-dispatched primitives: (s - a) == (-a) + s.
	// neg32 and addScalar each gate on hasNEON internally and fall back to pure
	// Go when NEON is unavailable, so no extra guard is needed here.
	neg32(dst, a)
	addScalar(dst, dst, s)
}

func fma32(dst, a, b, c []float32) {
	if hasNEON && len(dst) >= 4 {
		fmaNEON(dst, a, b, c)
		return
	}
	fmaGo(dst, a, b, c)
}

func affine32(dst, a []float32, alpha, beta float32) {
	if hasNEON && len(dst) >= 4 {
		affineNEON(dst, a, alpha, beta)
		return
	}
	affineGo(dst, a, alpha, beta)
}

//go:noescape
func affineNEON(dst, a []float32, alpha, beta float32)

func clamp32(dst, a []float32, minVal, maxVal float32) {
	if hasNEON && len(dst) >= 4 {
		clampNEON(dst, a, minVal, maxVal)
		return
	}
	clampGo(dst, a, minVal, maxVal)
}

func dotProductBatch32(results []float32, rows [][]float32, vec []float32) {
	vecLen := len(vec)
	if vecLen == 0 {
		for i := range rows {
			results[i] = 0
		}
		return
	}
	// The batch-of-4 kernel keeps the query vector resident across the group instead of
	// reloading it per row, and it makes one call for four rows.
	if hasNEON && len(rows) >= batchDotRows {
		if (len(rows)-batchDotRows)*vecLen > dotProductBatchMaxProducts {
			dotProductBatchLong(results, rows, vec)
			return
		}
		dotProductBatchKernel(results, rows, vec, vecLen)
		return
	}
	for i, row := range rows {
		n := min(len(row), vecLen)
		if n == 0 {
			results[i] = 0
			continue
		}
		results[i] = dotProduct(row[:n], vec[:n])
	}
}

// dotProductBatchKernel scores rows against vec in groups of four, keeping the
// query vector resident across each group via dotProduct4NEON instead of
// reloading it per row. Rows shorter than vecLen (and any tail past the last
// full group of four) fall back to the per-row dotProduct, so results stay
// anchored to the scalar contract regardless of row shape.
func dotProductBatchKernel(results []float32, rows [][]float32, vec []float32, vecLen int) {
	i := 0
	for i+3 < len(rows) {
		row0, row1, row2, row3 := rows[i], rows[i+1], rows[i+2], rows[i+3]
		if len(row0) >= vecLen && len(row1) >= vecLen && len(row2) >= vecLen && len(row3) >= vecLen {
			res := (*float32)(unsafe.Pointer(&results[i]))
			r0 := (*float32)(unsafe.Pointer(&row0[0]))
			r1 := (*float32)(unsafe.Pointer(&row1[0]))
			r2 := (*float32)(unsafe.Pointer(&row2[0]))
			r3 := (*float32)(unsafe.Pointer(&row3[0]))
			q := (*float32)(unsafe.Pointer(&vec[0]))
			dotProduct4NEON(res, r0, r1, r2, r3, q, vecLen)
			i += 4
			continue
		}
		for j := range 4 {
			row := rows[i+j]
			n := min(len(row), vecLen)
			if n == 0 {
				results[i+j] = 0
			} else {
				results[i+j] = dotProduct(row[:n], vec[:n])
			}
		}
		i += 4
	}
	for ; i < len(rows); i++ {
		row := rows[i]
		n := min(len(row), vecLen)
		if n == 0 {
			results[i] = 0
		} else {
			results[i] = dotProduct(row[:n], vec[:n])
		}
	}
}

func dotProductIndexed(dst, base, query []float32, rowIDs []uint32, dims int) bool {
	n := min(len(dst), len(rowIDs))
	if n == 0 {
		return false
	}
	if !hasNEON || !batchDotIndexedSIMDEligible(n, dims, len(query)) {
		dotProductIndexedFallback(dst[:n], base, query, rowIDs[:n], dims)
		return false
	}
	maxRow := fullRowMaxIndex(len(base), dims, dims)
	if maxRow < 0 {
		dotProductIndexedFallback(dst[:n], base, query, rowIDs[:n], dims)
		return false
	}

	queryFull := query[:dims]
	usedSIMD := false
	i := 0
	for ; i+batchDotRows-1 < n; i += batchDotRows {
		id0, id1, id2, id3 := rowIDs[i], rowIDs[i+1], rowIDs[i+2], rowIDs[i+3]
		if rowIDInFullRange(id0, maxRow) && rowIDInFullRange(id1, maxRow) && rowIDInFullRange(id2, maxRow) && rowIDInFullRange(id3, maxRow) {
			off0 := int(id0) * dims
			off1 := int(id1) * dims
			off2 := int(id2) * dims
			off3 := int(id3) * dims
			dotProduct4Batch(dst, i, base, off0, off1, off2, off3, queryFull, dims)
			usedSIMD = true
			continue
		}
		for j := range batchDotRows {
			dst[i+j] = dotProductIndexedTail(base, query, queryFull, rowIDs[i+j], dims, maxRow)
		}
	}
	for ; i < n; i++ {
		dst[i] = dotProductIndexedTail(base, query, queryFull, rowIDs[i], dims, maxRow)
	}
	return usedSIMD
}

func dotProductStrided(dst, base, query []float32, rowCount, dims, stride int) bool {
	if rowCount <= 0 || len(dst) == 0 {
		return false
	}
	n := min(len(dst), rowCount)
	if !hasNEON || !batchDotStridedSIMDEligible(n, dims, stride, len(query)) {
		dotProductStridedFallback(dst[:n], base, query, n, dims, stride)
		return false
	}
	maxRow := fullRowMaxIndex(len(base), dims, stride)
	if maxRow < 0 {
		dotProductStridedFallback(dst[:n], base, query, n, dims, stride)
		return false
	}

	queryFull := query[:dims]
	usedSIMD := false
	i := 0
	for ; i+batchDotRows-1 < n; i += batchDotRows {
		if i+batchDotRows-1 <= maxRow {
			off0 := i * stride
			off1 := off0 + stride
			off2 := off1 + stride
			off3 := off2 + stride
			dotProduct4Batch(dst, i, base, off0, off1, off2, off3, queryFull, dims)
			usedSIMD = true
			continue
		}
		for j := range batchDotRows {
			dst[i+j] = dotProductStridedTail(base, query, queryFull, i+j, dims, stride, maxRow)
		}
	}
	for ; i < n; i++ {
		dst[i] = dotProductStridedTail(base, query, queryFull, i, dims, stride, maxRow)
	}
	return usedSIMD
}

// dotProduct4Batch scores four full rows (base[off0..off3], each dims long)
// against query and writes the four results starting at dst[di], centralizing
// the unsafe pointer setup shared by the indexed and strided batch loops.
func dotProduct4Batch(dst []float32, di int, base []float32, off0, off1, off2, off3 int, query []float32, dims int) {
	results := (*float32)(unsafe.Pointer(&dst[di]))
	r0 := (*float32)(unsafe.Pointer(&base[off0]))
	r1 := (*float32)(unsafe.Pointer(&base[off1]))
	r2 := (*float32)(unsafe.Pointer(&base[off2]))
	r3 := (*float32)(unsafe.Pointer(&base[off3]))
	q := (*float32)(unsafe.Pointer(&query[0]))
	dotProduct4NEON(results, r0, r1, r2, r3, q, dims)
}

const (
	// convolveBlock is the number of outputs that convolveValidNEON and convolveValidMaxAbsNEON compute at
	// a time.
	convolveBlock = 8

	// convolveSingles is the largest rest behind the blocks that is faster one output at a time than with
	// one more block. convolveValidMaxAbsNEON has the same limit.
	convolveSingles = 2
)

// convolveInBlocks returns how many of n outputs convolveValidNEON computes: all of them, or all but the last 1
// to 7.
func convolveInBlocks(n int) int {
	if n > convolveBlock && n%convolveBlock > convolveSingles {
		return n
	}
	return n &^ (convolveBlock - 1)
}

// convolveValid32 gives every output the bits of dotProduct of its window, however long dst is. Only the
// bits of a NaN can differ, for a filter of fewer than 4 taps: dotProduct computes that in Go, where the
// compiler chooses the factor whose NaN a product keeps. The caller guarantees that dst is not empty.
func convolveValid32(dst, signal, kernel []float32) {
	if !hasNEON {
		convolveValid32Go(dst, signal, kernel)
		return
	}
	if len(dst)*len(kernel) > convolveMaxProducts {
		convolveValidLong(dst, signal, kernel)
		return
	}
	n := convolveInBlocks(len(dst))
	if n == len(dst) {
		convolveValidNEON(dst, signal, kernel)
		return
	}
	if n > 0 {
		convolveValidNEON(dst[:n], signal, kernel)
	}
	// The outputs that are left. With factor 1 and phase 0 the decimating kernel is valid convolution, and
	// one call of it computes all of them.
	convolveDecimateNEON(dst[n:], signal[n:], kernel, 1, 0)
}

// convolveValidLong computes a call with more than convolveMaxProducts products: the blocks in parts, each
// through a function with a stack check, then the outputs that are left.
func convolveValidLong(dst, signal, kernel []float32) {
	part := max(convolveMaxProducts/(convolveBlock*len(kernel)), 1) * convolveBlock
	n := convolveInBlocks(len(dst))
	for i := 0; i < n; i += part {
		i = min(i, n-convolveBlock) // with fewer than 8 outputs, the last part starts in the one before it
		convolveValidPart(dst[i:min(i+part, n)], signal[i:], kernel)
	}
	convolveDecimateLong(dst[n:], signal[n:], kernel, 1, 0)
}

// convolveValidPart has a stack check, where the runtime can stop the goroutine. It calls the kernel
// and not convolveValid32: one block can have more than convolveMaxProducts products.
//
//go:noinline
func convolveValidPart(dst, signal, kernel []float32) {
	convolveValidNEON(dst, signal, kernel)
}

func convolveDecimate32(dst, signal, kernel []float32, factor, phase int) {
	if hasNEON {
		convolveDecimateNEON(dst, signal, kernel, factor, phase)
		return
	}
	convolveDecimate32Go(dst, signal, kernel, factor, phase)
}

func convolveValidMaxAbs32(signal, kernel []float32) float32 {
	if (len(signal)-len(kernel))*len(kernel) > convolveMaxProducts {
		if hasNEON {
			return convolveValidMaxAbsBlocks(signal, kernel)
		}
		return convolveValidMaxAbsLong(signal, kernel)
	}
	if hasNEON {
		return convolveValidMaxAbsNEON(signal, kernel)
	}
	return convolveValidMaxAbsGo(signal, kernel)
}

// convolveValidMaxAbsBlocks is convolveValidMaxAbsLong for the NEON kernel, which works in blocks of 8
// outputs. It treats a part that is NaN in the same way.
func convolveValidMaxAbsBlocks(signal, kernel []float32) float32 {
	outputs := len(signal) - len(kernel) + 1
	part := max(convolveMaxProducts/(convolveBlock*len(kernel)), 1) * convolveBlock
	single := max(convolveMaxProducts/len(kernel), 1)
	m := float32(math.NaN()) // any part replaces it
	for i := 0; i < outputs; {
		n := min(outputs-i, part)
		if n < convolveBlock {
			n = min(n, single) // the kernel passes over the filter once per output here, not once per block
		}
		pm := convolveValidMaxAbsBlocksPart(signal[i:i+n+len(kernel)-1], kernel)
		if pm > m || m != m { // m != m is true for NaN
			m = pm
		}
		i += n
	}
	return m
}

// convolveValidMaxAbsBlocksPart has a stack check, where the runtime can stop the goroutine. It calls the
// kernel and not convolveValidMaxAbs32: one block can have more than convolveMaxProducts products.
//
//go:noinline
func convolveValidMaxAbsBlocksPart(signal, kernel []float32) float32 {
	return convolveValidMaxAbsNEON(signal, kernel)
}

//go:noescape
func convolveValidNEON(dst, signal, kernel []float32)

//go:noescape
func convolveValidMaxAbsNEON(signal, kernel []float32) float32

//go:noescape
func convolveDecimateNEON(dst, signal, kernel []float32, factor, phase int)

func accumulateAdd32(dst, src []float32) {
	// AccumulateAdd is dst += src, use add with dst as both operands
	if hasNEON && len(dst) >= 4 {
		addNEON(dst, dst, src)
		return
	}
	accumulateAdd32Go(dst, src)
}

//go:noescape
func dotProductNEON(a, b []float32) float32

//go:noescape
func dotProduct4NEON(results, row0, row1, row2, row3, vec *float32, n int)

//go:noescape
func addNEON(dst, a, b []float32)

//go:noescape
func subNEON(dst, a, b []float32)

//go:noescape
func mulNEON(dst, a, b []float32)

//go:noescape
func divNEON(dst, a, b []float32)

//go:noescape
func scaleNEON(dst, a []float32, s float32)

//go:noescape
func addScalarNEON(dst, a []float32, s float32)

//go:noescape
func sumNEON(a []float32) float32

//go:noescape
func minNEON(a []float32) float32

//go:noescape
func maxNEON(a []float32) float32

//go:noescape
func maxAbsNEON(a []float32) float32

//go:noescape
func absNEON(dst, a []float32)

//go:noescape
func negNEON(dst, a []float32)

//go:noescape
func copySignNEON(dst, mag, sign []float32)

//go:noescape
func fmaNEON(dst, a, b, c []float32)

//go:noescape
func clampNEON(dst, a []float32, minVal, maxVal float32)

func interleave2_32(dst, a, b []float32) {
	if hasNEON && len(a) >= 4 {
		interleave2NEON(dst, a, b)
		return
	}
	interleave2Go(dst, a, b)
}

func deinterleave2_32(a, b, src []float32) {
	if hasNEON && len(a) >= 4 {
		deinterleave2NEON(a, b, src)
		return
	}
	deinterleave2Go(a, b, src)
}

// interleaveN32 interleaves nc = len(srcs) planar streams into dst. N == 2
// reuses the existing Interleave2 NEON; N in {3,4} use the NEON ST3/ST4
// structured stores (added incrementally); the rest fall back to generic Go.
// Stream counts with dedicated ARM64 NEON interleave/deinterleave kernels (the
// 2-stream path reuses interleave2Channels). neonInterleaveBlock is the NEON
// structured load/store block size in frames (4 float32 per .4S register).
const (
	interleave3Streams  = 3
	interleave4Streams  = 4
	interleave6Streams  = 6
	interleave8Streams  = 8
	neonInterleaveBlock = 4
)

func interleaveN32(dst []float32, srcs [][]float32, n int) {
	switch len(srcs) {
	case interleave2Channels:
		interleave2_32(dst[:n*interleave2Channels], srcs[0][:n], srcs[1][:n])
	case interleave3Streams:
		if hasNEON && n >= neonInterleaveBlock {
			interleave3NEON(dst, srcs[0], srcs[1], srcs[2], n)
			return
		}
		interleaveNGo(dst, srcs, n)
	case interleave4Streams:
		if hasNEON && n >= neonInterleaveBlock {
			interleave4NEON(dst, srcs[0], srcs[1], srcs[2], srcs[3], n)
			return
		}
		interleaveNGo(dst, srcs, n)
	case interleave6Streams:
		if hasNEON && n >= neonInterleaveBlock {
			interleave6NEON(dst, srcs[0], srcs[1], srcs[2], srcs[3], srcs[4], srcs[5], n)
			return
		}
		interleaveNGo(dst, srcs, n)
	case interleave8Streams:
		if hasNEON && n >= neonInterleaveBlock {
			interleave8NEON(dst, srcs[0], srcs[1], srcs[2], srcs[3], srcs[4], srcs[5], srcs[6], srcs[7], n)
			return
		}
		interleaveNGo(dst, srcs, n)
	default:
		interleaveNGo(dst, srcs, n)
	}
}

// deinterleaveN32 splits src into nc = len(dsts) planar streams. N == 2 reuses
// the existing Deinterleave2 NEON; N in {3,4} use the NEON LD3/LD4 structured
// loads (added incrementally); the rest fall back to generic Go.
func deinterleaveN32(dsts [][]float32, src []float32, n int) {
	switch len(dsts) {
	case interleave2Channels:
		deinterleave2_32(dsts[0][:n], dsts[1][:n], src[:n*interleave2Channels])
	case interleave3Streams:
		if hasNEON && n >= neonInterleaveBlock {
			deinterleave3NEON(dsts[0], dsts[1], dsts[2], src, n)
			return
		}
		deinterleaveNGo(dsts, src, n)
	case interleave4Streams:
		if hasNEON && n >= neonInterleaveBlock {
			deinterleave4NEON(dsts[0], dsts[1], dsts[2], dsts[3], src, n)
			return
		}
		deinterleaveNGo(dsts, src, n)
	case interleave6Streams:
		if hasNEON && n >= neonInterleaveBlock {
			deinterleave6NEON(dsts[0], dsts[1], dsts[2], dsts[3], dsts[4], dsts[5], src, n)
			return
		}
		deinterleaveNGo(dsts, src, n)
	case interleave8Streams:
		if hasNEON && n >= neonInterleaveBlock {
			deinterleave8NEON(dsts[0], dsts[1], dsts[2], dsts[3], dsts[4], dsts[5], dsts[6], dsts[7], src, n)
			return
		}
		deinterleaveNGo(dsts, src, n)
	default:
		deinterleaveNGo(dsts, src, n)
	}
}

func convolveValidMulti32(dsts [][]float32, signal []float32, kernels [][]float32, n, _ int) {
	// Kernel-major loop order: each kernel stays hot in cache for entire signal pass
	for k, kernel := range kernels {
		convolveValid32(dsts[k][:n], signal, kernel)
	}
}

//go:noescape
func interleave2NEON(dst, a, b []float32)

//go:noescape
func deinterleave2NEON(a, b, src []float32)

//go:noescape
func interleave3NEON(dst, s0, s1, s2 []float32, n int)

//go:noescape
func deinterleave3NEON(d0, d1, d2, src []float32, n int)

//go:noescape
func interleave4NEON(dst, s0, s1, s2, s3 []float32, n int)

//go:noescape
func deinterleave4NEON(d0, d1, d2, d3, src []float32, n int)

//go:noescape
func interleave6NEON(dst, s0, s1, s2, s3, s4, s5 []float32, n int)

//go:noescape
func deinterleave6NEON(d0, d1, d2, d3, d4, d5, src []float32, n int)

//go:noescape
func interleave8NEON(dst, s0, s1, s2, s3, s4, s5, s6, s7 []float32, n int)

//go:noescape
func deinterleave8NEON(d0, d1, d2, d3, d4, d5, d6, d7, src []float32, n int)

func sqrt32(dst, a []float32) {
	if hasNEON && len(dst) >= 4 {
		sqrtNEON(dst, a)
		return
	}
	sqrt32Go(dst, a)
}

func absPow34_32(dst, src []float32) {
	if hasNEON && len(dst) >= 4 {
		absPow34NEON(dst, src)
		return
	}
	absPow34Go(dst, src)
}

func round32(dst, src []float32) {
	if hasNEON && len(dst) >= 4 {
		roundNEON(dst, src)
		return
	}
	round32Go(dst, src)
}

func reciprocal32(dst, a []float32) {
	if hasNEON && len(dst) >= 4 {
		reciprocalNEON(dst, a)
		return
	}
	reciprocal32Go(dst, a)
}

func minIdx32(a []float32) int {
	return minIdxGo(a)
}

func maxIdx32(a []float32) int {
	return maxIdxGo(a)
}

// minIdxOfSumRows32 runs the sliding-window shapes (slide +1 and -1) through the
// NEON kernels in blocks of 8 and 4 rows, and leftover rows as minIdxOverlap
// describes. Other slides, fewer than 4 rows and disabled NEON take the Go
// reference. All paths are bit-identical (see minIdxOfSumRows4NEON).
func minIdxOfSumRows32(vals []float32, idxs []int32, node, a, k []float32, base, slide int, limit, sentinel float32) {
	if m := len(vals); hasNEON && m >= minIdxRows4 && (slide == 1 || slide == -1) {
		rev := 0
		if slide < 0 {
			rev = 1
		}
		r := 0
		for ; m-r >= minIdxRows8; r += minIdxRows8 {
			minIdxOfSumRows8NEON(&vals[r], &idxs[r], &a[0], len(a), &k[minIdxBlockOff(base, slide, r, minIdxRows8)], rev, nodePtr(node, r), limit, sentinel)
		}
		if m-r >= minIdxOverlap {
			if m-r > minIdxRows8/2 && m >= minIdxRows8 && !valsAliasNode(vals, node) {
				r = m - minIdxRows8
				minIdxOfSumRows8NEON(&vals[r], &idxs[r], &a[0], len(a), &k[minIdxBlockOff(base, slide, r, minIdxRows8)], rev, nodePtr(node, r), limit, sentinel)
				return
			}
			for m-r >= minIdxRows4 || m-r >= minIdxOverlap && !valsAliasNode(vals, node) {
				r = min(r, m-minIdxRows4)
				minIdxOfSumRows4NEON(&vals[r], &idxs[r], &a[0], len(a), &k[minIdxBlockOff(base, slide, r, minIdxRows4)], rev, nodePtr(node, r), limit, sentinel)
				r += minIdxRows4
			}
		}
		if r < m {
			minIdxOfSumRowsScalar(vals[r:], idxs[r:], nodeRows(node, r, m-r), a, k, base+r*slide, slide, limit, sentinel)
		}
		return
	}
	minIdxOfSumRowsScalar(vals, idxs, node, a, k, base, slide, limit, sentinel)
}

//go:noescape
func minIdxOfSumRows8NEON(vals *float32, idxs *int32, a *float32, n int, k *float32, rev int, node *float32, limit, sentinel float32)

//go:noescape
func minIdxOfSumRows4NEON(vals *float32, idxs *int32, a *float32, n int, k *float32, rev int, node *float32, limit, sentinel float32)

func addScaled32(dst []float32, alpha float32, s []float32) {
	if hasNEON && len(dst) >= 4 {
		addScaledNEON(dst, alpha, s)
		return
	}
	addScaledGo(dst, alpha, s)
}

func cumulativeSum32(dst, a []float32) {
	cumulativeSum32Go(dst, a)
}

//go:noescape
func sqrtNEON(dst, a []float32)

//go:noescape
func absPow34NEON(dst, src []float32)

//go:noescape
func roundNEON(dst, src []float32)

//go:noescape
func reciprocalNEON(dst, a []float32)

//go:noescape
func addScaledNEON(dst []float32, alpha float32, s []float32)

func variance32(a []float32, mean float32) float32 {
	if hasNEON && len(a) >= 4 {
		return varianceNEON32(a, mean)
	}
	return variance32Go(a, mean)
}

func euclideanDistance32(a, b []float32) float32 {
	if hasNEON && len(a) >= 4 {
		return euclideanDistanceNEON32(a, b)
	}
	return euclideanDistance32Go(a, b)
}

//go:noescape
func varianceNEON32(a []float32, mean float32) float32

//go:noescape
func euclideanDistanceNEON32(a, b []float32) float32

func cubicInterpDot32(hist, a, b, c, d []float32, x float32) float32 {
	if hasNEON && len(hist) >= 4 {
		return cubicInterpDotNEON(hist, a, b, c, d, x)
	}
	return cubicInterpDotGo(hist, a, b, c, d, x)
}

//go:noescape
func cubicInterpDotNEON(hist, a, b, c, d []float32, x float32) float32

func sigmoid32(dst, src []float32) {
	// Assumes len(src) >= len(dst); caller ensures this via public API
	if hasNEON {
		sigmoidNEON(dst, src)
		return
	}
	sigmoid32Go(dst, src)
}

//go:noescape
func sigmoidNEON(dst, src []float32)

func relu32(dst, src []float32) {
	// Assumes len(src) >= len(dst); caller ensures this via public API
	if hasNEON && len(dst) >= 4 {
		reluNEON(dst, src)
		return
	}
	relu32Go(dst, src)
}

//go:noescape
func reluNEON(dst, src []float32)

func clampScale32(dst, src []float32, minVal, maxVal, scale float32) {
	// Assumes len(src) >= len(dst); caller ensures this via public API
	if hasNEON && len(dst) >= 4 {
		clampScaleNEON(dst, src, minVal, maxVal, scale)
		return
	}
	clampScale32Go(dst, src, minVal, maxVal, scale)
}

//go:noescape
func clampScaleNEON(dst, src []float32, minVal, maxVal, scale float32)

func tanh32(dst, src []float32) {
	// Assumes len(src) >= len(dst); caller ensures this via public API
	if hasNEON {
		tanhNEON(dst, src)
		return
	}
	tanh32Go(dst, src)
}

//go:noescape
func tanhNEON(dst, src []float32)

func exp32(dst, src []float32) {
	// Assumes len(src) >= len(dst); caller ensures this via public API
	if hasNEON {
		expNEON(dst, src)
		return
	}
	exp32Go(dst, src)
}

//go:noescape
func expNEON(dst, src []float32)

func log32(dst, src []float32) {
	// Assumes len(src) >= len(dst); caller ensures this via public API
	if hasNEON {
		logNEON32(dst, src, logLn2Hi32, logLn2Lo32, 1.0)
		return
	}
	logGo(dst, src)
}

func log2_32(dst, src []float32) {
	// log2(x) = e + ln(m)*log2(e): the e term is exact, so no hi/lo split is
	// needed and exact powers of two come out exact.
	if hasNEON {
		logNEON32(dst, src, 1.0, 0.0, logLog2E32)
		return
	}
	log2Go(dst, src)
}

func log10_32(dst, src []float32) {
	if hasNEON {
		logNEON32(dst, src, logL102Hi32, logL102Lo32, logLog10E32)
		return
	}
	log10Go(dst, src)
}

func log10FlooredAffine32(dst, src []float32, floor, alpha, beta float32) {
	if hasNEON {
		log10FlooredAffineFast32(dst, src, floor, alpha, beta)
		return
	}
	log10FlooredAffineGo(dst, src, floor, alpha, beta)
}

// log10FlooredAffineSIMD32 names the kernel for the code shared with the other architecture.
func log10FlooredAffineSIMD32(dst, src []float32, floor, alpha, beta, k1hi, k1lo, k2 float32) {
	log10FlooredAffineNEON(dst, src, floor, alpha, beta, k1hi, k1lo, k2)
}

//go:noescape
func log10FlooredAffineNEON(dst, src []float32, floor, alpha, beta, k1hi, k1lo, k2 float32)

// logSIMDOK32 reports whether the pow kernels can run.
func logSIMDOK32() bool {
	return hasNEON
}

// powScanMin is the number of elements that posFiniteNEON and allFiniteNEON need.
const powScanMin = 4

// The names of the kernels for the code in log_dispatch.go.
func powSIMD32(dst, src []float32, exp float32) { powNEON32(dst, src, exp) }
func powElemSIMD32(dst, base, exp []float32)    { powElemNEON32(dst, base, exp) }
func posFiniteSIMD32(a []float32) bool          { return posFiniteNEON(a) }
func allFiniteSIMD32(a []float32) bool          { return allFiniteNEON(a) }

//go:noescape
func logNEON32(dst, src []float32, k1hi, k1lo, k2 float32)

//go:noescape
func posFiniteNEON(a []float32) bool

//go:noescape
func allFiniteNEON(a []float32) bool

//go:noescape
func powNEON32(dst, src []float32, exp float32)

//go:noescape
func powElemNEON32(dst, base, exp []float32)

func expE1_32(dst, src []float32) {
	// Assumes len(src) >= len(dst); caller ensures this via public API
	switch {
	case hasNEON && len(dst) >= 4:
		expE1NEON(dst, src)
	case hasNEON && len(dst) > 1: // too short for the kernel, so the values go through it in a block of their own
		var block [4]float32
		copy(block[:], src)
		expE1NEON(block[:], block[:])
		copy(dst, block[:])
	default: // one element too, for which the Go loop is faster
		expE1Go(dst, src)
	}
}

//go:noescape
func expE1NEON(dst, src []float32)

func int32ToFloat32Scale(dst []float32, src []int32, scale float32) {
	if hasNEON && len(dst) >= 4 {
		int32ToFloat32ScaleNEON(dst, src, scale)
		return
	}
	int32ToFloat32ScaleGo(dst, src, scale)
}

//go:noescape
func int32ToFloat32ScaleNEON(dst []float32, src []int32, scale float32)

func int32ToFloat32ScaleAdd(dst, a []float32, src []int32, scale float32) {
	// NEON keeps the multiply and add separate (FMUL then FADD, two roundings) so it
	// stays bit-identical to the Go reference and the two-pass composition. See #248.
	if hasNEON && len(dst) >= 4 {
		int32ToFloat32ScaleAddNEON(dst, a, src, scale)
		return
	}
	int32ToFloat32ScaleAddGo(dst, a, src, scale)
}

//go:noescape
func int32ToFloat32ScaleAddNEON(dst, a []float32, src []int32, scale float32)

func pairSumScaleAdd(dst, acc, a, b []float32, c float32) {
	// NEON keeps the sum, product and accumulate as three separate roundings (FADD,
	// FMUL, FADD), see the #156 contract. Direct branch to a noescape kernel.
	if hasNEON && len(dst) >= 4 {
		pairSumScaleAddNEON(dst, acc, a, b, c)
		return
	}
	pairSumScaleAddGo(dst, acc, a, b, c)
}

//go:noescape
func pairSumScaleAddNEON(dst, acc, a, b []float32, c float32)

func int16ToFloat32Scale(dst []float32, src []int16, scale float32) {
	if hasNEON && len(dst) >= 4 {
		int16ToFloat32ScaleNEON(dst, src, scale)
		return
	}
	int16ToFloat32ScaleGo(dst, src, scale)
}

//go:noescape
func int16ToFloat32ScaleNEON(dst []float32, src []int16, scale float32)

func float32ToInt16Scale(dst []int16, src []float32, scale float32) {
	if hasNEON && len(dst) >= 4 {
		float32ToInt16ScaleNEON(dst, src, scale)
		return
	}
	float32ToInt16ScaleGo(dst, src, scale)
}

//go:noescape
func float32ToInt16ScaleNEON(dst []int16, src []float32, scale float32)

func float32ToInt32ScaleClamp(dst []int32, src []float32, scale, offset, minV, maxV float32) {
	if hasNEON && len(dst) >= 4 {
		float32ToInt32ScaleClampNEON(dst, src, scale, offset, minV, maxV)
		return
	}
	float32ToInt32ScaleClampGo(dst, src, scale, offset, minV, maxV)
}

func float32ToInt32ScaleClampSigned(dst []int32, mag, sign []float32, scale, offset, minV, maxV float32) {
	if hasNEON && len(dst) >= 4 {
		float32ToInt32ScaleClampSignedNEON(dst, mag, sign, scale, offset, minV, maxV)
		return
	}
	float32ToInt32ScaleClampSignedGo(dst, mag, sign, scale, offset, minV, maxV)
}

//go:noescape
func float32ToInt32ScaleClampSignedNEON(dst []int32, mag, sign []float32, scale, offset, minV, maxV float32)

//go:noescape
func float32ToInt32ScaleClampNEON(dst []int32, src []float32, scale, offset, minV, maxV float32)

// bucketBlock is the 16-lane block of float32ToUint8BucketNEON; shorter inputs
// use the Go path.
const bucketBlock = 16

func float32ToUint8Bucket(dst []uint8, src []float32, scale, offset, hi float32) {
	if hasNEON && len(dst) >= bucketBlock {
		float32ToUint8BucketNEON(dst, src, scale, offset, hi)
		return
	}
	float32ToUint8BucketGo(dst, src, scale, offset, hi)
}

//go:noescape
func float32ToUint8BucketNEON(dst []uint8, src []float32, scale, offset, hi float32)

// ============================================================================
// SPLIT-FORMAT COMPLEX OPERATIONS
// ============================================================================

func mulComplex32(dstRe, dstIm, aRe, aIm, bRe, bIm []float32) {
	if hasNEON && len(dstRe) >= 4 {
		mulComplexNEON(dstRe, dstIm, aRe, aIm, bRe, bIm)
		return
	}
	mulComplex32Go(dstRe, dstIm, aRe, aIm, bRe, bIm)
}

func mulConjComplex32(dstRe, dstIm, aRe, aIm, bRe, bIm []float32) {
	if hasNEON && len(dstRe) >= 4 {
		mulConjComplexNEON(dstRe, dstIm, aRe, aIm, bRe, bIm)
		return
	}
	mulConjComplex32Go(dstRe, dstIm, aRe, aIm, bRe, bIm)
}

func absSqComplex32(dst, aRe, aIm []float32) {
	if hasNEON && len(dst) >= 4 {
		absSqComplexNEON(dst, aRe, aIm)
		return
	}
	absSqComplex32Go(dst, aRe, aIm)
}

func butterflyComplex32(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm []float32) {
	if hasNEON && len(upperRe) >= 4 {
		butterflyComplexNEON(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm)
		return
	}
	butterflyComplex32Go(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm)
}

func butterflyComplexStage32(re, im []float32, span, blocks int, twRe, twIm []float32) {
	// butterflyComplexStageNEON is correct for every span: across j when span
	// fills a 4-wide vector, across blocks for span 1 and 2 (both below the
	// float32 lane count). span 3 fills neither axis and runs entirely in the
	// kernel's scalar tail, which still beats the Go fallback's call per block.
	// One 4-wide iteration needs 4 lanes, so anything below 4 total butterflies
	// falls to Go.
	if hasNEON && blocks*span >= 4 {
		butterflyComplexStageNEON(re, im, span, blocks, twRe, twIm)
		return
	}
	butterflyComplexStage32Go(re, im, span, blocks, twRe, twIm)
}

func butterflyComplexStage4x32(re, im []float32, span, blocks int,
	tw1Re, tw1Im, tw2Re, tw2Im, tw3Re, tw3Im []float32) {
	// butterflyComplexStage4NEON vectorizes across j for span >= 2 (4-wide .4S, span
	// 4 filling it exactly, spans 2 and 3 running the scalar tail) and across blocks
	// for span 1. One 4-wide iteration needs 4 lanes, so anything below 4 total
	// radix-4 groups falls to Go.
	if hasNEON && blocks*span >= 4 {
		butterflyComplexStage4NEON(re, im, span, blocks, tw1Re, tw1Im, tw2Re, tw2Im, tw3Re, tw3Im)
		return
	}
	butterflyComplexStage4x32Go(re, im, span, blocks, tw1Re, tw1Im, tw2Re, tw2Im, tw3Re, tw3Im)
}

// realFFTBlock is the number of bins that a realFFTUnpackNEON or realFFTPowerNEON pass writes.
const realFFTBlock = 4

// realFFTUnpack32 writes bins 1 to len(outRe)-1 of the n-1 interior bins; n is the length
// of z, and outRe and outIm have the same length, at most n. The vector kernel writes whole
// blocks, so with n above realFFTBlock that length has to be at least realFFTBlock+1.
func realFFTUnpack32(outRe, outIm, zRe, zIm, twRe, twIm []float32, n int) {
	if hasNEON && n > realFFTBlock {
		realFFTUnpackNEON(outRe, outIm, zRe, zIm, twRe, twIm, n)
		return
	}
	realFFTUnpack32Go(outRe, outIm, zRe, zIm, twRe, twIm, n)
}

// realFFTPower32 is realFFTUnpack32 for the power: the same rules hold for dst.
func realFFTPower32(dst, zRe, zIm, twRe, twIm []float32, n int) {
	if hasNEON && n > realFFTBlock {
		realFFTPowerNEON(dst, zRe, zIm, twRe, twIm, n)
		return
	}
	realFFTPower32Go(dst, zRe, zIm, twRe, twIm, n)
}

//go:noescape
func mulComplexNEON(dstRe, dstIm, aRe, aIm, bRe, bIm []float32)

//go:noescape
func mulConjComplexNEON(dstRe, dstIm, aRe, aIm, bRe, bIm []float32)

//go:noescape
func absSqComplexNEON(dst, aRe, aIm []float32)

//go:noescape
func butterflyComplexNEON(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm []float32)

// Callers MUST satisfy len(re) == len(im) == 2*span*blocks and
// len(twRe) == len(twIm) >= span, with span >= 1 and blocks >= 1. Every address
// the kernel forms is derived from span and blocks, never from the slice headers,
// so a violated precondition reads and writes out of bounds silently rather than
// panicking the way the Go fallback would. ButterflyComplexStage establishes it.
//
//go:noescape
func butterflyComplexStageNEON(re, im []float32, span, blocks int, twRe, twIm []float32)

// ButterflyComplexStage4 assembly function declaration.
//
// Callers MUST satisfy len(re) == len(im) == 4*span*blocks and
// len(tw1Re) == len(tw1Im) == len(tw2Re) == len(tw2Im) == len(tw3Re) ==
// len(tw3Im) >= span, with span >= 1 and blocks >= 1. Every address the kernel
// forms is derived from span and blocks, never from the slice headers, so a
// violated precondition reads and writes out of bounds silently rather than
// panicking the way the Go fallback would. ButterflyComplexStage4 establishes it.
//
//go:noescape
func butterflyComplexStage4NEON(re, im []float32, span, blocks int, tw1Re, tw1Im, tw2Re, tw2Im, tw3Re, tw3Im []float32)

//go:noescape
func realFFTUnpackNEON(outRe, outIm, zRe, zIm, twRe, twIm []float32, n int)

//go:noescape
func realFFTPowerNEON(dst, zRe, zIm, twRe, twIm []float32, n int)

func reverse32(dst, src []float32) {
	if hasNEON && len(dst) >= 4 {
		reverseNEON(dst, src)
		return
	}
	reverse32Go(dst, src)
}

func addSub32(sumDst, diffDst, a, b []float32) {
	if hasNEON && len(sumDst) >= 4 {
		addSubNEON(sumDst, diffDst, a, b)
		return
	}
	addSub32Go(sumDst, diffDst, a, b)
}

//go:noescape
func reverseNEON(dst, src []float32)

//go:noescape
func addSubNEON(sumDst, diffDst, a, b []float32)

// ============================================================================
// BIQUAD CASCADE
// ============================================================================

//go:noescape
func biquadCascade4NEON(dst, src []float32, co, st *float32, sel *uint32, sections int)

//go:noescape
func biquadCascade8NEON(dst, src []float32, co, st *float32, sel *uint32, sections int)

//go:noescape
func biquadCascadePair4NEON(dst0, dst1, src0, src1 []float32, co, st *float32, sel *uint32, sections int)

// biquadKernelLanes is the widest pass the host runs on a kernel, or 0.
func biquadKernelLanes() int {
	if hasNEON {
		return biquadMaxLanes
	}
	return 0
}

func biquadCascade32(dst, src, coeffs, state []float32) {
	biquadCascadeBlocks(dst, src, coeffs, state, biquadKernelLanes(), biquadMinWork)
}

// biquadCascadeBlocks runs the cascade in passes of up to lanes sections: the
// first pass reads src, later ones run in place over dst. lanes is 8 (the
// 8-section kernel, and the 4-section one for blocks of up to 4), 4 (only the
// 4-section kernel), or 0 (no kernel: the whole cascade runs in Go). A block
// takes a kernel only when hasNEON and biquadKernelOK hold for it, otherwise
// the Go path.
// len(dst) == len(src) >= 1 is the caller's contract.
// A long call comes back in parts, see biquadCascadeLong.
func biquadCascadeBlocks(dst, src, coeffs, state []float32, lanes, minWork int) {
	if lanes <= 0 {
		biquadCascadeGo(dst, src, coeffs, state)
		return
	}
	n := len(dst)
	sections := len(coeffs) / biquadCoeffs
	if n >= 2*biquadPart {
		biquadCascadeLong(dst, src, coeffs, state, lanes, minWork)
		return
	}
	for s := 0; s < sections; s += lanes {
		b := min(lanes, sections-s)
		in := src
		if s > 0 {
			in = dst
		}
		co := coeffs[biquadCoeffs*s : biquadCoeffs*(s+b)]
		st := state[biquadStateLen*s : biquadStateLen*(s+b)]
		switch {
		case b > biquadNarrowLanes && hasNEON && biquadKernelOK(n, b, minWork):
			var l biquadLanes
			l.pack(co, st, neonSelector(b))
			biquadCascade8NEON(dst, in, &l.co[0], &l.st[0], &l.sel[0], b)
			l.unpack(st)
		case b <= biquadNarrowLanes && hasNEON && biquadKernelOK(n, b, minWork):
			var l biquadLanes
			l.pack(co, st, neonSelector(b))
			biquadCascade4NEON(dst, in, &l.co[0], &l.st[0], &l.sel[0], b)
			l.unpack(st)
		default:
			// No pack or unpack here: the Go path works on the caller's state.
			biquadCascadeGo(dst, in, co, st)
		}
	}
}

// neonSelector is the TBL byte-index word that moves lane (sections-1)%4 of a Q
// register to lane 0: bytes 4L, 4L+1, 4L+2, 4L+3 with L = (sections-1)%4.
func neonSelector(sections int) uint32 {
	const laneWidth = 4
	return neonLaneBytes((sections - 1) % laneWidth)
}

// neonLaneBytes is the TBL byte-index word that moves lane of a Q register to
// lane 0: bytes 4*lane to 4*lane+3.
func neonLaneBytes(lane int) uint32 {
	const (
		bytes0123 = 0x03020100
		fourEach  = 0x04040404
	)
	return bytes0123 + fourEach*uint32(lane)
}

// biquadPairSel returns the TBL byte-index words that move the last section's
// lanes for channels 0 and 1 (lanes L and L+1, L = 2*(sections-1)) to lanes 0
// and 1.
func biquadPairSel(sections int) (sel0, sel1 uint32) {
	lane := biquadPairChannels * (sections - 1)
	return neonLaneBytes(lane), neonLaneBytes(lane + 1)
}

// biquadCascadePair runs channels c and c+1 of a cascade of at most
// biquadPairSections sections. When both channels have a common length m that
// biquadKernelOK accepts at pairMinWork, the pair kernel filters the first m
// samples of each; the remainder of the longer channel, or both whole channels
// when there is no kernel run, then go through biquadCascadeChannel from the
// written-back state, which gives the bits of one uninterrupted call (NaN bit
// patterns aside).
func biquadCascadePair(dst, src [][]float32, coeffs []float32, state [][]float32, c, lanes, minWork, pairMinWork int) {
	d0, d1, s0, s1 := dst[c], dst[c+1], src[c], src[c+1]
	n0, n1 := min(len(d0), len(s0)), min(len(d1), len(s1))
	m := min(n0, n1)
	sections := len(coeffs) / biquadCoeffs
	if sections <= biquadPairSections && hasNEON && biquadKernelOK(m, sections, pairMinWork) {
		var l biquadLanes
		sel0, sel1 := biquadPairSel(sections)
		l.packPair(coeffs, state[c], state[c+1], sel0, sel1)
		biquadCascadePair4NEON(d0[:m], d1[:m], s0[:m], s1[:m], &l.co[0], &l.st[0], &l.sel[0], sections)
		l.unpackPair(state[c], state[c+1])
		d0, s0, d1, s1 = d0[m:n0], s0[m:n0], d1[m:n1], s1[m:n1]
	}
	biquadCascadeChannel(d0, s0, coeffs, state[c], lanes, minWork)
	biquadCascadeChannel(d1, s1, coeffs, state[c+1], lanes, minWork)
}
