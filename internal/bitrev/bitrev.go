// Package bitrev holds the bit-reversal permutation that the FFTs of f64 and the
// STFTPlan of f32 start with.
package bitrev

import (
	"math/bits"
	"unsafe"
)

const (
	// tiledBytes is the size of one array from which Permute works in tiles. Below it one
	// pass over both arrays is faster. From 32 KiB on, the rows of the two arrays compete
	// for too few sets of a 32 KiB L1 cache in such a pass.
	tiledBytes = 32 << 10

	// tile is the side of a tile in elements.
	tile = 8

	// minSwapped is the shortest array in which the permutation moves something. Permute
	// tests it to save the call for shorter ones.
	minSwapped = 4
)

// rows returns how many entries of the table the size n uses: the square root of n, or of
// n/2 when log2(n) is odd. It panics unless n is a power of two.
func rows(n int) int {
	if n <= 0 || n&(n-1) != 0 {
		panic("bitrev: size is not a power of two")
	}
	return 1 << (bits.TrailingZeros(uint(n)) >> 1)
}

// Table returns the table Permute needs for every power of two up to maxN: 1<<(log2(maxN)/2)
// entries. Entry i is i with all bits of the word reversed, so it does not depend on maxN.
// Table panics unless maxN is a power of two.
func Table(maxN int) []uint {
	table := make([]uint, rows(maxN))
	for i := range table {
		table[i] = bits.Reverse(uint(i))
	}
	return table
}

// Permute swaps every element i of re and of im with the element whose index has the
// log2(len(re)) bits of i in reverse order. re and im must not overlap, and have the same
// length, a power of two no larger than the maxN of the table. From 4 elements in re on,
// Permute panics before it moves an element if the lengths differ or are no power of two.
func Permute[T float32 | float64](re, im []T, table []uint) {
	if len(re) >= minSwapped {
		permute(re, im, table)
	}
}

// split returns the entries of the table that the size n uses, and the shift that makes an
// entry the reversal in log2(n) bits. An index has the row in its upper bits and the column
// in its lower ones, len(used) of each. An odd log2(n) leaves one bit between them, which the
// reversal does not move.
func split(n int, table []uint) (used []uint, shift uint) {
	// The mask changes nothing for n > 1. It tells the compiler that the shift is smaller than
	// the word, which saves a compare and a select in the inner loops.
	return table[:rows(n)], uint(bits.UintSize-bits.TrailingZeros(uint(n))) & (bits.UintSize - 1)
}

// permute swaps the element at row rev(a) and column b with the one at row rev(b) and column
// a, for every pair a < b. The elements with a == b stay where they are.
func permute[T float32 | float64](re, im []T, table []uint) {
	if len(im) != len(re) {
		panic("bitrev: re and im differ in length")
	}
	if len(re) >= tiledBytes/int(unsafe.Sizeof(T(0))) {
		permuteTiled(re, table)
		permuteTiled(im, table)
		return
	}
	table, shift := split(len(re), table)
	odd := len(re) > len(table)*len(table) // there is a bit between row and column
	for b := 1; b < len(table); b++ {
		rb := int(table[b] >> shift)
		for a, r := range table[:b] {
			i, j := int(r>>shift)+b, rb+a
			re[i], re[j] = re[j], re[i]
			im[i], im[j] = im[j], im[i]
			if odd {
				i, j = i+len(table), j+len(table)
				re[i], re[j] = re[j], re[i]
				im[i], im[j] = im[j], im[i]
			}
		}
	}
}

// permuteTiled is permute for one array, in strips of 8 columns. 8 rows of a strip and the
// elements they are swapped with are two tiles of 8 by 8 elements. x has at least 64 elements.
func permuteTiled[T float32 | float64](x []T, table []uint) {
	table, shift := split(len(x), table)
	for off := 0; off < len(x)/len(table); off += len(table) { // the bit between row and column
		for t := 0; t < len(table); t += tile {
			cols := table[t : t+tile]
			for a, r := range table[:t+tile-1] {
				row := x[int(r>>shift)+off+t:][:len(cols)]
				for k := max(a+1-t, 0); k < len(cols); k++ {
					j := int(cols[k]>>shift) + off + a
					row[k], x[j] = x[j], row[k]
				}
			}
		}
	}
}
