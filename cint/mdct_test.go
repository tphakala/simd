package cint

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"strings"
	"testing"
)

// rotArgs holds what a rotation reads. trig is the split table of the codec, and tw has
// the same twiddles in the layout of the API. A rotation ignores what it does not take.
type rotArgs struct {
	a             []int32
	trig          []int16
	tw, perm      []int16
	scale         int16
	stride, shift int
}

// rotation is one public function with its Go reference, for the benchmark, and its oracle.
// run takes slices longer than it needs, goRef exact ones.
type rotation struct {
	name                 string
	stridedDst, stridedA bool
	usesPerm, usesShift  bool
	run, goRef, oracle   func(dst []int32, r *rotArgs) (peak int32)
}

var (
	rotPre = &rotation{
		name: "MDCTPreRotate", usesPerm: true,
		run:    func(dst []int32, r *rotArgs) int32 { return MDCTPreRotate(dst, r.a, r.tw, r.perm, r.scale) },
		goRef:  func(dst []int32, r *rotArgs) int32 { return mdctPreRotateGo(dst, r.a, r.tw, r.perm, r.scale, 0) },
		oracle: func(dst []int32, r *rotArgs) int32 { return cltForwardPreRotate(dst, r.a, r.trig, r.perm, r.scale) },
	}
	rotPost = &rotation{
		name: "MDCTPostRotate", stridedDst: true, usesShift: true,
		run:   func(dst []int32, r *rotArgs) int32 { MDCTPostRotate(dst, r.a, r.tw, r.stride, r.shift); return 0 },
		goRef: func(dst []int32, r *rotArgs) int32 { postRotateGo(dst, r.a, r.tw, r.stride, r.shift, false); return 0 },
		oracle: func(dst []int32, r *rotArgs) int32 {
			cltForwardPostRotate(dst, r.a, r.trig, r.stride, r.shift)
			return 0
		},
	}
	rotInvPre = &rotation{
		name: "IMDCTPreRotate", stridedA: true, usesPerm: true, usesShift: true,
		run: func(dst []int32, r *rotArgs) int32 {
			IMDCTPreRotate(dst, r.a, r.tw, r.perm, r.stride, r.shift)
			return 0
		},
		goRef: func(dst []int32, r *rotArgs) int32 {
			imdctPreRotateGo(dst, r.a, r.tw, r.perm, r.stride, r.shift, 0)
			return 0
		},
		oracle: func(dst []int32, r *rotArgs) int32 {
			cltBackwardPreRotate(dst, r.a, r.trig, r.perm, r.stride, r.shift)
			return 0
		},
	}
	rotInvPost = &rotation{
		name: "IMDCTPostRotate", usesShift: true,
		run:   func(dst []int32, r *rotArgs) int32 { IMDCTPostRotate(dst, r.a, r.tw, r.shift); return 0 },
		goRef: func(dst []int32, r *rotArgs) int32 { postRotateGo(dst, r.a, r.tw, 1, r.shift, true); return 0 },
		oracle: func(dst []int32, r *rotArgs) int32 {
			n := len(r.trig)
			copy(dst[:n], r.a)
			cltBackwardPostRotate(dst[:n], r.trig, r.shift)
			return 0
		},
	}

	allRotations = []*rotation{rotPre, rotPost, rotInvPre, rotInvPost}
)

// span is the length of a slice that holds n values at a stride.
func span(n, stride int) int {
	if n == 0 {
		return 0
	}
	return (n-1)*stride + 1
}

// lens returns the lengths of dst and a for n values.
func (rot *rotation) lens(n, stride int) (dst, a int) {
	dst, a = n, n
	if rot.stridedDst {
		dst = span(n, stride)
	}
	if rot.stridedA {
		a = span(n, stride)
	}
	return dst, a
}

// strides returns the strides of ss the rotation takes: all of them, or 1.
func (rot *rotation) strides(ss ...int) []int {
	if rot.stridedDst || rot.stridedA {
		return ss
	}
	return []int{1}
}

// packTrig puts a split table, cosines before sines, into the pairs the API takes.
func packTrig(trig []int16) []int16 {
	n4 := len(trig) / 2
	tw := make([]int16, 0, 2*n4)
	for k := range n4 {
		tw = append(tw, trig[k], trig[n4+k])
	}
	return tw
}

// genPerm returns a random permutation of 0 to n-1.
func genPerm(n int, seed uint32) []int16 {
	perm := make([]int16, n)
	for i, v := range rand.New(rand.NewSource(int64(seed))).Perm(n) {
		perm[i] = int16(v)
	}
	return perm
}

// genRotArgs returns arguments for n4 columns, with exact lengths. See genTw for lowest.
func (rot *rotation) genRotArgs(n4, stride, shift int, scale, lowest int16, seed uint32) *rotArgs {
	_, lenA := rot.lens(2*n4, stride)
	trig := genTw(2*n4, seed+1, lowest)
	return &rotArgs{
		a: genX(lenA, seed), trig: trig, tw: packTrig(trig), perm: genPerm(n4, seed),
		scale: scale, stride: stride, shift: shift,
	}
}

const (
	rotPad      = 7
	rotSentinel = int32(0x5EED1234)
)

// newRotDst returns a buffer of sentinels and the dst in it, which starts after rotPad
// of them and has length n. The sentinels show a store outside dst, or between the
// values of a strided one. 28 bytes into the buffer an aligned vector store faults.
func newRotDst(n int) (buf, dst []int32) {
	buf = slices.Repeat([]int32{rotSentinel}, n+2*rotPad)
	return buf, buf[rotPad : rotPad+n]
}

func diffRotation(t *testing.T, name string, got, want []int32, gotPeak, wantPeak int32) {
	t.Helper()
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s at dst[%d]: got %d, want %d", name, i-rotPad, got[i], want[i])
		}
	}
	if gotPeak != wantPeak {
		t.Fatalf("%s: got peak %d, want %d", name, gotPeak, wantPeak)
	}
}

// check compares run, the API or one kernel, with the oracle.
func (rot *rotation) check(t *testing.T, name string, run func(dst []int32, r *rotArgs) int32, r *rotArgs) {
	t.Helper()
	lenDst, _ := rot.lens(len(r.trig), r.stride)
	wantBuf, want := newRotDst(lenDst)
	wantPeak := rot.oracle(want, r)
	gotBuf, got := newRotDst(lenDst)
	peak := run(got, r)
	name = fmt.Sprintf("%s N=%d stride=%d shift=%d scale=%d", name, len(r.trig)/2, r.stride, r.shift, r.scale)
	diffRotation(t, name, gotBuf, wantBuf, peak, wantPeak)
}

// rotScales has the scale of the 480-point transform, the extremes and zero.
var rotScales = []int16{17476, math.MaxInt16, math.MinInt16, 0}

// TestMDCTRotations compares the four functions with the oracle. Twiddles come from the
// split table, which pins the layout of tw in the package doc. Every slice is longer than
// tw asks for, so a mirrored index taken from a length shows. The second pass has -32768
// in its tables, the first has not, see genTw.
func TestMDCTRotations(t *testing.T) {
	ns := []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 60, 480}
	shifts := []int{0, 1, 2, 15, 30, 31}
	for _, lowest := range []int16{-math.MaxInt16, math.MinInt16} {
		for _, rot := range allRotations {
			run := func(dst []int32, r *rotArgs) int32 {
				long := *r
				long.a = append(slices.Clone(r.a), 1, 2, 3)
				long.tw = append(slices.Clone(r.tw), 4) // an odd value that is not a pair
				long.perm = append(slices.Clone(r.perm), -1)
				return rot.run(dst[:len(dst)+rotPad], &long)
			}
			for _, n := range ns {
				for _, stride := range rot.strides(1, 2, 3, 4, 8) {
					for i, shift := range shifts {
						r := rot.genRotArgs(n, stride, shift, rotScales[i%len(rotScales)], lowest, uint32(n*8+i))
						rot.check(t, rot.name, run, r)
					}
				}
			}
		}
	}
}

// TestPreRotate_RepeatedIndex repeats an index across groups of four columns, and within
// a group between each two of its columns. The last column wins, so a kernel may not
// reorder its stores.
func TestPreRotate_RepeatedIndex(t *testing.T) {
	for _, index := range []func(k int) int{
		func(k int) int { return k % 3 },
		func(k int) int { return k &^ 1 },
		func(k int) int { return k &^ 2 },
		func(k int) int { return min(k, k^3) },
	} {
		for _, rot := range []*rotation{rotPre, rotInvPre} {
			r := rot.genRotArgs(16, 1, 0, rotScales[0], -math.MaxInt16, 5)
			for k := range r.perm {
				r.perm[k] = int16(index(k))
			}
			rot.check(t, rot.name, rot.run, r)
		}
	}
}

// TestRotations_MinInt32TimesMinTwiddle puts a -32768 at each place of an otherwise zero
// table and multiplies MinInt32 by it, where a multiply that saturates is off by one.
func TestRotations_MinInt32TimesMinTwiddle(t *testing.T) {
	for _, rot := range allRotations {
		for _, n := range []int{5, 8, 19} {
			for pos := range 2 * n {
				trig := make([]int16, 2*n)
				trig[pos] = math.MinInt16
				r := &rotArgs{
					a: slices.Repeat([]int32{math.MinInt32}, 2*n), trig: trig, tw: packTrig(trig),
					perm: genPerm(n, 1), scale: rotScales[0], stride: 1,
				}
				rot.check(t, fmt.Sprintf("%s with -32768 at %d", rot.name, pos), rot.run, r)
			}
		}
	}
}

// recovered returns what f panics with, nil when it returns.
func recovered(f func()) (v any) {
	defer func() { v = recover() }()
	f()
	return nil
}

// checkBadIndex puts an index that is not in [0, N) at column pos. The call must panic
// after it has stored the columns before pos, and nothing else.
func (rot *rotation) checkBadIndex(t *testing.T, r *rotArgs, pos int, bad int16) {
	t.Helper()
	n := len(r.tw)
	name := fmt.Sprintf("%s N=%d stride=%d with index %d at %d", rot.name, n/2, r.stride, bad, pos)
	wantBuf, want := newRotDst(n)
	before := *r
	before.perm = r.perm[:pos]
	rot.oracle(want, &before)

	broken := *r
	broken.perm = slices.Clone(r.perm)
	broken.perm[pos] = bad
	gotBuf, got := newRotDst(n)
	if recovered(func() { rot.run(got[:n+rotPad], &broken) }) == nil {
		t.Fatalf("%s: no panic", name)
	}
	diffRotation(t, name, gotBuf, wantBuf, 0, 0)
}

// TestPreRotate_BadIndex covers an index out of range at every column. dst is longer than
// 2N, so that an index of N lies inside it. Index -32768 read without its sign is 32768,
// which only a table of more columns than that would let through.
func TestPreRotate_BadIndex(t *testing.T) {
	for _, rot := range []*rotation{rotPre, rotInvPre} {
		for _, stride := range rot.strides(1, 4) {
			for _, n := range []int{4, 7, 8, 13} {
				r := rot.genRotArgs(n, stride, 1, rotScales[0], -math.MaxInt16, uint32(n))
				for pos := range n {
					for _, bad := range []int16{int16(n), -1, math.MaxInt16, math.MinInt16} {
						rot.checkBadIndex(t, r, pos, bad)
					}
				}
			}
		}
		const n = math.MaxInt16 + 5
		r := rot.genRotArgs(n, 1, 1, rotScales[0], -math.MaxInt16, 3)
		for pos := range 4 {
			rot.checkBadIndex(t, r, pos, math.MinInt16)
		}
	}
}

// TestRotations_ArgumentPanics covers the slices that are one element too short, all of
// them with the capacity for more, and the strides and shifts out of range. A change that
// does not apply to a function must leave it working.
func TestRotations_ArgumentPanics(t *testing.T) {
	const n4, stride = 2, 3
	for _, rot := range allRotations {
		strided := rot.stridedDst || rot.stridedA
		lenDst, lenA := rot.lens(2*n4, stride)
		for _, c := range []struct {
			name   string
			panics bool
			edit   func(dst *[]int32, r *rotArgs)
		}{
			{"exact lengths", false, func(*[]int32, *rotArgs) {}},
			{"short dst", true, func(dst *[]int32, _ *rotArgs) { *dst = (*dst)[:lenDst-1] }},
			{"short a", true, func(_ *[]int32, r *rotArgs) { r.a = r.a[:lenA-1] }},
			{"short perm", rot.usesPerm, func(_ *[]int32, r *rotArgs) { r.perm = r.perm[:n4-1] }},
			{"empty dst", true, func(dst *[]int32, _ *rotArgs) { *dst = nil }},
			{"empty a", true, func(_ *[]int32, r *rotArgs) { r.a = nil }},
			{"stride 0", strided, func(_ *[]int32, r *rotArgs) { r.stride = 0 }},
			{"stride -1", strided, func(_ *[]int32, r *rotArgs) { r.stride = -1 }},
			// 3 * stride wraps to a negative number.
			{"stride that overflows", strided, func(_ *[]int32, r *rotArgs) { r.stride = math.MaxInt/2 + 1 }},
			// 3 * stride wraps to 2, also without a sign.
			{"stride that overflows a uint", strided, func(_ *[]int32, r *rotArgs) { r.stride = math.MaxUint/3 + 1 }},
			{"shift -1", rot.usesShift, func(_ *[]int32, r *rotArgs) { r.shift = -1 }},
			{"shift 32", rot.usesShift, func(_ *[]int32, r *rotArgs) { r.shift = 32 }},
			{"empty tables and slices", false, func(dst *[]int32, r *rotArgs) { *dst, r.a, r.tw, r.perm = nil, nil, nil, nil }},
			{"stride 0 with an empty table", strided, func(_ *[]int32, r *rotArgs) { r.tw, r.stride = nil, 0 }},
			{"shift 32 with an empty table", rot.usesShift, func(_ *[]int32, r *rotArgs) { r.tw, r.shift = nil, 32 }},
		} {
			r := rot.genRotArgs(n4, stride, 1, rotScales[0], -math.MaxInt16, 7)
			_, dst := newRotDst(lenDst)
			c.edit(&dst, r)
			v := recovered(func() { rot.run(dst, r) })
			if !c.panics {
				if v != nil {
					t.Errorf("%s, %s: panics with %v", rot.name, c.name, v)
				}
				continue
			}
			if msg, ok := v.(string); !ok || !strings.HasPrefix(msg, "cint."+rot.name+": ") {
				t.Errorf("%s, %s: got %v, want a panic that names the function", rot.name, c.name, v)
			}
		}
	}
}

// rotationKernels holds the three kernels of one architecture. group is the number of
// columns a pass takes.
type rotationKernels struct {
	name   string
	group  int
	pre    func(dst, a []int32, tw, perm []int16, scale int16) (done int, peak int32)
	invPre func(dst, a []int32, tw, perm []int16, stride, shift int) (done int)
	post   func(dst, a []int32, tw []int16, stride, shift int, inverse bool)
}

// check calls the kernels without the dispatcher and checks how far the pre-rotations
// got: Go finishes what a kernel leaves, so nothing else shows one that stops early. No
// twiddle is -32768.
func (k *rotationKernels) check(t *testing.T, ns, strides []int) {
	t.Helper()
	// bad is the column of an index out of range, or -1.
	checkPre := func(rot *rotation, r *rotArgs, bad int, kernel func(dst []int32, r *rotArgs) (int, int32)) {
		t.Helper()
		n := len(r.tw)
		good := n / 2
		if bad >= 0 {
			good = bad
		}
		wantDone := good / k.group * k.group
		wantBuf, want := newRotDst(n)
		first := *r
		first.perm = r.perm[:wantDone]
		wantPeak := rot.oracle(want, &first)
		gotBuf, got := newRotDst(n)
		done, peak := kernel(got, r)
		name := fmt.Sprintf("%s kernel of %s N=%d stride=%d bad=%d", k.name, rot.name, n/2, r.stride, bad)
		if done != wantDone {
			t.Fatalf("%s: done = %d, want %d", name, done, wantDone)
		}
		diffRotation(t, name, gotBuf, wantBuf, peak, wantPeak)
	}
	pre := func(dst []int32, r *rotArgs) (int, int32) { return k.pre(dst, r.a, r.tw, r.perm, r.scale) }
	invPre := func(dst []int32, r *rotArgs) (int, int32) {
		return k.invPre(dst, r.a, r.tw, r.perm, r.stride, r.shift), 0
	}

	for i, n := range ns {
		seed := uint32(n)
		for bad := -1; bad < n; bad++ {
			r := rotPre.genRotArgs(n, 1, 0, rotScales[i%len(rotScales)], -math.MaxInt16, seed)
			if bad >= 0 {
				r.perm[bad] = int16(n)
			}
			checkPre(rotPre, r, bad, pre)
			for _, stride := range strides {
				r := rotInvPre.genRotArgs(n, stride, i, 0, -math.MaxInt16, seed)
				if bad >= 0 {
					r.perm[bad] = -1
				}
				checkPre(rotInvPre, r, bad, invPre)
			}
		}
		if n%k.group != 0 {
			continue // the post-rotation kernels take whole groups alone
		}
		for _, inverse := range []bool{false, true} {
			rot := rotPost
			if inverse {
				rot = rotInvPost
			}
			for _, stride := range rot.strides(strides...) {
				rot.check(t, k.name+" kernel of "+rot.name, func(dst []int32, r *rotArgs) int32 {
					k.post(dst, r.a, r.tw, r.stride, r.shift, inverse)
					return 0
				}, rot.genRotArgs(n, stride, i, 0, -math.MaxInt16, seed))
			}
		}
	}
}

// FuzzMDCTRotations compares the four functions with the oracle on arbitrary data,
// twiddles, strides, shifts and scales.
func FuzzMDCTRotations(f *testing.F) {
	for _, n := range []uint8{1, 4, 7, 12} {
		for sel := range allRotations {
			data, trig := make([]byte, 200), make([]byte, 60)
			for i := range data {
				data[i] = byte(i*37 + 11)
			}
			for i := range trig {
				trig[i] = byte(i*53 + 7)
			}
			f.Add(data, trig, uint8(sel), n, n, uint8(sel), int16(17476), uint32(n))
		}
	}
	f.Fuzz(func(t *testing.T, dataRaw, trigRaw []byte, sel, nRaw, strideRaw, shiftRaw uint8, scale int16, seed uint32) {
		data, rawTrig := i32sFromBits(dataRaw), i16sFromBits(trigRaw)
		if len(data) == 0 || len(rawTrig) == 0 {
			return
		}
		rot := allRotations[int(sel)%len(allRotations)]
		n := int(nRaw) % 70
		ss := rot.strides(1, 2, 3, 4, 5, 6, 7, 8)
		stride := ss[int(strideRaw)%len(ss)]
		_, lenA := rot.lens(2*n, stride)
		r := &rotArgs{
			a: make([]int32, lenA), trig: make([]int16, 2*n), perm: genPerm(n, seed),
			scale: scale, stride: stride, shift: int(shiftRaw % 32),
		}
		for i := range r.a {
			r.a[i] = data[i%len(data)]
		}
		for i := range r.trig {
			r.trig[i] = rawTrig[i%len(rawTrig)]
		}
		r.tw = packTrig(r.trig)
		rot.check(t, rot.name, rot.run, r)
	})
}
