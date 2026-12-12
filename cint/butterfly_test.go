package cint

import (
	"fmt"
	"math"
	"math/cmplx"
	"slices"
	"testing"
)

// stage is one public function with its Go reference and its oracle. fixedM is the run
// length of the two stages that take no twiddles and 0 for the others.
type stage struct {
	name   string
	radix  int
	fixedM int
	run    func(x []int32, tw []int16)
	goRef  func(x []int32, tw []int16, m int)
	oracle func(fout []kissCpx, table []kissTwiddle, fstride, m, n int)
}

var (
	stage4x1 = &stage{"Butterfly4x1", 4, 1, func(x []int32, _ []int16) { Butterfly4x1(x) }, noTwiddles(butterfly4x1Go), kissBfly4x1}
	stage2x4 = &stage{"Butterfly2x4", 2, 4, func(x []int32, _ []int16) { Butterfly2x4(x) }, noTwiddles(butterfly2x4Go), kissBfly2}
	stage3   = &stage{"Butterfly3", 3, 0, Butterfly3, butterfly3Go, kissBfly3}
	stage4   = &stage{"Butterfly4", 4, 0, Butterfly4, butterfly4Go, kissBfly4}
	stage5   = &stage{"Butterfly5", 5, 0, Butterfly5, butterfly5Go, kissBfly5}

	twiddleStages = []*stage{stage3, stage4, stage5}
	allStages     = []*stage{stage4x1, stage2x4, stage3, stage4, stage5}
)

// noTwiddles gives a function of the two fixed stages the signature of the others.
func noTwiddles(f func(x []int32)) func(x []int32, tw []int16, m int) {
	return func(x []int32, _ []int16, _ int) { f(x) }
}

// runLens returns the run lengths of ms the stage takes: all of them, or its fixed one.
func (s *stage) runLens(ms ...int) []int {
	if s.fixedM != 0 {
		return []int{s.fixedM}
	}
	return ms
}

// tableStride is the step between the twiddles of run 1 in the strided table, so that
// the table holds entries no stage may use.
const tableStride = 2

// tableLen is the length of the strided table a stage reads.
func tableLen(radix, m int) int { return (radix-1)*(m-1)*tableStride + 1 }

// stageTable returns a strided table for one stage, taken from raw in a cycle, and the
// same twiddles packed into the runs the API wants: run r holds table[r*k*stride]. tw
// starts one element into its buffer, where an aligned vector load faults.
func stageTable(raw []int16, radix, m int) (table []kissTwiddle, tw []int16) {
	table = make([]kissTwiddle, tableLen(radix, m))
	for i := range table {
		table[i] = kissTwiddle{raw[2*i%len(raw)], raw[(2*i+1)%len(raw)]}
	}
	buf := make([]int16, 1, 1+2*(radix-1)*m)
	for r := 1; r < radix; r++ {
		for k := range m {
			w := table[r*k*tableStride]
			buf = append(buf, w.r, w.i)
		}
	}
	return table, buf[1:]
}

// oracleStage returns what the oracle makes of blocks blocks of x.
func (s *stage) oracleStage(x []int32, table []kissTwiddle, m, blocks int) []int32 {
	fout := make([]kissCpx, len(x)/2)
	for k := range fout {
		fout[k] = kissCpx{x[2*k], x[2*k+1]}
	}
	s.oracle(fout, table, tableStride, m, blocks)
	want := slices.Clone(x) // keeps the last lane of an odd length
	for k, v := range fout {
		want[2*k], want[2*k+1] = v.r, v.i
	}
	return want
}

func diffStage(t *testing.T, name string, m, blocks int, got, want []int32) {
	t.Helper()
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s m=%d blocks=%d at lane %d: got %d, want %d", name, m, blocks, i, got[i], want[i])
		}
	}
}

// genX returns random data with MinInt32, MaxInt32 or -1 in every third lane.
func genX(n int, seed uint32) []int32 {
	x := genI32(n, seed)
	for i := 0; i < n; i += 3 {
		x[i] = []int32{math.MinInt32, math.MaxInt32, -1}[i/3%3]
	}
	return x
}

// genTw returns random twiddle values with 32767, lowest or -1 in every third place. The
// others are at least -32767. A table that holds -32768 runs in Go on arm64, so a test
// of the NEON kernels needs a lowest of -32767.
func genTw(n int, seed uint32, lowest int16) []int16 {
	tw := genI16(n, seed)
	for i := range tw {
		tw[i] = max(tw[i], -math.MaxInt16)
		if i%3 == 0 {
			tw[i] = []int16{math.MaxInt16, lowest, -1}[i/3%3]
		}
	}
	return tw
}

// checkStage compares run, the API or one kernel, with the oracle over every
// combination of ms and blocks. The twiddles come from genTw with lowest. x sits between
// sentinels, which show a store outside it, and 28 bytes into their buffer, where an
// aligned 16-byte or 32-byte load or store faults.
func checkStage(t *testing.T, name string, s *stage, run func(x []int32, tw []int16, m int), lowest int16, ms, blocks []int) {
	t.Helper()
	const pad, sentinel = 7, int32(0x5EED1234)
	for _, m := range s.runLens(ms...) {
		for _, n := range blocks {
			seed := uint32(m*8 + n)
			x := genX(2*s.radix*m*n, seed)
			table, tw := stageTable(genTw(2*tableLen(s.radix, m), seed+1, lowest), s.radix, m)
			want := s.oracleStage(x, table, m, n)

			buf := slices.Repeat([]int32{sentinel}, len(x)+2*pad)
			got := buf[pad : pad+len(x) : pad+len(x)]
			copy(got, x)
			run(got, tw, m)
			diffStage(t, name, m, n, got, want)
			for i, v := range buf {
				if (i < pad || i >= pad+len(x)) && v != sentinel {
					t.Fatalf("%s m=%d blocks=%d stored %d at lane %d, outside x", name, m, n, v, i-pad)
				}
			}
		}
	}
}

// stageKernel is one assembly kernel as the test of its architecture calls it.
type stageKernel struct {
	name  string
	stage *stage
	run   func(x []int32, tw []int16, m int)
}

// checkKernels compares kernels with the oracle without going through the dispatcher, so
// the assembly stays covered when a dispatch condition changes. No twiddle is -32768.
func checkKernels(t *testing.T, kernels []stageKernel, ms ...int) {
	t.Helper()
	for _, k := range kernels {
		checkStage(t, k.name, k.stage, k.run, -math.MaxInt16, ms, []int{1, 2, 3})
	}
}

// TestButterflyStages compares every stage with the oracle. It finds a stray lane, a
// wrong run offset, and a twiddle pointer that is not set back for the next block. The
// second pass has -32768 in its tables, the first has not, see genTw.
func TestButterflyStages(t *testing.T) {
	ms := []int{1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20}
	for _, lowest := range []int16{-math.MaxInt16, math.MinInt16} {
		for _, s := range allStages {
			run := func(x []int32, tw []int16, _ int) { s.run(x, tw) }
			checkStage(t, s.name, s, run, lowest, ms, []int{1, 2, 3, 5})
		}
	}
}

// TestButterflyStages_MinInt32TimesMinTwiddle puts a -32768 at each place of an
// otherwise zero table and multiplies MinInt32 by it. The product is 2^46, so S_MUL
// wraps to MinInt32; a multiply that saturates gives MaxInt32.
func TestButterflyStages_MinInt32TimesMinTwiddle(t *testing.T) {
	const m, blocks = 8, 2
	for _, s := range twiddleStages {
		for pos := range 2 * tableLen(s.radix, m) {
			raw := make([]int16, 2*tableLen(s.radix, m))
			raw[pos] = math.MinInt16
			table, tw := stageTable(raw, s.radix, m)
			x := slices.Repeat([]int32{math.MinInt32}, 2*s.radix*m*blocks)
			want := s.oracleStage(x, table, m, blocks)
			s.run(x, tw)
			diffStage(t, fmt.Sprintf("%s with -32768 at %d", s.name, pos), m, blocks, x, want)
		}
	}
}

// unitRoot returns exp(-2*pi*i*k/n).
func unitRoot(k, n int) complex128 {
	return cmplx.Rect(1, -2*math.Pi*float64(k)/float64(n))
}

// dftTwiddles returns the Q15 runs of one stage of a transform: run r holds W^(r*k)
// with W = exp(-2*pi*i/(radix*m)).
func dftTwiddles(radix, m int) []int16 {
	tw := make([]int16, 0, 2*(radix-1)*m)
	for r := 1; r < radix; r++ {
		for k := range m {
			w := unitRoot(r*k, radix*m)
			tw = append(tw, int16(math.Round(real(w)*math.MaxInt16)), int16(math.Round(imag(w)*math.MaxInt16)))
		}
	}
	return tw
}

// transform is a sequence of stages with their run lengths and twiddles.
type transform struct {
	points int
	stages []*stage
	ms     []int
	tws    [][]int16
}

func newTransform(stages ...*stage) *transform {
	tr := &transform{points: 1, stages: stages}
	for _, s := range stages {
		tr.ms = append(tr.ms, tr.points)
		tr.tws = append(tr.tws, dftTwiddles(s.radix, tr.points))
		tr.points *= s.radix
	}
	return tr
}

func (tr *transform) run(x []int32) {
	for i, s := range tr.stages {
		s.run(x, tr.tws[i])
	}
}

var (
	fft480 = newTransform(stage4x1, stage2x4, stage4, stage3, stage5)
	fft240 = newTransform(stage4x1, stage4, stage3, stage5)
	fft120 = newTransform(stage4x1, stage2x4, stage3, stage5)
	fft60  = newTransform(stage4x1, stage3, stage5)
)

// TestStagesFormDFT runs whole transforms on digit-reversed input and compares them with
// a DFT in float64. An oracle that read the C code wrong would agree with functions that
// did the same; this pins the direction, the sign of the twiddles and the stage order
// the package doc gives.
func TestStagesFormDFT(t *testing.T) {
	const (
		headroom = 13   // leaves 18 bits and the sign, so that no sum wraps at 480 points
		maxErr   = 2000 // the largest seen is about 1100, from the truncation in each stage
	)
	for _, tr := range []*transform{fft480, fft240, fft120, fft60} {
		n := tr.points
		in := genI32(2*n, 3)
		for i := range in {
			in[i] >>= headroom
		}
		x := make([]int32, 2*n)
		for i := range n {
			// The last stage takes the least significant digit of the index.
			rest, pos := i, 0
			for j, s := range slices.Backward(tr.stages) {
				pos += rest % s.radix * tr.ms[j]
				rest /= s.radix
			}
			x[2*pos], x[2*pos+1] = in[2*i], in[2*i+1]
		}
		tr.run(x)

		roots := make([]complex128, n)
		for k := range roots {
			roots[k] = unitRoot(k, n)
		}
		worst := 0.0
		for k := range n {
			var sum complex128
			for i := range n {
				sum += complex(float64(in[2*i]), float64(in[2*i+1])) * roots[i*k%n]
			}
			worst = max(worst, cmplx.Abs(sum-complex(float64(x[2*k]), float64(x[2*k+1]))))
		}
		if worst > maxErr {
			t.Errorf("%d points: the largest error against the DFT is %.0f, want at most %d", n, worst, maxErr)
		}
	}
}

// TestButterflyShapes covers slices that do not hold whole blocks and whole runs: the
// stage runs on the whole blocks and leaves the rest alone.
func TestButterflyShapes(t *testing.T) {
	const blocks = 2
	for _, s := range allStages {
		runLen := s.runLens(4)[0]
		block := 2 * s.radix * runLen
		x := genX(block*(blocks+1), 91)
		raw := genTw(2*tableLen(s.radix, runLen)+2*s.radix, 92, -math.MaxInt16)
		table, tw := stageTable(raw, s.radix, runLen)
		for _, c := range []struct {
			name   string
			lenX   int
			tw     []int16
			blocks int
		}{
			{"empty x", 0, tw, 0},
			{"one lane short of a block", block - 1, tw, 0},
			{"a partial block at the end", block*(blocks+1) - 1, tw, blocks},
			{"nil tw", block * blocks, nil, 0},
			{"tw one value short of a column", block * blocks, tw[:2*(s.radix-1)-1], 0},
			{"a partial run at the end of tw", block * blocks, append(slices.Clone(tw), raw[:2*(s.radix-1)-1]...), blocks},
		} {
			if s.fixedM != 0 && len(c.tw) < len(tw) {
				continue // the fixed stages take no table
			}
			got := slices.Clone(x)
			s.run(got[:c.lenX], c.tw)
			diffStage(t, s.name+", "+c.name, runLen, c.blocks, got, s.oracleStage(x, table, runLen, c.blocks))
		}
	}
}

// FuzzButterfly compares every stage with the oracle on arbitrary data and twiddles.
func FuzzButterfly(f *testing.F) {
	for _, m := range []uint8{1, 3, 4, 8, 12} {
		for sel := range allStages {
			data, tw := make([]byte, 1000), make([]byte, 100)
			for i := range data {
				data[i] = byte(i*37 + 11)
			}
			for i := range tw {
				tw[i] = byte(i*53 + 7)
			}
			f.Add(data, tw, uint8(sel), m)
		}
	}
	f.Fuzz(func(t *testing.T, dataRaw, twRaw []byte, sel, mRaw uint8) {
		s := allStages[int(sel)%len(allStages)]
		m := s.runLens(int(mRaw))[0]
		raw := i16sFromBits(twRaw)
		if m == 0 || len(raw) == 0 {
			return
		}
		x := i32sFromBits(dataRaw)
		blocks := len(x) / (2 * s.radix * m)
		table, tw := stageTable(raw, s.radix, m)
		want := s.oracleStage(x, table, m, blocks)
		s.run(x, tw)
		diffStage(t, s.name, m, blocks, x, want)
	})
}
