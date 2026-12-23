package simd

// FMA3 is the sibling of the AVX2 axis that #200 modelled. cpu.X86.FMA is a CPUID
// bit separate from AVX: Sandy Bridge and Ivy Bridge have AVX and no FMA3, which
// is why f64 and c128 test hasAVX next to hasAVXFMA.
//
// Three edits used to pass the whole suite and SIGILL on Sandy Bridge (#201):
//
//  1. adding VFMADD231PD to f64 clampAVX, a kernel behind hasAVX
//  2. adding VFMADD231PS to f32 copySignAVX, dispatched on plain cpu.X86.AVX
//  3. deleting `&& cpu.X86.FMA` from f32 realFFTUnpack32's guard
//
// TestAmd64KernelDispatchRequiresFMA catches all three with the #200 dominance
// walker on the FMA identifier set.

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tphakala/simd/asmcheck"
)

// fmaAxis is the FMA3 dispatch axis.
var fmaAxis = gateAxis{
	name:   "FMA3",
	idents: fmaGateIdents,
	remedy: "An AVX1-only CPU without FMA3 (Intel Sandy/Ivy Bridge) " +
		"reaching this kernel faults with SIGILL, the same way #196/#197 did on the " +
		"AVX2 axis. Test hasAVXFMA, or add the cpu.X86.FMA conjunct to this " +
		"branch, or move the kernel behind one.",
	firstLine: firstFMAUseLine,
	firstText: firstFMAUseText,
}

func firstFMAUseLine(k asmcheck.X86Kernel) int {
	uses := k.FeatureUses(asmcheck.X86FeatureFMA)
	if len(uses) == 0 {
		return k.Line
	}
	return uses[0].Line
}

func firstFMAUseText(k asmcheck.X86Kernel) string {
	uses := k.FeatureUses(asmcheck.X86FeatureFMA)
	if len(uses) == 0 {
		return ""
	}
	return uses[0].Text + "  (" + uses[0].Reason + ")"
}

// TestAmd64KernelDispatchRequiresFMA asserts that every AMD64 kernel whose body
// uses FMA3 is dispatched only from a branch whose condition requires FMA3.
func TestAmd64KernelDispatchRequiresFMA(t *testing.T) {
	parsed := map[string]*pkgFuncs{}
	checked := 0

	for _, file := range findAmd64Asm(t) {
		src, err := os.ReadFile(file)
		if err != nil {
			t.Fatalf("read %s: %v", file, err)
		}
		pkgDir := filepath.Dir(file)

		for _, k := range asmcheck.ScanX86Source(string(src)) {
			if !k.Needs(asmcheck.X86FeatureFMA) {
				continue
			}
			pf := parsed[pkgDir]
			if pf == nil {
				pf = parseAmd64Package(t, pkgDir)
				parsed[pkgDir] = pf
			}
			checked++
			checkKernelGated(t, file, pkgDir, k, pf, fmaAxis)
		}
	}

	// A scanner that stopped recognising the FMA mnemonics would leave every
	// assertion above vacuous while the test still reported success.
	if checked == 0 {
		t.Error("no FMA-using kernels found in any amd64 assembly, but this repo has " +
			"many. The FMA classifier has stopped matching and this test is checking " +
			"nothing.")
	}
}

// fmaMnemonics is every FMA3 instruction Go's assembler accepts on amd64: the
// four multiply-add bases in packed and scalar, single and double, across the
// three operand orders, plus the two alternating forms which are packed-only.
//
// The list is not a sample. It was checked against the toolchain's own opcode
// table, where it is exactly the set whose name begins VFM or VFNM:
//
//	grep -ohE '\bVF[A-Z0-9]*\b' "$(go env GOROOT)"/src/cmd/internal/obj/x86/anames.go |
//	  sort -u | grep -E '^VF(N)?M'
//
// On go1.26 that yields 60 names, all 60 of which the classifier's pattern
// matches, and it matches none of the other 1544 amd64 mnemonics in the table.
// Regenerate and recompare if a future Go adds an encoding.
func fmaMnemonics() []string {
	out := make([]string, 0, 60)
	for _, base := range []string{"VFMADD", "VFMSUB", "VFNMADD", "VFNMSUB"} {
		for _, order := range []string{"132", "213", "231"} {
			for _, size := range []string{"PD", "PS", "SD", "SS"} {
				out = append(out, base+order+size)
			}
		}
	}
	// VFMADDSUB and VFMSUBADD alternate add and subtract across lanes, which has
	// no meaning for a single scalar, so they exist only in packed form.
	for _, base := range []string{"VFMADDSUB", "VFMSUBADD"} {
		for _, order := range []string{"132", "213", "231"} {
			for _, size := range []string{"PD", "PS"} {
				out = append(out, base+order+size)
			}
		}
	}
	return out
}

// TestFMAMnemonicCoverage pins the classifier against every FMA3 mnemonic Go's
// assembler accepts, so a narrowing of the pattern is caught here rather than by
// a SIGILL on hardware nobody in CI owns.
func TestFMAMnemonicCoverage(t *testing.T) {
	names := fmaMnemonics()
	if len(names) != 60 {
		t.Fatalf("built %d FMA mnemonics, expected the 60 in Go's amd64 opcode table; "+
			"the generator above no longer matches the ISA it documents", len(names))
	}
	fma := make([]string, 0, len(names))
	for _, n := range names {
		fma = append(fma, n+" Y1, Y2, Y0")
	}

	notFMA := []string{
		"VMULPD Y1, Y2, Y0", "VADDPS Y1, Y2, Y0", "VMOVUPS (DI), Y0",
		"VFMADD X1, X2, X0", // no operand-order digits: not an FMA3 spelling
		"MULPD X1, X0", "RET", "VPERMPD $0x1B, Y2, Y2",
	}

	for _, instr := range fma {
		src := "TEXT ·k(SB), NOSPLIT, $0-0\n    " + instr + "\n    RET\n"
		k := asmcheck.ScanX86Source(src)
		if len(k) != 1 {
			t.Fatalf("%s: expected 1 kernel, got %d", instr, len(k))
		}
		if !k[0].Needs(asmcheck.X86FeatureFMA) {
			t.Errorf("%s: not classified as needing FMA3", instr)
		}
		// An FMA instruction must not inflate the AVX level ladder: these
		// kernels are named ...AVX on purpose and the ISA test would reject them.
		if k[0].Level != asmcheck.X86LevelAVX {
			t.Errorf("%s: inflated the level to %s; FMA is an orthogonal axis",
				instr, k[0].Level)
		}
	}

	for _, instr := range notFMA {
		src := "TEXT ·k(SB), NOSPLIT, $0-0\n    " + instr + "\n    RET\n"
		k := asmcheck.ScanX86Source(src)
		if len(k) != 1 {
			t.Fatalf("%s: expected 1 kernel, got %d", instr, len(k))
		}
		if k[0].Needs(asmcheck.X86FeatureFMA) {
			t.Errorf("%s: wrongly classified as needing FMA3", instr)
		}
	}
}

// TestFMAGateIdentsExcludeAVX2 pins the deliberate omission. AVX2 and FMA3 are
// separate CPUID bits; treating AVX2 as evidence of FMA3 would make an
// AVX2-gated branch look like a valid home for an FMA kernel.
func TestFMAGateIdentsExcludeAVX2(t *testing.T) {
	for _, ident := range []string{avx2Feature, "AVX", "AVXVNNI", "SSE2"} {
		if fmaGateIdents[ident] {
			t.Errorf("fmaGateIdents accepts %q as establishing FMA3, but it does not. "+
				"Only cpu.X86.FMA does directly, and AVX512F/AVX512VL by implication.",
				strings.ToUpper(ident))
		}
	}
	if !fmaGateIdents["FMA"] {
		t.Error("fmaGateIdents does not accept FMA, so no branch can ever satisfy the " +
			"FMA dispatch check and TestAmd64KernelDispatchRequiresFMA would fail wholesale")
	}
}
