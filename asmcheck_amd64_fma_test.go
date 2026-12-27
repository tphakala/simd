package simd

import (
	"testing"

	"github.com/tphakala/simd/asmcheck"
)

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
