package simd

import (
	"os"
	"strings"
	"testing"

	"github.com/tphakala/simd/asmcheck"
)

// upperRemedy says how to fix each kind of upper-state finding.
func upperRemedy(kind asmcheck.X86UpperIssueKind) string {
	switch kind {
	case asmcheck.X86LegacyWhileDirty:
		return "Use the VEX form (VMOVQ, VMOVDQU and so on; Go's MOVD is an alias of MOVQ on " +
			"amd64, so its VEX form is VMOVQ, while VMOVD moves 32 bits), or move the instruction " +
			"to where the uppers are clean: after VZEROUPPER, or before the first Y/Z use."
	case asmcheck.X86ReturnWhileDirty:
		return "Execute VZEROUPPER on every path that can reach this return with dirty uppers."
	case asmcheck.X86Unreachable:
		return "This is dead code, or a branch the check does not model. Delete the code or extend the check."
	default:
		return "Unknown issue kind."
	}
}

// TestAmd64KernelUpperState asserts that no AMD64 kernel runs a legacy-encoded
// XMM instruction, or returns, while the YMM/ZMM upper halves may be dirty. On
// parts before Skylake either one costs a state transition (#327).
func TestAmd64KernelUpperState(t *testing.T) {
	wide := 0
	for _, file := range findAmd64Asm(t) {
		src, err := os.ReadFile(file)
		if err != nil {
			t.Fatalf("read %s: %v", file, err)
		}
		kernels, err := asmcheck.ScanX86UpperState(string(src))
		if err != nil {
			t.Errorf("%s: %v", file, err)
			continue
		}
		// A parser bug that swallows lines (a continuation that never ends, say)
		// would drop whole TEXTs from the check without any finding.
		if got, want := len(kernels), len(asmcheck.ScanX86Source(string(src))); got != want {
			t.Errorf("%s: the upper-state scanner found %d TEXT symbols, ScanX86Source %d", file, got, want)
		}
		for _, k := range kernels {
			if k.Wide {
				wide++
			}
			for _, is := range k.Issues {
				t.Errorf("%s:%d: %s: %s  <- %s\n\t%s", file, is.Line, k.Name, is.Text, is.Reason, upperRemedy(is.Kind))
			}
		}
	}
	if wide == 0 {
		t.Error("no kernel with a YMM or ZMM operand found in any amd64 assembly, but this repo " +
			"has many. The classifier has stopped matching and this test is checking nothing.")
	}
}

// TestAmd64UpperStateCatchesIssue327Sites reverts each VEX extract fixed for #327
// to its legacy spelling, in memory, and asserts the check reports it. Rows are
// keyed by content, so an edit elsewhere in the file does not move them.
func TestAmd64UpperStateCatchesIssue327Sites(t *testing.T) {
	sites := []struct {
		file, kernel string
		legacy       []string
	}{
		{"i16/i16_amd64.s", "dotAVX2", []string{"MOVQ X0, AX"}},
		{"i16/i16_amd64.s", "xcorr4AVX2", []string{"MOVQ X4, R8", "MOVQ X5, R9", "MOVQ X6, R10", "MOVQ X7, R11"}},
		{"i16/i16_amd64.s", "xcorr4AVXVNNI", []string{"MOVQ X4, R8", "MOVQ X5, R9", "MOVQ X6, R10", "MOVQ X7, R11"}},
		{"i16/i16_amd64.s", "maxAbsAVX2", []string{"MOVQ X0, AX"}},
		{"i16/i16_amd64.s", "sumAVX2", []string{"MOVQ X2, AX"}},
		{"i16/i16_amd64.s", "minMaxAVX2", []string{"MOVD X0, AX", "MOVD X1, DX"}},
		{"i32/i32_amd64.s", "minMaxAVX2", []string{"MOVQ X0, AX", "MOVQ X1, DX"}},
		{"i32/i32_amd64.s", "sumAVX2", []string{"MOVQ X0, AX"}},
		{"i32/i32_amd64.s", "maxAbsAVX2", []string{"MOVQ X0, AX", "MOVQ X1, DX"}},
		{"i8/i8_amd64.s", "sumAVX2", []string{"MOVQ X2, AX"}},
		{"i8/i8_amd64.s", "dotAVX2", []string{"MOVQ X2, AX"}},
		{"i8/i8_amd64.s", "minMaxAVX2", []string{"MOVD X0, AX", "MOVD X1, DX"}},
		{"i8/i8_amd64.s", "maxAbsAVX2", []string{"MOVD X0, AX"}},
		{"i8/i8_amd64.s", "sumAbsAVX2", []string{"MOVQ X2, AX"}},
		{"i8/i8_amd64.s", "sadAVX2", []string{"MOVQ X2, AX"}},
		{"i8/i8_amd64.s", "dotProduct4AVX2", []string{"MOVQ X8, AX", "MOVQ X9, AX", "MOVQ X10, AX", "MOVQ X11, AX"}},
		{"i8/i8_amd64.s", "dotProduct4AVXVNNI", []string{"MOVQ X5, BX", "MOVQ X1, AX", "MOVQ X2, AX", "MOVQ X3, AX", "MOVQ X4, AX"}},
	}
	for _, site := range sites {
		raw, err := os.ReadFile(site.file)
		if err != nil {
			t.Fatalf("read %s: %v", site.file, err)
		}
		lines := strings.Split(string(raw), "\n")
		for _, legacy := range site.legacy {
			t.Run(site.file+"/"+site.kernel+"/"+legacy, func(t *testing.T) {
				_, operands, _ := strings.Cut(legacy, " ")
				fixed := "VMOVQ " + operands
				idx := findInKernel(t, lines, site.kernel, fixed)

				mutated := append([]string(nil), lines...)
				mutated[idx] = strings.Replace(mutated[idx], fixed, legacy, 1)
				kernels, err := asmcheck.ScanX86UpperState(strings.Join(mutated, "\n"))
				if err != nil {
					t.Fatalf("ScanX86UpperState: %v", err)
				}
				for _, k := range kernels {
					if k.Name != site.kernel {
						continue
					}
					if len(k.Issues) != 1 || k.Issues[0].Kind != asmcheck.X86LegacyWhileDirty || k.Issues[0].Line != idx+1 {
						t.Errorf("%s:%d: reverting to %q gave issues %+v, want one legacy issue at that line",
							site.file, idx+1, legacy, k.Issues)
					}
					return
				}
				t.Fatalf("kernel %s not found in %s", site.kernel, site.file)
			})
		}
	}
}

// findInKernel returns the index of the one line in kernel's body whose statement
// is exactly stmt.
func findInKernel(t *testing.T, lines []string, kernel, stmt string) int {
	t.Helper()
	head := "TEXT ·" + kernel + "(SB)"
	inKernel := false
	idx := -1
	for i, line := range lines {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "TEXT ") {
			inKernel = strings.HasPrefix(trimmed, head)
			continue
		}
		if !inKernel {
			continue
		}
		code, _, _ := strings.Cut(trimmed, "//")
		if strings.TrimSpace(code) != stmt {
			continue
		}
		if idx >= 0 {
			t.Fatalf("%s: %q appears more than once; the row is stale, update or drop it", kernel, stmt)
		}
		idx = i
	}
	if idx < 0 {
		t.Fatalf("%s: %q not found; the row is stale, update or drop it", kernel, stmt)
	}
	return idx
}
