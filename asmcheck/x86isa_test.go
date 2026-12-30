package asmcheck

import (
	"bytes"
	"fmt"
	"go/build"
	"os"
	"regexp"
	"strings"
	"testing"
)

func TestX86InstrLevelClassification(t *testing.T) {
	cases := []struct {
		instr string
		want  X86Level
	}{
		// AVX1-legal, or not SIMD at all.
		{"VMOVUPS 0(SI), Y0", X86LevelAVX},
		{"VDIVPS Y0, Y7, Y0", X86LevelAVX},
		{"VMULPD Y1, Y2, Y3", X86LevelAVX},
		{"VBROADCASTSS recip32_one<>(SB), Y7", X86LevelAVX},
		{"VBROADCASTSD s+48(FP), Y1", X86LevelAVX},
		{"VBROADCASTSS alpha+24(FP), Y3", X86LevelAVX},
		{"VPERM2F128 $0x01, Y0, Y1, Y2", X86LevelAVX},
		{"VPERMILPS $0x1B, Y0, Y1", X86LevelAVX},
		{"VPTEST Y0, Y1", X86LevelAVX},
		{"VPERMILPD $0x5, Y0, Y1", X86LevelAVX},
		{"VINSERTF128 $1, X1, Y0, Y0", X86LevelAVX},
		{"VEXTRACTF128 $1, Y0, X1", X86LevelAVX},
		{"VPAND X1, X2, X3", X86LevelAVX}, // 128-bit integer VEX op is AVX1
		{"MOVQ dst_base+0(FP), DX", X86LevelAVX},
		{"RET", X86LevelAVX},
		{"recip32_avx_loop32:", X86LevelAVX},

		// AVX2: register-source broadcast.
		{"VBROADCASTSS X7, Y7", X86LevelAVX2},
		{"VBROADCASTSD X3, Y3", X86LevelAVX2},

		// AVX2: 256-bit integer operations.
		{"VPADDD Y10, Y4, Y4", X86LevelAVX2},
		{"VPCMPEQD Y14, Y14, Y14", X86LevelAVX2},
		{"VPSLLD $31, Y14, Y14", X86LevelAVX2},
		{"VPSUBQ log64_off<>(SB), Y0, Y2", X86LevelAVX2},
		{"VPMOVSXWD (SI), Y0", X86LevelAVX2},
		{"VPABSB (SI), Y1", X86LevelAVX2},

		// AVX2: mnemonics that are AVX2-only in every form.
		{"VPERMPD $0x1B, Y2, Y2", X86LevelAVX2},
		{"VPERMD Y3, Y9, Y3", X86LevelAVX2},
		{"VPERMPS Y0, Y3, Y12", X86LevelAVX2},
		{"VPBLENDD $0xAA, Y5, Y4, Y6", X86LevelAVX2},
		{"VEXTRACTI128 $1, Y0, X3", X86LevelAVX2},
		{"VPBROADCASTB lo+48(FP), Y3", X86LevelAVX2},

		// AVX2: 256-bit integer ops whose mnemonic does not start with VP, so
		// only the explicit list can catch them.
		{"VMPSADBW $0, Y1, Y2, Y3", X86LevelAVX2},
		{"VMOVNTDQA (SI), Y0", X86LevelAVX2},

		// Hand-encoded bytes are opaque to source analysis, so they must not
		// read as AVX1-legal. This is how i16 spells AVX-VNNI VPDPWSSD (#169).
		{"BYTE $0xC4", X86LevelAVX2},
		{"WORD $0x1234", X86LevelAVX2},

		// AVX-512: ZMM or opmask operands.
		{"VPBROADCASTD AX, Z7", X86LevelAVX512},
		{"VMOVUPS 0(SI), Z0", X86LevelAVX512},
		{"VDIVPS Z0, Z7, Z0", X86LevelAVX512},
		{"VMOVUPS Y0, Y1, K1", X86LevelAVX512},

		// AVX-512: an EVEX decorator is AVX-512 even with X/Y operands. Without
		// the decorator in the mnemonic pattern these lines match nothing and
		// are skipped as though they were not instructions.
		{"VADDPD.RN_SAE Z1, Z2, Z3", X86LevelAVX512},
		{"VMOVUPS.Z (SI), K1, Y0", X86LevelAVX512},
		{"VADDPS.BCST (SI), Y1, Y2", X86LevelAVX512},

		// AVX-512: no Z register, mask or suffix, but Go's assembler has no VEX
		// form for the mnemonic, for a register above 15, or for these operands.
		{"VPSRAQ $1, X0, X1", X86LevelAVX512},
		{"VMOVDQU64 (SI), Y0", X86LevelAVX512},
		{"VMOVUPS X31, (DI)", X86LevelAVX512},
		{"VADDPS Y20<>(SB), Y1, Y2", X86LevelAVX},
		{"VPSRAW $1, tab<>+8(SB), X1", X86LevelAVX512},
		{"VPSRLD (DI), Y1, Y2", X86LevelAVX2}, // the count is in memory
		{"VPSRLD $(1+2), X1, X2", X86LevelAVX},
		{"VPBROADCASTD X1, Y0", X86LevelAVX2},
		{"VPBROADCASTD (AX), Y0", X86LevelAVX2},
		{"VPERMQ Y0, Y1, Y2", X86LevelAVX512},
		{"VPERMPD (SI), Y1, Y2", X86LevelAVX512},
		{"VPERMQ $(1<<4), (SI), Y2", X86LevelAVX2},
		{"VPERMQ imm, Y1, Y2", X86LevelAVX2},    // a parameter in the body of a macro
		{"VPERMQ 0xD8, Y1, Y2", X86LevelAVX512}, // without the $ it is an address
		{"VPSRLD $7, -8, X2", X86LevelAVX512},
		{"VPSRLD $ROT(32, 7), Y1, Y2", X86LevelAVX2}, // the 7 is not an operand
		{"VPBROADCASTQ g, X0", X86LevelAVX512},       // another name of R14

		// Other spellings that the assembler takes: A: B for B, A, blanks around the dot
		// of a suffix, and no blank in front of an operand that starts with a sign.
		{"VBROADCASTSS Y1: X0", X86LevelAVX2},
		{"VBROADCASTSS Y1 : (X0)", X86LevelAVX},
		{"KMOVW K1: K2", X86LevelAVX512},
		{"VPBROADCASTD Y0: AX", X86LevelAVX512},
		{"VADDSS . RN_SAE X0, X1, X2", X86LevelAVX512},
		{"VPADDD(DI), Y1, Y2", X86LevelAVX2},
		{"VPSRLD$1, Y1, Y2", X86LevelAVX2},
		{"VPADDD-8(DI), Y1, Y2", X86LevelAVX2},
		{"VPADDD(DI)(AX*4), Y1, Y2", X86LevelAVX2},
		{"VPADDD((1+1)*8)(DI), Y1, Y2", X86LevelAVX2},
		{"VPADDD(8)*4(DI), Y1, Y2", X86LevelAVX2},
		{"VADDSD.RN_SAE.Z X0, X1, K1, X2", X86LevelAVX512},
		{"VPSRLD $7, - 8, Y2", X86LevelAVX512},
		// Quotes and comments: a character is a number.
		{"VMOVUPS K1: ':'(SI), X0", X86LevelAVX512},
		{"VPERMQ 'a', Y1, Y2", X86LevelAVX512},
		{`VPSRLD $'\''+';', (DI), Y2`, X86LevelAVX512},
		{"VMOVUPS/* don't; // */X0, X16 /* can't */", X86LevelAVX512},
		// Not an instruction: another name, and the call of a macro.
		{"VPADDDfoo(DI), Y1, Y2", X86LevelAVX},
		{"VPSTEP(8(DI), Y1) VPSTEP(Y2, Y3)", X86LevelAVX},

		// A symbol that merely happens to be named K1 is not an opmask operand.
		{"MOVOU K1<>(SB), X1", X86LevelAVX},
		{"VMOVUPS zmm_const<>(SB), Y1", X86LevelAVX},
	}
	for _, c := range cases {
		k := ScanX86Source("TEXT ·f(SB), 4, $0\n" + c.instr)[0]
		if k.Level != c.want {
			t.Errorf("%s: level %v, want %v", c.instr, k.Level, c.want)
		}
		if k.Level != X86LevelAVX && k.Uses[0].Reason == "" {
			t.Errorf("%s: level %v with no reason", c.instr, k.Level)
		}
	}
}

// TestX86InstrLevelEVEXForms goes through the registers above and below 16, the shifts and the
// broadcasts, which need AVX-512 only with some operands.
func TestX86InstrLevelEVEXForms(t *testing.T) {
	check := func(instr string, want X86Level) {
		t.Helper()
		if got, reason := x86InstrLevel(instr); got != want {
			t.Errorf("x86InstrLevel(%q) = %v (%s), want %v", instr, got, reason, want)
		}
	}
	for n := range 32 {
		want := X86LevelAVX
		if n > 15 {
			want = X86LevelAVX512
		}
		check(fmt.Sprintf("VADDPS X%d, X1, X2", n), want)
		check(fmt.Sprintf("VADDPS Y0, Y1, Y%d", n), want)
		check(fmt.Sprintf("VMOVUPS (SI), Z%d", n), X86LevelAVX512)
	}
	for shift := range strings.FieldsSeq("SLLW SLLD SLLQ SLLDQ SRLW SRLD SRLQ SRLDQ SRAW SRAD") {
		check("VP"+shift+" $1, (DI)(CX*8), X1", X86LevelAVX512)
		check("VP"+shift+" $1, (DI)(CX*8), Y1", X86LevelAVX512)
		check("VP"+shift+" $1, Y1, Y2", X86LevelAVX2)
	}
	for reg := range strings.FieldsSeq("AX BX CX DX SI DI BP SP R8 R9 R10 R11 R12 R13 R14 R15") {
		for _, size := range []string{"B", "W", "D", "Q"} {
			check("VPBROADCAST"+size+" "+reg+", X0", X86LevelAVX512)
			check("VPBROADCAST"+size+" "+reg+", Y0", X86LevelAVX512)
		}
	}
}

// TestEVEXMnemonics compares evexMnemonics and fixedLengthMnemonics with the opcode table of Go's
// assembler, so that a mnemonic that a new Go adds does not go unnoticed. One that an older Go does
// not have yet is fine.
func TestEVEXMnemonics(t *testing.T) {
	src, err := os.ReadFile(build.Default.GOROOT + "/src/cmd/internal/obj/x86/avx_optabs.go")
	if err != nil {
		t.Skipf("no source of the assembler: %v", err)
	}
	entries := regexp.MustCompile(`(?s)\{as: A(V\w+),.*?\n\t\}\}`).FindAllSubmatch(src, -1)
	if len(entries) < len(evexMnemonics) {
		t.Fatalf("found only %d V mnemonics in the opcode table", len(entries))
	}
	for _, e := range entries {
		mnem, vex := string(e[1]), bytes.Contains(e[0], []byte("| vex"))
		switch {
		case vex && evexMnemonics[mnem]:
			t.Errorf("%s is in evexMnemonics, but the assembler has a VEX form of it", mnem)
		case !vex && !evexMnemonics[mnem]:
			t.Errorf("%s is not in evexMnemonics, but the assembler has only an EVEX form of it", mnem)
		}
		// The assembler gives scalar instructions 128 bits. A name with an X or Y at its end is the
		// 128 or 256-bit form of an instruction that has a name for each length.
		has := func(length string) bool { return bytes.Contains(e[0], []byte("evex"+length)) }
		fixed := has("512") != has("128") && !has("256") && !strings.HasSuffix(mnem, "X")
		if fixed != fixedLengthMnemonics[mnem] {
			t.Errorf("%s in fixedLengthMnemonics: %v, want %v", mnem, !fixed, fixed)
		}
	}
}

// TestX86InstrLevelIgnoresRegisterNamesInMnemonic guards against a classifier
// that looks for a YMM register anywhere in the line: only operands count, so a
// float mnemonic on YMM registers must stay AVX1.
func TestX86InstrLevelClassificationIgnoresRegisterNamesInMnemonic(t *testing.T) {
	for _, instr := range []string{"VADDPS Y0, Y1, Y2", "VXORPD Y3, Y3, Y3", "VSHUFPS $0xB1, Y1, Y1, Y4"} {
		if got, _ := x86InstrLevel(instr); got != X86LevelAVX {
			t.Errorf("x86InstrLevel(%q) = %v, want %v", instr, got, X86LevelAVX)
		}
	}
}

const scanFixture = `#include "textflag.h"

DATA one<>+0x00(SB)/4, $0x3f800000
GLOBL one<>(SB), RODATA|NOPTR, $4

TEXT ·cleanAVX(SB), NOSPLIT, $0-48
    VBROADCASTSS one<>(SB), Y7   // VBROADCASTSS X7, Y7 would be AVX2
    VDIVPS Y0, Y7, Y0
    RET

TEXT ·dirtyAVX(SB), NOSPLIT, $0-48
    VBROADCASTSS X7, Y7
    VPADDD Y1, Y2, Y3
    RET

TEXT ·wideAVX512(SB), NOSPLIT, $0-48
    VPBROADCASTD AX, Z7
    RET
`

func TestScanX86Source(t *testing.T) {
	kernels := ScanX86Source(scanFixture)
	if len(kernels) != 3 {
		t.Fatalf("got %d kernels, want 3: %+v", len(kernels), kernels)
	}

	if got := kernels[0]; got.Name != "cleanAVX" || got.Level != X86LevelAVX || len(got.Uses) != 0 {
		t.Errorf("kernel 0 = %+v, want cleanAVX at AVX with no uses "+
			"(the comment naming an AVX2 form must be stripped)", got)
	}

	dirty := kernels[1]
	if dirty.Name != "dirtyAVX" || dirty.Level != X86LevelAVX2 {
		t.Errorf("kernel 1 = %+v, want dirtyAVX at AVX2", dirty)
	}
	if len(dirty.Uses) != 2 {
		t.Fatalf("dirtyAVX uses = %+v, want 2", dirty.Uses)
	}
	// Line numbers are 1-based and point at the offending instruction.
	if dirty.Uses[0].Line != 12 || dirty.Uses[1].Line != 13 {
		t.Errorf("dirtyAVX use lines = %d, %d; want 12, 13", dirty.Uses[0].Line, dirty.Uses[1].Line)
	}

	if got := kernels[2]; got.Name != "wideAVX512" || got.Level != X86LevelAVX512 {
		t.Errorf("kernel 2 = %+v, want wideAVX512 at AVX512", got)
	}
}

// TestScanX86SourceEmpty checks a source with no TEXT symbols, and that
// instructions appearing before the first TEXT are not attributed to a kernel.
func TestScanX86SourceEmpty(t *testing.T) {
	if got := ScanX86Source("#include \"textflag.h\"\n    VPADDD Y1, Y2, Y3\n"); len(got) != 0 {
		t.Errorf("ScanX86Source with no TEXT = %+v, want none", got)
	}
}

func TestDeclaredX86Level(t *testing.T) {
	cases := map[string]X86Level{
		"reciprocalAVX":    X86LevelAVX,
		"addScaledSSE":     X86LevelAVX,
		"interleave2_32":   X86LevelAVX,
		"minMaxAVX2":       X86LevelAVX2,
		"xcorr4AVXVNNI":    X86LevelAVX2,
		"addScaledAVX512":  X86LevelAVX512,
		"dotProductAVX512": X86LevelAVX512,
	}
	for name, want := range cases {
		if got := DeclaredX86Level(name); got != want {
			t.Errorf("DeclaredX86Level(%q) = %v, want %v", name, got, want)
		}
	}
}

func TestX86LevelString(t *testing.T) {
	cases := map[X86Level]string{
		X86LevelAVX:    "AVX",
		X86LevelAVX2:   "AVX2",
		X86LevelAVX512: "AVX512",
	}
	for level, want := range cases {
		if got := level.String(); got != want {
			t.Errorf("X86Level(%d).String() = %q, want %q", int(level), got, want)
		}
	}
}

func TestStripAsmCommentHelper(t *testing.T) {
	cases := map[string]string{
		"    VPADDD Y1, Y2, Y3   // comment": "VPADDD Y1, Y2, Y3",
		"// whole line":                      "",
		"    VZEROUPPER":                     "VZEROUPPER",
		"":                                   "",
	}
	for in, want := range cases {
		if got := stripAsmComment(in); got != want {
			t.Errorf("stripAsmComment(%q) = %q, want %q", in, got, want)
		}
	}
}

// TestScanX86SourceTakesLevelMaximum pins that a kernel reports the HIGHEST
// level any instruction needs, not the last one seen. Without the maximum, an
// AVX-512 instruction followed by an AVX2 one would report AVX2, so an
// ...AVX2-named kernel containing an AVX-512 instruction would pass.
func TestScanX86SourceTakesLevelMaximum(t *testing.T) {
	const src = `TEXT ·mixedAVX2(SB), NOSPLIT, $0-0
    VPBROADCASTD AX, Z7
    VPADDD Y1, Y2, Y3
    RET
`
	kernels := ScanX86Source(src)
	if len(kernels) != 1 {
		t.Fatalf("got %d kernels, want 1", len(kernels))
	}
	if kernels[0].Level != X86LevelAVX512 {
		t.Errorf("Level = %v, want %v (the AVX-512 use must not be overwritten by "+
			"the later AVX2 one)", kernels[0].Level, X86LevelAVX512)
	}
	if len(kernels[0].Uses) != 2 {
		t.Errorf("Uses = %d, want 2", len(kernels[0].Uses))
	}
}

// TestScanX86SourceSplitsStatements pins that several statements on one line,
// separated by ";", are each classified, also behind labels and next to a TEXT.
// i16 writes its hand-encoded AVX-VNNI instruction that way, so classifying only
// the first statement would hide the rest as though they were operands.
func TestScanX86SourceSplitsStatements(t *testing.T) {
	const text = "TEXT ·f(SB), NOSPLIT, $0-0"
	for _, src := range []string{
		text + "\n    MOVQ AX, BX; VPADDD Y1: Y2, Y3\n    RET",
		text + "\nloop: VPADDD Y1: Y2, Y3\n    RET",
		text + "\n#define M \\\n    VPADDD Y1: Y2, Y3 \\\n    RET",
		text + "\n    NOP; é: a·b.c : _:VPADDD Y1: Y2, Y3\n    RET",
		text + "; VPADDD Y1: Y2, Y3\n    RET",
		text + "\n    DATA ·s+0(SB)/8, $\"\\\";TEXT ·g//\"; VPADDD Y1: Y2, Y3 //* no; TEXT ·g */\n    RET",
		"TEXT ·e(SB), NOSPLIT, $0-0\n    RET; l: " + text + "\n    VPADDD Y1: Y2, Y3\n    RET",
	} {
		kernels := ScanX86Source(src)
		f := kernels[len(kernels)-1]
		if f.Name != "f" || f.Level != X86LevelAVX2 || !f.NeedsAVX() || len(f.Uses) != 1 || f.Uses[0].Text != "VPADDD Y1: Y2, Y3" {
			t.Errorf("%s\ngot %+v for the last kernel, want f at AVX2 with the VPADDD as it is written", src, f)
		}
	}
}

func TestX86InstrNeedsAVX(t *testing.T) {
	cases := []struct {
		instr string
		want  bool
	}{
		// VEX at any width, and anything above AVX1.
		{"VADDPS X1, X2, X0", true}, // 128-bit VEX still faults without AVX
		{"VZEROUPPER", true},
		{"VMOVD AX, X0", true},
		{"VPXOR X0, X0, X0", true},
		{"VADDPS Y1, Y2, Y0", true},
		{"BYTE $0xc4", true},
		{"VADDPS.Z Z1, Z2, K1, Z0", true},
		{"KMOVW K1, AX", true},

		// Legacy SSE, scalar, and the V-prefixed instructions that are not VEX.
		{"ADDPS X1, X0", false},
		{"PXOR X0, X0", false},
		{"MOVUPS (SI), X0", false},
		{"PCLMULQDQ $0, X1, X0", false},
		{"VERR AX", false},
		{"VERW AX", false},
		{"RET", false},
		{"MOVQ AX, BX", false},
		{"loop:", false},
	}
	for _, c := range cases {
		if got, _ := x86InstrNeedsAVX(c.instr); got != c.want {
			t.Errorf("x86InstrNeedsAVX(%q) = %v, want %v", c.instr, got, c.want)
		}
	}
}

const avxScanFixture = `#include "textflag.h"

TEXT ·sseOnly(SB), NOSPLIT, $0-8
    MOVUPS (SI), X0
    ADDPS X1, X0
    RET

TEXT ·plainAVX(SB), NOSPLIT, $0-8
    MOVQ a+0(FP), SI
    VMOVUPS (SI), Y0
    VADDPS Y1, Y0, Y0
    RET

TEXT ·narrowVEX(SB), NOSPLIT, $0-8
    MOVD AX, X0
    VMOVD AX, X0
    RET
`

// TestScanX86SourceRecordsFirstAVXUse pins the AVX field and that adding it did
// not change Uses: a plain AVX1 kernel still reports no Uses.
func TestScanX86SourceRecordsFirstAVXUse(t *testing.T) {
	kernels := ScanX86Source(avxScanFixture)
	if len(kernels) != 3 {
		t.Fatalf("got %d kernels, want 3: %+v", len(kernels), kernels)
	}

	if k := kernels[0]; k.NeedsAVX() || k.AVX != nil {
		t.Errorf("sseOnly: NeedsAVX = %v, AVX = %+v; want none", k.NeedsAVX(), k.AVX)
	}

	plain := kernels[1]
	if !plain.NeedsAVX() || plain.AVX.Line != 10 || plain.AVX.Text != "VMOVUPS (SI), Y0" {
		t.Fatalf("plainAVX AVX = %+v, want line 10 VMOVUPS (SI), Y0", plain.AVX)
	}
	if len(plain.Uses) != 0 || plain.Level != X86LevelAVX {
		t.Errorf("plainAVX Uses = %+v, Level = %v; the AVX field must not alter either",
			plain.Uses, plain.Level)
	}

	narrow := kernels[2]
	if !narrow.NeedsAVX() || narrow.AVX.Line != 16 {
		t.Fatalf("narrowVEX AVX = %+v, want line 16 (the VEX-encoded VMOVD, not the legacy MOVD)", narrow.AVX)
	}
}
