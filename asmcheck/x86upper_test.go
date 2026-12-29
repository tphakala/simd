package asmcheck

import (
	"strings"
	"testing"
)

// upperSrc joins fixture lines, so a fixture's line numbers are its slice index plus one.
func upperSrc(lines ...string) string { return strings.Join(lines, "\n") }

type wantUpperIssue struct {
	kernel string
	line   int
	kind   X86UpperIssueKind
	text   string // checked only when non-empty
}

func TestScanX86UpperState(t *testing.T) {
	const text = "TEXT ·f(SB), NOSPLIT, $0"
	cases := []struct {
		name string
		src  string
		want []wantUpperIssue
	}{
		{
			// A linear scan sees the MOVQ before any Y op; the back edge carries
			// the dirty state of the loop body into the entry node.
			name: "back edge onto the first statement",
			src: upperSrc(text,
				"top: MOVQ AX, X0",
				"    VPBROADCASTQ X0, Y0",
				"    DECQ CX",
				"    JNZ top",
				"    VZEROUPPER",
				"    RET"),
			want: []wantUpperIssue{{"f", 2, X86LegacyWhileDirty, ""}},
		},
		{
			name: "multi-exit tail after an early VZEROUPPER and RET",
			src: upperSrc(text,
				"    VPXOR Y0, Y0, Y0",
				"    DECQ CX",
				"    JNZ tail",
				"    VZEROUPPER",
				"    RET",
				"tail:",
				"    MOVQ X0, AX",
				"    RET"),
			want: []wantUpperIssue{
				{"f", 8, X86LegacyWhileDirty, ""},
				{"f", 9, X86ReturnWhileDirty, ""},
			},
		},
		{
			name: "label between VZEROUPPER and RET reached by a dirty jump",
			src: upperSrc(text,
				"    VPXOR Y0, Y0, Y0",
				"    DECQ CX",
				"    JNZ done",
				"    VZEROUPPER",
				"done:",
				"    RET"),
			want: []wantUpperIssue{{"f", 7, X86ReturnWhileDirty, ""}},
		},
		{
			name: "clean early exit behind a label",
			src: upperSrc(text,
				"    TESTQ CX, CX",
				"    JEQ empty",
				"    VPXOR Y0, Y0, Y0",
				"    VZEROUPPER",
				"    RET",
				"empty:",
				"    MOVSD X1, X0",
				"    RET"),
		},
		{
			// VEX.L is bit 2 of the third byte (0x75 here). The next row clears
			// only that bit, so the pair fails if the decoder reads another byte
			// (the 0xC4 prefix has bit 2 set too) or ignores the bit.
			name: "wide C4 run with no textual Y operand",
			src: upperSrc(text,
				"    BYTE $0xC4; BYTE$0xE2; BYTE $0x75; BYTE $0x52; BYTE $0xE0",
				"    MOVQ X4, AX",
				"    VZEROUPPER",
				"    RET"),
			want: []wantUpperIssue{{"f", 3, X86LegacyWhileDirty, ""}},
		},
		{
			name: "VEX.128 C4 run leaves the uppers clean",
			src: upperSrc(text,
				"    BYTE $0xC4; BYTE $0xE2; BYTE $0x71; BYTE $0x52; BYTE $0xE0",
				"    MOVQ X4, AX",
				"    RET"),
		},
		{
			name: "macro body is expanded at its invocation, not attributed to the TEXT above",
			src: upperSrc(`#include "textflag.h"`,
				"TEXT ·a(SB), NOSPLIT, $0",
				"    VPXOR Y0, Y0, Y0",
				"    VZEROUPPER",
				"    RET",
				"#define EXTRACT(r, dst) \\",
				"    NOP \\ // continuation with a comment",
				"    MOVQ r, dst",
				"TEXT ·b(SB), NOSPLIT, $0",
				"    VPXOR Y0, Y0, Y0",
				"m: EXTRACT(X1, AX)",
				"    VZEROUPPER",
				"    RET"),
			want: []wantUpperIssue{{"b", 11, X86LegacyWhileDirty, "MOVQ X1, AX"}},
		},
		{
			// Sequential replacement would turn the body into MOVQ AX, AX.
			name: "parameters are substituted in a single pass",
			src: upperSrc("#define MV(X1, X2) MOVQ X1, X2",
				text,
				"    VPXOR Y0, Y0, Y0",
				"    MV(X2, AX)",
				"    VZEROUPPER",
				"    RET"),
			want: []wantUpperIssue{{"f", 4, X86LegacyWhileDirty, "MOVQ X2, AX"}},
		},
		{
			name: "macro with a label parameter, a back edge and a nested macro",
			src: upperSrc("#define ACC(r) VPADDD r, r, r",
				"#define LOOPM(top) \\",
				"top: \\",
				"    MOVQ AX, X1 \\",
				"    ACC(Y1) \\",
				"    DECQ CX \\",
				"    JNZ top",
				text,
				"    LOOPM(again)",
				"    VZEROUPPER",
				"    RET"),
			want: []wantUpperIssue{{"f", 9, X86LegacyWhileDirty, "MOVQ AX, X1"}},
		},
		{
			// Go's assembler skips whitespace between a macro name and its
			// parenthesis, so this is an invocation, not an instruction TAIL.
			name: "macro invoked with a space before the parenthesis",
			src: upperSrc("#define TAIL(r) MOVQ r, AX",
				text,
				"    VPXOR Y0, Y0, Y0",
				"    TAIL (X0)",
				"    VZEROUPPER",
				"    RET"),
			want: []wantUpperIssue{{"f", 4, X86LegacyWhileDirty, "MOVQ X0, AX"}},
		},
		{
			// ·foo is one identifier to Go's lexer, so the parameter foo is not
			// replaced inside it. Replacing it would yield ·Y1(SB), which reads as
			// a Y operand.
			name: "parameter is not substituted inside a qualified symbol",
			src: upperSrc("#define M(foo) MOVQ ·foo(SB), AX",
				text,
				"    M(Y1)",
				"    RET"),
		},
		{
			// Go's lexer also reads the division slash as an identifier
			// character, as in runtime∕internal·foo package paths.
			name: "parameter is not substituted inside a package-path symbol",
			src: upperSrc("#define M(a) MOVQ a∕b·c(SB), AX",
				text,
				"    M(Y1)",
				"    RET"),
		},
		{
			name: "qualified symbol named like a macro is not an invocation",
			src: upperSrc("#define TAIL(r) MOVQ r, AX",
				text,
				"    MOVQ ·TAIL(SB), AX",
				"    MOVQ pkg·TAIL (SB), BX",
				"    RET"),
		},
		{
			name: "dead code after RET",
			src: upperSrc(text,
				"    VZEROUPPER",
				"    RET",
				"    MOVQ AX, BX"),
			want: []wantUpperIssue{{"f", 4, X86Unreachable, ""}},
		},
		{
			name: "dead code after JMP",
			src: upperSrc(text,
				"    VPXOR Y0, Y0, Y0",
				"    JMP done",
				"    MOVQ AX, BX",
				"done: VZEROUPPER",
				"    RET"),
			want: []wantUpperIssue{{"f", 4, X86Unreachable, ""}},
		},
		{
			name: "falling off the end while dirty",
			src:  upperSrc(text, "    VPXOR Y0, Y0, Y0"),
			want: []wantUpperIssue{{"f", 2, X86ReturnWhileDirty, "(end of TEXT)"}},
		},
		{
			name: "macros with an empty and without a parameter list",
			src: upperSrc(`#include "go_asm.h"`,
				"#define DIRTY() VPXOR Y0, Y0, Y0",
				"#define STEP \\",
				"    DIRTY() \\",
				"    MOVQ X0, AX",
				text,
				"a: STEP",
				"    VZEROUPPER",
				"    RET"),
			want: []wantUpperIssue{{"f", 7, X86LegacyWhileDirty, "MOVQ X0, AX"}},
		},
		{
			name: "data from a macro before and inside a TEXT",
			src: upperSrc("#define C(off, v) DATA c<>+off(SB)/8, v",
				"c: C(0, $1)",
				text,
				"    VPXOR Y0, Y0, Y0",
				"    C(8, $1)",
				"    RET",
				"GLOBL c<>(SB), RODATA, $16"),
			want: []wantUpperIssue{{"f", 6, X86ReturnWhileDirty, ""}},
		},
		{
			name: "BYTE run and an instruction behind the TEXT on its line",
			src: upperSrc(text+"; BYTE $0xC4; BYTE $0xE2; BYTE $0x75; BYTE $0x52; BYTE $0xE0; MOVQ X4, AX",
				"    VZEROUPPER",
				"    RET"),
			want: []wantUpperIssue{{"f", 1, X86LegacyWhileDirty, "MOVQ X4, AX"}},
		},
		{
			name: "macros with an empty body and a body right behind the name or the list",
			src: upperSrc("#define empty",
				`#define STEP\`,
				"    MOVQ X0, AX",
				"#define COPY(r)MOVQ r, BX",
				text,
				"    VPXOR Y0, Y0, Y0",
				"    empty",
				"    STEP",
				"    COPY(X0)",
				"    VZEROUPPER",
				"    RET"),
			want: []wantUpperIssue{{"f", 8, X86LegacyWhileDirty, "MOVQ X0, AX"}, {"f", 9, X86LegacyWhileDirty, "MOVQ X0, BX"}},
		},
		{
			name: "text in quotes",
			src: upperSrc("#define M NOP",
				`#define D(s) DATA c<>+0(SB)/16, $";VZEROALL; M //s"`,
				text,
				"    VPXOR Y0, Y0, Y0",
				"    D(x); MOVQ X0, AX",
				"    CMPB AX, $'M'",
				"    VZEROUPPER",
				"    RET"),
			want: []wantUpperIssue{{"f", 5, X86LegacyWhileDirty, "MOVQ X0, AX"}},
		},
		{
			name: "macro named after a data directive",
			src: upperSrc("#define DATA(r) MOVQ r, AX",
				text,
				"    VPXOR Y0, Y0, Y0",
				"    DATA (X0)",
				"    VZEROUPPER",
				"    RET"),
			want: []wantUpperIssue{{"f", 4, X86LegacyWhileDirty, "MOVQ X0, AX"}},
		},
		{
			name: "PCALIGN after JMP is not an instruction",
			src: upperSrc(text,
				"    MOVQ $4, CX",
				"    JMP loop",
				"    PCALIGN $32",
				"loop:",
				"    VPXOR Y0, Y0, Y0",
				"    DECQ CX",
				"    JNZ loop",
				"    VZEROUPPER",
				"    RET"),
		},
		{
			name: "jump to a label with a non-ASCII letter",
			src: upperSrc(
				"#define J(é) JEQ é",
				text,
				"    VPXOR Y0, Y0, Y0",
				"    TESTQ CX, CX",
				"    J(é)",
				"    VZEROUPPER",
				"é:  NOP",
				"    MOVQ X0, AX",
				"    RET"),
			want: []wantUpperIssue{
				{"f", 8, X86LegacyWhileDirty, "MOVQ X0, AX"},
				{"f", 9, X86ReturnWhileDirty, ""},
			},
		},
		{
			name: "parameter right behind a numeric literal",
			src: upperSrc(
				"#define M(α) VGATHERQPS X0, 1α, X1",
				"#define N(g) VGATHERQPS X0, 0x1g, X1",
				"#define H(xF5) MOVQ $0xF5, AX",
				text,
				"    H(Y0)",
				"    MOVQ X0, AX",
				"    M((AX)(Y2*4))",
				"    MOVQ X0, AX",
				"    VZEROUPPER",
				"    N((AX)(Y2*4))",
				"    RET"),
			want: []wantUpperIssue{
				{"f", 8, X86LegacyWhileDirty, "MOVQ X0, AX"},
				{"f", 11, X86ReturnWhileDirty, "RET"},
			},
		},
		{
			name: "instruction behind a string with //",
			src: upperSrc(text,
				`    DATA ·s+0(SB)/8, $"//"; VPADDD Y0, Y1, Y2`,
				"    RET"),
			want: []wantUpperIssue{{"f", 3, X86ReturnWhileDirty, "RET"}},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			kernels, err := ScanX86UpperState(tc.src)
			if err != nil {
				t.Fatalf("ScanX86UpperState: %v", err)
			}
			var got []wantUpperIssue
			for _, k := range kernels {
				for _, is := range k.Issues {
					got = append(got, wantUpperIssue{k.Name, is.Line, is.Kind, is.Text})
				}
			}
			if len(got) != len(tc.want) {
				t.Fatalf("got issues %+v, want %+v", got, tc.want)
			}
			for i, w := range tc.want {
				g := got[i]
				if g.kernel != w.kernel || g.line != w.line || g.kind != w.kind || (w.text != "" && g.text != w.text) {
					t.Errorf("issue %d = %+v, want %+v", i, g, w)
				}
			}
		})
	}
}

func TestScanX86UpperStateLegacyClassification(t *testing.T) {
	cases := []struct {
		stmt    string
		flagged bool
	}{
		{"MOVQ X0, AX", true},
		{"VMOVQ X0, AX", false},           // the V prefix selects the VEX form
		{"MOVQ AX, BX", false},            // GP only
		{"SHLXQ CX, AX, BX", false},       // VEX-encoded, but no X operand
		{"MOVQ X0<>(SB), AX", false},      // a symbol spelled like a register
		{"L : MOVQ X0, AX", true},         // Go allows a blank before the colon
		{"DATA .x.é : MOVQ X0, AX", true}, // and drops the suffixes of a label
		{"é: a·b: MOVQ X0, AX", true},
		{"MOVQ (DI): X0", true}, // MOVQ X0, (DI)
		{"MOVQ(DI), X0", true},
		{"MOVQ(DI)(AX*4), X0", true},
		{"MOVQ((1+1)*8)(DI), X0", true},
		{"MOVQ(8)*4(DI), X0", true},
		{"MOVQ':'(DI), X0", true},
		{"VADDSD.RN_SAE.Z X0, X1, K1, X2", false},
	}
	for _, tc := range cases {
		t.Run(tc.stmt, func(t *testing.T) {
			kernels, err := ScanX86UpperState(upperSrc(
				"TEXT ·f(SB), NOSPLIT, $0",
				"    VPXOR Y0, Y0, Y0",
				"    "+tc.stmt,
				"    VZEROUPPER",
				"    RET"))
			if err != nil {
				t.Fatalf("ScanX86UpperState: %v", err)
			}
			issues := kernels[0].Issues
			want := 0
			if tc.flagged {
				want = 1
			}
			if len(issues) != want || (want == 1 && (issues[0].Kind != X86LegacyWhileDirty || issues[0].Line != 3)) {
				t.Errorf("issues = %+v, want flagged = %v", issues, tc.flagged)
			}
		})
	}
}

func TestScanX86UpperStateRejectsUnmodeledSource(t *testing.T) {
	const text = "TEXT ·f(SB), NOSPLIT, $0"
	cases := []struct {
		name string
		src  string
		want string // the error must contain this: the line and the start of the reason
	}{
		{"branch to an undefined label", upperSrc(text, "    JNZ nowhere", "    RET"), "line 2: JNZ nowhere: branch target"},
		{"CALL", upperSrc(text, "    CALL ·g(SB)", "    RET"), "line 2: CALL ·g(SB): CALL is not modeled"},
		{"LOOP", upperSrc(text, "top: LOOP top", "    RET"), "line 2: LOOP top: LOOP is not modeled"},
		{"#ifdef", upperSrc("#ifdef X", text, "    RET"), "line 1: preprocessor directive #ifdef"},
		{"#include of another header", upperSrc(`#include "m_amd64.h"`, text, "    RET"), "line 1: #include"},
		{"macro with a name that is not modeled", upperSrc("#define N·x NOP", text, "    RET"), "line 1: #define N·x NOP: malformed"},
		{"macro as an operand", upperSrc("#define ACC Y0", text, "    VPXOR ACC, ACC, ACC", "    RET"), "line 3: VPXOR ACC, ACC, ACC: macro ACC used inside"},
		{"macro as a label", upperSrc("#define N a: NOP; b", "#define M NOP", text, "N: M", "    RET"), "line 4: N:: macro N used inside"},
		{"macro as the BYTE directive", upperSrc("#define BYTE LONG", text, "    BYTE $0xC4; BYTE $0xE2; BYTE $0x75; BYTE $0x52; BYTE $0xE0", "    RET"), "line 3: BYTE $0xC4: macro BYTE used inside"},
		{"macro in a TEXT line", upperSrc("#define SIZE $0; NOP", "TEXT ·f(SB), NOSPLIT, SIZE", "    RET"), "line 2: TEXT ·f(SB), NOSPLIT, SIZE: macro SIZE used inside"},
		{"macro in a DATA line", upperSrc("#define V(a) $a; NOP", text, "    DATA c<>+0(SB)/8, V(1)", "    RET"), "line 3: DATA c<>+0(SB)/8, V(1): macro V used inside"},
		{"macro defined twice", upperSrc("#define F(a) NOP", "#define F(a) NOP", text, "    RET"), "line 2: macro F is defined twice"},
		{"macro arity mismatch", upperSrc("#define F(a, b) MOVQ a, b", text, "    F(AX)", "    RET"), "line 3: macro F takes 2 arguments"},
		{"macro used inside a statement", upperSrc("#define OFF(x) 8", text, "    MOVQ OFF(x), AX", "    RET"), "line 3: MOVQ OFF(x), AX: macro OFF used inside"},
		{"macro used inside a statement with a space", upperSrc("#define OFF(x) 8", text, "    MOVQ OFF (SI), AX", "    RET"), "line 3: MOVQ OFF (SI), AX: macro OFF used inside"},
		{"macro used inside a statement with a carriage return", upperSrc("#define OFF(x) 8", text, "    MOVQ OFF\r(SI), AX", "    RET"), "line 3: MOVQ OFF\r(SI), AX: macro OFF used inside"},
		{"self-recursive macro", upperSrc("#define R(a) R(a)", text, "    R(X0)", "    RET"), "line 3: macro R nests deeper"},
		{"macros that expand to too much text", upperSrc("#define G(a) NOP;"+strings.Repeat(" ", maxMacroText/2)+"NOP", "#define F(a) G(a); G(a)", text, "    F(AX)", "    RET"), "line 4: macro G: the source expands to more"},
		{"name that starts like an instruction", upperSrc(text, "    MOVQfoo(SB), AX", "    RET"), "line 2: MOVQfoo(SB), AX: not an instruction"},
		{"undefined macro-like statement", upperSrc(text, "    FOO(X0)", "    RET"), "line 2: FOO(X0): not an instruction"},
		{"two undefined macro-like statements", upperSrc(text, "    FOO(X0) BAR(Y0)", "    RET"), "line 2: FOO(X0) BAR(Y0): not an instruction"},
		{"branch target with an interpunct", upperSrc(text, "a·b: NOP", "    JMP a·b", "    RET"), "line 3: JMP a·b: branch target"},
		{"branch target with a division slash", upperSrc(text, "a∕b: NOP", "    JMP a∕b", "    RET"), "line 3: JMP a∕b: branch target"},
		{"macro parameter with an interpunct", upperSrc("#define F(a·b) NOP", text, "    RET"), "line 1: macro F: bad parameter"},
		{"macro parameter with a division slash", upperSrc("#define F(a∕b) NOP", text, "    RET"), "line 1: macro F: bad parameter"},
		{"duplicate label", upperSrc(text, "a: NOP", "a: RET"), "line 3: duplicate label a"},
		{"TEXT without the interpunct", upperSrc("TEXT helper<>(SB), NOSPLIT, $0", "    RET"), "line 1: TEXT helper<>(SB), NOSPLIT, $0: TEXT symbol without"},
		{"instruction before the first TEXT", upperSrc("    MOVQ AX, BX", text, "    RET"), "line 1: MOVQ AX, BX: statement before the first TEXT"},
		{"instruction from a macro before the first TEXT", upperSrc("#define M(a) MOVQ a, BX", "M(AX)", text, "    RET"), "line 2: MOVQ AX, BX: statement before the first TEXT"},
		{"block comment", upperSrc(text, "    /* x */ NOP", "    RET"), "line 2: block comments"},
		{"BYTE run that is not VEX3", upperSrc(text, "    BYTE $0x66; BYTE $0x48; BYTE $0x0F; BYTE $0x7E; BYTE $0xC0", "    RET"), "line 2: BYTE run starts with 0x66"},
		{"BYTE run with a label in the middle", upperSrc(text, "    BYTE $0xC4; BYTE $0xE2; BYTE $0x75; a: BYTE $0x52; BYTE $0xE0", "    RET"), "line 2: BYTE run of 3 bytes"},
		{"BYTE run with an instruction in the middle", upperSrc(text, "    BYTE $0xC4; BYTE $0xE2; BYTE $0x75; NOP; BYTE $0x52; BYTE $0xE0", "    RET"), "line 2: BYTE run of 3 bytes"},
		{"character in a BYTE run", upperSrc(text, "    BYTE $0xC4; BYTE $0xE2; BYTE $'u'; BYTE $0x52; BYTE $0xE0", "    RET"), "line 2: operand "},
		{"C4 run of the wrong length", upperSrc(text, "    BYTE $0xC4; BYTE $0xE2", "    RET"), "line 2: BYTE run of 2 bytes"},
		{"C4 run with a memory ModR/M", upperSrc(text, "    BYTE $0xC4; BYTE $0xE2; BYTE $0x75; BYTE $0x52; BYTE $0x20", "    RET"), "line 2: BYTE run has a memory-form ModR/M"},
		{"C4 run holding VZEROUPPER, which has no ModR/M, then RET", upperSrc(text, "    BYTE $0xC4; BYTE $0xE1; BYTE $0x78; BYTE $0x77; BYTE $0xC3", "    RET"), "line 2: BYTE run in VEX opcode map 1"},
		{"C4 run in map 0F3A, whose opcodes take an immediate", upperSrc(text, "    BYTE $0xC4; BYTE $0xE3; BYTE $0x7D; BYTE $0x19; BYTE $0xC1", "    RET"), "line 2: BYTE run in VEX opcode map 3"},
		{"IRETQ", upperSrc(text, "    IRETQ"), "line 2: IRETQ: IRETQ is not modeled"},
		{"BYTE immediate out of range", upperSrc(text, "    BYTE $0xC4; BYTE $0x1E2; BYTE $0x75; BYTE $0x52; BYTE $0xE0", "    RET"), "line 2: operand \"$0x1E2\" is not"},
		{"LONG directive", upperSrc(text, "    LONG $0x5275E2C4", "    RET"), "line 2: LONG $0x5275E2C4: LONG is not modeled"},
		{"continuation at the end of the source", upperSrc(text, "    RET", "#define F(a) \\"), "line 3: macro F: continuation at the end"},
		{"macro that produces TEXT", upperSrc("#define T TEXT ·g(SB), NOSPLIT, $0", text, "    T", "    RET"), "line 3: TEXT ·g(SB), NOSPLIT, $0: TEXT produced by macro expansion"},
		{"unbalanced parentheses in macro arguments", upperSrc("#define F(a) NOP", text, "    F((AX)", "    RET"), "line 3: macro F: unbalanced parentheses"},
		{"duplicate macro parameter", upperSrc("#define F(a, a) NOP", text, "    RET"), "line 1: macro F: bad parameter"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ScanX86UpperState(tc.src)
			if err == nil {
				t.Fatalf("ScanX86UpperState accepted source it cannot model:\n%s", tc.src)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Errorf("error %q does not contain %q", err, tc.want)
			}
		})
	}
}
