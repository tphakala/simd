package asmcheck

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// checkFiles runs CheckDispatch on a package that consists of the given files.
func checkFiles(t *testing.T, goos, goarch string, files map[string]string) ([]DispatchIssue, error) {
	t.Helper()
	dir := t.TempDir()
	for name, src := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(src), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	return CheckDispatch(dir, goos, goarch)
}

// missing runs CheckDispatch on a package with one assembly and one Go file and returns the Feature
// of each finding, "" for one that is not about a feature.
func missing(t *testing.T, goarch, asm, src string) string {
	t.Helper()
	issues, err := checkFiles(t, "linux", goarch, map[string]string{"p.s": asm, "p.go": src})
	if err != nil {
		t.Fatal(err)
	}
	features := make([]string, 0, len(issues))
	for _, issue := range issues {
		if issue.Kernel != "kernel" || issue.Message == "" || !issue.Pos.IsValid() {
			t.Errorf("incomplete finding %+v", issue)
		}
		features = append(features, "["+issue.Feature+"]")
	}
	return strings.Join(features, "")
}

const (
	// VPDPWSSD Y0, Y1, Y2 with the VEX encoding. The assembler gives it the EVEX one.
	vpdpwssd = "BYTE $0xC4; BYTE $0xE2; BYTE $0x75; BYTE $0x52; BYTE $0xD0"

	avxKernel = "TEXT ·kernel(SB), 4, $0\n\tVADDPS Y0, Y1, Y2\n\tRET\n"

	dispatchPrelude = `package p

import (
	"example.com/bar"
	"example.com/cpu"
	"example.com/foo"
	"github.com/tphakala/simd/cpu"
	simdcpu "github.com/tphakala/simd/cpu"
	syscpu "golang.org/x/sys/cpu"
)

func kernel() bool

`
)

// TestCheckDispatchFeatures runs a kernel with one instruction behind one condition and pins which
// feature is then missing: what each instruction needs, and which flag proves what.
func TestCheckDispatchFeatures(t *testing.T) {
	for _, tt := range []struct{ goarch, instr, gate, want string }{
		{"amd64", "VMOVD AX, X0", "cpu.X86.SSE42", "[AVX]"},
		{"amd64", "VMOVD AX, X0", "cpu.X86.FMA", "[AVX]"},
		{"amd64", "VMOVD AX, X0", "cpu.X86.F16C", ""},
		{"amd64", "VPADDD Y0, Y1, Y2", "cpu.X86.F16C", "[AVX2]"},
		{"amd64", "VPADDD Y0, Y1, Y2", "cpu.X86.AVX", "[AVX2]"},
		{"amd64", "VPADDD Y0, Y1, Y2", "cpu.X86.AVX2", ""},
		{"amd64", "VPADDD Y0, Y1, Y2", "cpu.X86.AVXVNNI", ""},
		{"amd64", "VPADDD Y0, Y1, Y2", "cpu.X86.AVX512F", ""},
		{"amd64", "VPADDD Z0, Z1, Z2", "cpu.X86.AVXVNNI", "[AVX512F]"},
		{"amd64", "VPSRLD $17, (DI), Y2", "cpu.X86.AVX2", "[AVX512VL]"},       // AVX2 has it for a register only
		{"amd64", "VPSRLD $17, ·Z0(SB), Y2", "cpu.X86.AVX512F", "[AVX512VL]"}, // not a Z register
		{"amd64", "VPSRLD $17, Z0·x(SB), Y2", "cpu.X86.AVX512F", "[AVX512VL]"},
		{"amd64", "VPSRLD $17, Z32(SB), Y2", "cpu.X86.AVX512F", "[AVX512VL]"},
		{"amd64", "VFPCLASSPDX $1, (DI), K1", "cpu.X86.AVX512F", "[AVX512VL]"},
		{"amd64", "VADDSD X16, X1, X2", "cpu.X86.AVX512F", ""}, // a scalar instruction
		{"amd64", "KMOVW K1, K2", "cpu.X86.AVX512F", ""},
		{"amd64", "VPGATHERQD (SI)(Z0*4), K1, Y1", "cpu.X86.AVX512F", ""},
		{"amd64", "VFMADD231PS Y0, Y1, Y2", "cpu.X86.AVX2", "[FMA]"},
		{"amd64", "VFMADD231PS Y0, Y1, Y2", "cpu.X86.AVX && cpu.X86.FMA", ""},
		{"amd64", "VFMADD231PS Z0, Z1, Z2", "cpu.X86.AVX2 && cpu.X86.FMA", "[AVX512F]"},
		{"amd64", "VFMADD231PS Z0, Z1, Z2", "cpu.X86.AVX512VL", ""},
		{"amd64", "VSQRTPS.RN_SAE Z1: Z0", "cpu.X86.AVX2", "[AVX512F]"}, // the old way to write Z0, Z1, not a label
		{"amd64", "VPADDD Y0, Y1, Y2", "cpu.ARM64.AVX2", "[AVX2]"},      // never set on amd64
		{"amd64", "SHLXQ AX, BX, CX", "cpu.X86.AVX2", "[BMI2]"},
		{"amd64", "SHLXQ AX, BX, CX", "cpu.X86.BMI2", ""},
		{"amd64", "PEXTRQ $1, X0, AX", "cpu.X86.SSE41", ""}, // not the BMI2 instruction PEXTQ
		{"arm64", "WORD $0x4E228420", "true", "[NEON]"},
		{"arm64", "WORD $0x4E228420", "cpu.ARM64.DOTPROD", ""},

		// The SSE levels.
		{"amd64", "MOVSHDUP X0, X1", "cpu.X86.SSE2", "[SSE3]"},
		{"amd64", "MOVSHDUP X0, X1", "cpu.X86.SSE3", ""},
		{"amd64", "PSHUFB X0, X1", "cpu.X86.SSE3", "[SSSE3]"},
		{"amd64", "PSHUFB X0, X1", "cpu.X86.SSSE3", ""},
		{"amd64", "BLENDPS $1, X0, X1", "cpu.X86.SSSE3", "[SSE41]"},
		{"amd64", "BLENDPS $1, X0, X1", "cpu.X86.SSE42", ""},
		{"amd64", "PCMPGTQ X0, X1", "cpu.X86.SSE41", "[SSE42]"},
		{"amd64", "PCMPGTQ X0, X1", "cpu.X86.AVX", ""},
		{"amd64", "PEXTRW $1, X0, (AX)", "true", "[SSE41]"},
		{"amd64", "PEXTRW $1, (AX): X0", "true", "[SSE41]"},
		{"amd64", "PEXTRW $1, X0, AX", "true", ""},
		{"amd64", "POPCNTQ AX, BX", "cpu.X86.SSE42", "[POPCNT]"},
		{"amd64", "POPCNTQ AX, BX", "cpu.X86.POPCNT", ""},
		{"amd64", "POPCNTQ AX, BX", "cpu.X86.AVX", ""},

		// Features with only their own flag.
		{"amd64", "BLSRQ AX, BX", "cpu.X86.BMI2", "[BMI1]"},
		{"amd64", "BLSRQ AX, BX", "cpu.X86.BMI1", ""},
		{"amd64", "LZCNTQ AX, BX", "cpu.X86.AVX512F", "[LZCNT]"},
		{"amd64", "LZCNTQ AX, BX", "cpu.X86.LZCNT", ""},
		{"amd64", "PCLMULQDQ $0, X0, X1", "cpu.X86.AVX512F", "[PCLMULQDQ]"},
		{"amd64", "PCLMULQDQ $0, X0, X1", "cpu.X86.PCLMULQDQ", ""},
		{"amd64", "VPCLMULQDQ $0, X0, X1, X2", "cpu.X86.PCLMULQDQ", "[AVX]"},
		{"amd64", "VCVTPH2PS X0, Y0", "cpu.X86.AVX2", "[F16C]"},
		{"amd64", "VCVTPH2PS X0, Y0", "cpu.X86.F16C", ""},
		{"amd64", "VCVTPH2PS X0, Y0", "cpu.X86.AVX512F", ""},
		{"amd64", "VPCLMULQDQ $0, Z0, Z1, Z2", "cpu.X86.AVX512F", "[PCLMULQDQ]"},
		{"amd64", vpdpwssd, "cpu.X86.AVX2", "[AVXVNNI]"},
		{"amd64", vpdpwssd, "cpu.X86.AVXVNNI", ""},
		{"amd64", strings.Replace(vpdpwssd, "0x52", "0x50", 1), "cpu.X86.AVX2", "[AVXVNNI]"},                                            // VPDPBUSD
		{"amd64", strings.Replace(vpdpwssd, "0x52", "0x53", 1), "cpu.X86.AVX2", "[AVXVNNI]"},                                            // VPDPWSSDS
		{"amd64", strings.Replace(vpdpwssd, "0x52", "0x04", 1), "cpu.X86.AVX2", ""},                                                     // VPMADDUBSW
		{"amd64", strings.Replace(strings.Replace(vpdpwssd, "0x52", "0x50", 1), "0x75", "0x77", 1), "cpu.X86.AVXVNNI", "[AVXVNNIINT8]"}, // VPDPBSSD
		{"arm64", "VPMULL V0.D1, V1.D1, V2.Q1", "cpu.ARM64.PMULL", ""},
		{"arm64", "VPMULL2 V0.D2, V1.D2, V2.Q1", "cpu.ARM64.NEON", "[PMULL]"},
		{"arm64", "VPMULL V0.B8, V1.B8, V2.H8", "cpu.ARM64.NEON", ""},
		{"arm64", "VPMULL a, b, c", "cpu.ARM64.NEON", "[PMULL]"},     // in a macro
		{"arm64", "WORD $0x4E829420", "cpu.ARM64.FP16", "[DOTPROD]"}, // SDOT V0.4S, V1.16B, V2.16B
		{"arm64", "WORD $0x4E829420", "cpu.ARM64.DOTPROD", ""},
		{"arm64", "WORD $0x4E421420", "true", "[FP16]"}, // FADD V0.8H, V1.8H, V2.8H, one finding without NEON
		{"arm64", "WORD $0x4E421420", "cpu.ARM64.FP16", ""},
		{"arm64", "WORD $0x6E42C420", "cpu.ARM64.FP16", "[FCMA]"}, // FCMLA V0.8H, V1.8H, V2.8H, #0
	} {
		asm := "TEXT ·kernel(SB), 4, $0\n\t" + tt.instr + "\n\tRET\n"
		if got := missing(t, tt.goarch, asm, dispatchPrelude+"func D() { if "+tt.gate+" { kernel() } }\n"); got != tt.want {
			t.Errorf("%s behind %s: missing %q, want %q", tt.instr, tt.gate, got, tt.want)
		}
	}
	// The kernel needs AVX too, but a gate for AVX2 covers that, so there is one finding.
	asm := "#define ADD(a) VPADDD a, a, a\nTEXT ·kernel(SB), 4, $0\n\tVMOVD AX, X0\n\tADD(Y0)\n\tADD(Y1)\n\tRET\n"
	if got := missing(t, "amd64", asm, dispatchPrelude+"func D() { kernel() }\n"); got != "[AVX2]" {
		t.Errorf("instruction in a macro: missing %q, want [AVX2]", got)
	}
}

// TestInstructionNames pins the names that belong to a feature. One that its pattern loses would pass
// behind any gate.
func TestInstructionNames(t *testing.T) {
	for _, tt := range []struct{ feature, names string }{
		{"SSE3", "ADDSUBPD ADDSUBPS HADDPD HADDPS HSUBPD HSUBPS LDDQU MOVDDUP MOVSHDUP MOVSLDUP"},
		{"SSSE3", "PABSB PABSD PABSW PALIGNR PHADDD PHADDSW PHADDW PHSUBD PHSUBSW PHSUBW PMADDUBSW PMULHRSW " +
			"PSHUFB PSIGNB PSIGND PSIGNW"},
		{"SSE41", "BLENDPD BLENDPS BLENDVPD BLENDVPS DPPD DPPS EXTRACTPS INSERTPS MOVNTDQA MPSADBW PACKUSDW " +
			"PBLENDVB PBLENDW PCMPEQQ PEXTRB PEXTRD PEXTRQ PHMINPOSUW PINSRB PINSRD PINSRQ PMAXSB PMAXSD PMAXUD " +
			"PMAXUW PMINSB PMINSD PMINUD PMINUW PMOVSXBD PMOVSXBQ PMOVSXBW PMOVSXDQ PMOVSXWD PMOVSXWQ PMOVZXBD " +
			"PMOVZXBQ PMOVZXBW PMOVZXDQ PMOVZXWD PMOVZXWQ PMULDQ PMULLD PTEST ROUNDPD ROUNDPS ROUNDSD ROUNDSS"},
		{"SSE42", "CRC32B CRC32L CRC32Q CRC32W PCMPESTRI PCMPESTRM PCMPGTQ PCMPISTRI PCMPISTRM"},
		{"POPCNT", "POPCNTL POPCNTQ POPCNTW"},
		{"PCLMULQDQ", "PCLMULQDQ VPCLMULQDQ"},
		{"F16C", "VCVTPH2PS VCVTPS2PH"},
		{"BMI1", "ANDNL ANDNQ BEXTRL BEXTRQ BLSIL BLSIQ BLSMSKL BLSMSKQ BLSRL BLSRQ TZCNTL TZCNTQ TZCNTW"},
		{"BMI2", "BZHIL BZHIQ MULXL MULXQ PDEPL PDEPQ PEXTL PEXTQ RORXL RORXQ SARXL SARXQ SHLXL SHLXQ SHRXL SHRXQ"},
		{"LZCNT", "LZCNTL LZCNTQ LZCNTW"},
		// Neighbours of the names above that every amd64 CPU has.
		{"", "ANDNPD ANDNPS BSFQ BSRQ MOVNTO MOVSD MOVSS PACKSSLW PACKUSWB PANDN PCMPEQL PCMPGTL PEXTRW PINSRW " +
			"PMADDWL PMAXSW PMAXUB PMINSW PMINUB PMOVMSKB PMULHW PMULLW PMULULQ PSHUFD PSHUFHW PSHUFLW SHUFPS"},
	} {
		for name := range strings.FieldsSeq(tt.names) {
			got := slices.DeleteFunc(x86Features(name+" X0, X1"), func(f string) bool { return f == "AVX" })
			if strings.Join(got, " ") != tt.feature {
				t.Errorf("%s needs %q, want %q", name, got, tt.feature)
			}
		}
	}
}

// TestARM64WordFeature pins what a WORD needs, with words for the variants that the rows of
// arm64Encodings stand for, and for neighbours of these that need NEON or an extension that is not
// reported. The comments are the disassembly of objdump.
func TestARM64WordFeature(t *testing.T) {
	for _, tt := range []struct {
		word    uint32
		feature string
	}{
		{0x0E829420, "DOTPROD"}, // SDOT V0.2S, V1.8B, V2.8B
		{0x6E829420, "DOTPROD"}, // UDOT V0.4S, V1.16B, V2.16B
		{0x0FA2E020, "DOTPROD"}, // SDOT V0.2S, V1.8B, V2.4B[1]
		{0x4F82E020, "DOTPROD"}, // SDOT V0.4S, V1.16B, V2.4B[0]
		{0x6FA2E820, "DOTPROD"}, // UDOT V0.4S, V1.16B, V2.4B[3]
		{0x0EE0E022, "PMULL"},   // PMULL V2.1Q, V1.1D, V0.1D
		{0x4EE0E022, "PMULL"},   // PMULL2 V2.1Q, V1.2D, V0.2D
		{0x0E421420, "FP16"},    // FADD V0.4H, V1.4H, V2.4H
		{0x4E420C20, "FP16"},    // FMLA V0.8H, V1.8H, V2.8H
		{0x2EC22420, "FP16"},    // FCMGT V0.4H, V1.4H, V2.4H
		{0x7EC21420, "FP16"},    // FABD H0, H1, H2
		{0x0EF8F820, "FP16"},    // FABS V0.4H, V1.4H
		{0x6EF9F820, "FP16"},    // FSQRT V0.8H, V1.8H
		{0x0E79D820, "FP16"},    // SCVTF V0.4H, V1.4H
		{0x4EF9B820, "FP16"},    // FCVTZS V0.8H, V1.8H
		{0x0EF8C820, "FP16"},    // FCMGT V0.4H, V1.4H, #0.0
		{0x4E30F820, "FP16"},    // FMAXV H0, V1.8H
		{0x0EB0C820, "FP16"},    // FMINNMV H0, V1.4H
		{0x5E30D820, "FP16"},    // FADDP H0, V1.2H
		{0x0F021020, "FP16"},    // FMLA V0.4H, V1.4H, V2.H[0]
		{0x4F025020, "FP16"},    // FMLS V0.8H, V1.8H, V2.H[0]
		{0x4F329820, "FP16"},    // FMUL V0.8H, V1.8H, V2.H[7]
		{0x7F129020, "FP16"},    // FMULX H0, H1, V2.H[1]
		{0x4F1FE420, "FP16"},    // SCVTF V0.8H, V1.8H, #1
		{0x6F1FE420, "FP16"},    // UCVTF V0.8H, V1.8H, #1
		{0x0F10FC20, "FP16"},    // FCVTZS V0.4H, V1.4H, #16
		{0x6F1FFC20, "FP16"},    // FCVTZU V0.8H, V1.8H, #1
		{0x0F03FE00, "FP16"},    // FMOV V0.4H, #1.0
		{0x4F03FE00, "FP16"},    // FMOV V0.8H, #1.0
		{0x2E42CC20, "FCMA"},    // FCMLA V0.4H, V1.4H, V2.4H, #90
		{0x6E42C420, "FCMA"},    // FCMLA V0.8H, V1.8H, V2.8H, #0
		{0x2E42E420, "FCMA"},    // FCADD V0.4H, V1.4H, V2.4H, #90
		{0x6E42F420, "FCMA"},    // FCADD V0.8H, V1.8H, V2.8H, #270
		{0x2F623020, "FCMA"},    // FCMLA V0.4H, V1.4H, V2.H[1], #90
		{0x6F627820, "FCMA"},    // FCMLA V0.8H, V1.8H, V2.H[3], #270
		{0x6E82CC20, "FCMA"},    // FCMLA V0.4S, V1.4S, V2.4S, #90
		{0x6E82D420, "FCMA"},    // FCMLA V0.4S, V1.4S, V2.4S, #180
		{0x6F821020, "FCMA"},    // FCMLA V0.4S, V1.4S, V2.S[0], #0
		{0x6E82E420, "FCMA"},    // FCADD V0.4S, V1.4S, V2.4S, #90
		{0x6EC2E420, "FCMA"},    // FCADD V0.2D, V1.2D, V2.2D, #90
		{0x1EE22820, "FP16"},    // FADD H0, H1, H2
		{0x1FC20C20, "FP16"},    // FMADD H0, H1, H2, H3
		{0x1EE24820, "FP16"},    // FMAX H0, H1, H2
		{0x1EE04020, "FP16"},    // FMOV H0, H1
		{0x1EE20020, "FP16"},    // SCVTF H0, W1
		{0x9EF80020, "FP16"},    // FCVTZS X0, H1
		{0x1EE70020, "FP16"},    // FMOV H0, W1
		{0x1E23C020, ""},        // FCVT H0, S1
		{0x1EE24020, ""},        // FCVT S0, H1
		{0x1EE2C020, ""},        // FCVT D0, H1
		{0x0E217820, ""},        // FCVTL V0.4S, V1.4H
		{0x4E217820, ""},        // FCVTL2 V0.4S, V1.8H
		{0x0E216820, ""},        // FCVTN V0.4H, V1.4S
		{0x0E22E020, ""},        // PMULL V0.8H, V1.8B, V2.8B
		{0x4E22D420, ""},        // FADD V0.4S, V1.4S, V2.4S
		{0x4E62D420, ""},        // FADD V0.2D, V1.2D, V2.2D
		{0x4E62B420, ""},        // SQDMULH V0.8H, V1.8H, V2.8H
		{0x6E428420, ""},        // SQRDMLAH V0.8H, V1.8H, V2.8H, of RDM, which is not reported
		{0x6E42FC20, ""},        // BFDOT V0.4S, V1.8H, V2.8H, of BF16, which is not reported
		{0x6F520020, ""},        // MLA V0.8H, V1.8H, V2.H[1]
		{0x4F008420, ""},        // MOVI V0.8H, #1
	} {
		if got := arm64WordFeature(tt.word); got != tt.feature {
			t.Errorf("%#08x needs %q, want %q", tt.word, got, tt.feature)
		}
	}
}

// TestCheckDispatchConditions pins how the check reads && and ||. A
// disjunction only gates when both sides do, since either side alone can make
// it true; under a negation the roles of && and || swap.
func TestCheckDispatchConditions(t *testing.T) {
	for _, tt := range []struct {
		cond     string
		positive bool // the then-branch of `if cond` requires the feature
		negative bool // code after `if cond { return }` requires the feature
	}{
		{cond: "cpu.X86.AVX", positive: true},
		{cond: "cpu.X86.AVX && n > 8", positive: true},
		{cond: "cpu.X86.AVX || n > 8"},
		{cond: "cpu.X86.AVX || cpu.X86.AVX2", positive: true},
		{cond: "!(!cpu.X86.AVX || n < 8)", positive: true},
		{cond: "!(!cpu.X86.AVX && n < 8)"},
		{cond: "!cpu.X86.AVX", negative: true},
		{cond: "!cpu.X86.AVX || n < 8", negative: true},
		{cond: "!cpu.X86.AVX && n < 8"},
		{cond: "!(cpu.X86.AVX && n > 8)", negative: true},
		{cond: "!(cpu.X86.AVX || n > 8)"},
		{cond: "!cpu.X86.AVX && !cpu.X86.AVX2", negative: true},
	} {
		if got := missing(t, "amd64", avxKernel, dispatchPrelude+"func D(n int) { if "+tt.cond+" { kernel() } }\n") == ""; got != tt.positive {
			t.Errorf("if %s { kernel() }: accepted = %v, want %v", tt.cond, got, tt.positive)
		}
		if got := missing(t, "amd64", avxKernel, dispatchPrelude+"func D(n int) { if "+tt.cond+" { return }; kernel() }\n") == ""; got != tt.negative {
			t.Errorf("if %s { return }; kernel(): accepted = %v, want %v", tt.cond, got, tt.negative)
		}
	}
}

// TestCheckDispatchShapes pins which shapes of Go code around a kernel that needs AVX the check
// accepts. Most of the refused ones run the kernel without the feature although a test of the flag
// is near. safe is a correct dispatcher, so that only the code beside it can be at fault.
func TestCheckDispatchShapes(t *testing.T) {
	const (
		safe    = "func Safe() { if cpu.X86.AVX { kernel() } }\n"
		ungated = "[AVX]"
	)
	for _, tt := range []struct{ name, src, want string }{
		// Predicates.
		{"a predicate whose every non-false return is a gate", `
func ok(n int) bool { if n < 4 { return false }; return cpu.X86.AVX }
func D(n int) { if ok(n) { kernel() } }`, ""},
		{"a predicate with an ungated return true", `
func leaky(n int) bool { if n < 4 { return true }; return cpu.X86.AVX }
func D(n int) { if leaky(n) { kernel() } }`, ungated},
		{"a negated predicate", `
func ok() bool { return cpu.X86.AVX }
func D() { if !ok() { kernel() } }`, ungated},
		{"a return inside a nested function literal does not count", `
func p(n int) bool { f := func() bool { return true }; _ = f; return cpu.X86.AVX }
func D(n int) { if p(n) { kernel() } }`, ""},
		{"a predicate that returns a constant with the name false", `
const false = true
func ok(n int) bool { if n < 4 { return false }; return cpu.X86.AVX }
func D(n int) { if ok(n) { kernel() } }`, ungated},
		{"mutually recursive predicates", `
func p(n int) bool { return q(n) }
func q(n int) bool { return p(n) }
func D(n int) { if p(n) { kernel() } }`, ungated},
		{"a predicate with named results", `
func ok(n int) (r bool) { if n < 2 { r = true; return }; return cpu.X86.AVX }
func D(n int) { if ok(n) { kernel() } }`, ungated},
		{"a gate behind two variables and two predicates", `
var hasAVX = cpu.X86.AVX
func inner() bool { return hasAVX }
func outer() bool { return inner() }
var ok = outer()
func D(n int) { if ok && n > 8 { kernel() } }`, ""},

		// Switches.
		{"a tagged switch", `
func D(v bool) { switch v { case cpu.X86.AVX: kernel() } }`, ungated},
		{"a case entered by fallthrough", `
func D(n int) { switch { case n > 8: goto next; next: fallthrough; case cpu.X86.AVX: kernel() } }`, ungated},
		{"a case entered by fallthrough behind a switch", `
func D(n int) { switch { case n > 8: switch { case n > 9: fallthrough; default: }; next: fallthrough; case cpu.X86.AVX: kernel() } }`, ungated},
		{"a case behind one with a fallthrough inside a switch", `
func D(n int) { switch { case n > 8: switch { case n > 9: fallthrough; default: }; case cpu.X86.AVX: kernel() } }`, ""},
		{"a case list where every expression is a gate", `
func D(n int) { switch { case cpu.X86.AVX && n > 8, cpu.X86.AVX: kernel() } }`, ""},
		{"a case list with one ungated expression", `
func D(n int) { switch { case cpu.X86.AVX, n > 8: kernel() } }`, ungated},
		{"a use in a case list before the gate", `
func D() { switch { case kernel() && cpu.X86.AVX: } }`, ungated},
		{"the default clause next to a gated case", `
func D() { switch { case cpu.X86.AVX: default: kernel() } }`, ungated},

		// Order of evaluation.
		{"the right operand of && after a gate", `
func D(n int) { if cpu.X86.AVX && n > 8 && !kernel() {} }`, ""},
		{"the left operand of && before a gate", `
func D(n int) { if kernel() && cpu.X86.AVX && n > 8 {} }`, ungated},
		{"the right operand of || after a gate", `
func D() { if cpu.X86.AVX || kernel() {} }`, ungated},
		{"the right operand of || after a negated gate", `
func D() { if !cpu.X86.AVX || kernel() {} }`, ""},

		// Branches and early returns.
		{"the else branch of a gate", `
func D() { if cpu.X86.AVX { return } else { kernel() } }`, ungated},
		{"code after a negated gate that does not leave", `
func D(n int) { if !cpu.X86.AVX { n++ }; kernel() }`, ungated},
		{"code after a negated gate with an empty body", `
func D() { if !cpu.X86.AVX {}; kernel() }`, ungated},
		{"code after a negated gate that calls another function with the name panic", `
func panic(string) {}
func D() { if !cpu.X86.AVX { panic("no AVX") }; kernel() }`, ungated},
		{"code after an early return in the same case", `
func D(n int) { switch n { case 1: if !cpu.X86.AVX { return }; kernel() } }`, ""},
		{"code after an early return in the same select clause", `
func D(c chan int) { select { case <-c: if !cpu.X86.AVX { return }; kernel() } }`, ""},
		{"a use in a case list before an early return in the case", `
func D() { switch { case kernel(): if !cpu.X86.AVX { return } } }`, ungated},
		{"code before an early return", `
func D() { kernel(); if !cpu.X86.AVX { return } }`, ungated},
		{"code after a negated gate that panics", `
func D() { if !cpu.X86.AVX { panic("no AVX") }; kernel() }`, ""},
		{"a goto over an early return", `
func D(n int) { if n > 8 { goto run }; if !cpu.X86.AVX { return }; run: kernel() }`, ungated},
		{"a goto in a switch over an early return", `
func D(n int) { switch { case n > 8: goto run }; if !cpu.X86.AVX { return }; run: kernel() }`, ungated},

		{"the kernel as its own condition", `
func D() { if kernel() { kernel() } }`, ungated + ungated},

		// What a name stands for.
		{"package cpu under another name", `
var hasAVX = simdcpu.X86.AVX
func D() { if hasAVX { kernel() } }`, ""},
		{"another package with the name cpu", `
func D() { if syscpu.X86.AVX { kernel() } }`, ungated},
		{"a struct field with the name of the flag", `
func D(opts struct{ AVX bool }) { if opts.AVX { kernel() } }`, ungated},
		{"a copy of the flags", `
func D() { f := cpu.X86; f.AVX = true; if f.AVX { kernel() } }`, ungated},
		{"a variable with the name of the flag", `
var AVX = true
func D() { if AVX { kernel() } }`, ungated},
		{"a local variable that holds a gate", `
func D(n int) { ok := cpu.X86.AVX && n > 8; if ok { kernel() } }`, ""},
		{"a parameter that hides a package gate", `
var hasAVX = cpu.X86.AVX
func D(hasAVX bool) { if hasAVX { kernel() } }`, ungated},
		{"a local variable that hides a package gate", `
var hasAVX = cpu.X86.AVX
func D() { var hasAVX = true; if hasAVX { kernel() } }`, ungated},
		{"local variables that a call sets", `
var hasAVX = cpu.X86.AVX
func D(f func() (int, bool)) { _, ok := f(); var _, hasAVX = f(); if ok && hasAVX { kernel() } }`, ungated},

		// Flags that change.
		{"a package gate that init sets", `
var hasAVX = cpu.X86.AVX
func init() { hasAVX = true }
func D() { if hasAVX { kernel() } }`, ungated},
		{"a local gate that a short declaration sets again", `
func D() { ok := cpu.X86.AVX; n, ok := 1, true; if ok && n > 0 { kernel() } }`, ungated},
		{"a package gate that a range clause sets", `
var hasAVX = cpu.X86.AVX
func init() { for _, hasAVX = range []bool{true} {} }
func D() { if hasAVX { kernel() } }`, ungated},
		{"a package gate whose address is taken", `
var hasAVX = cpu.X86.AVX
func init() { p := &(hasAVX); *p = true }
func D() { if hasAVX { kernel() } }`, ungated},

		// Helpers.
		{"helpers that are used only behind a gate", `
func k() { kernel() }
func a() { k() }
func b() { k() }
func m() { a(); b() }
func D() { if cpu.X86.AVX { m() } }`, ""},
		{"a helper with one ungated use", `
func k() { kernel() }
func D() { if cpu.X86.AVX { k() } }
func E() { k() }`, ungated},
		{"a helper without a use", safe + `
func k() { kernel() }`, ungated},
		{"helpers that call each other", `
func j(n int) { if n > 0 { k(n - 1) } }
func k(n int) { kernel(); j(n) }
func D() { if cpu.X86.AVX { k(1) } }`, ungated},
		{"an exported helper", safe + `
func K() { kernel() }
func D() { if cpu.X86.AVX { K() } }`, ungated},
		{"a method", safe + `
type T struct{}
func (T) run() { kernel() }
func D() { if cpu.X86.AVX { T{}.run() } }`, ungated},
		{"a method that tests the flag", `
type T struct{}
func (T) run() { if cpu.X86.AVX { kernel() } }`, ""},
		{"an init function that tests the flag", `
func init() { if cpu.X86.AVX { kernel() } }`, ""},
		{"a main function that tests the flag", `
func main() { if cpu.X86.AVX { kernel() } }`, ""},

		// Uses that are not calls in a function.
		{"a package variable that is set by the kernel", safe + `
var ok = kernel()`, ungated},
		{"a value behind an imported key", safe + `
var runs = map[string]func() bool{foo.Name: kernel}`, ungated},
		{"a write to a gate behind an imported key", `
func D() { ok := cpu.X86.AVX; _ = map[string]*bool{foo.Name: &ok}; if ok { kernel() } }`, ungated},
		{"a use in a file that imports a path ending in the name of the helper", `
func bar() { kernel() }
func D() { if cpu.X86.AVX { bar() } }
func E() { bar() }`, ungated},
		{"a gate in a file that imports a path ending in the name of the gate", `
var bar = cpu.X86.AVX
func D() { if bar { kernel() } }`, ""},

		// Kernels that never run.
		{"a use in a function that nothing calls", `
func d() { if cpu.X86.AVX { kernel() } }`, "[]"},
		{"no use", "", "[]"},
		{"other things with the name of the kernel", `
type T struct { kernel func() bool }
func D(t T) { kernel := t.kernel; _ = T{kernel: kernel} }`, "[]"},
		{"a field with the name of the kernel in code that depends on an import", `
type T struct { kernel func() bool }
func D() { if cpu.X86.AVX { foo.New().(*T).kernel(); _ = map[string]T{foo.Name: {kernel: nil}} } }`, "[]"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := missing(t, "amd64", avxKernel, dispatchPrelude+tt.src+"\n"); got != tt.want {
				t.Errorf("missing %q, want %q", got, tt.want)
			}
		})
	}
	if got := missing(t, "amd64", strings.Replace(avxKernel, "(SB)", "+0 (SB)", 1), dispatchPrelude+safe); got != "" {
		t.Errorf("another spelling of the TEXT line: missing %q, want no finding", got)
	}
	issues, err := checkFiles(t, "linux", "amd64", map[string]string{
		"p.s":  strings.ReplaceAll(avxKernel, "kernel", "Kernel"),
		"p.go": strings.ReplaceAll(dispatchPrelude, "kernel", "Kernel"),
	})
	if err != nil || len(issues) != 1 || issues[0].Feature != featureAVX {
		t.Errorf("exported kernel: got %v, %v, want one finding about AVX", issues, err)
	}
}

// TestCheckDispatchReadsTheBuild pins that the check reads the files that go build selects for the
// target, which is not the host here: a use in a file without an architecture in its name counts,
// and a file for another target or behind a tag does not.
func TestCheckDispatchReadsTheBuild(t *testing.T) {
	const gated, ungated = "func D() { if cpu.X86.AVX || cpu.ARM64.NEON { kernel() } }\n", "func D() { kernel() }\n"
	for goarch, tag := range map[string]string{"amd64": "amd64.v1", "arm64": "arm64.v8.0"} {
		// Every Go release sets the regabiwrappers tag on the hosts that have these architectures.
		build := "plan9 && !cgo && !special && !goexperiment.regabiwrappers && " + tag
		files := map[string]string{
			"kernel_" + goarch + ".s": avxKernel,
			"kernel_riscv64.s":        "not read",
			"dispatch.go":             "//go:build " + build + "\n\n" + dispatchPrelude + ungated,
			"other.go":                "//go:build !(" + build + ")\n\n" + dispatchPrelude + gated,
			"dispatch_test.go":        "package p\n\nfunc init() { kernel() }\n",
		}
		issues, err := checkFiles(t, "plan9", goarch, files)
		if err != nil {
			t.Fatal(err)
		}
		if len(issues) != 1 || filepath.Base(issues[0].Pos.Filename) != "dispatch.go" || issues[0].Pos.Line != 16 {
			t.Errorf("%s: got %v, want one finding in line 16 of dispatch.go", goarch, issues)
		}
	}
}

// TestCheckDispatchUnreadable pins that code which the check cannot follow is an error or a finding.
func TestCheckDispatchUnreadable(t *testing.T) {
	const src = dispatchPrelude + "func D() { if cpu.X86.AVX || cpu.ARM64.NEON { kernel() } }\n"
	for _, tt := range []struct{ name, goarch, asm, src, want string }{
		{"static function", "amd64", avxKernel + "TEXT help<>(SB), 4, $0\n\tRET\n", src, "package qualifier"},
		{"static function with a middle dot", "amd64", avxKernel + "\tRET; TEXT ·help<>(SB), 4, $0\n\tRET\n", src, "static functions"},
		{"call", "amd64", "TEXT ·kernel(SB), 4, $0\n\tCALL ·other(SB)\n\tRET\n", src, "CALL"},
		{"jump to another function", "amd64", "TEXT ·kernel(SB), 4, $0\n\tJMP ·other(SB)\n", src, "not a label"},
		{"return into another function", "amd64", "TEXT ·kernel(SB), 4, $0\n\tRET ·other(SB)\n", src, "line 2"},
		{"no assembly for the target", "amd64", "//go:build arm64\n\n" + avxKernel, src, "no assembly file"},
		{"syntax error", "amd64", avxKernel, src + "}", "p.go:"},
		{"another architecture", "riscv64", avxKernel, src, "riscv64"},
		{"hand encoding from an expression", "arm64", "TEXT ·kernel(SB), 4, $0\n\tWORD $(1<<8)\n\tRET\n", src, "line 2"},
		{"header with unknown macros", "arm64", "#include \"m_arm64.h\"\n" + avxKernel, src, "line 1"},
		{"static function", "arm64", avxKernel + "TEXT help<>(SB), 4, $0\n\tRET\n", src, "line 4"},
		{"static function behind a kernel in its line", "arm64", "TEXT ·kernel(SB), 4, $0; RET; TEXT ·help<>(SB), 4, $0\n\tRET\n", src, "line 1"},
		{"function behind another statement", "arm64", "\tNOP; TEXT ·kernel(SB), 4, $0\n\tRET\n", src, "line 1"},
		{"function from a macro", "arm64", "#define KERNEL(name) TEXT name(SB), 4, $0; RET\nKERNEL(·kernel)\n", src, "line 1"},
		{"function in the body of a macro", "arm64", "#define KERNEL \\\nTEXT ·kernel(SB), 4, $0; RET\nKERNEL\n", src, "line 2"},
		{"macro that stands for TEXT", "arm64", "#define FN TEXT\nFN ·kernel(SB), 4, $0\n\tRET\n", src, "line 1"},
		{"jump to another kernel", "arm64", "TEXT ·kernel(SB), 4, $0\n\tB ·other(SB)\n", src, "line 2"},
		{"jump with blanks", "arm64", "TEXT ·kernel(SB), 4, $0\n\tNOP; JMP ·other + 0 ( SB )\n", src, "line 2"},
		{"return into another kernel", "arm64", "TEXT ·kernel(SB), 4, $0\n\tRET ·other(SB)\n", src, "line 2"},
		{"call of another kernel", "arm64", "TEXT ·kernel(SB), 4, $0\n\tBL ·other(SB)\n\tRET\n", src, "line 2"},
		{"jump in the line of the TEXT", "arm64", "TEXT ·kernel(SB), 4, $0; B ·other(SB)\n", src, "line 1"},
		{"call in a macro", "arm64", "#define HELP NOP; CALL ·other(SB)\n" + avxKernel, src, "line 1"},
		{"block comment", "arm64", "TEXT ·kernel(SB), 4, $0\n\tWORD $1 /* a */\n\tRET\n", src, "line 2"},
	} {
		_, err := checkFiles(t, "linux", tt.goarch, map[string]string{"p.s": tt.asm, "p.go": tt.src})
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: got error %v, want one that contains %q", tt.name, err, tt.want)
		}
	}
	if got := missing(t, "amd64", avxKernel, "package p\n"); got != "[]" {
		t.Errorf("kernel without a Go declaration: missing %q, want a finding without a feature", got)
	}
	// The check does not expand macros on arm64, so what one needs counts for every kernel. What another
	// kernel needs does not.
	const macro = "#define SDOT \\ // a comment\n\tVMOV V0.B16, V1.B16 \\\n\tWORD $0x4E829420\n"
	other := src + "func other()\nfunc E() { if cpu.ARM64.DOTPROD { other() } }\n"
	for _, tt := range []struct{ between, want string }{
		{macro, "[DOTPROD]"},
		{strings.Replace(macro, "WORD $0x4E829420", "RET", 1), "[NEON]"},
		{"TEXT_loop:\n\tWORD $0x4E829420\n\tB TEXT_loop\n", "[NEON]"},
	} {
		asm := "#include \"textflag.h\"\n#include \"go_asm.h\"\n#define NOP2 NOP; \\\n\tNOP\n" +
			"TEXT ·other(SB), 4, $0\n\tWORD $0x4E829420\n\tRET\n" + tt.between + "TEXT ·kernel(SB), 4, $0\n\tRET\n"
		if got := missing(t, "arm64", asm, other); got != tt.want {
			t.Errorf("%q before the kernel: missing %q, want %q", tt.between, got, tt.want)
		}
	}
}
