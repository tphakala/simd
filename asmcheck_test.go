package simd

import (
	"context"
	"maps"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/tphakala/simd/asmcheck"
)

// requireObjdumpEnv, when set in the environment, makes a missing aarch64
// objdump a hard failure instead of a skip-with-warning. CI sets it so the
// FP16 (.8H) cross-check cannot silently regress to "unchecked" if the
// binutils install ever breaks. Local runs without it stay green.
const requireObjdumpEnv = "SIMD_REQUIRE_OBJDUMP"

// findAsm returns every file under the module root whose name ends in suffix,
// skipping by name what the go command ignores in "./...": directories and
// files whose name starts with "." or "_", and directories named testdata or
// vendor. A worktree under .claude or a stale _old copy then does not reach
// the root checks. It does not look for go.mod, so a nested module or a
// worktree at a plain path is still walked.
func findAsm(t *testing.T, suffix string) []string {
	t.Helper()
	var files []string
	err := filepath.WalkDir(".", func(p string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		// The root arrives as "." and must not be skipped.
		if p == "." {
			return nil
		}
		name := d.Name()
		ignored := strings.HasPrefix(name, ".") || strings.HasPrefix(name, "_")
		if d.IsDir() {
			if ignored || name == "testdata" || name == "vendor" {
				return filepath.SkipDir
			}
			return nil
		}
		if !ignored && strings.HasSuffix(name, suffix) {
			// Normalize to forward slashes so reporting is identical on
			// Windows (WalkDir yields backslashes).
			files = append(files, filepath.ToSlash(p))
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walk: %v", err)
	}
	if len(files) == 0 {
		t.Fatalf("no *%s files found; is the test running from the module root?", suffix)
	}
	return files
}

// TestFindAsmSkipsIgnoredDirs pins the names findAsm skips: a worktree under
// .claude, an _old copy, testdata, a vendor tree or a file starting with _
// must not leak into the root checks.
func TestFindAsmSkipsIgnoredDirs(t *testing.T) {
	t.Chdir(t.TempDir())
	for _, p := range []string{
		"pkg/a_amd64.s",
		".claude/worktrees/w/pkg/b_amd64.s",
		"_old/c_amd64.s",
		"testdata/d_amd64.s",
		"vendor/m/e_amd64.s",
		"pkg/_f_amd64.s",
	} {
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, nil, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	got := findAsm(t, "_amd64.s")
	if want := []string{"pkg/a_amd64.s"}; !slices.Equal(got, want) {
		t.Errorf("findAsm = %q, want %q", got, want)
	}
}

// asmForeignInclude matches an #include of a header from another directory. A name without a slash is
// a header of the package or of the toolchain.
var asmForeignInclude = regexp.MustCompile(`(?m)^\s*#\s*include\s+"[^"]*/[^"]*"`)

// TestAsmIncludesStayInPackage asserts that an assembly file includes no header from another
// directory. Such a header is not part of the build cache key of the package, so a cached build
// would miss an edit there.
func TestAsmIncludesStayInPackage(t *testing.T) {
	if !asmForeignInclude.MatchString("TEXT\n # include \"../p/gate.h\"\n") || asmForeignInclude.MatchString("#include \"textflag.h\" // a/b\n") {
		t.Fatal("asmForeignInclude does not tell the two kinds of header apart")
	}
	for _, file := range findAsm(t, ".s") {
		src, err := os.ReadFile(file)
		if err != nil {
			t.Fatalf("read %s: %v", file, err)
		}
		if include := asmForeignInclude.FindString(string(src)); include != "" {
			t.Errorf("%s: %s is not part of the build cache key of the package", file, strings.TrimSpace(include))
		}
	}
}

// TestPackageGlobsSkipIgnoredFiles pins that the per-package file lists the
// dispatch checks read leave out files starting with "." or "_", which the go
// command does not build: a stale _old copy must not fail or change a check.
func TestPackageGlobsSkipIgnoredFiles(t *testing.T) {
	t.Chdir(t.TempDir())
	for name, src := range map[string]string{
		"a_amd64.go":    "package p\n\nfunc kept() {}\n",
		"_old_amd64.go": "package p\n\nfunc broken( {\n",
		"_old_amd64.s":  "TEXT ·old(SB), 4, $0\n\tVFMADD231PS Y0, Y1, Y2\n\tRET\n",
		".old_amd64.go": "package p\n\nfunc broken( {\n",
		".old_amd64.s":  "TEXT ·dot(SB), 4, $0\n\tVFMADD231PS Y0, Y1, Y2\n\tRET\n",
	} {
		if err := os.WriteFile(name, []byte(src), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if pf := parseAmd64Package(t, "."); pf.funcs["kept"] == nil {
		t.Errorf("parseAmd64Package lost kept from a_amd64.go")
	}
	if got := fmaKernels(t, "."); len(got) != 0 {
		t.Errorf("fmaKernels read an ignored file: %v", slices.Collect(maps.Keys(got)))
	}
}

// objdumpDirective is a WORD directive that golang.org/x/arch/arm64asm cannot
// decode (an ARMv8.2 half-precision .8H FP16 SIMD instruction, or a FEAT_DotProd
// SDOT/UDOT dot product), deferred to the objdump cross-check.
type objdumpDirective struct {
	line    int
	hex     uint32
	comment string
}

// deferredToObjdump reports whether a WORD directive that arm64asm cannot decode
// is nonetheless a sanctioned encoding to be cross-checked with objdump: an
// ARMv8.2 FP16 (.8H) SIMD instruction, or a FEAT_DotProd dot product (SDOT/UDOT,
// which arm64asm does not know). Anything else is treated as a real error.
func deferredToObjdump(comment string) bool {
	u := strings.ToUpper(comment)
	if strings.Contains(u, ".8H") {
		return true
	}
	mnem, _, _ := strings.Cut(strings.TrimSpace(u), " ")
	return mnem == "SDOT" || mnem == "UDOT"
}

// TestArm64WordEncodings decodes every hand-encoded WORD directive in the ARM64
// assembly and asserts it matches the instruction named in its comment.
// Instructions arm64asm can decode are checked directly; ARMv8.2 FP16 (.8H) and
// FEAT_DotProd (SDOT/UDOT) instructions, which it cannot decode, are
// cross-checked with an aarch64 objdump when one is available. Without objdump
// these directives are accepted unchecked (so the test stays green on machines
// lacking cross binutils) unless SIMD_REQUIRE_OBJDUMP is set, which CI does.
func TestArm64WordEncodings(t *testing.T) {
	tool := asmcheck.FindObjdump()
	if os.Getenv(requireObjdumpEnv) != "" && tool == "" {
		t.Fatalf("%s is set but no aarch64-capable objdump was found; install binutils-aarch64-linux-gnu", requireObjdumpEnv)
	}
	if tool == "" {
		t.Logf("no aarch64 objdump found; FP16 (.8H) encodings are accepted unchecked. "+
			"Install binutils-aarch64-linux-gnu, or set %s=1 to require the cross-check.", requireObjdumpEnv)
	}

	for _, file := range findAsm(t, "_arm64.s") {
		checkArm64File(t, file, tool)
	}
}

// TestArmWordEncodings is TestArm64WordEncodings for the 32-bit ARM assembly. Every
// WORD must carry its own comment, and armasm must decode it to that instruction.
func TestArmWordEncodings(t *testing.T) {
	for _, file := range findAsm(t, "_arm.s") {
		src, err := os.ReadFile(file)
		if err != nil {
			t.Fatalf("read %s: %v", file, err)
		}
		for _, d := range asmcheck.ScanSource(string(src)) {
			decoded, err := asmcheck.DecodeARM(d.Hex)
			if err != nil {
				// armasm does not know every valid encoding, so this is not proof of a
				// bad one: check it with an ARM objdump before changing the WORD.
				t.Errorf("%s:%d  0x%08X  claims=%q  armasm: %v", file, d.Line, d.Hex, d.Comment, err)
				continue
			}
			if res := asmcheck.VerifyDecoded(decoded, d.Comment); res.Status != asmcheck.Match {
				t.Errorf("%s:%d  0x%08X  claims=%q  decodes=%q", file, d.Line, d.Hex, res.Claimed, res.Decoded)
			}
		}
	}
}

// checkArm64File validates every WORD directive in one assembly file.
func checkArm64File(t *testing.T, file, tool string) {
	t.Helper()
	src, err := os.ReadFile(file)
	if err != nil {
		t.Fatalf("read %s: %v", file, err)
	}
	directives := asmcheck.ScanSource(string(src))

	// matched holds hexes proven to match their comment, whether decoded by
	// arm64asm or cross-checked by objdump. Uncommented repeats of a matched
	// hex are then accepted.
	matched := map[uint32]bool{}
	var deferred []objdumpDirective

	// Pass 1: every commented directive. Decodable ones are verified now;
	// undecodable ones (FP16 .8H, or SDOT/UDOT) are deferred to the objdump
	// cross-check.
	for _, d := range directives {
		if d.Source == asmcheck.NoComment {
			continue
		}
		res := asmcheck.Verify(d.Hex, d.Comment)
		switch res.Status {
		case asmcheck.Match:
			matched[d.Hex] = true
		case asmcheck.Mismatch:
			t.Errorf("%s:%d  0x%08X  claims=%q  decodes=%q", file, d.Line, d.Hex, res.Claimed, res.Decoded)
		case asmcheck.Undecodable:
			// ARMv8.2 FP16 (.8H) SIMD and FEAT_DotProd (SDOT/UDOT) are the only
			// sanctioned reasons arm64asm cannot decode a directive here; both are
			// cross-checked with objdump. Any other undecodable WORD (a malformed
			// encoding, or a future extension) is a real problem: fail loudly
			// instead of funneling it into the objdump fallback, which is lenient
			// when no objdump is installed.
			if !deferredToObjdump(d.Comment) {
				t.Errorf("%s:%d  0x%08X  undecodable WORD that is neither FP16 (.8H) nor DotProd (SDOT/UDOT): %q", file, d.Line, d.Hex, d.Comment)
				continue
			}
			deferred = append(deferred, objdumpDirective{line: d.Line, hex: d.Hex, comment: d.Comment})
		}
	}

	crossCheckObjdump(t, file, tool, deferred, matched)

	// Pass 2: uncommented directives must reuse a hex proven above.
	for _, d := range directives {
		if d.Source != asmcheck.NoComment {
			continue
		}
		if matched[d.Hex] {
			continue
		}
		t.Errorf("%s:%d  0x%08X  uncommented WORD, cannot validate (add a comment naming the instruction)", file, d.Line, d.Hex)
	}
}

// crossCheckObjdump verifies directives that arm64asm cannot decode (FP16 .8H,
// or SDOT/UDOT) by disassembling them with aarch64 objdump and comparing against
// their comments. When no objdump is available it accepts them (marking each hex
// matched so uncommented repeats pass) and relies on the warning and
// SIMD_REQUIRE_OBJDUMP gate in TestArm64WordEncodings.
func crossCheckObjdump(t *testing.T, file, tool string, deferred []objdumpDirective, matched map[uint32]bool) {
	t.Helper()
	if len(deferred) == 0 {
		return
	}
	if tool == "" {
		for _, d := range deferred {
			matched[d.hex] = true
		}
		return
	}

	hexes := make([]uint32, 0, len(deferred))
	for _, d := range deferred {
		hexes = append(hexes, d.hex)
	}
	decoded, err := asmcheck.DisassembleWords(context.Background(), tool, hexes)
	if err != nil {
		t.Fatalf("objdump cross-check of %s failed: %v", file, err)
	}

	for _, d := range deferred {
		got, ok := decoded[d.hex]
		if !ok {
			t.Errorf("%s:%d  0x%08X  objdump produced no disassembly", file, d.line, d.hex)
			continue
		}
		if res := asmcheck.VerifyDecoded(got, d.comment); res.Status == asmcheck.Match {
			matched[d.hex] = true
		} else {
			t.Errorf("%s:%d  0x%08X  claims=%q  objdump=%q", file, d.line, d.hex, res.Claimed, res.Decoded)
		}
	}
}

// TestNoUncheckedAmd64Encodings is a warn-only tripwire over hand-encoded amd64
// instructions, which are not covered by a decoder-based check the way the ARM64
// WORDs are. It logs what it finds and does not fail the build.
//
// It is not looking at an empty set: i16's AVX-VNNI kernel (VPDPWSSD) and i8's
// (VPDPBUSD, dotProduct4AVXVNNI) both carry BYTE directives, because the
// assembler knows only the EVEX form of those mnemonics, which faults on
// Alder Lake, so the VEX bytes are spelled out instead (#169). Those lines are
// what this test prints on every run. AVX-512 work that the assembler cannot
// express as mnemonics would land here too.
func TestNoUncheckedAmd64Encodings(t *testing.T) {
	var hits []string
	for _, p := range findAsm(t, "_amd64.s") {
		src, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		for i, line := range strings.Split(string(src), "\n") {
			trimmed := strings.TrimSpace(line)
			for _, kw := range []string{"BYTE $0x", "WORD $0x", "LONG $0x", "QUAD $0x"} {
				if strings.HasPrefix(trimmed, kw) {
					hits = append(hits, p+":"+strconv.Itoa(i+1)+"  "+trimmed)
				}
			}
		}
	}
	if len(hits) > 0 {
		t.Logf("WARNING: %d hand-encoded amd64 directive(s) are not decoder-checked:\n  %s",
			len(hits), strings.Join(hits, "\n  "))
	}
}

// TestNoGoroutineRegisterClobber fails if any hand-written assembly uses the
// register that holds the current goroutine pointer g as an instruction
// operand. Clobbering g is the single biggest footgun in hand-written Go
// assembly (see AGENTS.md): a latent, GC-time crash the moment the function
// gains a CALL into the runtime or a stack map. This is the regression guard
// for the hazard fixed in #57 (ConvolveDecimate) and #58 (realFFTUnpackAVX):
// scratch math must live in a non-reserved register (e.g. BX on amd64).
//
// Only operands are flagged; comments that name the register for documentation
// (the "BX (not R14) ..." convention notes) are ignored, so those reminders
// stay legal. R15 on amd64 is intentionally not flagged: it is sanctioned
// static scratch in this repo (see AGENTS.md), unlike g.
func TestNoGoroutineRegisterClobber(t *testing.T) {
	// g lives in R14 on amd64, R28 on arm64 and R10 on 32-bit arm; the spellings
	// matched per architecture are documented on asmcheck.GoroutineRegisterUses.
	regName := map[string]string{"amd64": "R14", "arm64": "R28/W28", "arm": "R10"}

	var violations []string
	for _, p := range findAsm(t, ".s") {
		var goarch string
		for arch := range regName {
			if strings.HasSuffix(p, "_"+arch+".s") {
				goarch = arch
			}
		}
		if goarch == "" {
			continue
		}
		src, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		uses, err := asmcheck.GoroutineRegisterUses(goarch, string(src))
		if err != nil {
			t.Fatal(err)
		}
		for _, u := range uses {
			violations = append(violations, p+":"+strconv.Itoa(u.Line)+
				"  uses "+regName[goarch]+" (goroutine g):  "+u.Text)
		}
	}
	if len(violations) > 0 {
		t.Errorf("goroutine-pointer register used as an operand in %d location(s); move scratch "+
			"to a non-reserved register (BX on amd64) and keep g untouched, see AGENTS.md:\n  %s",
			len(violations), strings.Join(violations, "\n  "))
	}
}

// singleRoundingKernel names a kernel whose scalar reference computes a*b+c
// (element-wise alpha*x+beta, or the products of a recurrence such as the biquad
// cascade's) as separate roundings: each product rounds to the element type
// (float32 or float64) before it is added. Its body must emit a distinct
// multiply and add, never a fused multiply-add: a consumer that reproduces the
// reference bit-for-bit (go-aac's quantize path #155; the f32/f64 Affine
// kernels' bit-identity to Scale then AddScalar, #298; the f64 radix-2 FFT stage
// and its consumers that reproduce a pure-Go butterfly bit-for-bit) depends on
// the intermediate rounding. Kernels whose exact reference has a multiply and an
// add that must stay separate even without an a*b+c shape (the f64 power-law
// quantizer) are listed too, so a fused rewrite fails the suite. See the package
// docs and #156.
type singleRoundingKernel struct {
	file, fn string
	mul, add string // the two separate mnemonics that must both appear
}

var singleRoundingKernels = []singleRoundingKernel{
	{"f32/f32_amd64.s", "float32ToInt32ScaleClampAVX", "VMULPS", "VADDPS"},
	{"f32/f32_arm64.s", "float32ToInt32ScaleClampNEON", "FMUL", "FADD"},
	{"f32/f32_amd64.s", "float32ToInt32ScaleClampSignedAVX", "VMULPS", "VADDPS"},
	{"f32/f32_arm64.s", "float32ToInt32ScaleClampSignedNEON", "FMUL", "FADD"},
	{"f32/f32_amd64.s", "float32ToUint8BucketAVX2", "VMULPS", "VADDPS"},
	{"f32/f32_arm64.s", "float32ToUint8BucketNEON", "FMUL", "FADD"},
	{"f32/f32_amd64.s", "int32ToFloat32ScaleAddAVX", "VMULPS", "VADDPS"},
	{"f32/f32_arm64.s", "int32ToFloat32ScaleAddNEON", "FMUL", "FADD"},
	{"f32/f32_amd64.s", "pairSumScaleAddAVX", "VMULPS", "VADDPS"},
	{"f32/f32_arm64.s", "pairSumScaleAddNEON", "FMUL", "FADD"},
	{"f32/f32_amd64.s", "affineAVX", "VMULPS", "VADDPS"},
	{"f32/f32_amd64.s", "affineAVX512", "VMULPS", "VADDPS"},
	{"f32/f32_amd64.s", "affineSSE", "MULPS", "ADDPS"},
	{"f32/f32_arm64.s", "affineNEON", "FMUL", "FADD"},
	{"f32/f32_amd64.s", "biquadCascade4AVX", "VMULPS", "VADDPS"},
	{"f32/f32_amd64.s", "biquadCascade8AVX2", "VMULPS", "VADDPS"},
	{"f32/f32_amd64.s", "biquadCascadePair4AVX", "VMULPS", "VADDPS"},
	{"f32/f32_arm64.s", "biquadCascade4NEON", "FMUL", "FADD"},
	{"f32/f32_arm64.s", "biquadCascade8NEON", "FMUL", "FADD"},
	{"f32/f32_arm64.s", "biquadCascadePair4NEON", "FMUL", "FADD"},
	{"f64/f64_amd64.s", "affineAVX", "VMULPD", "VADDPD"},
	{"f64/f64_amd64.s", "affineAVX512", "VMULPD", "VADDPD"},
	{"f64/f64_amd64.s", "affineSSE2", "MULPD", "ADDPD"},
	{"f64/f64_arm64.s", "affineNEON", "FMUL", "FADD"},
	{"f64/f64_amd64.s", "vecMatBlock32AVX", "VMULPD", "VADDPD"},
	{"f64/f64_amd64.s", "vecMatBlock16AVX", "VMULPD", "VADDPD"},
	{"f64/f64_amd64.s", "vecMatBlock4AVX", "VMULPD", "VADDPD"},
	{"f64/f64_arm64.s", "vecMatBlock16NEON", "FMUL", "FADD"},
	{"f64/f64_arm64.s", "vecMatBlock4NEON", "FMUL", "FADD"},
	{"f64/f64_arm64.s", "vecMatBlock2NEON", "FMUL", "FADD"},
	{"f64/f64_amd64.s", "autocorrStep4AVX", "VMULPD", "VADDPD"},
	{"f64/f64_amd64.s", "autocorrStep16AVX", "VMULPD", "VADDPD"},
	{"f64/f64_arm64.s", "autocorrStepNEON", "FMUL", "FADD"},
	{"f64/f64_amd64.s", "butterflyComplexStageAVX", "VMULPD", "VADDPD"},
	{"f64/f64_amd64.s", "butterflyComplexStageSSE2", "MULPD", "ADDPD"},
	{"f64/f64_arm64.s", "butterflyComplexStageNEON", "FMUL", "FADD"},

	{"f64/f64_amd64.s", "quantizePow34BandsSSE2", "MULPD", "ADDPD"},
	{"f64/f64_arm64.s", "quantizePow34BandsNEON", "FMUL", "FADD"},
}

// asmFuncBody returns the lines of the TEXT ·fn(...) block, from its TEXT line to
// the next TEXT line (or EOF). The header doc comment sits above the TEXT line
// and is deliberately excluded, so a comment mentioning "VFMADD" or "FMLA" (as
// the no-FMA kernels' own comments do) is not scanned.
func asmFuncBody(src, fn string) ([]string, bool) {
	lines := strings.Split(src, "\n")
	start := -1
	for i, l := range lines {
		if strings.HasPrefix(strings.TrimSpace(l), "TEXT ·"+fn+"(") {
			start = i
			break
		}
	}
	if start < 0 {
		return nil, false
	}
	end := len(lines)
	for i := start + 1; i < len(lines); i++ {
		if strings.HasPrefix(strings.TrimSpace(lines[i]), "TEXT ·") {
			end = i
			break
		}
	}
	return lines[start:end], true
}

// fusedMnemonicRe matches a fused multiply-add.
//
// VFMADD/VFNMADD/VFMSUB/VFNMSUB (amd64); FMADD/FMSUB/FNMADD/FNMSUB and the
// FMLA/FMLS vector forms (arm64). Deliberately excludes FMUL/FADD/FMAX/FMIN.
//
// FML[AS] carries an optional V because the two spellings reach this test by
// different routes: a WORD decoded through arm64asm yields the ARM spelling
// FMLA, while a source-level mnemonic yields Go's Plan 9 spelling VFMLA.
// Matching only the former would let a kernel written with the mnemonic (the
// form docs/assembly-encoding.md recommends for new kernels) fuse silently.
var fusedMnemonicRe = regexp.MustCompile(`^(VFN?M(ADD|SUB)|FN?M(ADD|SUB)|V?FML[AS])`)

var (
	defineHeadRe = regexp.MustCompile(`^#\s*define\s+\w+(\([^)]*\))?`)
	asmLabelRe   = regexp.MustCompile(`^\w+:`)
)

// lineMnemonics returns the mnemonic of each statement on one assembly line, a line of
// a #define body included. A WORD directive counts as the operation it encodes.
func lineMnemonics(line string) []string {
	line, _, _ = strings.Cut(line, "//")
	line = defineHeadRe.ReplaceAllString(strings.TrimSpace(line), "")
	var out []string
	for stmt := range strings.SplitSeq(line, ";") {
		stmt = asmLabelRe.ReplaceAllString(strings.TrimSpace(stmt), "")
		if hex, _, isWord := asmcheck.ParseWordLine(stmt); isWord {
			dec, err := asmcheck.Decode(hex)
			if err != nil {
				continue // undecodable words are TestArm64WordEncodings' job
			}
			stmt = dec
		}
		if f := strings.Fields(stmt); len(f) > 0 {
			out = append(out, strings.ToUpper(f[0]))
		}
	}
	return out
}

// TestLineMnemonics covers the line shapes that could hide an instruction from the two
// fused multiply-add checks. They would still pass if such a line were no longer read.
func TestLineMnemonics(t *testing.T) {
	for _, tc := range []struct {
		name, line string
		want       []string
	}{
		{"macro body", `    VFMADD231PS Y0, Y1, Y2 \`, []string{"VFMADD231PS"}},
		{"one-line macro", "#define MULADD(off, re) VFMADD231PS off(CX), re, re", []string{"VFMADD231PS"}},
		{"label", "loop: VFMADD231PS Y0, Y1, Y2", []string{"VFMADD231PS"}},
		{"two statements", "VMULPS Y0, Y1, Y2; VADDPS Y2, Y3, Y3", []string{"VMULPS", "VADDPS"}},
		{"WORD in a macro body", `    WORD $0x4E22CC20 \ // FMLA V0.4S, V1.4S, V2.4S`, []string{"FMLA"}},
		{"commented out", "// VFMADD231PS Y0, Y1, Y2", nil},
	} {
		if got := lineMnemonics(tc.line); !slices.Equal(got, tc.want) {
			t.Errorf("%s: %q gives %q, want %q", tc.name, tc.line, got, tc.want)
		}
	}
}

// singleRoundingFiles lists assembly files that may not hold a fused multiply-add
// anywhere, #define bodies included. TestNoFMAContract reads the lines of a TEXT and
// does not expand macros, so a fused instruction in a macro escapes it; a file whose
// arithmetic sits in macros belongs here instead of in singleRoundingKernels. ops are
// the separate multiplies and adds that must occur, so that a changed spelling cannot
// leave the check looking at nothing.
var singleRoundingFiles = []struct {
	file string
	ops  []string
}{
	{"f32/realfft_amd64.s", []string{"VMULPS", "VADDPS", "MULPS", "ADDPS"}},
	{"f32/realfft_arm64.s", []string{"FMUL", "FADD"}},
}

// TestNoFMAInSingleRoundingFiles is TestNoFMAContract for whole files.
func TestNoFMAInSingleRoundingFiles(t *testing.T) {
	for _, f := range singleRoundingFiles {
		src, err := os.ReadFile(f.file)
		if err != nil {
			t.Fatalf("%s: %v", f.file, err)
		}
		seen := map[string]bool{}
		for i, line := range strings.Split(string(src), "\n") {
			for _, mnem := range lineMnemonics(line) {
				seen[mnem] = true
				if fusedMnemonicRe.MatchString(mnem) {
					t.Errorf("%s:%d: fused %s in a file whose kernels round every product (see #156)", f.file, i+1, mnem)
				}
			}
		}
		for _, op := range f.ops {
			if !seen[op] {
				t.Errorf("%s: no %s found, so the check no longer reads this file's arithmetic", f.file, op)
			}
		}
	}
}

// TestNoFMAContract enforces the single-rounding contract (#156): the
// listed kernels must contain a separate multiply and add and no fused
// multiply-add. amd64 instructions are read as mnemonics; arm64 vector-float
// ops are WORD-encoded, so each WORD is decoded through arm64asm and the decoded
// mnemonic is checked (a WORD-encoded FMLA is caught even though the source text
// is a hex literal).
func TestNoFMAContract(t *testing.T) {
	for _, k := range singleRoundingKernels {
		src, err := os.ReadFile(k.file)
		if err != nil {
			t.Fatalf("%s: %v", k.file, err)
		}
		body, ok := asmFuncBody(string(src), k.fn)
		if !ok {
			t.Fatalf("%s: TEXT ·%s not found (renamed? update singleRoundingKernels)", k.file, k.fn)
		}

		var mulSeen, addSeen bool
		for _, line := range body {
			for _, mnem := range lineMnemonics(line) {
				if fusedMnemonicRe.MatchString(mnem) {
					t.Errorf("%s ·%s: forbidden fused %s in a single-rounding kernel; emit a "+
						"separate %s then %s so the product rounds to the element type first (see #156)",
						k.file, k.fn, mnem, k.mul, k.add)
				}
				switch mnem {
				case k.mul:
					mulSeen = true
				case k.add:
					addSeen = true
				}
			}
		}
		if !mulSeen || !addSeen {
			t.Errorf("%s ·%s: the two-rounding multiply+add must be present and unfused, "+
				"but got %s=%v %s=%v (see #156)", k.file, k.fn, k.mul, mulSeen, k.add, addSeen)
		}
	}
}
