package asmcheck

// This file checks the Go code that calls an assembly function (a kernel). A kernel that runs on a
// CPU without a feature it needs faults with SIGILL, and a kernel that never runs is not noticed at
// all, because the Go code beside it gives the same results.

import (
	"fmt"
	"go/ast"
	"go/build"
	"go/parser"
	"go/token"
	"go/types"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// DispatchIssue is one finding of CheckDispatch.
type DispatchIssue struct {
	// Pos is the place in the Go code that names the kernel, or the declaration or the TEXT line of
	// the kernel if the finding is not about one place.
	Pos token.Position
	// Kernel is the name of the assembly function.
	Kernel string
	// Feature is the feature that the kernel needs and the Go code does not test, spelled like the
	// field of cpu.Features if it has one, for example AVX2, FMA or NEON. It is empty if the finding
	// is not about a feature.
	Feature string
	// Message explains the finding.
	Message string
}

// cpuPackage is the import path of the package whose flags count as gates.
const cpuPackage = "github.com/tphakala/simd/cpu"

// The features that a kernel can need, spelled like the fields of cpu.Features.
const (
	featureSSE3      = "SSE3"
	featureSSSE3     = "SSSE3"
	featureSSE41     = "SSE41"
	featureSSE42     = "SSE42"
	featureAVX       = "AVX"
	featureAVX2      = "AVX2"
	featureAVX512    = "AVX512F"
	featureAVX512VL  = "AVX512VL"
	featureFMA       = string(X86FeatureFMA)
	featureF16C      = "F16C"
	featureAVXVNNI   = "AVXVNNI"
	featureBMI1      = "BMI1"
	featureBMI2      = "BMI2"
	featureLZCNT     = "LZCNT"
	featurePOPCNT    = "POPCNT"
	featurePCLMULQDQ = "PCLMULQDQ"
	featureNEON      = "NEON"
	featureFP16      = "FP16"
	featureDOTPROD   = "DOTPROD"
	featurePMULL     = "PMULL"

	// These have no field in cpu.Features, so no guard proves them.
	featureVNNIINT8 = "AVXVNNIINT8"
	featureFCMA     = "FCMA"
)

// x86Tiers orders the flags so that each of the SSE levels, AVX, AVX2, AVX512F and AVX512VL is proven
// by its own flag and by every one behind it. F16C and AVXVNNI stand there only for what they prove.
var x86Tiers = []string{
	featureSSE3, featureSSSE3, featureSSE41, featureSSE42, featureAVX, featureF16C, featureAVX2, featureAVXVNNI, featureAVX512, featureAVX512VL,
}

// tiersFrom returns the flags of x86Tiers from the given one on.
func tiersFrom(flag string) []string { return x86Tiers[slices.Index(x86Tiers, flag):] }

// establishedBy lists, for each feature, the flags of package cpu that prove it besides its own. A
// feature that is not in it has only its own flag.
//
// Package cpu sets AVXVNNI only together with AVX2, and F16C only together with AVX. SIMD_DISABLE
// clears the AVX-512 flags with AVX2, AVX2 with AVX, AVX with any SSE level, and every arm64 flag
// with NEON. Every part with AVX implements SSE4.2 and POPCNT, every part with AVX512F FMA3 and
// F16C, and every part with AVX512VL AVX512F.
//
// FMA does not prove AVX, although package cpu sets it only together with AVX: a guard then names
// the vector tier that its kernel needs. AVX2 does not prove FMA, because they are two CPUID bits.
var establishedBy = map[string][]string{
	featureSSE3:   tiersFrom(featureSSE3),
	featureSSSE3:  tiersFrom(featureSSSE3),
	featureSSE41:  tiersFrom(featureSSE41),
	featureSSE42:  tiersFrom(featureSSE42),
	featureAVX:    tiersFrom(featureAVX),
	featureAVX2:   tiersFrom(featureAVX2),
	featureAVX512: tiersFrom(featureAVX512),
	featureFMA:    tiersFrom(featureAVX512),
	featureF16C:   tiersFrom(featureAVX512),
	featurePOPCNT: tiersFrom(featureAVX),
	featureNEON:   {featureFP16, featurePMULL, featureDOTPROD, "SVE", "SVE2"},
}

// dispatchTargets holds, for each GOARCH, the tag that the go command sets by default, the variable
// of package cpu with the flags, and the function that finds the kernels in a source.
var dispatchTargets = map[string]struct {
	tag   string
	flags string
	scan  func(src string) ([]dispatchKernel, error)
}{
	"amd64":     {"amd64.v1", "X86", scanAMD64Kernels},
	goarchARM64: {"arm64.v8.0", "ARM64", scanARM64Kernels},
}

// dispatchKernel is an assembly function and the features that it needs.
type dispatchKernel struct {
	name  string
	line  int
	needs []featureUse
}

// featureUse is the first instruction of a kernel that needs a feature.
type featureUse struct {
	feature string
	line    int
	text    string
}

// need adds a use, unless an earlier instruction needs the same feature.
func (k *dispatchKernel) need(use featureUse) {
	if !slices.ContainsFunc(k.needs, func(u featureUse) bool { return u.feature == use.feature }) {
		k.needs = append(k.needs, use)
	}
}

// CheckDispatch reports where the Go code of the package in dir can run an assembly function (a
// kernel) on a CPU without a feature that the kernel needs, and which kernels it never runs. It
// reads the files that go build selects for goos and goarch, without cgo, build tags and
// goexperiment tags.
//
// The features of a kernel come from its instructions. Each is spelled like the field of
// cpu.Features in github.com/tphakala/simd/cpu. On amd64 they are SSE3, SSSE3, SSE41, SSE42, AVX,
// AVX2, AVX512F, AVX512VL, FMA, F16C, AVXVNNI, BMI1, BMI2, LZCNT, POPCNT and PCLMULQDQ, after macro
// expansion. AVX, AVX2 and AVX-512 are told apart like in ScanX86Source. AVX-512 means
// AVX512VL, which proves AVX512F too, for the 128 and 256-bit forms of an instruction that also has a
// 512-bit form, and AVX512F for any other. A hand-encoded instruction counts as AVX2, or as AVXVNNI if
// it belongs to that extension.
//
// An arm64 kernel always needs NEON. FP16, DOTPROD and PMULL come from its WORD directives, which
// are decoded, and from VPMULL. Macros are not expanded there: what the body of a macro needs counts
// for every kernel of the file.
//
// Two features have no field in cpu.Features, so no test proves them: AVXVNNIINT8, for hand-encoded
// instructions, and FCMA. CheckDispatch reports no other feature, such as AVX512BW, SVE, or the
// VPCLMULQDQ extension for Y and Z registers.
//
// A use of a kernel has to be behind a test of a cpu.X86 field of that package, or of a cpu.ARM64
// field on arm64. The test can be in the condition of an if, for its body but not for an else, in a
// case of a switch without a tag, to the left of && or ||, or in an earlier if that returns or
// panics, in a block or clause around the use that has no goto. It can read the field itself, a
// variable that is set only where it is declared, or a function of the package with an unnamed
// result whose every return is false or such a test, up to four of these deep. A use without a test
// is fine in a function that is not exported and not a method, if every use of that function is
// behind a test.
//
// A parameter, a struct field, a variable that is assigned later and a function of package cpu such
// as HasAVX2 prove nothing, whatever their value. Some code that depends on another package is not
// resolved, such as the value behind a key from that package in a map literal: a test there proves
// nothing, and a name there counts as the function or variable of the package in dir that is spelled
// like it. So a local variable there with the name of a kernel can hide that the kernel never runs.
//
// A kernel is never run if no exported function, method, init or main function or package variable
// leads to it. A function without a Go body whose TEXT line is not found is reported as well.
//
// CheckDispatch trusts the flags in package cpu. It does not see what other packages do, a function
// that go:linkname gives to one of them, or a kernel that arm64 assembly runs through a register or
// through a macro that stands for the jump or for its target.
//
// It returns an error if the package has no assembly for the target, if a file does not parse, and
// for a goarch other than amd64 and arm64. On amd64 it returns one for assembly that
// ScanX86UpperState cannot read, such as a CALL or a jump to another function, for a RET with a
// target, and for a static function. On arm64 it returns one for a block comment, a hand encoding other than a WORD with an
// integer literal, a header other than textflag.h and go_asm.h, a call or a jump to a function, and
// a TEXT that stands in a macro, does not start its line, or is not of the form TEXT ·name(SB), such
// as a static one.
func CheckDispatch(dir, goos, goarch string) ([]DispatchIssue, error) {
	target, ok := dispatchTargets[goarch]
	if !ok {
		return nil, fmt.Errorf("asmcheck: no dispatch rules for goarch %q", goarch)
	}
	ctx := build.Default
	ctx.GOOS, ctx.GOARCH, ctx.CgoEnabled = goos, goarch, false
	ctx.BuildTags, ctx.ToolTags = nil, []string{target.tag}
	files, err := ctx.ImportDir(dir, 0)
	if err != nil {
		return nil, fmt.Errorf("asmcheck: %w", err)
	}
	if len(files.SFiles) == 0 {
		return nil, fmt.Errorf("asmcheck: no assembly file in %s builds for %s/%s", dir, goos, goarch)
	}
	p, err := parseDispatch(dir, files.GoFiles, target.flags)
	if err != nil {
		return nil, err
	}
	var issues []DispatchIssue
	assembled := map[string]bool{}
	for _, name := range files.SFiles {
		file := filepath.Join(dir, name)
		src, err := os.ReadFile(file)
		if err != nil {
			return nil, fmt.Errorf("asmcheck: %w", err)
		}
		kernels, err := target.scan(string(src))
		if err != nil {
			return nil, fmt.Errorf("asmcheck: %s: %w", file, err)
		}
		for _, k := range kernels {
			assembled[k.name] = true
			issues = append(issues, p.check(file, k)...)
		}
	}
	for _, fn := range p.bodyless {
		if !assembled[fn.Name] {
			issues = append(issues, DispatchIssue{Pos: p.fset.Position(fn.Pos()), Kernel: fn.Name,
				Message: fmt.Sprintf("%s has no Go body, and its TEXT line was not found, so its dispatch is not checked", fn.Name)})
		}
	}
	return issues, nil
}

// staticTextRe matches the TEXT statement of a static function, which Go code cannot call.
var staticTextRe = regexp.MustCompile(`^TEXT\s+·\w+\s*<\s*>`)

// scanAMD64Kernels returns the kernels in an AMD64 assembly source, with macros expanded.
func scanAMD64Kernels(src string) ([]dispatchKernel, error) {
	texts, err := parseX86Texts(src)
	if err != nil {
		return nil, err
	}
	kernels := make([]dispatchKernel, 0, len(texts))
	for _, t := range texts {
		if staticTextRe.MatchString(t.stmt) {
			return nil, fmt.Errorf("line %d: %s: static functions are not modeled", t.kernel.Line, t.stmt)
		}
		k := dispatchKernel{name: t.kernel.Name, line: t.kernel.Line}
		for _, n := range t.nodes {
			if n.kind == upperRet && n.text != mnemRET {
				return nil, fmt.Errorf("line %d: %s: a jump to another function is not modeled", n.line, n.text)
			}
			for _, feature := range x86Features(n.text) {
				k.need(featureUse{feature, n.line, n.text})
			}
			if op := n.vex3[vex3Opcode]; op >= firstVNNI && op <= lastVNNI {
				feature := featureAVXVNNI
				if n.vex3[vex3LByte]&vex3PPMask != vex3PP66 {
					feature = featureVNNIINT8
				}
				k.need(featureUse{feature, n.line, n.text})
			}
		}
		kernels = append(kernels, k)
	}
	return kernels, nil
}

// x86Instructions holds the instructions of each feature that x86InstrLevel and x86InstrFeature do
// not know, by the names of the Go assembler. No other name of it belongs to one of these features.
var x86Instructions = []struct {
	feature string
	re      *regexp.Regexp
}{
	{featureSSE3, regexp.MustCompile(`^(?:ADDSUB|HADD|HSUB)P[DS]\b|^(?:LDDQU|MOVDDUP|MOVS[HL]DUP)\b`)},
	{featureSSSE3, regexp.MustCompile(`^(?:PABS[BDW]|PALIGNR|PH(?:ADD|SUB)(?:D|S?W)|PMADDUBSW|PMULHRSW|PSHUFB|PSIGN[BDW])\b`)},
	{featureSSE41, regexp.MustCompile(`^(?:BLENDV?P[DS]|DPP[DS]|EXTRACTPS|INSERTPS|MOVNTDQA|MPSADBW|PACKUSDW|PBLENDVB|PBLENDW|` +
		`PCMPEQQ|P(?:EXT|INS)R[BDQ]|PHMINPOSUW|P(?:MAX|MIN)(?:S[BD]|U[DW])|PMOV[SZ]X[BDWQ]+|PMUL[DL][DQ]|PTEST|ROUND[PS][DS])\b`)},
	{featureSSE41, regexp.MustCompile(`^PEXTRW\b.*\)$`)}, // to memory; the form with a register is SSE2
	{featureSSE42, regexp.MustCompile(`^(?:CRC32[BLQW]|PCMP[EI]STR[IM]|PCMPGTQ)\b`)},
	{featurePOPCNT, regexp.MustCompile(`^POPCNT[LQW]\b`)},
	{featurePCLMULQDQ, regexp.MustCompile(`^V?PCLMULQDQ\b`)},
	{featureF16C, regexp.MustCompile(`^VCVTP(?:H2PS|S2PH)\b`)},
	// Without its feature, TZCNT runs as BSF and LZCNT as BSR, which give other results. The other
	// instructions of BMI1 and BMI2 are VEX-encoded, but need no AVX.
	{featureBMI1, regexp.MustCompile(`^(?:(?:ANDN|BEXTR|BLSI|BLSMSK|BLSR)[LQ]|TZCNT[LQW])\b`)},
	{featureBMI2, regexp.MustCompile(`^(?:BZHI|MULX|PDEP|PEXT|RORX|SARX|SHLX|SHRX)[LQ]\b`)},
	{featureLZCNT, regexp.MustCompile(`^LZCNT[LQW]\b`)},
}

// The opcodes of AVX-VNNI in map 0F38, from VPDPBUSD to VPDPWSSDS, with the prefix 66. With another
// one, 0x50 and 0x51 are AVX-VNNI-INT8.
const (
	firstVNNI = 0x50
	lastVNNI  = 0x53
)

// x86Features returns the features that one AMD64 instruction needs.
func x86Features(instr string) []string {
	var features []string
	level, _ := x86InstrLevel(instr)
	avx, _ := x86InstrNeedsAVX(instr)
	mnem, _, operands := splitX86Instr(instr)
	switch {
	case level == X86LevelAVX512 && isVEXMnemonic(mnem) && !zmmRe.MatchString(operands) && !fixedLengthMnemonics[mnem]:
		features = append(features, featureAVX512VL) // the 128 or 256-bit form of a wider one
	case level == X86LevelAVX512:
		features = append(features, featureAVX512)
	case level == X86LevelAVX2:
		features = append(features, featureAVX2)
	case avx:
		features = append(features, featureAVX)
	}
	if feature, _ := x86InstrFeature(instr); feature != "" {
		features = append(features, string(feature))
	}
	canonical := mnem + " " + operands
	for _, x := range x86Instructions {
		if x.re.MatchString(canonical) {
			features = append(features, x.feature)
		}
	}
	return features
}

// arm64TextRe matches the TEXT statement of a function that Go code can call, and captures its name.
var arm64TextRe = regexp.MustCompile(`^TEXT\s+·(\w+)\(SB\)`)

var arm64AnyTextRe = regexp.MustCompile(`\bTEXT\b`)

// arm64JumpRe matches a call or a jump to a function.
var arm64JumpRe = regexp.MustCompile(`\b(?:B[A-Z]*|JMP|CALL|RET)\s[^;,]*\(\s*SB\s*\)`)

var arm64IncludeRe = regexp.MustCompile(`^#\s*include\b`)

// pmullRe matches a polynomial multiply. The one with .H8 results is part of NEON.
var pmullRe = regexp.MustCompile(`\bVPMULL2?\b[^;]*`)

// arm64Encodings holds the encodings of the features above NEON. The first match counts. The rows
// for the vector instructions cover the scalar forms too, see arm64WordFeature. The assembler of
// Go 1.27 has a name for none of them but PMULL.
var arm64Encodings = []struct {
	mask, bits uint32
	feature    string
}{
	{0x9FE0FC00, 0x0E809400, featureDOTPROD}, // SDOT, UDOT
	{0x9FC0F400, 0x0F80E000, featureDOTPROD}, // SDOT, UDOT by element
	{0xBFE0FC00, 0x0EE0E000, featurePMULL},   // PMULL, PMULL2 to 1Q
	{0xFFFF7C00, 0x1EE24000, ""},             // FCVT from half to single and to double precision
	{0x7EC00000, 0x1EC00000, featureFP16},    // any other scalar instruction on half precision
	{0x9F60C400, 0x0E400400, featureFP16},    // three registers: FADD, FMLA, FCMGT
	{0x9F7E0C00, 0x0E780800, featureFP16},    // two registers: FABS, FSQRT, FCMGT with zero, SCVTF
	{0xBF7FCC00, 0x0E30C800, featureFP16},    // across or pairwise: FMAXV, FMINNMV, scalar FADDP
	{0x9FC03400, 0x0F001000, featureFP16},    // by element: FMLA, FMLS, FMUL, FMULX
	{0x9FF0E400, 0x0F10E400, featureFP16},    // fixed point: SCVTF, UCVTF, FCVTZS, FCVTZU
	{0xBFF8FC00, 0x0F00FC00, featureFP16},    // FMOV of a constant
	{0xBF20E400, 0x2E00C400, featureFCMA},    // FCMLA, on half precision FP16 too
	{0xBF20EC00, 0x2E00E400, featureFCMA},    // FCADD, on half precision FP16 too
	{0xBF009400, 0x2F001000, featureFCMA},    // FCMLA by element, on half precision FP16 too
}

// arm64WordFeature returns the feature above NEON that an ARM64 instruction word needs, or "".
func arm64WordFeature(w uint32) string {
	// The scalar form of a NEON instruction differs from the vector form with Q set in one bit.
	const vector, scalar = 0x4E000000, 0x5E000000
	if w&scalar == scalar {
		w ^= vector ^ scalar
	}
	for _, e := range arm64Encodings {
		if w&e.mask == e.bits {
			return e.feature
		}
	}
	return ""
}

// scanARM64Kernels returns the kernels in an ARM64 assembly source. Every one counts as a NEON
// kernel. What a macro needs counts for every kernel of the file, because each of them can use it.
func scanARM64Kernels(src string) ([]dispatchKernel, error) {
	kernels := []dispatchKernel{{}} // the first one collects what macros need
	inMacro := false
	for i, raw := range strings.Split(src, "\n") {
		line, err := upperStripLine(raw, i+1)
		if err != nil {
			return nil, err
		}
		if arm64IncludeRe.MatchString(line) && !strings.HasSuffix(line, `"textflag.h"`) && !strings.HasSuffix(line, `"go_asm.h"`) {
			return nil, fmt.Errorf("line %d: %s: a header could define macros the check cannot see", i+1, line)
		}
		inMacro = inMacro || strings.HasPrefix(line, "#")
		texts, text := len(arm64AnyTextRe.FindAllString(line, -1)), arm64TextRe.FindStringSubmatch(line)
		switch {
		case texts > 1, texts == 1 && (text == nil || inMacro):
			return nil, fmt.Errorf("line %d: %s: only TEXT ·name(SB) at the start of a line, outside a macro, is modeled", i+1, line)
		case arm64JumpRe.MatchString(line):
			return nil, fmt.Errorf("line %d: %s: a call or a jump to another function is not modeled", i+1, line)
		case text != nil:
			kernels = append(kernels, dispatchKernel{text[1], i + 1, []featureUse{{featureNEON, i + 1, line}}})
		}
		k := &kernels[len(kernels)-1]
		if inMacro {
			k = &kernels[0]
		}
		inMacro = inMacro && strings.HasSuffix(line, `\`)
		if slices.ContainsFunc(pmullRe.FindAllString(line, -1), func(s string) bool { return !strings.Contains(s, ".H8") }) {
			k.need(featureUse{featurePMULL, i + 1, line})
		}
		for _, d := range ScanSource(line) {
			if d.Err != nil {
				return nil, fmt.Errorf("line %d: %w", i+1, d.Err)
			}
			if feature := arm64WordFeature(d.Hex); feature != "" {
				k.need(featureUse{feature, i + 1, line})
			}
		}
	}
	shared, kernels := kernels[0], kernels[1:]
	for i := range kernels {
		for _, use := range shared.needs {
			kernels[i].need(use)
		}
	}
	return kernels, nil
}

// dispatchPackage is the Go code of a package for one target. Identifiers are resolved to objects,
// so a parameter with the name of a flag is not that flag.
type dispatchPackage struct {
	flags    string // the variable of package cpu that has the flags of the target
	fset     *token.FileSet
	info     *types.Info
	scope    *types.Scope
	refs     map[types.Object][]codePath    // where the code names a function of the package
	values   map[types.Object]ast.Expr      // what a variable is defined with
	written  map[types.Object]bool          // variables that are assigned, or whose address is taken
	lost     map[string]bool                // the same, by name, in code that the type checker leaves out
	funcs    map[types.Object]*ast.FuncDecl // the functions of the package
	bodyless []*ast.Ident                   // the names of the functions without a Go body
}

// codePath is a place in the code: the nodes from the top-level declaration down to an identifier.
type codePath []ast.Node

// parseDispatch parses the named files in dir and resolves their identifiers.
//
// The type checker gets no importer. It then reports an error for every import, which does not
// matter here, and continues with a package that has only the import path. So the check needs no
// dependencies, and it works for any target.
func parseDispatch(dir string, names []string, flags string) (*dispatchPackage, error) {
	p := &dispatchPackage{
		flags:   flags,
		fset:    token.NewFileSet(),
		info:    &types.Info{Defs: map[*ast.Ident]types.Object{}, Uses: map[*ast.Ident]types.Object{}},
		refs:    map[types.Object][]codePath{},
		values:  map[types.Object]ast.Expr{},
		written: map[types.Object]bool{},
		lost:    map[string]bool{},
		funcs:   map[types.Object]*ast.FuncDecl{},
	}
	files := make([]*ast.File, 0, len(names))
	for _, name := range names {
		f, err := parser.ParseFile(p.fset, filepath.Join(dir, name), nil, parser.SkipObjectResolution)
		if err != nil {
			return nil, fmt.Errorf("asmcheck: %w", err)
		}
		for _, spec := range f.Imports {
			// Without an importer the name of a package is a guess from its path. A wrong one could take
			// the name of the package with the flags, or of a declaration, so only that package gets one.
			importPath, _ := strconv.Unquote(spec.Path.Value)
			if spec.Name == nil && importPath != cpuPackage && importPath != "unsafe" {
				spec.Name = ast.NewIdent("_")
			}
		}
		files = append(files, f)
	}
	conf := types.Config{Error: func(error) {}}
	pkg, _ := conf.Check(dir, p.fset, files, p.info) // the error is the first one of the many
	p.scope = pkg.Scope()
	for _, f := range files {
		for _, d := range f.Decls {
			if fn, ok := d.(*ast.FuncDecl); ok {
				p.funcs[p.info.Defs[fn.Name]] = fn
				if fn.Body == nil {
					p.bodyless = append(p.bodyless, fn.Name)
				}
			}
			ast.PreorderStack(d, nil, func(n ast.Node, stack []ast.Node) bool {
				p.visit(n, stack)
				return true
			})
		}
	}
	return p, nil
}

// visit records what the node n, below the nodes in stack, says about functions and variables.
func (p *dispatchPackage) visit(n ast.Node, stack []ast.Node) {
	switch x := n.(type) {
	case *ast.Ident:
		obj := p.info.Uses[x]
		if p.leftOut(x) && !isMember(x, stack[len(stack)-1]) {
			obj = p.scope.Lookup(x.Name)
		}
		if fn, ok := obj.(*types.Func); ok {
			p.refs[fn] = append(p.refs[fn], append(slices.Clone(stack), n))
		}
	case *ast.ValueSpec:
		for i, id := range x.Names {
			if len(x.Names) == len(x.Values) {
				p.values[p.info.Defs[id]] = x.Values[i]
			}
		}
	case *ast.AssignStmt:
		for i, lhs := range x.Lhs {
			if id, ok := lhs.(*ast.Ident); ok && p.info.Defs[id] != nil && len(x.Lhs) == len(x.Rhs) {
				p.values[p.info.Defs[id]] = x.Rhs[i]
			} else {
				p.write(lhs)
			}
		}
	case *ast.RangeStmt:
		p.write(x.Key)
		p.write(x.Value)
	case *ast.UnaryExpr:
		if x.Op == token.AND {
			p.write(x.X)
		}
	}
}

// isMember reports whether id is the name behind the dot of a selector or the key in a composite
// literal. Neither can name a function of the package.
func isMember(id *ast.Ident, parent ast.Node) bool {
	switch x := parent.(type) {
	case *ast.SelectorExpr:
		return x.Sel == id
	case *ast.KeyValueExpr:
		return x.Key == id
	}
	return false
}

// write records that the code changes the variable e, if e is one.
func (p *dispatchPackage) write(e ast.Expr) {
	id, ok := ast.Unparen(e).(*ast.Ident)
	switch {
	case !ok:
	case p.leftOut(id):
		p.lost[id.Name] = true
	default:
		p.written[p.info.Uses[id]] = true
	}
}

// leftOut reports whether the type checker did not look at id. It skips some code that depends on
// an import, such as the value behind an imported key in a map literal. There a name stands for the
// function of the package, and for every variable that is spelled like it, so that no use of a
// kernel and no write to a flag is lost. A condition in such code proves nothing.
func (p *dispatchPackage) leftOut(id *ast.Ident) bool {
	_, declares := p.info.Defs[id]
	return !declares && p.info.Uses[id] == nil
}

// check reports what is wrong with the dispatch of one kernel in the assembly file.
func (p *dispatchPackage) check(file string, k dispatchKernel) []DispatchIssue {
	var issues []DispatchIssue
	report := func(pos token.Position, feature, format string, args ...any) {
		issues = append(issues, DispatchIssue{pos, k.name, feature, "kernel " + k.name + " " + fmt.Sprintf(format, args...)})
	}
	text := token.Position{Filename: file, Line: k.line}
	fn, ok := p.scope.Lookup(k.name).(*types.Func)
	if !ok {
		report(text, "", "has no Go declaration in the files of the build")
		return issues
	}
	if !p.reached(fn, map[types.Object]bool{}) {
		report(text, "", "is never run: no exported function, method, init or main function or package variable leads to it")
	}
	for _, need := range k.needs {
		// A gate for AVX2 is a gate for AVX too, so a kernel that needs both needs AVX2.
		if slices.ContainsFunc(k.needs, func(u featureUse) bool {
			return u.feature != need.feature && slices.Contains(establishedBy[need.feature], u.feature)
		}) {
			continue
		}
		flags := append([]string{need.feature}, establishedBy[need.feature]...)
		needs := fmt.Sprintf("needs %s (%s:%d: %s)", need.feature, filepath.Base(file), need.line, need.text)
		if fn.Exported() {
			report(p.fset.Position(fn.Pos()), need.feature, "%s, but it is exported, so another package can call it without a test", needs)
		}
		done := map[types.Object]bool{}
		for _, ref := range p.refs[fn] {
			if p.gated(ref, flags, done) {
				continue
			}
			callers := ""
			if holder := p.holder(ref); holder != nil {
				callers = ", and neither is every use of " + holder.Name()
			}
			report(p.fset.Position(ref[len(ref)-1].Pos()), need.feature, "%s, but this use is not behind a test of it%s", needs, callers)
		}
	}
	return issues
}

// holder returns the function that a place in the code belongs to, or nil for a place that code
// outside the package can run without calling another function first: an exported function, a method,
// which an interface can hide, an init or main function, and the initializer of a variable.
func (p *dispatchPackage) holder(ref codePath) types.Object {
	fn, ok := ref[0].(*ast.FuncDecl)
	if !ok || fn.Recv != nil || fn.Name.IsExported() || fn.Name.Name == "init" || fn.Name.Name == "main" {
		return nil
	}
	return p.info.Defs[fn.Name]
}

// reached reports whether code outside the package can get to fn.
func (p *dispatchPackage) reached(fn types.Object, seen map[types.Object]bool) bool {
	if seen[fn] {
		return false
	}
	seen[fn] = true
	return fn.Exported() || slices.ContainsFunc(p.refs[fn], func(ref codePath) bool {
		holder := p.holder(ref)
		return holder == nil || p.reached(holder, seen)
	})
}

// gated reports whether the place ref runs only if one of the flags is set: either a condition
// around it makes sure of that, or one around every use of the function that holds it. A function
// without a use is not gated: a use that this check does not see could be the reason. done has the
// result for the functions seen so far, and a function that is still being looked at counts as not
// gated, so one that calls itself is refused.
func (p *dispatchPackage) gated(ref codePath, flags []string, done map[types.Object]bool) bool {
	if p.dominated(ref, flags) {
		return true
	}
	fn := p.holder(ref)
	if fn == nil {
		return false
	}
	if result, ok := done[fn]; ok {
		return result
	}
	done[fn] = false
	uses := p.refs[fn]
	done[fn] = len(uses) > 0 && !slices.ContainsFunc(uses, func(use codePath) bool { return !p.gated(use, flags, done) })
	return done[fn]
}

// dominated reports whether a condition around the end of path, or an earlier return in a block
// around it, makes sure that one of the flags is set there.
func (p *dispatchPackage) dominated(path codePath, flags []string) bool {
	for i, n := range path[:len(path)-1] {
		next := path[i+1]
		switch node := n.(type) {
		case *ast.IfStmt:
			if next == node.Body && p.implies(node.Cond, true, flags, 0) {
				return true
			}
		case *ast.CaseClause:
			// Any one expression of the list selects the case, so each has to require the flag. A
			// switch with a tag compares them with the tag, and a fallthrough skips them.
			sw, ok := path[i-2].(*ast.SwitchStmt)
			inBody := next.Pos() > node.Colon
			if ok && sw.Tag == nil && len(node.List) > 0 && inBody && !fallsIntoClause(sw.Body, node) &&
				!slices.ContainsFunc(node.List, func(e ast.Expr) bool { return !p.implies(e, true, flags, 0) }) {
				return true
			}
			if p.earlyOutGuardBefore(node.Body, next, flags) {
				return true
			}
		case *ast.CommClause:
			if p.earlyOutGuardBefore(node.Body, next, flags) {
				return true
			}
		case *ast.BlockStmt:
			if p.earlyOutGuardBefore(node.List, next, flags) {
				return true
			}
		case *ast.BinaryExpr:
			// The right operand of && runs only if the left one is true, that of || only if it is false.
			if next == node.Y &&
				(node.Op == token.LAND && p.implies(node.X, true, flags, 0) ||
					node.Op == token.LOR && p.implies(node.X, false, flags, 0)) {
				return true
			}
		}
	}
	return false
}

// earlyOutGuardBefore reports whether list contains, before stmt, an
// `if !<gate> { ... return ... }` guard. A goto could jump over the guard, so a
// list that contains one has none. A stmt that is not in the list is in the head
// of the clause, which runs before the list.
func (p *dispatchPackage) earlyOutGuardBefore(list []ast.Stmt, stmt ast.Node, flags []string) bool {
	before := slices.IndexFunc(list, func(s ast.Stmt) bool { return s == stmt })
	guarded := slices.ContainsFunc(list[:max(before, 0)], func(s ast.Stmt) bool {
		ifStmt, ok := s.(*ast.IfStmt)
		return ok && p.implies(ifStmt.Cond, false, flags, 0) && p.blockExits(ifStmt.Body)
	})
	return guarded && !slices.ContainsFunc(list, func(s ast.Stmt) bool { return hasBranch(s, token.GOTO) })
}

// hasBranch reports whether n contains a goto or a fallthrough statement, whichever tok is. A
// fallthrough in a switch inside n belongs to that switch and does not count.
func hasBranch(n ast.Node, tok token.Token) bool {
	found := false
	ast.Inspect(n, func(n ast.Node) bool {
		if _, ok := n.(*ast.SwitchStmt); ok && tok == token.FALLTHROUGH {
			return false
		}
		br, ok := n.(*ast.BranchStmt)
		found = found || ok && br.Tok == tok
		return !found
	})
	return found
}

// blockExits reports whether every path through the block leaves the function.
// It knows two shapes: a trailing return, and a trailing panic.
func (p *dispatchPackage) blockExits(b *ast.BlockStmt) bool {
	if len(b.List) == 0 {
		return false
	}
	switch last := b.List[len(b.List)-1].(type) {
	case *ast.ReturnStmt:
		return true
	case *ast.ExprStmt:
		if call, ok := last.X.(*ast.CallExpr); ok {
			id, _ := call.Fun.(*ast.Ident)
			return p.info.Uses[id] == types.Universe.Lookup("panic")
		}
	}
	return false
}

// fallsIntoClause reports whether the clause before cc in the switch body has a
// fallthrough.
func fallsIntoClause(body *ast.BlockStmt, cc *ast.CaseClause) bool {
	i := slices.Index(body.List, ast.Stmt(cc))
	return i > 0 && hasBranch(body.List[i-1], token.FALLTHROUGH)
}

// gateDepth bounds the recursion of implies through variables and predicate functions, so that
// predicates that call each other end.
const gateDepth = 4

// implies reports whether one of the flags is set whenever cond has the value holds. So a kernel is
// gated in the body of `if cond` when cond implies a flag with holds true, and after
// `if cond { return }` when it does with holds false.
func (p *dispatchPackage) implies(cond ast.Expr, holds bool, flags []string, depth int) bool {
	if depth > gateDepth {
		return false
	}
	switch x := cond.(type) {
	case *ast.ParenExpr:
		return p.implies(x.X, holds, flags, depth)
	case *ast.UnaryExpr:
		return x.Op == token.NOT && p.implies(x.X, !holds, flags, depth)
	case *ast.BinaryExpr:
		// Both sides of a true && are true, so either one can prove the flag. Only one side of a
		// true || has to be, so both have to prove it. For false the two swap.
		switch {
		case x.Op == token.LAND && holds, x.Op == token.LOR && !holds:
			return p.implies(x.X, holds, flags, depth) || p.implies(x.Y, holds, flags, depth)
		case x.Op == token.LOR && holds, x.Op == token.LAND && !holds:
			return p.implies(x.X, holds, flags, depth) && p.implies(x.Y, holds, flags, depth)
		}
	case *ast.SelectorExpr:
		return holds && p.isFlag(x, flags)
	case *ast.Ident:
		// A variable stands for the expression that defines it, never for its name: hasAVX2
		// defined as cpu.X86.AVX must fail the check.
		obj := p.info.Uses[x]
		value := p.values[obj]
		return value != nil && !p.written[obj] && !p.lost[x.Name] && p.implies(value, holds, flags, depth+1)
	case *ast.CallExpr:
		id, ok := x.Fun.(*ast.Ident)
		return ok && holds && p.predicateGates(p.info.Uses[id], flags, depth+1)
	}
	return false
}

// isFlag reports whether x is one of the flags of the target, such as cpu.X86.AVX2 on amd64, where
// cpu is the package of this module and not something else with that name.
func (p *dispatchPackage) isFlag(x *ast.SelectorExpr, flags []string) bool {
	features, ok := x.X.(*ast.SelectorExpr)
	if !ok || features.Sel.Name != p.flags || !slices.Contains(flags, x.Sel.Name) {
		return false
	}
	id, _ := features.X.(*ast.Ident)
	pkg, ok := p.info.Uses[id].(*types.PkgName)
	return ok && pkg.Imported().Path() == cpuPackage
}

// hasNamedResults reports whether fn names its results. A bare return, or a
// deferred closure, can then set the result without a return expression the
// walk could check, so such a function is never accepted as a predicate gate.
func hasNamedResults(fn *ast.FuncDecl) bool {
	return fn.Type.Results != nil && slices.ContainsFunc(fn.Type.Results.List, func(f *ast.Field) bool { return len(f.Names) > 0 })
}

// predicateGates reports whether a function of the package only returns true when
// one of the flags is set.
// Every return must be a gate, except a literal false, which never makes the
// caller's condition hold; a single ungated `return true` would let the kernel
// run without the feature. Returns inside nested function literals belong to
// those literals and are skipped.
func (p *dispatchPackage) predicateGates(obj types.Object, flags []string, depth int) bool {
	fn := p.funcs[obj]
	if fn == nil || fn.Body == nil || hasNamedResults(fn) {
		return false
	}
	gated, ungated := false, false
	ast.Inspect(fn.Body, func(n ast.Node) bool {
		switch x := n.(type) {
		case *ast.FuncLit:
			return false
		case *ast.ReturnStmt:
			for _, r := range x.Results {
				if id, ok := r.(*ast.Ident); ok && p.info.Uses[id] == types.Universe.Lookup("false") {
					continue
				}
				if p.implies(r, true, flags, depth) {
					gated = true
				} else {
					ungated = true
				}
			}
		}
		return true
	})
	return gated && !ungated
}
