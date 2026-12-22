package simd

import (
	"fmt"
	"go/ast"
	"go/types"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// armKernelText matches the TEXT line of an assembly function and captures its name.
var armKernelText = regexp.MustCompile(`(?m)^TEXT\s+·(\w+)\(SB\)`)

// armv6GateIdents are the identifiers that establish the ARMv6 tier. A package
// cache such as `var hasARMv6 = cpu.ARM.ARMv6` is resolved to its initializer.
var armv6GateIdents = map[string]bool{"ARMv6": true}

// armGateMacro is the macro every ARMv6 kernel starts with, on one line. Each package repeats
// it: a header outside the package directory would not be part of the build cache key of the
// package. No other macro may name a function or a variable, because this check does not
// expand macros.
const armGateMacro = "#define GO_UNLESS_ARMV6(ref) MOVBU ·hasARMv6(SB), R12 CMP $0, R12 BNE 2(PC) RET ref"

// armReturn is BX LR, the return of a kernel without a stack frame.
const armReturn = "WORD $0xE12FFF1E"

var (
	armGateUse   = regexp.MustCompile(`^GO_UNLESS_ARMV6\(·\w+\(SB\)\)$`)
	armSymbol    = regexp.MustCompile(`·(\w+)\(SB\)`)
	armSlotWrite = regexp.MustCompile(`, (\w+)\+\d+\(FP\)$`)
	armComment   = regexp.MustCompile(`//.*`)
	armContinued = regexp.MustCompile(`\\\s*\n`)
)

// armPartialKernels are the kernels that leave some of their input to a Go function
// after the gate, with the input they leave. The results are bit-identical, so no parity
// test notices a kernel that sends its input to Go by mistake.
var armPartialKernels = map[string]string{}

// TestArmKernelDispatchRequiresARMv6 asserts that every ARMv6 kernel runs only while
// cpu.ARM.ARMv6 is set, and that every kernel can run. The kernels are bit-identical to
// the Go loops, so no parity test fails when a call runs the Go loop in place of a kernel,
// or a kernel that SIMD_DISABLE turned off.
//
// A kernel is called without a Go dispatcher, so the gate is in the assembly: the first
// statement is GO_UNLESS_ARMV6. A kernel without it has to be gated in Go, at every
// reference. The package is parsed as linux/arm builds it, generic files included, because
// that is where the callers are. AGENTS.md gives the reasons for the other rules.
func TestArmKernelDispatchRequiresARMv6(t *testing.T) {
	for _, file := range findAsm(t, "_arm.s") {
		src, err := os.ReadFile(file)
		if err != nil {
			t.Fatalf("read %s: %v", file, err)
		}
		pf := parseBuildPackage(t, filepath.Dir(file), "linux", "arm", "arm.5", "arm.6")
		for _, p := range armGateProblems(string(src), pf) {
			t.Errorf("%s: %s", file, p)
		}
	}
}

// armGateProblems reports what is wrong with the gates of the kernels in src, one ARM
// assembly file of the package pf.
func armGateProblems(src string, pf *pkgFuncs) []string {
	var problems []string
	report := func(format string, args ...any) { problems = append(problems, fmt.Sprintf(format, args...)) }

	kernels, macros := scanArmKernels(src)
	if len(kernels) == 0 {
		report("no TEXT line found, so no gate could be checked")
	}
	if len(macros) != 1 || macros[0] != armGateMacro {
		report("the only macro that names a symbol has to be %q, not %q", armGateMacro, macros)
	}
	if !positiveGate(ast.NewIdent("hasARMv6"), pf, armv6GateIdents) {
		report("hasARMv6 does not come from cpu.ARM.ARMv6")
	}

	reached := reachableFromExported(pf)
	for _, k := range kernels {
		if !reached[k.name] {
			report("%s: no exported function reaches it", k.name)
		}
		decl := pf.funcs[k.name]
		if decl == nil {
			report("%s: no Go declaration", k.name)
			continue
		}
		if len(k.body) == 0 || !armGateUse.MatchString(k.body[0]) {
			if ungated, refs := ungatedDispatches(k.name, pf, armv6GateIdents); refs == 0 || len(ungated) > 0 {
				report("%s: does not start with GO_UNLESS_ARMV6, and these functions run it outside a "+
					"branch that requires cpu.ARM.ARMv6: %q", k.name, ungated)
			}
			continue
		}
		checkArmBody(k, decl, pf, report)
	}
	return problems
}

// checkArmBody reports what is wrong with the returns of a self-gating kernel, with its use of
// the argument slots and with the Go functions it jumps to.
func checkArmBody(k armKernel, decl *ast.FuncDecl, pf *pkgFuncs, report func(format string, args ...any)) {
	wrongReturn := "RET"
	if k.framed {
		wrongReturn = armReturn
	}
	for i, line := range k.body {
		if line == wrongReturn {
			report("%s: %q is not the return for its frame size", k.name, line)
		}
		if slot := armSlotWrite.FindStringSubmatch(line); len(slot) > 1 && !strings.HasPrefix(slot[1], "ret") {
			report("%s: %q writes to an argument slot", k.name, line)
		}
		for _, sym := range armSymbol.FindAllStringSubmatch(line, -1) {
			target := pf.funcs[sym[1]]
			switch {
			case i > 0 && !strings.HasPrefix(line, "RET "):
				report("%s: %q leaves the kernel without RET, which alone drops the frame first", k.name, line)
			case target == nil || target.Body == nil:
				report("%s: %s is not a Go function of the package", k.name, sym[1])
			case types.ExprString(target.Type) != types.ExprString(decl.Type):
				// The jump leaves the arguments where they are, so the target reads
				// them through its own signature.
				report("%s %s jumps to %s %s", k.name, types.ExprString(decl.Type), sym[1], types.ExprString(target.Type))
			case i > 0 && armPartialKernels[k.name] == "":
				report("%s: jumps to %s after the gate and is not in armPartialKernels", k.name, sym[1])
			}
		}
	}
}

// armKernel is one TEXT of an ARM assembly file: its name, whether it has a stack frame, and
// its statements, without comments and with single spaces.
type armKernel struct {
	name   string
	framed bool
	body   []string
}

// scanArmKernels returns the kernels in src and the macros that name a symbol, each joined to
// one line.
func scanArmKernels(src string) (kernels []armKernel, macros []string) {
	src = armContinued.ReplaceAllString(armComment.ReplaceAllString(src, ""), " ")
	for line := range strings.Lines(src) {
		line = strings.Join(strings.Fields(line), " ")
		text := armKernelText.FindStringSubmatch(line)
		switch {
		case strings.HasPrefix(line, "#define") && armSymbol.MatchString(line):
			macros = append(macros, line)
		case text != nil:
			kernels = append(kernels, armKernel{name: text[1], framed: !strings.Contains(line, ", $0-")})
		case line != "" && line[0] != '#' && len(kernels) > 0:
			k := &kernels[len(kernels)-1]
			k.body = append(k.body, line)
		}
	}
	return kernels, macros
}

// reachableFromExported returns the names of the functions that some exported function
// refers to, directly or through other functions.
func reachableFromExported(pf *pkgFuncs) map[string]bool {
	reached := map[string]bool{}
	var visit func(name string)
	visit = func(name string) {
		fn := pf.funcs[name]
		if fn == nil || reached[name] {
			return
		}
		reached[name] = true
		ast.Inspect(fn, func(n ast.Node) bool {
			if id, ok := n.(*ast.Ident); ok {
				visit(id.Name)
			}
			return true
		})
	}
	for name := range pf.funcs {
		if ast.IsExported(name) {
			visit(name)
		}
	}
	return reached
}

// TestArmGateProblems breaks a correct kernel in one way at a time.
func TestArmGateProblems(t *testing.T) {
	const (
		macro = armGateMacro + "\n"
		text  = "TEXT ·kernel(SB), NOSPLIT, $0-28\n"
		gate  = "\tGO_UNLESS_ARMV6(·kernelGo(SB))\n"
		zero  = "\tMOVW $0, R3 // the sum\n"
		store = "\tMOVW R3, ret+24(FP)\n"
		bxlr  = "\t" + armReturn + " // BX LR\n"
		rest  = zero + store + bxlr

		flag    = "var hasARMv6 = cpu.ARM.ARMv6\n"
		decl    = "func kernel(a, b []int16) int32\n"
		ref     = "func kernelGo(a, b []int16) int32 { return 0 }\n"
		caller  = "func Kernel(x, y []int16) int32 { return kernel(x, y) }\n"
		prelude = "package p\n\nvar cpu struct{ ARM struct{ ARMv6 bool } }\n"
		gated   = "func Gated(a, b []int16) int32 {\n\tif hasARMv6 {\n\t\treturn kernel(a, b)\n\t}\n\treturn kernelGo(a, b)\n}\n"
	)
	const asm, src = macro + text + gate + rest, prelude + flag + decl + ref + caller
	for _, tt := range []struct{ name, asm, src, want string }{
		{"correct", asm, src, ""},
		{"no TEXT", macro, src, "no TEXT line"},
		{"gate after another statement", macro + text + zero + gate, src, "does not start with GO_UNLESS_ARMV6"},
		{"no gate, one of two callers gated", macro + text + rest, src + gated, "does not start with GO_UNLESS_ARMV6"},
		{"no gate, every caller gated", macro + text + rest, prelude + flag + decl + ref + gated, ""},
		{"inverted gate", strings.Replace(asm, "BNE", "BEQ", 1), src, "the only macro"},
		{"flag that is always set", asm, strings.Replace(src, flag, "var hasARMv6 = true\n", 1), "does not come from cpu.ARM.ARMv6"},
		{"reference with another parameter", asm, strings.Replace(src, "kernelGo(a, b []int16)", "kernelGo(a []int16, b []int32)", 1), "jumps to kernelGo func(a []int16, b []int32) int32"},
		{"reference with another result", asm, strings.Replace(src, ref, "func kernelGo(a, b []int16) int64 { return 0 }\n", 1), "jumps to kernelGo"},
		{"reference in assembly", asm, strings.Replace(src, ref, "func kernelGo(a, b []int16) int32\n", 1), "not a Go function"},
		{"called from dead code", asm, strings.Replace(src, "func Kernel(", "func unused(", 1), "no exported function"},
		{"second jump to the reference", asm + "\tRET ·kernelGo(SB)\n", src, "not in armPartialKernels"},
		{"jump that keeps the frame", asm + "\tB ·kernelGo(SB)\n", src, "without RET"},
		{"jump hidden in a macro", "#define FALL_BACK RET ·kernelGo(SB)\n" + asm, src, "the only macro"},
		{"RET without a frame", strings.Replace(asm, bxlr, "\tRET\n", 1), src, "not the return for its frame size"},
		{"RET with a frame", strings.NewReplacer("$0-28", "$8-28", bxlr, "\tRET\n").Replace(asm), src, ""},
		{"BX LR with a frame", strings.Replace(asm, "$0-28", "$8-28", 1), src, "not the return for its frame size"},
		{"advanced pointer in an argument slot", strings.Replace(asm, zero, zero+"\tMOVW R0, a_base+0(FP)\n", 1), src, "writes to an argument slot"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got := armGateProblems(tt.asm, parseDispatchSource(t, tt.src))
			if tt.want == "" && len(got) > 0 {
				t.Errorf("a correct kernel is reported: %q", got)
			}
			if tt.want != "" && !strings.Contains(strings.Join(got, "\n"), tt.want) {
				t.Errorf("got %q, want a problem that contains %q", got, tt.want)
			}
		})
	}
}
