package simd

import (
	"cmp"
	"go/ast"
	"go/token"
	"go/types"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tphakala/simd/asmcheck"
)

// noTiers names the packages that do not repeat their tests for each tier, with the reason. It holds as
// long as such a package has one flag per target.
var noTiers = map[string]string{
	"cint": "the parity tests compare the kernel, the Go loop and an oracle at every length",
	"crc":  "the Go loop also runs behind the kernel, for the bytes that are left over",
	"md5":  "TestWrite_WithoutKernel clears the only flag",
}

// flagTests is what each CPU flag of a package tests. With a further condition, or the wrong feature, a CPU
// would run a lower tier than it can, with the same results.
var flagTests = map[string]string{
	"hasAVX512":  "cpu.X86.AVX512F && cpu.X86.AVX512VL",
	"hasAVXVNNI": "cpu.X86.AVXVNNI",
	"hasAVX2":    "cpu.X86.AVX2",
	"hasAVXFMA":  "cpu.X86.AVX && cpu.X86.FMA",
	"hasAVX":     "cpu.X86.AVX",
	"hasF16C":    "cpu.X86.F16C",
	"hasSSE41":   "cpu.X86.SSE41",
	"hasSSE2":    "cpu.X86.SSE2",
	"hasFoldISA": "cpu.X86.PCLMULQDQ && cpu.X86.SSE41",
	"hasDotProd": "cpu.ARM64.NEON && cpu.ARM64.DOTPROD",
	"hasFP16":    "cpu.ARM64.FP16",
	"hasNEON":    "cpu.ARM64.NEON",
	"hasPMULL":   "cpu.ARM64.PMULL",
	"hasARMv6":   "cpu.ARM.ARMv6",
}

// TestTierFlags asserts, for each package on each target, that forTiers lists every CPU flag of the
// package in the order of declaration, and that every switch over these flags tests them in that
// order. The results do not show either mistake, because every kernel gives the same ones: a flag that
// is not listed stays set, so the runs named after the lower tiers and after Go still use its
// kernels, and a case behind that of a lower tier never runs its kernel. TestRoutes sees such a case
// too, but only on a CPU that has the features. A function that reads
// package cpu itself has the first problem too, because forTiers clears the flags only.
//
// In a package that declares hasAVX, a case for hasAVXFMA has to call a kernel with an FMA
// instruction. A kernel without one belongs behind hasAVX, or CPUs with AVX and without FMA run a
// slower one with the same results. f32 is left out: 19 of its operations do that on purpose.
func TestTierFlags(t *testing.T) {
	type target struct{ dir, goos, goarch string }
	tags := map[string][]string{"amd64": {"amd64.v1"}, "arm64": {"arm64.v8.0"}, "arm": {"arm.5", "arm.6"}}
	var targets []target
	for _, platform := range []string{"linux/amd64", "linux/arm64", "linux/arm"} {
		goos, goarch, _ := strings.Cut(platform, "/")
		files, _ := filepath.Glob("*/*_" + goarch + ".go")
		for _, file := range files {
			if dir := filepath.Dir(file); dir != "cpu" {
				targets = append(targets, target{dir, goos, goarch})
			}
		}
	}
	for _, target := range slices.Compact(targets) {
		dir := target.dir + " on " + target.goarch
		pf := parseBuildPackage(t, target.dir, target.goos, target.goarch, tags[target.goarch]...)
		flags := cpuFlags(pf)
		for _, flag := range flags {
			if got := types.ExprString(pf.varInits[flag]); got != flagTests[flag] {
				t.Errorf("%s: %s tests %s, want %q", dir, flag, got, flagTests[flag])
			}
		}
		for _, name := range slices.Sorted(maps.Keys(pf.funcs)) {
			if fn := pf.funcs[name]; fn.Body != nil && slices.Contains(identNames([]ast.Node{fn.Body}), "cpu") {
				t.Errorf("%s: %s reads package cpu. Test a package flag instead, which forTiers can clear", dir, name)
			}
		}
		if noTiers[target.dir] != "" && len(flags) == 1 {
			continue
		}
		files, _ := filepath.Glob(target.dir + "/aliasing_" + target.goarch + "_test.go")
		forTiers := parseFiles(t, files).funcs["forTiers"]
		if forTiers == nil {
			t.Errorf("%s: no forTiers in aliasing_%s_test.go clears the flags %v", dir, target.goarch, flags)
			continue
		}
		if listed := addressedVars(forTiers); !slices.Equal(listed, flags) {
			t.Errorf("%s: forTiers lists the flags %v, but the package declares %v", dir, listed, flags)
		}
		for _, name := range slices.Sorted(maps.Keys(pf.funcs)) {
			if fn := pf.funcs[name]; fn.Body != nil && !testsInOrder(fn, flags) {
				t.Errorf("%s: a switch in %s tests the CPU flags in another order than %v, so the case "+
					"of a higher tier does not run", dir, name, flags)
			}
		}
		if slices.Contains(flags, "hasAVX") && target.dir != "f32" {
			// dotProductBatchKernel is a Go function that calls kernels with an FMA instruction.
			fma := append(fmaKernelNames(t, target.dir), "dotProductBatchKernel")
			for _, name := range slices.Sorted(maps.Keys(pf.funcs)) {
				if fn := pf.funcs[name]; fn.Body != nil && needlessFMACase(fn, fma) {
					t.Errorf("%s: the hasAVXFMA case in %s calls no kernel with an FMA instruction. Test "+
						"hasAVX, so that a CPU with AVX and without FMA runs the kernel too", dir, name)
				}
			}
		}
	}
	if len(targets) == 0 {
		t.Error("no package has a file for a target, so this test checked nothing")
	}
}

// cpuFlags returns the package variables that are initialized from package cpu, in the order of
// declaration.
func cpuFlags(pf *pkgFuncs) []string {
	var flags []string
	for name, init := range pf.varInits {
		if strings.Contains(types.ExprString(init), "cpu.") {
			flags = append(flags, name)
		}
	}
	slices.SortFunc(flags, func(a, b string) int { return cmp.Compare(pf.varInits[a].Pos(), pf.varInits[b].Pos()) })
	return flags
}

// addressedVars returns the variables whose address fn takes, in source order.
func addressedVars(fn *ast.FuncDecl) []string {
	var vars []string
	ast.Inspect(fn.Body, func(n ast.Node) bool {
		if u, ok := n.(*ast.UnaryExpr); ok && u.Op == token.AND {
			if id, ok := u.X.(*ast.Ident); ok {
				vars = append(vars, id.Name)
			}
		}
		return true
	})
	return vars
}

// testsInOrder reports whether the case lists of every tagless switch in fn name the flags in
// the given order.
func testsInOrder(fn *ast.FuncDecl, flags []string) bool {
	ordered := true
	ast.Inspect(fn.Body, func(n ast.Node) bool {
		sw, ok := n.(*ast.SwitchStmt)
		if !ok || sw.Tag != nil {
			return true
		}
		var order []int
		for _, st := range sw.Body.List {
			clause, _ := st.(*ast.CaseClause)
			for _, name := range identNames(clause.List) {
				if i := slices.Index(flags, name); i >= 0 {
					order = append(order, i)
				}
			}
		}
		ordered = ordered && slices.IsSorted(order)
		return true
	})
	return ordered
}

// identNames returns the names of all identifiers in nodes, in source order.
func identNames[N ast.Node](nodes []N) []string {
	var names []string
	for _, node := range nodes {
		ast.Inspect(node, func(n ast.Node) bool {
			if id, ok := n.(*ast.Ident); ok {
				names = append(names, id.Name)
			}
			return true
		})
	}
	return names
}

// fmaKernelNames returns the amd64 kernels in dir that contain an FMA instruction.
func fmaKernelNames(t *testing.T, dir string) []string {
	t.Helper()
	var names []string
	files, _ := filepath.Glob(filepath.Join(dir, "*_amd64.s"))
	for _, file := range files {
		src, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		for _, k := range asmcheck.ScanX86Source(string(src)) {
			if k.Needs(asmcheck.X86FeatureFMA) {
				names = append(names, k.Name)
			}
		}
	}
	return names
}

// needlessFMACase reports whether fn has a case for hasAVXFMA that names none of the kernels in fma.
func needlessFMACase(fn *ast.FuncDecl, fma []string) bool {
	found := false
	ast.Inspect(fn.Body, func(n ast.Node) bool {
		clause, ok := n.(*ast.CaseClause)
		found = found || ok && slices.Contains(identNames(clause.List), "hasAVXFMA") &&
			!slices.ContainsFunc(identNames(clause.Body), func(name string) bool { return slices.Contains(fma, name) })
		return !found
	})
	return found
}

func TestNeedlessFMACase(t *testing.T) {
	for body, want := range map[string]bool{
		"switch { case hasAVX512, hasAVXFMA: dotAVX() }": false,
		"switch { case hasAVX: addAVX() }":               false,
		"switch { case hasAVX512, hasAVXFMA: addAVX() }": true,
	} {
		fn := parseDispatchSource(t, "package p\nfunc d() { "+body+" }").funcs["d"]
		if got := needlessFMACase(fn, []string{"dotAVX"}); got != want {
			t.Errorf("needlessFMACase(%s) = %v, want %v", body, got, want)
		}
	}
}
