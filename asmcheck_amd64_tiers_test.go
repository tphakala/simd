package simd

import (
	"cmp"
	"go/ast"
	"go/token"
	"go/types"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tphakala/simd/asmcheck"
)

// TestAmd64TierFlags asserts, for each package whose tests force its amd64 tiers with
// aliastest.ForTiers, that forTiers lists every CPU flag of the package in the order of
// declaration, and that every switch over these flags tests them in that order. No other test sees
// either mistake, because every kernel gives the same results: a flag that is not listed stays set,
// so the runs named after the lower tiers and after Go still use its kernels, and a case behind
// that of a lower tier never runs its kernel.
//
// In a package that declares hasAVX, a case for hasAVXFMA has to call a kernel with an FMA
// instruction. A kernel without one belongs behind hasAVX, or CPUs with AVX and without FMA run a
// slower one with the same results.
func TestAmd64TierFlags(t *testing.T) {
	files, _ := filepath.Glob("*/aliasing_amd64_test.go")
	checked := 0
	for _, file := range files {
		forTiers := parseFiles(t, []string{file}).funcs["forTiers"]
		if forTiers == nil || len(referencePaths(forTiers, "ForTiers")) == 0 {
			continue
		}
		checked++
		dir := filepath.Dir(file)
		pf := parseAmd64Package(t, dir)
		flags := cpuFlags(pf)
		if listed := addressedVars(forTiers); !slices.Equal(listed, flags) {
			t.Errorf("%s: forTiers lists the flags %v, but the package declares %v", dir, listed, flags)
		}
		for _, name := range sortedFuncNames(pf.funcs) {
			if fn := pf.funcs[name]; fn.Body != nil && !testsInOrder(fn, flags) {
				t.Errorf("%s: a switch in %s tests the CPU flags in another order than %v, so the case "+
					"of a higher tier does not run", dir, name, flags)
			}
		}
		if slices.Contains(flags, "hasAVX") {
			fma := fmaKernelNames(t, dir)
			for _, name := range sortedFuncNames(pf.funcs) {
				if fn := pf.funcs[name]; fn.Body != nil && needlessFMACase(fn, fma) {
					t.Errorf("%s: the hasAVXFMA case in %s calls no kernel with an FMA instruction. Test "+
						"hasAVX, so that a CPU with AVX and without FMA runs the kernel too", dir, name)
				}
			}
		}
	}
	if checked == 0 {
		t.Error("no package forces its tiers with aliastest.ForTiers, so this test checked nothing")
	}
}

// cpuFlags returns the package variables that are initialized from cpu.X86, in the order of
// declaration.
func cpuFlags(pf *pkgFuncs) []string {
	var flags []string
	for name, init := range pf.varInits {
		if strings.Contains(types.ExprString(init), "cpu.X86.") {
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
