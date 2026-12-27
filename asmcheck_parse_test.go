package simd

// These helpers parse Go files for TestTierFlags and for the checks of the ARMv6 gates, which look
// functions and variables up by name.

import (
	"go/ast"
	"go/build"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// pkgFuncs holds the functions and the package variables of some Go files by name.
type pkgFuncs struct {
	funcs    map[string]*ast.FuncDecl
	varInits map[string]ast.Expr
}

// parseBuildPackage parses every non-test Go file in dir that the go command
// builds for goos/goarch without cgo or extra tags. toolTags are the tags the go
// command derives from settings such as GOARM, for example arm.6. A second init
// function is kept under a distinct key, so no body is dropped.
func parseBuildPackage(t *testing.T, dir, goos, goarch string, toolTags ...string) *pkgFuncs {
	t.Helper()
	ctx := build.Default
	ctx.GOOS, ctx.GOARCH = goos, goarch
	ctx.BuildTags, ctx.ToolTags = nil, toolTags
	ctx.CgoEnabled = false
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("read %s: %v", dir, err)
	}
	var paths []string
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		ok, merr := ctx.MatchFile(dir, name)
		if merr != nil {
			t.Fatalf("match %s: %v", filepath.Join(dir, name), merr)
		}
		if ok {
			paths = append(paths, filepath.Join(dir, name))
		}
	}
	if len(paths) == 0 {
		t.Fatalf("no Go file in %s builds for %s/%s, so no dispatch could be checked", dir, goos, goarch)
	}
	return parseFiles(t, paths)
}

// parseFiles parses the given files of one package into a pkgFuncs. A package
// may declare init more than once; each one after the first is kept under the
// key "(init <n>)", so no body is dropped.
func parseFiles(t *testing.T, paths []string) *pkgFuncs {
	t.Helper()
	pf := &pkgFuncs{funcs: map[string]*ast.FuncDecl{}, varInits: map[string]ast.Expr{}}
	fset := token.NewFileSet()
	inits := 0
	for _, p := range paths {
		f, perr := parser.ParseFile(fset, p, nil, parser.SkipObjectResolution)
		if perr != nil {
			t.Fatalf("parse %s: %v", p, perr)
		}
		for _, d := range f.Decls {
			switch decl := d.(type) {
			case *ast.FuncDecl:
				if decl.Recv != nil {
					continue
				}
				key := decl.Name.Name
				if key == "init" {
					if inits > 0 {
						key = "(init " + strconv.Itoa(inits+1) + ")"
					}
					inits++
				}
				pf.funcs[key] = decl
			case *ast.GenDecl:
				collectVarInits(decl, pf.varInits)
			}
		}
	}
	return pf
}

// collectVarInits records package-level vars together with their initializer
// expressions.
func collectVarInits(decl *ast.GenDecl, out map[string]ast.Expr) {
	if decl.Tok != token.VAR {
		return
	}
	for _, spec := range decl.Specs {
		vs, ok := spec.(*ast.ValueSpec)
		if !ok {
			continue
		}
		for i, name := range vs.Names {
			if i < len(vs.Values) {
				out[name.Name] = vs.Values[i]
			}
		}
	}
}

// parseDispatchSource parses one Go source.
func parseDispatchSource(t *testing.T, src string) *pkgFuncs {
	t.Helper()
	f, err := parser.ParseFile(token.NewFileSet(), "src.go", src, parser.SkipObjectResolution)
	if err != nil {
		t.Fatalf("parse: %v\n%s", err, src)
	}
	pf := &pkgFuncs{funcs: map[string]*ast.FuncDecl{}, varInits: map[string]ast.Expr{}}
	for _, d := range f.Decls {
		switch decl := d.(type) {
		case *ast.FuncDecl:
			if decl.Recv == nil {
				pf.funcs[decl.Name.Name] = decl
			}
		case *ast.GenDecl:
			collectVarInits(decl, pf.varInits)
		}
	}
	return pf
}

// sortedFuncNames returns the map's keys in a stable order so that a failure
// reports the same way on every run.
func sortedFuncNames(m map[string]*ast.FuncDecl) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	slices.Sort(out)
	return out
}
