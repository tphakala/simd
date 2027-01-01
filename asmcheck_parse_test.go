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
	"strconv"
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
	pkg, err := ctx.ImportDir(dir, 0)
	if err != nil {
		t.Fatalf("%s for %s/%s: %v", dir, goos, goarch, err)
	}
	paths := make([]string, len(pkg.GoFiles))
	for i, name := range pkg.GoFiles {
		paths[i] = filepath.Join(dir, name)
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
	path := filepath.Join(t.TempDir(), "src.go")
	if err := os.WriteFile(path, []byte(src), 0o600); err != nil {
		t.Fatal(err)
	}
	return parseFiles(t, []string{path})
}

// reachableFrom returns the given names and those of the functions that they refer to, directly
// or through other functions. A kernel has no body in Go, so what it jumps to does not count.
func reachableFrom(pf *pkgFuncs, names ...string) map[string]bool {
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
	for _, name := range names {
		visit(name)
	}
	return reached
}
