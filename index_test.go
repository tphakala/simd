package simd

import (
	"go/ast"
	"os"
	"regexp"
	"strings"
	"testing"
)

// TestOperationIndex asserts that the index in doc.go and the README name every exported function
// of every package, except for the InPlace and Unsafe forms. Both lists are kept by hand. In the
// README only a row of a table counts, because the text around it names functions too.
func TestOperationIndex(t *testing.T) {
	read := func(name string) string {
		t.Helper()
		src, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		return string(src)
	}
	doc, readme := read("doc.go"), read("README.md")
	section := func(pkg string) string {
		_, text, _ := strings.Cut(readme, "\n### `"+pkg+"` - ")
		text, _, _ = strings.Cut(text, "\n### ")
		return text
	}
	// check looks for the name after the regexp prefix in index, and for a row with a call in tables.
	check := func(pkg, index, prefix, tables string) {
		t.Helper()
		found := 0
		for name := range parseBuildPackage(t, pkg, "linux", "amd64", "amd64.v1").funcs {
			if !ast.IsExported(name) || strings.HasSuffix(name, "InPlace") || strings.HasSuffix(name, "Unsafe") {
				continue
			}
			found++
			if !regexp.MustCompile(prefix + name + `\b`).MatchString(index) {
				t.Errorf("the index in doc.go has no %s.%s", pkg, name)
			}
			if !regexp.MustCompile("(?m)^\\|.*`" + name + `\(`).MatchString(tables) {
				t.Errorf("the README tables of %s have no %s", pkg, name)
			}
		}
		if found == 0 {
			t.Errorf("no exported function in %s", pkg)
		}
	}
	// These packages have one line each, where only an entry of the list counts.
	for pkg, label := range map[string]string{
		"c64": "c64/c128", "c128": "c64/c128", "cint": "cint", "crc": "crc", "md5": "md5", "i8": "i8", "i16": "i16", "i32": "i32",
	} {
		_, index, _ := strings.Cut(doc, " ("+label+"): ")
		index, _, _ = strings.Cut(index, "\n")
		check(pkg, index, `(^|, )`, section(pkg))
	}
	// The float packages share the lines above the one of i16, where the name anywhere counts. The
	// heading is matched without its line end, which can be CRLF on Windows.
	_, floats, _ := strings.Cut(doc, "\n// # Available Operations")
	floats, _, _ = strings.Cut(floats, " (i16): ")
	check("f16", floats, `\b`, section("f16"))
	check("f32", floats, `\b`, section("f64")+section("f32")) // the f32 section has only what f64 lacks
	check("f64", floats, `\b`, section("f64"))
}
