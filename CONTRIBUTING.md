# Contributing to simd

Thank you for your interest in contributing to the SIMD library! This document provides guidelines and information for contributors.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/YOUR_USERNAME/simd.git`
3. Create a feature branch: `git checkout -b feature/your-feature-name`
4. Make your changes
5. Run tests: `go test ./...`
6. Run linter: `task lint`
7. Commit your changes with a descriptive message
8. Push to your fork and submit a pull request

## Development Setup

### Prerequisites

- Go 1.26 or later
- golangci-lint (for linting)
- [Task](https://taskfile.dev) (for `task lint`)

### Building and Testing

```bash
# Run all tests
go test ./...

# Run tests with verbose output
go test -v ./...

# Run benchmarks
go test ./f64 -bench=. -benchmem
go test ./f32 -bench=. -benchmem

# Run linter for amd64, arm64, arm and 386, as CI does
task lint

# Differential fuzzing: each SIMD path is fuzzed against a reference
# (`*/fuzz_test.go`). The seed corpus runs as part of `go test ./...`; to actively
# fuzz a single target, run for example:
go test ./f32 -run '^$' -fuzz '^FuzzF32Reductions$' -fuzztime=30s
go test ./i32 -run '^$' -fuzz '^FuzzI32Interleave$' -fuzztime=30s
go test ./c64 -run '^$' -fuzz '^FuzzC64DotProduct$' -fuzztime=30s
go test ./f16 -run '^$' -fuzz '^FuzzF16RoundTrip$' -fuzztime=30s
```

## Code Organization

```
simd/
├── cpu/               # CPU feature detection
│   ├── cpu.go         # Common types and functions
│   ├── cpu_amd64.go
│   ├── cpu_arm64.go
│   └── cpu_other.go
├── f64/               # float64 operations
│   ├── f64.go         # Public API
│   ├── f64_go.go      # Pure Go implementations
│   ├── f64_amd64.go   # AMD64 dispatchers
│   ├── f64_amd64.s    # AMD64 assembly
│   ├── f64_arm64.go   # ARM64 dispatchers
│   ├── f64_arm64.s    # ARM64 assembly
│   ├── f64_other.go   # Fallback dispatchers
│   └── *_test.go      # Tests and benchmarks
├── f32/               # float32 operations (same structure)
├── c128/              # complex128 operations (same structure)
├── testdata/          # Script that writes the librosa golden files
├── .githooks/         # Git pre-commit hooks
├── Taskfile.yml       # Task runner configuration
├── doc.go             # Package documentation
├── README.md
├── CONTRIBUTING.md
├── LICENSE
└── go.mod
```

## Adding New Operations

When adding a new SIMD operation, follow these steps:

### 1. Add the Public API (`f64.go` / `f32.go`)

```go
// OperationName performs [description].
// Processes min(len(dst), len(a)) elements.
func OperationName(dst, a []float64) {
    n := min(len(dst), len(a))
    if n == 0 {
        return
    }
    operationName64(dst[:n], a[:n])
}
```

### 2. Add Pure Go Implementation (`f64_go.go`)

```go
func operationNameGo(dst, a []float64) {
    for i := range dst {
        dst[i] = // operation
    }
}
```

### 3. Add Dispatchers

**For AMD64 (`f64_amd64.go`):**

```go
func operationName64(dst, a []float64) {
    if hasAVX && len(dst) >= 4 {
        operationNameAVX(dst, a)
        return
    }
    operationNameGo(dst, a)
}

//go:noescape
func operationNameAVX(dst, a []float64)
```

Call the kernel directly, never through a function value: an indirect call makes the slices escape to the heap.

**For ARM64 (`f64_arm64.go`):**

```go
func operationName64(dst, a []float64) {
    if hasNEON && len(dst) >= 2 {
        operationNameNEON(dst, a)
        return
    }
    operationNameGo(dst, a)
}

//go:noescape
func operationNameNEON(dst, a []float64)
```

**For other architectures (`f64_other.go`):**

```go
func operationName64(dst, a []float64) { operationNameGo(dst, a) }
```

Add a line to `route_test.go` that says which kernel runs from which size on. `AGENTS.md` explains the format:

```go
steptest.Check(t, "OperationName", "AVX 4 operationNameAVX", "NEON 2 operationNameNEON", func(n int) { OperationName(dst[:n], x[:n]) })
```

### 4. Add Assembly Implementation

Add to `f64_amd64.s` and `f64_arm64.s`. For initial development, you can add a stub:

```asm
TEXT ·operationNameAVX(SB), $0-48
    JMP ·operationNameGo(SB)
```

### 5. Add Tests

Add tests in `f64_test.go` or create a new test file:

```go
func TestOperationName(t *testing.T) {
    tests := []struct {
        name string
        a    []float64
        want []float64
    }{
        {"empty", nil, nil},
        {"single", []float64{1}, []float64{1}},
        // Add more test cases
    }

    for _, tt := range tests {
        t.Run(tt.name, func(t *testing.T) {
            dst := make([]float64, len(tt.a))
            OperationName(dst, tt.a)
            // Assert results
        })
    }
}
```

### 6. Add a Parity Test

Compare the operation with its pure Go implementation at lengths around every vector
width, as `vector_path_test.go` does, and add it to a fuzz target in `fuzz_test.go`.

### 7. Update Documentation

Update `README.md` to include the new operation in the API table, and add it to
the package index in `doc.go`. Both are hand-maintained. `TestOperationIndex` fails when
either does not name an exported function, except for the `InPlace` and `Unsafe` forms.
It does not see which float package an entry is for: `f16`, `f32` and `f64` share their
lines in `doc.go`, and the README tables of `f64` count for `f32` too.

## Code Style

- Follow standard Go formatting (`gofmt`)
- Use meaningful variable names
- Add doc comments for all public functions
- Keep functions focused and small
- Avoid magic numbers - use named constants

## Assembly Guidelines

- Use Go's plan9 assembly syntax
- Include comments explaining the algorithm
- Handle remainder elements after SIMD loops
- Use `VZEROUPPER` at the end of AVX functions (AMD64)
- Test with various slice sizes to exercise all code paths

Before hand-encoding a NEON instruction as a `WORD`, or reaching for an unfamiliar
Plan 9 mnemonic, read [docs/assembly-encoding.md](docs/assembly-encoding.md): it
lists which arm64 integer-multiply instructions the assembler rejects (so must be
`WORD`-encoded), the amd64 spellings that differ from Intel (`PMADDWD` is
`PMADDWL`), and how to verify a new encoding without aarch64 binutils.

## Pull Request Guidelines

1. **Title**: Use a clear, descriptive title
2. **Description**: Explain what the PR does and why
3. **Tests**: Include tests for new functionality
4. **Benchmarks**: Include benchmarks for performance-critical code
5. **Documentation**: Update README if adding new features

## Reporting Issues

When reporting issues, please include:

- Go version (`go version`)
- Operating system and architecture
- Steps to reproduce
- Expected vs actual behavior
- Relevant code snippets

## Questions?

Feel free to open an issue for questions or discussions about potential contributions.
