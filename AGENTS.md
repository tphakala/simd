# simd - project notes for AI assistants

High-performance SIMD library in pure Go assembly (no CGO). AMD64 (SSE2/AVX/AVX-512),
ARM64 (NEON) and a few 32-bit ARM integer kernels (ARMv6), with a Go fallback.
Cross-compiles cleanly because there is no C.

## Scope: generic primitives only

This library holds generic primitives: operations whose contract can be stated
without naming any consumer's algorithm, such as dot products, shifted or rounded
sums, elementwise ops and reductions. A generic primitive belongs here even if only
one consumer uses it today.

A kernel shaped by one consumer's algorithm does not belong here: a codec's
reference routine (an Opus `haar1` or `celt_fir5`, a libopus FFT radix stage), a
walk over a format's tables, a filter in one codec's in-place form. It belongs in
that consumer as an internal package with its own assembly, a scalar reference, a
parity test and a fuzz target. Consumers can check hand-encoded `WORD`s, the
goroutine register (`GoroutineRegisterUses`), the amd64 upper state
(`ScanX86UpperState`) and the dispatch of their kernels (`CheckDispatch`) with the
public `asmcheck` package. When unsure, the kernel starts in the consumer and moves here
once a second consumer needs the same contract.

## Hand-written assembly: reserved registers

The single biggest footgun in this repo is clobbering a register the Go runtime
reserves. The Go internal ABI fixes the meaning of a few registers across calls;
hand-written `.s` files must respect that. Source of truth:
https://go.googlesource.com/go/+/refs/heads/master/src/cmd/compile/abi-internal.md

### AMD64

| Register | Reserved meaning | Safe to clobber in a leaf `.s` function? |
|----------|------------------|------------------------------------------|
| `R14`    | Current goroutine `g` | No - treat as off-limits |
| `R15`    | GOT temporary when dynamically linked | No |
| `BP`     | Frame pointer | No (unless you save/restore it) |
| `SP`     | Stack pointer | No |
| `R12`, `R13`, `R15`(static) | Permanent scratch | Yes |
| `RAX RBX RCX RDX RSI RDI R8 R9 R10 R11` | Args/results, general use | Yes |

Prefer the legacy registers `RAX RBX RCX RDX RSI RDI` for scratch: they avoid the
REX prefix that `R8`-`R15` require, so the encoding is one byte shorter.

**Do not use `R14` as a scratch register.** `R14` holds the current goroutine
pointer `g`. Use `BX` (or another general-purpose register) instead.

Nuance worth knowing (verified empirically against go1.26 on amd64): a *leaf*
`NOSPLIT` kernel that clobbers `R14` and returns does not actually crash today,
because (1) the ABIInternal->ABI0 call wrapper restores `g` into `R14` from TLS on
the way back, and (2) stackmap-less hand-written asm is never async-preempted, so
the preemption handler never reads the clobbered `R14` mid-loop. That safety is an
implementation detail, not a contract: the moment such a function gains a `CALL`
into the runtime, or a stack map, the clobbered `g` becomes a live, GC-time crash.
So follow the convention regardless and keep `R14` untouched. See PR #57 for the
ConvolveDecimate kernels that originally used `R14` for the strided `pos` and were
switched to `BX`.

### ARM64

| Register | Reserved meaning | Safe to clobber? |
|----------|------------------|------------------|
| `R28`    | Current goroutine `g` | No |
| `R27`    | Assembler scratch (instruction expansion) | No |
| `R18`    | Platform-reserved, never used | No |
| `R29`    | Frame pointer | No |
| `R30`    | Link register | Scratch in non-leaf bodies only |
| `R16`, `R17` | Linker/trampoline scratch | No |
| `R19`-`R25` | Permanent scratch | Yes |

Most NEON instructions in this repo are hand-encoded as `WORD $0x...` with a decoded
mnemonic in the trailing comment; `docs/assembly-encoding.md` lists some that have a
mnemonic in Go 1.26, such as `VZIP1`. The comment must match the encoding: the test
suite cross-checks every `WORD` against `golang.org/x/arch/arm64asm` (see
`asmcheck_test.go` / the public `asmcheck` package). When you add or change a `WORD`,
verify the encoding with `aarch64-linux-gnu-as` + objdump or `arm64asm`.
A `WORD` may only become a mnemonic that the assembler of the Go minimum in
`go.mod` (1.26) accepts: CI's go-minimum job builds every assembly target with that
release.

`SQDMULH` of x by `c<<16` is the truncating Q15 multiply `int32(int64(x)*int64(c) >> 15)`
for every int16 c except -32768, where MinInt32 saturates instead of wrapping.

### ARM (32-bit)

| Register | Reserved meaning | Safe to clobber? |
|----------|------------------|------------------|
| `g` (R10) | Current goroutine `g` | No (the assembler rejects the name `R10`, but takes `g` and `R(10)`) |
| `R11`    | Assembler scratch (large constants and offsets, DIV/MOD) | No |
| `R13`, `R15` | Stack pointer, program counter | No |
| `R14`    | Link register | Not in a leaf kernel: `$0` frames do not save it. A kernel with a frame may use it |
| `R12`    | Linker trampoline scratch | Yes in a leaf kernel |
| `R9`     | GOT temporary when dynamically linked | Yes after `GO_UNLESS_ARMV6`, in a kernel that references no other global |
| `R0`-`R8` | General use (arguments arrive on the stack) | Yes |

The kernels live in `*_arm.s` and `*_arm.go`, tagged `linux && arm.6`: `GOARM=5` has
no SMLAD, and unaligned word loads are checked on Linux only. An operation with an
ARMv6 kernel has its fallback for the remaining targets in `<pkg>_noasm.go`; every
other operation stays in `<pkg>_other.go`, which 32-bit ARM builds too.
`docs/assembly-encoding.md` lists the ARM instructions that Go has a mnemonic for and the
encodings of the others, such as SMLAD. Each of those is a `WORD` with its GNU-order name in
the comment, which the suite checks against `golang.org/x/arch/arm/armasm` (it prints `R12`
as `IP` and `R14` as `LR`).

Order a loop for ARM1176, which issues one instruction per cycle. A multiply can use
a word four cycles after its load and an accumulator two cycles after the multiply before it,
and an ALU instruction can use a word three cycles after its load. `MOVM` moves two registers
in one cycle, two `MOVW` take two, and an unaligned `MOVW` keeps the load unit busy for two.

`MOVM` faults on an address that is not word aligned. A `[]int16` often has one, and so
can a `[]int32` made from bytes with unsafe. A kernel either does without `MOVM` or
tests its pointers first and runs such a slice through a loop without it.

A kernel has no Go dispatcher, because a Go frame costs about 50 cycles per call on
ARM1176. It is declared without a body in `<pkg>_arm.go` under the name the other targets
use for the dispatcher (`dotI16`), and its first statement is `GO_UNLESS_ARMV6(·dotGo(SB))`,
which jumps to the Go reference when `SIMD_DISABLE` cleared `hasARMv6`. A length threshold
is rarely worth it: called like this, every kernel so far is at least as fast as its
reference behind a dispatcher from one element up. `TestArmKernelDispatchRequiresARMv6`
checks these rules:

- The reference has exactly the signature of the kernel, because it finds the arguments
  where the caller left them. It must not let its slices escape either: the `//go:noescape`
  of the kernel speaks for it too (`TestArgumentsDoNotEscape`).
- A kernel never writes to its argument slots, and it leaves for a Go function only with
  `RET ·f(SB)`, which drops the frame first. The garbage collector scans those slots with the
  argument map of the Go function.
- A kernel is `NOSPLIT`, because the stack check of a kernel with a frame would run before the
  gate. Each package has its own copy of the macro: a header from another directory is not part
  of the build cache key of the package, so a cached build would miss an edit there
  (`TestAsmIncludesStayInPackage`).
- After the gate a kernel does not jump to its reference, nor to a Go function that ends up in
  the same loop. That would hide that the kernel never runs: the results are bit-identical.
  Input that is left over goes to a Go function for that part, and `armJumps` lists the jump.
  Input that the fast loop cannot take goes to a slower loop of the same kernel, as in
  `dotShiftedI16`.
- The test knows these ways to use the arguments, the frame, a variable and the program
  counter, and reports any other: a `MOV` between a register and `arg+0(FP)` or `local-4(SP)`,
  a `MOV` from a variable to a register, a branch to a label, `RET ·f(SB)` and the two returns.
  It also checks what the table above says about `R9` and `R14`.
- A kernel without a frame returns with `WORD $0xE12FFF1E // BX LR`. Its `RET` would
  assemble to `ADD $0, R14, R15`, which ARM1176 does not predict as a return. `BX (R14)` is
  not an alternative: in Go assembly it is a call. A kernel with a frame returns with `RET`.

### The dispatch guard is machine-checked

A kernel's body is checked against the CPU features its dispatch actually
requires. A guard that is merely documented is not enough; all of these fail the
suite rather than SIGILLing on hardware CI does not own. `TestAmd64KernelISALevel`
compares the name of an amd64 kernel with its body. `TestKernelDispatch` calls
`asmcheck.CheckDispatch`, which consumers can call for their own packages.

- **AVX2** (#200). The name suffix is a claim: a kernel called `...AVX` may not
  contain an AVX2-only encoding. The traps are register-source
  `VBROADCASTSS`/`VBROADCASTSD` and any 256-bit integer op, since AVX1's YMM support
  is float-only. A kernel that must outrun its name goes in `avx2GatedAVXKernels`
  together with the gate that protects it; renaming it to `...AVX2` is the better fix.
- **FMA3** (#201). `cpu.X86.FMA` is a CPUID bit separate from AVX, so a
  `VFMADD`-family instruction needs its own conjunct in the guard. A kernel using one
  may not be dispatched from a branch that tests only `cpu.X86.AVX`. f32, f64 and c128
  test `hasAVX` next to `hasAVXFMA` for the parts that have AVX and no FMA3.
- **AVX**. A kernel with any VEX or EVEX encoding (a `V...` mnemonic at any width, or a
  YMM or ZMM operand) must be dispatched from a branch that requires `cpu.X86.AVX` or a
  flag implying it: `AVX2`, `AVX512F`, `AVX512VL`, `AVXVNNI` or `F16C`. `cpu.X86.FMA` does
  not count, although the cpu package sets it only with AVX (#350): every FMA guard names
  AVX or AVX2 as well, so the rule keeps asking for that conjunct rather than relying on
  how the cpu package derives FMA. A hand-encoded byte run counts as AVX2, or as AVX-VNNI.
  One of AVX-VNNI-INT8 is always reported, because package cpu has no flag for it.
- **AVX-512** needs `AVX512F` or `AVX512VL`. That is every instruction with a mask register and
  every one that Go's assembler encodes with EVEX, at any width. Some look like AVX2:
  `VPSRLD $7, (SI), Y0`, `VPBROADCASTD AX, Y0`, `VPERMQ Y0, Y1, Y2`. The 128 or 256-bit form of an
  instruction that also has a 512-bit form, like these three, needs `AVX512VL`, which proves `AVX512F`
  too. For any other, such as one with a ZMM register, a scalar one or one on mask registers only,
  the check takes either flag. `hasAVX512` tests both. The check does not report a further
  extension, such as AVX512-VNNI for `VPDPBUSD`, and package cpu has no flag for one.
- **BMI1** (`BLSRQ`, `TZCNTQ`), **BMI2** (`SHLXQ`, `MULXQ`) and **LZCNT** each need their own flag.
- **SSE3, SSSE3, SSE4.1, SSE4.2 and POPCNT** each need their own flag, or `AVX` or a flag
  implying it. A higher SSE level proves the lower ones. **F16C** needs its own flag or an AVX-512
  one, **AVX-VNNI** and **PCLMULQDQ** need their own.
- **ARM64**. Every kernel needs `cpu.ARM64.NEON` or a flag implying it, and one with an
  **FP16**, **DOTPROD** or **PMULL** instruction needs that flag. FCMLA and FCADD are always
  reported, because package cpu has no flag for FCMA. What a macro needs counts for every kernel of
  the file: keep a macro with such an instruction out of a file with plain NEON kernels.

`CheckDispatch` is pure source analysis, so it runs on any host. It reads what the go
command builds for the target, files without an architecture in their name included, and
it does not see across a package boundary. It resolves a guard spelled through a
package var or a local that is set only where it is declared, and follows a helper to
its uses. An exported function and a method count as called without a guard. A parameter
proves nothing, so `dotProductBatchKernel` and `dotProduct4Batch` test `hasAVX512` next to
theirs. A kernel that no exported function, method, init function or package var leads to
fails too.

In f32, f64, c64 and c128 a dispatcher tests the flags at the top of `<pkg>_amd64.go`,
best first, in a tagless switch or an `if`, and it calls its `//go:noescape` kernels
directly. A call through a function value makes every slice argument escape, so the
caller's stack buffers move to the heap (#326); `TestArgumentsDoNotEscape` fails on it.
Package code reads `cpu.X86`, `cpu.ARM64` and `cpu.ARM` only to initialize these flags,
because `forTiers` cannot clear a feature that a dispatcher reads itself. A new flag, on
any architecture, also goes into the list in `forTiers`, and what it tests goes into
`flagTests`. `TestTierFlags` checks all of this and, in a switch over these flags, the order of
the cases.

Separately, `TestNoFMAContract` forbids fusing in the kernels listed in
`singleRoundingKernels`. That is the #156 numerical contract about where rounding
happens, not about CPU features, and it applies to both architectures. It does not
expand macros: a file whose arithmetic sits in macros goes into `singleRoundingFiles`.

#### Which kernel a call runs

A call that runs the slower kernel gives the same results. `TestRoutes` in each package runs the real
dispatchers in single steps (`internal/steptest`, linux/amd64 and linux/arm64 without `-race`) and compares
the kernels that ran with one line per operation, in `<pkg>/route_test.go`:

```go
steptest.Check(t, "Abs", "AVX2 8 absAVX2", "NEON 4 absNEON", func(n int) { Abs(dst[:n], x[:n]) })
```

An entry is a tier of `forTiers`, the smallest size and the kernels. The first entry that fits counts, and
without one no kernel may run. Write it from the dispatcher, not from what a failure reports. A kernel
whose widest loop takes four vectors or more per pass, or that picks its loop by a span or a number of
lags, gets an entry for each main loop. Other kernels can have one too, but every entry costs run time.
Scalar tails and single leftover blocks get none. The call must not allocate. `TestRoutesAreComplete` fails
for a kernel or an exported function that the file does not name. It does not see methods.

The AVX-512 tier is skipped, because no host of the project has it. Where ptrace is not allowed, set
`SIMD_TEST_EMULATED=1`. It skips these tests and others, such as `TestArgumentsDoNotEscape`. The route
tests do not work with `-covermode=atomic` on an arm64 CPU without LSE, such as a Cortex-A72.

### AMD64: no legacy SSE while the upper state is dirty

A legacy-encoded XMM instruction (any mnemonic without the VEX `V` prefix that has
an `Xn` operand, such as `MOVQ X0, AX`) may not run while the YMM/ZMM upper halves
may be dirty, and every path from a Y/Z use to a `RET` goes through `VZEROUPPER`.
`TestAmd64KernelUpperState` (`asmcheck_amd64_upper_test.go`, #327) enforces both with
`asmcheck.ScanX86UpperState`, a control-flow dataflow over each `TEXT` that expands
macros and assumes the uppers are clean on entry. Inside a wide kernel, write XMM work
in VEX form (`VMOVDQU`, `VMOVQ`). Go's `MOVD` is an alias of `MOVQ` on amd64, so its
VEX form is `VMOVQ`; `VMOVD` moves 32 bits.

## Testing across architectures

- AMD64 tests run on an amd64 host.
- ARM64 is exercised on native ARM64 hardware (a Raspberry Pi 5, Cortex-A76):
  cross-compile, copy the test binary over, and run it there. No qemu emulation
  needed.
- 32-bit targets other than ARMv6 Linux run the pure-Go paths.
  `GOARCH=386 go test ./...` runs natively on an amd64 Linux host (without `-race`,
  which linux/386 does not support). CI runs it and vets 386, arm and mipsle.
- 32-bit ARM kernels run in CI under qemu's ARM1176 model. Run them on ARMv6
  hardware (a Raspberry Pi Zero or 1) as well, and measure thresholds only there.
- `SIMD_DISABLE` is not part of Go's test cache key. Without `-count=1`, a masked
  `go test` can print cached results from an unmasked run.
- Each SIMD primitive ships a Go reference, parity tests against the active SIMD
  path, a bit-exactness check vs the per-element scalar path where applicable, and
  a `testing.AllocsPerRun == 0` allocation-free assertion.

## Conventions

- Zero allocations: every operation writes into caller-provided slices.
- Public `XxxScale`/`Xxx` functions validate inputs and clamp `n := min(len(dst), ...)`;
  the `Unsafe` variants skip bounds reconciliation.
- The runtime cannot stop a goroutine inside a kernel, so a garbage collection waits for it. A new
  function whose work is the product of two lengths needs a stack check between the parts of a
  long call, as in `convolveValidMaxAbsLong`, and a `LongCallCanBeStopped` test
  (`internal/stoptest`).
- `golangci-lint run ./...` runs with `new: false` (lints the whole tree), so
  dupl/goconst/mnd/modernize all apply to new code. It reads only the files that the
  target builds, so CI also runs it with `GOARCH` set to arm64, arm and 386, as `task lint` does.
- Issues are tracked on GitHub (this repo), not elsewhere.
