# Assembly encoding notes

Reference for the instruction-selection constraints that shape every hand-written
kernel in this repo. These are Go-toolchain facts, not micro-architecture tuning:
they explain *why* the integer NEON kernels are written as raw `WORD` encodings
and why some Plan 9 mnemonics differ from their Intel names. Verified empirically
against go1.26 (one instruction at a time in a minimal `TEXT` block); re-check on
a toolchain bump, since the assembler's accepted set can change between releases.

## ARM (32-bit): the halfword SIMD instructions need a WORD, the multiplies mostly do not

Go's arm assembler rejects `SMLAD`, `SMUAD`, `SMLSD`, `SMULTT`, `SMULTB`, `SMULBT`, `SMLABT`,
`SADD16`, `QADD16`, `SSUB16` and `SEL` with `unrecognized instruction`, so a kernel spells them as `WORD`:

```
SMLAD Rd, Rn, Rm, Ra  =  0xE7000010 | Rd<<16 | Ra<<12 | Rm<<8 | Rn
SMULTT Rd, Rn, Rm     =  0xE16000E0 | Rd<<16 | Rm<<8 | Rn
SMULTB Rd, Rn, Rm     =  0xE16000A0 | Rd<<16 | Rm<<8 | Rn
SMULBT Rd, Rn, Rm     =  0xE16000C0 | Rd<<16 | Rm<<8 | Rn
SMLABT Rd, Rn, Rm, Ra =  0xE10000C0 | Rd<<16 | Ra<<12 | Rm<<8 | Rn
SADD16 Rd, Rn, Rm     =  0xE6100F10 | Rn<<16 | Rd<<12 | Rm
QADD16 Rd, Rn, Rm     =  0xE6200F10 | Rn<<16 | Rd<<12 | Rm
SSUB16 Rd, Rn, Rm     =  0xE6100F70 | Rn<<16 | Rd<<12 | Rm
SEL Rd, Rn, Rm        =  0xE6800FB0 | Rn<<16 | Rd<<12 | Rm
```

A shift by 32 fails with `register shift count too large`. ARM encodes it as a count of 0, so
`EORS Rd, Rn, Rm, ASR #32 = 0xE0300040 | Rn<<16 | Rd<<12 | Rm`. It leaves the sign of Rm in the
carry.

These are native under Go's names: `MULL` (SMULL), `MULLU` (UMULL), `MULAL` (SMLAL), `MMUL` (SMMUL),
`MMULA` (SMMLA), `MULA` (MLA), `MULBB` (SMULBB), `MULABB` (SMLABB), `MULWB` (SMULWB), `MULWT` (SMULWT),
`MULAWB` (SMLAWB), `MULAWT` (SMLAWT), `MULALU` (UMLAL) and `MMULS` (SMMLS). The operand order is `MMUL Rm, Rn, Rd`,
`MMULA Rm, Rn, Ra, Rd` and `MULAL Rm, Rn, (RdHi, RdLo)`.

`BX LR`, the return ARM1176 predicts, needs a WORD as well: `0xE12FFF1E`. `BX (R14)`
assembles, but to a call that saves LR first, and `RET` in a function without a frame becomes
`ADD $0, R14, R15`.

## ARM64: Go's assembler cannot express integer vector multiply

Go's arm64 assembler rejects every integer vector multiply and multiply-accumulate
with `unrecognized instruction`. Confirmed for, among others:

```
SMLAL, VSMLAL, VSMLAL2, VSMULL, VSMULL2, VUMULL, VMUL (int vector, .S4 and .H8),
SQRDMULH, VSQRDMULH, SQDMULH, VSQDMULH, SRSHR, VSRSHR, VSSHR, VXTN, VXTN2,
VABS, VSMAX, VSMIN, VSADDLP, VSADALP, VUMAXV, VSMAXV
```

The scalar `SMULL` with vector operands fails differently, with `illegal
combination`: the general-register form exists, the vector form does not.

**So NEON integer multiply-accumulate requires raw `WORD $0x...` encodings.** That
is why `i8` and `i16` look the way they do: the widening multiply-add at the core
of those kernels has no spelling the assembler accepts. Each `WORD` carries a
decoded mnemonic in its trailing comment, and the test suite cross-checks every
one against `golang.org/x/arch/arm64asm` (see the `asmcheck` package and
`asmcheck_test.go`).

### These ARE native, do not hand-encode them

```
VADD (.S4/.H8), VSHL, VADDV, VEXT, VDUP, VMOV, VEOR, VUMAX, VTBL, VBIT, VREV64,
VLD1/VLD1.P/VST1/VST1.P (including the multi-register forms), VLD2/VST2 (and .P),
VZIP1/VZIP2/VUZP1/VUZP2 (any arrangement),
VFMLA/VFMLS (.S2/.S4/.D2 only, NOT the FP16 .H4/.H8)
```

This list says these instructions do not NEED a `WORD`. It is not an instruction
to convert the existing kernels, which hand-encode them deliberately; see the note
below the tables before changing any of them.

`VADDV` and `VUMAX` are the two worth calling out: both look like they might need
encoding and both do not. Reach for a `WORD` only after confirming the mnemonic is
actually rejected.

The float permutes and the fused multiply-adds are the other easy ones to miss.
Verified against go1.26.5 by assembling each with `go tool asm` and reading the
word back with `go tool objdump`: every one of the six is accepted on both `.D2`
and `.S4`, and each emits exactly the word the repo already hand-encodes for the
same operands. The `.D2` set, against `f64/f64_arm64.s`:

| Plan 9 source                 | Emitted word | Decodes as                    |
| ----------------------------- | ------------ | ----------------------------- |
| `VUZP1 V1.D2, V0.D2, V2.D2`   | `0x4EC11802` | `UZP1 V2.2D, V0.2D, V1.2D`    |
| `VUZP2 V1.D2, V0.D2, V3.D2`   | `0x4EC15803` | `UZP2 V3.2D, V0.2D, V1.2D`    |
| `VZIP1 V11.D2, V10.D2, V0.D2` | `0x4ECB3940` | `ZIP1 V0.2D, V10.2D, V11.2D`  |
| `VZIP2 V11.D2, V10.D2, V1.D2` | `0x4ECB7941` | `ZIP2 V1.2D, V10.2D, V11.2D`  |
| `VFMLS V5.D2, V3.D2, V6.D2`   | `0x4EE5CC66` | `FMLS V6.2D, V3.2D, V5.2D`    |
| `VFMLA V4.D2, V3.D2, V7.D2`   | `0x4E64CC67` | `FMLA V7.2D, V3.2D, V4.2D`    |

Note the operand order: Plan 9 writes `Vm, Vn, Vd` where ARM writes `Vd, Vn, Vm`.

The `.S4` forms behave the same way. Spot-checked against `f32/f32_arm64.s`:
`VZIP1 V1.S4, V0.S4, V2.S4` emits `0x4E813802`, `VUZP1 V1.S4, V0.S4, V2.S4`
emits `0x4E811802`, and `VFMLA V4.S4, V2.S4, V0.S4` emits `0x4E24CC40`, each
identical to the `WORD` that file already carries for those operands.

Most kernels in the tree write a `WORD` for them. That is consistency with the
neighbouring instructions in kernels that hand-encode anyway, not a toolchain
constraint. A new kernel with no other `WORD` in it should use the mnemonics.

One caveat if you do. `TestNoFMAContract` forbids a fused multiply-add in the
kernels listed in `singleRoundingKernels`, and it sees a `WORD` through its decoded
ARM spelling (`FMLA`) but a mnemonic through Go's Plan 9 spelling (`VFMLA`). Its
regex covers both, so either form is caught; do not narrow it.

An amusing asymmetry: `go tool objdump` happily *decodes* a hand-encoded word back
to `VSMLAL ...`. The toolchain knows the instruction on the way out but not on the
way in.

## AMD64: Plan 9 spellings that differ from Intel

- **`PMADDWD` does not assemble; the SSE2 form is spelled `PMADDWL`** ("long" for
  the 32-bit result). The VEX form keeps the Intel name, `VPMADDWD`.
- `PADDD`/`PADDL` and `PSRLDQ`/`PSRLO` are accepted as aliases.
- `PSHUFD`, `MOVWLSX`, `CMOVQLT` all assemble under their familiar names.
- **`go vet` rejects `VPBROADCASTD` from an int32 argument** (`invalid VPBROADCASTD of
  v+0(FP); int32 is 4-byte value`), because it takes the `D` for eight bytes.
  `VBROADCASTSS` loads the same 32 bits.

## AMD64: ISA-level and dispatch checks on kernels

Beyond spelling, an amd64 kernel is machine-checked against the CPU features its
name claims and its dispatch actually guards, and against mixing legacy SSE with a
dirty YMM/ZMM upper state. All five checks below are pure source analysis, so they
run on any host and fail the suite with an actionable message rather than letting a
mis-gated kernel SIGILL, or a slow one ship, on hardware CI does not own.
The authoritative write-ups are the `AGENTS.md` sections "AMD64: the dispatch guard
is machine-checked, on three axes" and "AMD64: no legacy SSE while the upper state is
dirty", and the enforcing tests named below are the source
of truth for the exact encodings and tiers each one covers. This is the short
pointer version, so a contributor adding a kernel meets the constraints here in the
assembly guide and follows the reference for the full rationale:

- **Name versus body** (`TestAmd64KernelISALevel`, `asmcheck_amd64_isa_test.go`,
  #200). A kernel named `...AVX` may not contain an AVX2-only encoding. The traps
  are register-source `VBROADCASTSS`/`VBROADCASTSD` and any 256-bit integer op,
  since AVX1's YMM support is float-only. A kernel that genuinely needs AVX2 under
  an `...AVX` name goes in `avx2GatedAVXKernels` alongside the gate that protects
  it; renaming it to `...AVX2` is the better fix.
- **Dispatch versus body, AVX2** (`TestAmd64KernelDispatchRequiresAVX2`,
  `asmcheck_amd64_gate_test.go`, #200). The Go guard selecting an AVX2 kernel must
  actually require AVX2, checked by dominance over the dispatch rather than by the
  word appearing somewhere in the function.
- **Dispatch versus body, FMA3** (`TestAmd64InitTierFMA` and
  `TestAmd64KernelDispatchRequiresFMA`, `asmcheck_amd64_fma_test.go`, #201).
  `cpu.X86.FMA` is a CPUID bit separate from AVX, so a `VFMADD`-family instruction
  needs its own conjunct in the guard. A kernel using one may not be assigned by
  `initAVXNoFMA`, `initSSE`, `initSSE2` or `initGo`, nor dispatched from a branch
  testing only `cpu.X86.AVX`.
- **Dispatch versus body, AVX** (`TestAmd64KernelDispatchRequiresAVX`,
  `asmcheck_amd64_avx_test.go`). A kernel with any VEX or EVEX encoding, including
  a 128-bit one such as `VMOVD`, must be dispatched only behind `cpu.X86.AVX` or a
  flag implying it (`AVX2`, `AVX512F`, `AVX512VL`, `AVXVNNI`, `F16C`). `cpu.X86.FMA`
  is not accepted, although the cpu package sets it only with AVX (#350): every
  FMA guard names AVX or AVX2 as well, and the rule keeps asking for that
  conjunct.
- **Upper state** (`TestAmd64KernelUpperState`, `asmcheck_amd64_upper_test.go`,
  #327). No legacy-encoded XMM instruction (`MOVQ X0, AX`, `PXOR X1, X1`) may run
  while the YMM/ZMM uppers may be dirty, and every path from a Y/Z use to a `RET`
  goes through `VZEROUPPER`. Write XMM work in a wide kernel in VEX form. The check
  is a dataflow over each `TEXT`'s branches that assumes clean entry, and it rejects
  any construct it does not model (a `CALL`, a non-VEX3 hand encoding) with the line.

`TestNoFMAContract` is unrelated despite the name. It forbids fusing in the kernels
listed in `singleRoundingKernels`, which is the #156 contract about where rounding
happens, not a CPU-feature check, and it applies to both architectures (it is the
same test flagged in the ARM64 FMA caveat above).

## Macros in kernels

- `go vet` reads `name+off(FP)` line by line and charges one inside a `#define` to the
  `TEXT` above it. Keep the loads of arguments out of macros.
- The amd64 ISA-level and dispatch checks do not expand macros. A kernel whose AVX2
  instructions all sit in macros counts as having none and escapes the gate check, so keep
  some in the `TEXT`. The upper-state check does expand them, labels and jumps included.
- `TestNoFMAContract` does not expand macros either, so a fused instruction inside one
  escapes it. List a file whose arithmetic sits in macros in `singleRoundingFiles`, where
  `TestNoFMAInSingleRoundingFiles` reads every line, `#define` bodies included.
- The preprocessor replaces a parameter name wherever it stands as a word. On arm64 a
  parameter `P` breaks `VLD2.P`, and `D` or `S` breaks `V2.D[1]`. Use longer names there.

## Verifying a new WORD encoding without aarch64 binutils

`aarch64-linux-gnu-as` / `objdump` are not installed on every dev box. The working
substitute:

1. Write the GNU-syntax instruction in a `.s` file, assemble with
   `clang -c -arch arm64`, disassemble with LLVM `objdump -d`. That yields the
   authoritative encoding.
2. Cross-check the word through the repo's own `asmcheck.Verify(hex, comment)` (ARM64
   only) and confirm `Status == Match`. `TestArmWordEncodings` checks the words in
   `_arm.s` files.

Worth knowing about `asmcheck_test.go`: it defers any directive whose comment
contains `.8H` to an objdump cross-check ONLY when `arm64asm` cannot decode it, and
without objdump those are then accepted UNCHECKED. Integer `SMLAL`/`SMLAL2` with
`.8H` operands decode fine and are checked directly, so a green run is meaningful
for them; `SDOT` genuinely needs the objdump path. If you add a `.8H` encoding,
confirm which side of that line it falls on rather than assuming the passing test
covered it.

To confirm quickly whether the assembler accepts a mnemonic at all, drop it into a
one-line `TEXT` block and `GOOS=linux GOARCH=arm64 go build` (or `GOARCH=amd64`):
an `unrecognized instruction` or `illegal combination` error is the answer.

## Do not trust an LLM's Plan 9 operand-order reasoning

Plan 9 reverses operand order from Intel, and reversed-convention reasoning is a
reliable way to get a confident, wrong answer. During the #143 review an LLM rated
a length clamp a critical out-of-bounds bug, arguing that Go's `CMPQ src, dst`
evaluates `dst - src` so `CMPQ DX, CX` computes `CX - DX`. It is the reverse. The
shipped sequence computed `min` correctly, and the suggested `CMOVQGT` "fix" would
have *introduced* the out-of-bounds read it warned about. Three independent checks
(a hardware probe returning the computed `n`, a disassembly showing
`cmp %rdx,%rcx` + `cmovl %rcx,%rdx`, and guard-page tests where any over-read
segfaults) all agreed the original was right.

Verify operand semantics by disassembly or execution, never by recalled
convention.
