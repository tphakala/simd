//go:build arm64

#include "go_asm.h"
#include "textflag.h"

// ARM64 NEON implementation for float64 operations
// NEON processes 2 x float64 per vector register (128-bit)
// Most vector arithmetic is written as WORD opcodes. docs/assembly-encoding.md
// lists instructions for which the Go assembler has a mnemonic.

// Opcode formulas for float64 (2D arrangement):
// FADD Vd.2D, Vn.2D, Vm.2D: 0x4E60D400 | (Vm << 16) | (Vn << 5) | Vd
// FSUB Vd.2D, Vn.2D, Vm.2D: 0x4EE0D400 | (Vm << 16) | (Vn << 5) | Vd
// FMUL Vd.2D, Vn.2D, Vm.2D: 0x6E60DC00 | (Vm << 16) | (Vn << 5) | Vd
// FDIV Vd.2D, Vn.2D, Vm.2D: 0x6E60FC00 | (Vm << 16) | (Vn << 5) | Vd
// FMIN Vd.2D, Vn.2D, Vm.2D: 0x4EE0F400 | (Vm << 16) | (Vn << 5) | Vd
// FMAX Vd.2D, Vn.2D, Vm.2D: 0x4E60F400 | (Vm << 16) | (Vn << 5) | Vd
// FABS Vd.2D, Vn.2D:        0x4EE0F800 | (Vn << 5) | Vd
// FNEG Vd.2D, Vn.2D:        0x6EE0F800 | (Vn << 5) | Vd
// FRINTN Vd.2D, Vn.2D:      0x4E618800 | (Vn << 5) | Vd  (round to nearest, ties to even)
// FMLA Vd.2D, Vn.2D, Vm.2D: 0x4E60CC00 | (Vm << 16) | (Vn << 5) | Vd
// FMLS Vd.2D, Vn.2D, Vm.2D: 0x4EE0CC00 | (Vm << 16) | (Vn << 5) | Vd
// FADDP Dd, Vn.2D:          0x7E70D800 | (Vn << 5) | Vd

// func dotProductNEON(a, b []float64) float64
// Handles mismatched slice lengths: uses min(len(a), len(b)).
TEXT ·dotProductNEON(SB), NOSPLIT, $0-56
    MOVD a_base+0(FP), R0      // R0 = &a[0]
    MOVD a_len+8(FP), R2       // R2 = len(a)
    MOVD b_len+32(FP), R3      // R3 = len(b)
    CMP R3, R2
    CSEL LT, R2, R3, R2        // R2 = min(len(a), len(b))
    MOVD b_base+24(FP), R1     // R1 = &b[0]

    // V0, V1 = dual accumulators for ILP
    VEOR V0.B16, V0.B16, V0.B16
    VEOR V1.B16, V1.B16, V1.B16

    // Process 4 elements (2 NEON ops) per iteration
    LSR $2, R2, R3             // R3 = len / 4
    CBZ R3, dot_remainder2

dot_loop4:
    VLD1.P 16(R0), [V2.D2]     // Load a[i:i+2]
    VLD1.P 16(R0), [V3.D2]     // Load a[i+2:i+4]
    VLD1.P 16(R1), [V4.D2]     // Load b[i:i+2]
    VLD1.P 16(R1), [V5.D2]     // Load b[i+2:i+4]
    WORD $0x4E64CC40           // FMLA V0.2D, V2.2D, V4.2D
    WORD $0x4E65CC61           // FMLA V1.2D, V3.2D, V5.2D
    SUB $1, R3
    CBNZ R3, dot_loop4

    // Combine accumulators: V0 = V0 + V1
    WORD $0x4E61D400           // FADD V0.2D, V0.2D, V1.2D

dot_remainder2:
    // Check for 2-3 remaining elements
    AND $3, R2, R3
    LSR $1, R3, R4             // R4 = remainder / 2
    CBZ R4, dot_remainder1

    VLD1.P 16(R0), [V2.D2]
    VLD1.P 16(R1), [V4.D2]
    WORD $0x4E64CC40           // FMLA V0.2D, V2.2D, V4.2D

dot_remainder1:
    // Check for final single element
    AND $1, R3, R4
    CBZ R4, dot_reduce

    // Reduce vector FIRST before scalar ops (scalar ops zero upper V bits)
    WORD $0x7E70D800           // FADDP D0, V0.2D

    FMOVD (R0), F2
    FMOVD (R1), F4
    FMADDD F4, F0, F2, F0      // F0 = F2 * F4 + F0 (Go syntax: Fm, Fa, Fn, Fd)

    FMOVD F0, ret+48(FP)
    RET

dot_reduce:
    // Horizontal sum when no scalar remainder
    WORD $0x7E70D800           // FADDP D0, V0.2D

    FMOVD F0, ret+48(FP)
    RET

// func addNEON(dst, a, b []float64)
TEXT ·addNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVD b_base+48(FP), R2

    LSR $1, R3, R4
    CBZ R4, add_scalar

add_loop2:
    VLD1.P 16(R1), [V0.D2]
    VLD1.P 16(R2), [V1.D2]
    WORD $0x4E61D402           // FADD V2.2D, V0.2D, V1.2D
    VST1.P [V2.D2], 16(R0)
    SUB $1, R4
    CBNZ R4, add_loop2

add_scalar:
    AND $1, R3
    CBZ R3, add_done
    FMOVD (R1), F0
    FMOVD (R2), F1
    FADDD F0, F1, F0
    FMOVD F0, (R0)

add_done:
    RET

// func subNEON(dst, a, b []float64)
TEXT ·subNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVD b_base+48(FP), R2

    LSR $1, R3, R4
    CBZ R4, sub_scalar

sub_loop2:
    VLD1.P 16(R1), [V0.D2]
    VLD1.P 16(R2), [V1.D2]
    WORD $0x4EE1D402           // FSUB V2.2D, V0.2D, V1.2D
    VST1.P [V2.D2], 16(R0)
    SUB $1, R4
    CBNZ R4, sub_loop2

sub_scalar:
    AND $1, R3
    CBZ R3, sub_done
    FMOVD (R1), F0
    FMOVD (R2), F1
    FSUBD F1, F0, F0
    FMOVD F0, (R0)

sub_done:
    RET

// func mulNEON(dst, a, b []float64)
TEXT ·mulNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVD b_base+48(FP), R2

    LSR $1, R3, R4
    CBZ R4, mul_scalar

mul_loop2:
    VLD1.P 16(R1), [V0.D2]
    VLD1.P 16(R2), [V1.D2]
    WORD $0x6E61DC02           // FMUL V2.2D, V0.2D, V1.2D
    VST1.P [V2.D2], 16(R0)
    SUB $1, R4
    CBNZ R4, mul_loop2

mul_scalar:
    AND $1, R3
    CBZ R3, mul_done
    FMOVD (R1), F0
    FMOVD (R2), F1
    FMULD F0, F1, F0
    FMOVD F0, (R0)

mul_done:
    RET

// func divNEON(dst, a, b []float64)
TEXT ·divNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVD b_base+48(FP), R2

    LSR $1, R3, R4
    CBZ R4, div_scalar

div_loop2:
    VLD1.P 16(R1), [V0.D2]
    VLD1.P 16(R2), [V1.D2]
    WORD $0x6E61FC02           // FDIV V2.2D, V0.2D, V1.2D
    VST1.P [V2.D2], 16(R0)
    SUB $1, R4
    CBNZ R4, div_loop2

div_scalar:
    AND $1, R3
    CBZ R3, div_done
    FMOVD (R1), F0
    FMOVD (R2), F1
    FDIVD F1, F0, F0
    FMOVD F0, (R0)

div_done:
    RET

// func scaleNEON(dst, a []float64, s float64)
TEXT ·scaleNEON(SB), NOSPLIT, $0-56
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R2
    MOVD a_base+24(FP), R1
    FMOVD s+48(FP), F3
    // DUP V3.2D, V3.D[0] - broadcast scalar to both lanes
    WORD $0x4E080463           // DUP V3.2D, V3.D[0]

    LSR $1, R2, R3
    CBZ R3, scale_scalar

scale_loop2:
    VLD1.P 16(R1), [V0.D2]
    WORD $0x6E63DC01           // FMUL V1.2D, V0.2D, V3.2D
    VST1.P [V1.D2], 16(R0)
    SUB $1, R3
    CBNZ R3, scale_loop2

scale_scalar:
    AND $1, R2
    CBZ R2, scale_done
    FMOVD (R1), F0
    FMULD F0, F3, F0
    FMOVD F0, (R0)

scale_done:
    RET

// func addScalarNEON(dst, a []float64, s float64)
TEXT ·addScalarNEON(SB), NOSPLIT, $0-56
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R2
    MOVD a_base+24(FP), R1
    FMOVD s+48(FP), F3
    // DUP V3.2D, V3.D[0] - broadcast scalar to both lanes
    WORD $0x4E080463           // DUP V3.2D, V3.D[0]

    LSR $1, R2, R3
    CBZ R3, addsc_scalar

addsc_loop2:
    VLD1.P 16(R1), [V0.D2]
    WORD $0x4E63D401           // FADD V1.2D, V0.2D, V3.2D
    VST1.P [V1.D2], 16(R0)
    SUB $1, R3
    CBNZ R3, addsc_loop2

addsc_scalar:
    AND $1, R2
    CBZ R2, addsc_done
    FMOVD (R1), F0
    FADDD F0, F3, F0
    FMOVD F0, (R0)

addsc_done:
    RET

// func affineNEON(dst, a []float64, alpha, beta float64)
// dst[i] = alpha*a[i] + beta. Split rounding (FMUL then FADD); never fuse to FMLA
// (mirrors the f32 #156 no-fuse guard).
TEXT ·affineNEON(SB), NOSPLIT, $0-64
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R2
    MOVD a_base+24(FP), R1
    FMOVD alpha+48(FP), F3
    WORD $0x4E080463           // DUP V3.2D, V3.D[0]
    FMOVD beta+56(FP), F4
    WORD $0x4E080484           // DUP V4.2D, V4.D[0]

    LSR $1, R2, R3
    CBZ R3, affine_scalar

affine_loop2:
    VLD1.P 16(R1), [V0.D2]
    WORD $0x6E63DC01           // FMUL V1.2D, V0.2D, V3.2D
    WORD $0x4E64D421           // FADD V1.2D, V1.2D, V4.2D
    VST1.P [V1.D2], 16(R0)
    SUB $1, R3
    CBNZ R3, affine_loop2

affine_scalar:
    AND $1, R2
    CBZ R2, affine_done
    FMOVD (R1), F0
    FMULD F0, F3, F0
    FADDD F0, F4, F0
    FMOVD F0, (R0)

affine_done:
    RET

// func sumNEON(a []float64) float64
TEXT ·sumNEON(SB), NOSPLIT, $0-32
    MOVD a_base+0(FP), R0
    MOVD a_len+8(FP), R1

    VEOR V0.B16, V0.B16, V0.B16

    LSR $1, R1, R2
    CBZ R2, sum_scalar

sum_loop2:
    VLD1.P 16(R0), [V1.D2]
    WORD $0x4E61D400           // FADD V0.2D, V0.2D, V1.2D
    SUB $1, R2
    CBNZ R2, sum_loop2

sum_scalar:
    AND $1, R1
    CBZ R1, sum_reduce

    // Reduce vector FIRST before scalar ops
    WORD $0x7E70D800           // FADDP D0, V0.2D
    FMOVD (R0), F1
    FADDD F0, F1, F0
    FMOVD F0, ret+24(FP)
    RET

sum_reduce:
    // No scalar remainder
    WORD $0x7E70D800           // FADDP D0, V0.2D
    FMOVD F0, ret+24(FP)
    RET

// func minNEON(a []float64) float64
TEXT ·minNEON(SB), NOSPLIT, $0-32
    MOVD a_base+0(FP), R0
    MOVD a_len+8(FP), R1

    VLD1.P 16(R0), [V0.D2]     // Initialize with first 2
    SUB $2, R1

    LSR $1, R1, R2
    CBZ R2, min_scalar

min_loop2:
    VLD1.P 16(R0), [V1.D2]
    WORD $0x4EE1F400           // FMIN V0.2D, V0.2D, V1.2D
    SUB $1, R2
    CBNZ R2, min_loop2

min_scalar:
    AND $1, R1
    CBZ R1, min_reduce

    // Reduce vector FIRST before scalar ops
    VDUP V0.D[1], V1.D2
    FMIND F0, F1, F0
    FMOVD (R0), F1
    FMIND F0, F1, F0
    FMOVD F0, ret+24(FP)
    RET

min_reduce:
    // No scalar remainder
    VDUP V0.D[1], V1.D2
    FMIND F0, F1, F0
    FMOVD F0, ret+24(FP)
    RET

// func maxNEON(a []float64) float64
TEXT ·maxNEON(SB), NOSPLIT, $0-32
    MOVD a_base+0(FP), R0
    MOVD a_len+8(FP), R1

    VLD1.P 16(R0), [V0.D2]
    SUB $2, R1

    LSR $1, R1, R2
    CBZ R2, max_scalar

max_loop2:
    VLD1.P 16(R0), [V1.D2]
    WORD $0x4E61F400           // FMAX V0.2D, V0.2D, V1.2D
    SUB $1, R2
    CBNZ R2, max_loop2

max_scalar:
    AND $1, R1
    CBZ R1, max_reduce

    // Reduce vector FIRST before scalar ops
    VDUP V0.D[1], V1.D2
    FMAXD F0, F1, F0
    FMOVD (R0), F1
    FMAXD F0, F1, F0
    FMOVD F0, ret+24(FP)
    RET

max_reduce:
    // No scalar remainder
    VDUP V0.D[1], V1.D2
    FMAXD F0, F1, F0
    FMOVD F0, ret+24(FP)
    RET

// func maxAbsNEON(a []float64) float64
// max_i |a[i]|. Mirrors maxNEON with FABS folded into each loaded vector and the
// scalar tail (2 x float64 per 128-bit register).
TEXT ·maxAbsNEON(SB), NOSPLIT, $0-32
    MOVD a_base+0(FP), R0
    MOVD a_len+8(FP), R1

    VLD1.P 16(R0), [V0.D2]
    WORD $0x4EE0F800           // FABS V0.2D, V0.2D
    SUB $2, R1

    LSR $1, R1, R2
    CBZ R2, maxabs_scalar

maxabs_loop2:
    VLD1.P 16(R0), [V1.D2]
    WORD $0x4EE0F821           // FABS V1.2D, V1.2D
    WORD $0x4E61F400           // FMAX V0.2D, V0.2D, V1.2D
    SUB $1, R2
    CBNZ R2, maxabs_loop2

maxabs_scalar:
    AND $1, R1
    CBZ R1, maxabs_reduce

    // Reduce vector FIRST before scalar ops
    VDUP V0.D[1], V1.D2
    FMAXD F0, F1, F0
    FMOVD (R0), F1
    FABSD F1, F1
    FMAXD F0, F1, F0
    FMOVD F0, ret+24(FP)
    RET

maxabs_reduce:
    // No scalar remainder
    VDUP V0.D[1], V1.D2
    FMAXD F0, F1, F0
    FMOVD F0, ret+24(FP)
    RET

// func absNEON(dst, a []float64)
TEXT ·absNEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R2
    MOVD a_base+24(FP), R1

    LSR $1, R2, R3
    CBZ R3, abs_scalar

abs_loop2:
    VLD1.P 16(R1), [V0.D2]
    WORD $0x4EE0F801           // FABS V1.2D, V0.2D
    VST1.P [V1.D2], 16(R0)
    SUB $1, R3
    CBNZ R3, abs_loop2

abs_scalar:
    AND $1, R2
    CBZ R2, abs_done
    FMOVD (R1), F0
    FABSD F0, F0
    FMOVD F0, (R0)

abs_done:
    RET

// func negNEON(dst, a []float64)
TEXT ·negNEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R2
    MOVD a_base+24(FP), R1

    LSR $1, R2, R3
    CBZ R3, neg_scalar

neg_loop2:
    VLD1.P 16(R1), [V0.D2]
    WORD $0x6EE0F801           // FNEG V1.2D, V0.2D
    VST1.P [V1.D2], 16(R0)
    SUB $1, R3
    CBNZ R3, neg_loop2

neg_scalar:
    AND $1, R2
    CBZ R2, neg_done
    FMOVD (R1), F0
    FNEGD F0, F0
    FMOVD F0, (R0)

neg_done:
    RET

// func fmaNEON(dst, a, b, c []float64)
TEXT ·fmaNEON(SB), NOSPLIT, $0-96
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R4
    MOVD a_base+24(FP), R1
    MOVD b_base+48(FP), R2
    MOVD c_base+72(FP), R3

    LSR $1, R4, R5
    CBZ R5, fma_scalar

fma_loop2:
    VLD1.P 16(R1), [V0.D2]     // a
    VLD1.P 16(R2), [V1.D2]     // b
    VLD1.P 16(R3), [V2.D2]     // c
    WORD $0x4E61CC02           // FMLA V2.2D, V0.2D, V1.2D
    VST1.P [V2.D2], 16(R0)
    SUB $1, R5
    CBNZ R5, fma_loop2

fma_scalar:
    AND $1, R4
    CBZ R4, fma_done
    FMOVD (R1), F0              // a[i]
    FMOVD (R2), F1              // b[i]
    FMOVD (R3), F2              // c[i]
    FMADDD F1, F2, F0, F2       // F2 = F0 * F1 + F2 = a[i] * b[i] + c[i] (Go syntax: Fm, Fa, Fn, Fd)
    FMOVD F2, (R0)

fma_done:
    RET

// func clampNEON(dst, a []float64, minVal, maxVal float64)
TEXT ·clampNEON(SB), NOSPLIT, $0-64
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R2
    MOVD a_base+24(FP), R1
    FMOVD minVal+48(FP), F2
    FMOVD maxVal+56(FP), F3
    // DUP V2.2D, V2.D[0] and DUP V3.2D, V3.D[0]
    WORD $0x4E080442           // DUP V2.2D, V2.D[0]
    WORD $0x4E080463           // DUP V3.2D, V3.D[0]

    LSR $1, R2, R3
    CBZ R3, clamp_scalar

clamp_loop2:
    VLD1.P 16(R1), [V0.D2]
    WORD $0x4E62F400           // FMAX V0.2D, V0.2D, V2.2D (clamp to min)
    WORD $0x4EE3F400           // FMIN V0.2D, V0.2D, V3.2D (clamp to max)
    VST1.P [V0.D2], 16(R0)
    SUB $1, R3
    CBNZ R3, clamp_loop2

clamp_scalar:
    AND $1, R2
    CBZ R2, clamp_done
    FMOVD (R1), F0
    FMAXD F0, F2, F0
    FMIND F0, F3, F0
    FMOVD F0, (R0)

clamp_done:
    RET

// FSQRT Vd.2D, Vn.2D: 0x6EE1F800 | (Vn << 5) | Vd
// FRECPE Vd.2D, Vn.2D: 0x4EE1D800 | (Vn << 5) | Vd (approximate)
// FRECPS Vd.2D, Vn.2D, Vm.2D: 0x4E60FC00 | (Vm << 16) | (Vn << 5) | Vd (Newton-Raphson step)

// func sqrtNEON(dst, a []float64)
TEXT ·sqrtNEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R2
    MOVD a_base+24(FP), R1

    LSR $1, R2, R3
    CBZ R3, sqrt64_scalar

sqrt64_loop2:
    VLD1.P 16(R1), [V0.D2]
    WORD $0x6EE1F801           // FSQRT V1.2D, V0.2D
    VST1.P [V1.D2], 16(R0)
    SUB $1, R3
    CBNZ R3, sqrt64_loop2

sqrt64_scalar:
    AND $1, R2
    CBZ R2, sqrt64_done
    FMOVD (R1), F0
    FSQRTD F0, F0
    FMOVD F0, (R0)

sqrt64_done:
    RET

// func reciprocalNEON(dst, a []float64)
// Uses division by 1.0 for full precision (FRECPE is only approximate)
TEXT ·reciprocalNEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R2
    MOVD a_base+24(FP), R1

    // Load 1.0 into F3 and broadcast
    FMOVD $1.0, F3
    WORD $0x4E080463           // DUP V3.2D, V3.D[0]

    LSR $1, R2, R3
    CBZ R3, recip64_scalar

recip64_loop2:
    VLD1.P 16(R1), [V0.D2]
    WORD $0x6E60FC61           // FDIV V1.2D, V3.2D, V0.2D
    VST1.P [V1.D2], 16(R0)
    SUB $1, R3
    CBNZ R3, recip64_loop2

recip64_scalar:
    AND $1, R2
    CBZ R2, recip64_done
    FMOVD (R1), F0
    FDIVD F0, F3, F0           // F0 = 1.0 / a[i]
    FMOVD F0, (R0)

recip64_done:
    RET

// func varianceNEON(a []float64, mean float64) float64
TEXT ·varianceNEON(SB), NOSPLIT, $0-40
    MOVD a_base+0(FP), R0
    MOVD a_len+8(FP), R1
    FMOVD mean+24(FP), F3
    // DUP V3.2D, V3.D[0] - broadcast mean to both lanes
    WORD $0x4E080463           // DUP V3.2D, V3.D[0]

    VEOR V0.B16, V0.B16, V0.B16     // Accumulator = 0

    LSR $1, R1, R2
    CBZ R2, var64_scalar

var64_loop2:
    VLD1.P 16(R0), [V1.D2]     // Load 2 elements
    WORD $0x4EE3D421           // FSUB V1.2D, V1.2D, V3.2D  (diff = a[i] - mean)
    WORD $0x4E61CC20           // FMLA V0.2D, V1.2D, V1.2D  (acc += diff * diff)
    SUB $1, R2
    CBNZ R2, var64_loop2

var64_scalar:
    AND $1, R1
    CBZ R1, var64_reduce

    // Reduce vector FIRST before scalar ops
    WORD $0x7E70D800           // FADDP D0, V0.2D
    FMOVD (R0), F1
    FSUBD F3, F1, F1           // diff = a[i] - mean
    FMADDD F1, F0, F1, F0      // acc += diff * diff
    B var64_div

var64_reduce:
    WORD $0x7E70D800           // FADDP D0, V0.2D

var64_div:
    // Divide by n
    MOVD a_len+8(FP), R1
    SCVTFD R1, F1              // Convert n to float64
    FDIVD F1, F0, F0           // variance = sum / n
    FMOVD F0, ret+32(FP)
    RET

// func euclideanDistanceNEON(a, b []float64) float64
// The caller guarantees at least one vector (2 elements).
TEXT ·euclideanDistanceNEON(SB), NOSPLIT, $0-56
    LDP a_base+0(FP), (R0, R2)
    MOVD b_base+24(FP), R1

    VEOR V0.B16, V0.B16, V0.B16     // Accumulator = 0

    LSR $1, R2, R3
    CMP $16, R3
    BGE euclid64_wide                // from 32 elements up

euclid64_loop2:
    VLD1.P 16(R0), [V1.D2]     // Load a[i:i+2]
    VLD1.P 16(R1), [V2.D2]     // Load b[i:i+2]
    WORD $0x4EE2D421           // FSUB V1.2D, V1.2D, V2.2D  (diff = a[i] - b[i])
    WORD $0x4E61CC20           // FMLA V0.2D, V1.2D, V1.2D  (acc += diff * diff)
    SUB $1, R3
    CBNZ R3, euclid64_loop2

euclid64_scalar:
    AND $1, R2
    CBZ R2, euclid64_sqrt

    // Reduce vector FIRST before scalar ops
    WORD $0x7E70D800           // FADDP D0, V0.2D
    FMOVD (R0), F1
    FMOVD (R1), F2
    FSUBD F2, F1, F1           // diff = a[i] - b[i]
    FMADDD F1, F0, F1, F0      // acc += diff * diff
    FSQRTD F0, F0
    FMOVD F0, ret+48(FP)
    RET

euclid64_sqrt:
    WORD $0x7E70D800           // FADDP D0, V0.2D
    FSQRTD F0, F0
    FMOVD F0, ret+48(FP)
    RET

euclid64_wide:
    // 8 elements per pass, each vector into a sum of its own, so that the additions of a pass do not
    // wait for each other. No term is negative, so none of the four sums is larger than the whole.
    VEOR V16.B16, V16.B16, V16.B16
    VEOR V17.B16, V17.B16, V17.B16
    VEOR V18.B16, V18.B16, V18.B16
    LSR $3, R2, R3

euclid64_loop8:
    FLDPQ (R0), (F2, F3)
    FLDPQ 32(R0), (F4, F5)
    FLDPQ (R1), (F6, F7)
    FLDPQ 32(R1), (F8, F9)
    ADD $64, R0
    ADD $64, R1
    WORD $0x4EE6D442           // FSUB V2.2D, V2.2D, V6.2D
    WORD $0x4EE7D463           // FSUB V3.2D, V3.2D, V7.2D
    WORD $0x4EE8D484           // FSUB V4.2D, V4.2D, V8.2D
    WORD $0x4EE9D4A5           // FSUB V5.2D, V5.2D, V9.2D
    WORD $0x4E62CC40           // FMLA V0.2D, V2.2D, V2.2D
    WORD $0x4E63CC70           // FMLA V16.2D, V3.2D, V3.2D
    WORD $0x4E64CC91           // FMLA V17.2D, V4.2D, V4.2D
    WORD $0x4E65CCB2           // FMLA V18.2D, V5.2D, V5.2D
    SUB $1, R3
    CBNZ R3, euclid64_loop8

    // Join the four sums in V0 and add what is left as for a short slice.
    WORD $0x4E71D400           // FADD V0.2D, V0.2D, V17.2D
    WORD $0x4E72D610           // FADD V16.2D, V16.2D, V18.2D
    WORD $0x4E70D400           // FADD V0.2D, V0.2D, V16.2D
    AND $7, R2
    LSR $1, R2, R3
    CBNZ R3, euclid64_loop2
    B euclid64_scalar

// func addScaledNEON(dst []float64, alpha float64, s []float64)
// dst[i] += alpha * s[i] - AXPY operation
TEXT ·addScaledNEON(SB), NOSPLIT, $0-56
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R2
    FMOVD alpha+24(FP), F3
    MOVD s_base+32(FP), R1

    // Broadcast alpha to both lanes
    WORD $0x4E080463           // DUP V3.2D, V3.D[0]

    LSR $1, R2, R3
    CBZ R3, addscaled64_scalar

addscaled64_loop2:
    VLD1 (R0), [V0.D2]         // Load dst[i:i+2]
    VLD1.P 16(R1), [V1.D2]     // Load s[i:i+2]
    WORD $0x4E63CC20           // FMLA V0.2D, V1.2D, V3.2D  (dst += s * alpha)
    VST1.P [V0.D2], 16(R0)
    SUB $1, R3
    CBNZ R3, addscaled64_loop2

addscaled64_scalar:
    AND $1, R2
    CBZ R2, addscaled64_done
    FMOVD (R0), F0
    FMOVD (R1), F1
    FMADDD F3, F0, F1, F0      // dst += s * alpha (Go: Fm, Fa, Fn, Fd -> Fd = Fn*Fm + Fa)
    FMOVD F0, (R0)

addscaled64_done:
    RET

// Interleave/Deinterleave with NEON ZIP/UZP instructions
// ZIP1 Vd.2D, Vn.2D, Vm.2D: 0x4EC03800 | (Vm << 16) | (Vn << 5) | Vd
// ZIP2 Vd.2D, Vn.2D, Vm.2D: 0x4EC07800 | (Vm << 16) | (Vn << 5) | Vd
// UZP1 Vd.2D, Vn.2D, Vm.2D: 0x4EC01800 | (Vm << 16) | (Vn << 5) | Vd
// UZP2 Vd.2D, Vn.2D, Vm.2D: 0x4EC05800 | (Vm << 16) | (Vn << 5) | Vd

// func interleave2NEON(dst, a, b []float64)
TEXT ·interleave2NEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0    // dst pointer
    MOVD a_base+24(FP), R1     // a pointer
    MOVD a_len+32(FP), R3      // n = len(a)
    MOVD b_base+48(FP), R2     // b pointer

    // Process 2 pairs at a time
    LSR $1, R3, R4             // R4 = n / 2
    CBZ R4, interleave2_neon_remainder

interleave2_neon_loop2:
    VLD1.P 16(R1), [V0.D2]     // V0 = [a0, a1]
    VLD1.P 16(R2), [V1.D2]     // V1 = [b0, b1]
    WORD $0x4EC13802           // ZIP1 V2.2D, V0.2D, V1.2D -> [a0, b0]
    WORD $0x4EC17803           // ZIP2 V3.2D, V0.2D, V1.2D -> [a1, b1]
    VST1.P [V2.D2], 16(R0)     // Store [a0, b0]
    VST1.P [V3.D2], 16(R0)     // Store [a1, b1]
    SUB $1, R4
    CBNZ R4, interleave2_neon_loop2

interleave2_neon_remainder:
    AND $1, R3
    CBZ R3, interleave2_neon_done

    FMOVD (R1), F0
    FMOVD (R2), F1
    FMOVD F0, (R0)
    FMOVD F1, 8(R0)

interleave2_neon_done:
    RET

// func deinterleave2NEON(a, b, src []float64)
TEXT ·deinterleave2NEON(SB), NOSPLIT, $0-72
    MOVD a_base+0(FP), R0      // a pointer
    MOVD a_len+8(FP), R3       // n = len(a)
    MOVD b_base+24(FP), R1     // b pointer
    MOVD src_base+48(FP), R2   // src pointer

    // Process 2 pairs at a time
    LSR $1, R3, R4             // R4 = n / 2
    CBZ R4, deinterleave2_neon_remainder

deinterleave2_neon_loop2:
    VLD1.P 16(R2), [V0.D2]     // V0 = [a0, b0]
    VLD1.P 16(R2), [V1.D2]     // V1 = [a1, b1]
    WORD $0x4EC11802           // UZP1 V2.2D, V0.2D, V1.2D -> [a0, a1]
    WORD $0x4EC15803           // UZP2 V3.2D, V0.2D, V1.2D -> [b0, b1]
    VST1.P [V2.D2], 16(R0)     // Store a
    VST1.P [V3.D2], 16(R1)     // Store b
    SUB $1, R4
    CBNZ R4, deinterleave2_neon_loop2

deinterleave2_neon_remainder:
    AND $1, R3
    CBZ R3, deinterleave2_neon_done

    FMOVD (R2), F0
    FMOVD 8(R2), F1
    FMOVD F0, (R0)
    FMOVD F1, (R1)

deinterleave2_neon_done:
    RET

// func interleave3NEON(dst, s0, s1, s2 []float64, n int)
// Interleaves 3 planar streams (dst[i*3+c] = s_c[i]) with the NEON ST3
// structured store, 2 frames per iteration, then a single scalar tail frame.
TEXT ·interleave3NEON(SB), NOSPLIT, $0-104
    MOVD dst_base+0(FP), R0
    MOVD s0_base+24(FP), R1
    MOVD s1_base+48(FP), R2
    MOVD s2_base+72(FP), R3
    MOVD n+96(FP), R4

    LSR $1, R4, R5             // R5 = n / 2
    CBZ R5, interleave3_neon_tail

interleave3_neon_loop2:
    VLD1.P 16(R1), [V0.D2]     // V0 = s0[i:i+2]
    VLD1.P 16(R2), [V1.D2]     // V1 = s1[i:i+2]
    VLD1.P 16(R3), [V2.D2]     // V2 = s2[i:i+2]
    VST3.P [V0.D2, V1.D2, V2.D2], 48(R0)  // interleaved store of 6 doubles
    SUB $1, R5
    CBNZ R5, interleave3_neon_loop2

interleave3_neon_tail:
    AND $1, R4
    CBZ R4, interleave3_neon_done
    FMOVD (R1), F0
    FMOVD (R2), F1
    FMOVD (R3), F2
    FMOVD F0, (R0)
    FMOVD F1, 8(R0)
    FMOVD F2, 16(R0)

interleave3_neon_done:
    RET

// func deinterleave3NEON(d0, d1, d2, src []float64, n int)
// Splits an interleaved 3-stream buffer (d_c[i] = src[i*3+c]) with the NEON LD3
// structured load, 2 frames per iteration, then a single scalar tail frame.
TEXT ·deinterleave3NEON(SB), NOSPLIT, $0-104
    MOVD d0_base+0(FP), R0
    MOVD d1_base+24(FP), R1
    MOVD d2_base+48(FP), R2
    MOVD src_base+72(FP), R3
    MOVD n+96(FP), R4

    LSR $1, R4, R5             // R5 = n / 2
    CBZ R5, deinterleave3_neon_tail

deinterleave3_neon_loop2:
    VLD3.P 48(R3), [V0.D2, V1.D2, V2.D2]  // de-interleave 6 doubles
    VST1.P [V0.D2], 16(R0)     // d0[i:i+2]
    VST1.P [V1.D2], 16(R1)     // d1[i:i+2]
    VST1.P [V2.D2], 16(R2)     // d2[i:i+2]
    SUB $1, R5
    CBNZ R5, deinterleave3_neon_loop2

deinterleave3_neon_tail:
    AND $1, R4
    CBZ R4, deinterleave3_neon_done
    FMOVD (R3), F0
    FMOVD 8(R3), F1
    FMOVD 16(R3), F2
    FMOVD F0, (R0)
    FMOVD F1, (R1)
    FMOVD F2, (R2)

deinterleave3_neon_done:
    RET

// func interleave4NEON(dst, s0, s1, s2, s3 []float64, n int)
// Interleaves 4 planar streams (dst[i*4+c] = s_c[i]) with the NEON ST4
// structured store, 2 frames per iteration, then a single scalar tail frame.
TEXT ·interleave4NEON(SB), NOSPLIT, $0-128
    MOVD dst_base+0(FP), R0
    MOVD s0_base+24(FP), R1
    MOVD s1_base+48(FP), R2
    MOVD s2_base+72(FP), R3
    MOVD s3_base+96(FP), R4
    MOVD n+120(FP), R5

    LSR $1, R5, R6             // R6 = n / 2
    CBZ R6, interleave4_neon_tail

interleave4_neon_loop2:
    VLD1.P 16(R1), [V0.D2]
    VLD1.P 16(R2), [V1.D2]
    VLD1.P 16(R3), [V2.D2]
    VLD1.P 16(R4), [V3.D2]
    VST4.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R0)  // interleaved store of 8 doubles
    SUB $1, R6
    CBNZ R6, interleave4_neon_loop2

interleave4_neon_tail:
    AND $1, R5
    CBZ R5, interleave4_neon_done
    FMOVD (R1), F0
    FMOVD (R2), F1
    FMOVD (R3), F2
    FMOVD (R4), F3
    FMOVD F0, (R0)
    FMOVD F1, 8(R0)
    FMOVD F2, 16(R0)
    FMOVD F3, 24(R0)

interleave4_neon_done:
    RET

// func deinterleave4NEON(d0, d1, d2, d3, src []float64, n int)
// Splits an interleaved 4-stream buffer (d_c[i] = src[i*4+c]) with the NEON LD4
// structured load, 2 frames per iteration, then a single scalar tail frame.
TEXT ·deinterleave4NEON(SB), NOSPLIT, $0-128
    MOVD d0_base+0(FP), R0
    MOVD d1_base+24(FP), R1
    MOVD d2_base+48(FP), R2
    MOVD d3_base+72(FP), R3
    MOVD src_base+96(FP), R4
    MOVD n+120(FP), R5

    LSR $1, R5, R6             // R6 = n / 2
    CBZ R6, deinterleave4_neon_tail

deinterleave4_neon_loop2:
    VLD4.P 64(R4), [V0.D2, V1.D2, V2.D2, V3.D2]  // de-interleave 8 doubles
    VST1.P [V0.D2], 16(R0)
    VST1.P [V1.D2], 16(R1)
    VST1.P [V2.D2], 16(R2)
    VST1.P [V3.D2], 16(R3)
    SUB $1, R6
    CBNZ R6, deinterleave4_neon_loop2

deinterleave4_neon_tail:
    AND $1, R5
    CBZ R5, deinterleave4_neon_done
    FMOVD (R4), F0
    FMOVD 8(R4), F1
    FMOVD 16(R4), F2
    FMOVD 24(R4), F3
    FMOVD F0, (R0)
    FMOVD F1, (R1)
    FMOVD F2, (R2)
    FMOVD F3, (R3)

deinterleave4_neon_done:
    RET

// ============================================================================
// CUBIC INTERPOLATION DOT PRODUCT
// ============================================================================

// func cubicInterpDotNEON(hist, a, b, c, d []float64, x float64) float64
// Computes: Σ hist[i] * (a[i] + x*(b[i] + x*(c[i] + x*d[i])))
// Uses Horner's method for polynomial evaluation with FMLA.
// Optimized with 2 independent accumulators for ILP.
//
// Frame layout (5 slices + 1 float64 + 1 return):
//   hist: base+0, len+8
//   a:    base+24, len+32
//   b:    base+48, len+56
//   c:    base+72, len+80
//   d:    base+96, len+104
//   x:    +120
//   ret:  +128
TEXT ·cubicInterpDotNEON(SB), NOSPLIT, $0-136
    MOVD hist_base+0(FP), R0   // R0 = hist pointer
    MOVD hist_len+8(FP), R6    // R6 = length
    MOVD a_base+24(FP), R1     // R1 = a pointer
    MOVD b_base+48(FP), R2     // R2 = b pointer
    MOVD c_base+72(FP), R3     // R3 = c pointer
    MOVD d_base+96(FP), R4     // R4 = d pointer
    FMOVD x+120(FP), F31       // F31 = x (scalar)

    // Broadcast x to both lanes of V31
    WORD $0x4E0807FF           // DUP V31.2D, V31.D[0]

    // Initialize dual accumulators to zero for ILP
    VEOR V0.B16, V0.B16, V0.B16  // acc0 = 0
    VEOR V1.B16, V1.B16, V1.B16  // acc1 = 0

    // Process 4 elements per iteration (2 NEON vectors)
    LSR $2, R6, R5             // R5 = len / 4
    CBZ R5, cubic_neon_loop2_check

cubic_neon_loop4:
    // Load first pair (2 elements)
    VLD1.P 16(R4), [V2.D2]     // V2 = d[i:i+2]
    VLD1.P 16(R3), [V3.D2]     // V3 = c[i:i+2]
    VLD1.P 16(R2), [V4.D2]     // V4 = b[i:i+2]
    VLD1.P 16(R1), [V5.D2]     // V5 = a[i:i+2]
    VLD1.P 16(R0), [V6.D2]     // V6 = hist[i:i+2]

    // Load second pair (2 elements)
    VLD1.P 16(R4), [V10.D2]    // V10 = d[i+2:i+4]
    VLD1.P 16(R3), [V11.D2]    // V11 = c[i+2:i+4]
    VLD1.P 16(R2), [V12.D2]    // V12 = b[i+2:i+4]
    VLD1.P 16(R1), [V13.D2]    // V13 = a[i+2:i+4]
    VLD1.P 16(R0), [V14.D2]    // V14 = hist[i+2:i+4]

    // Horner's method for first pair: coef = a + x*(b + x*(c + x*d))
    // FMLA Vd.2D, Vn.2D, Vm.2D: Vd = Vd + Vn * Vm
    // Step 1: V3 = c + d*x
    WORD $0x4E7FCC43           // FMLA V3.2D, V2.2D, V31.2D
    // Step 2: V4 = b + (c + d*x)*x
    WORD $0x4E7FCC64           // FMLA V4.2D, V3.2D, V31.2D
    // Step 3: V5 = a + (b + (c + d*x)*x)*x = coef
    WORD $0x4E7FCC85           // FMLA V5.2D, V4.2D, V31.2D
    // Accumulate: acc0 += hist * coef
    WORD $0x4E65CCC0           // FMLA V0.2D, V6.2D, V5.2D

    // Horner's method for second pair
    WORD $0x4E7FCD4B           // FMLA V11.2D, V10.2D, V31.2D
    WORD $0x4E7FCD6C           // FMLA V12.2D, V11.2D, V31.2D
    WORD $0x4E7FCD8D           // FMLA V13.2D, V12.2D, V31.2D
    // Accumulate: acc1 += hist * coef
    WORD $0x4E6DCDC1           // FMLA V1.2D, V14.2D, V13.2D

    SUB $1, R5
    CBNZ R5, cubic_neon_loop4

    // Combine accumulators: V0 = V0 + V1
    WORD $0x4E61D400           // FADD V0.2D, V0.2D, V1.2D

cubic_neon_loop2_check:
    // Check for 2-3 remaining elements
    AND $3, R6, R5
    LSR $1, R5, R7             // R7 = remainder / 2
    CBZ R7, cubic_neon_remainder1

    // Process 2 elements
    VLD1.P 16(R4), [V2.D2]     // V2 = d
    VLD1.P 16(R3), [V3.D2]     // V3 = c
    VLD1.P 16(R2), [V4.D2]     // V4 = b
    VLD1.P 16(R1), [V5.D2]     // V5 = a
    VLD1.P 16(R0), [V6.D2]     // V6 = hist

    // Horner's method
    WORD $0x4E7FCC43           // FMLA V3.2D, V2.2D, V31.2D
    WORD $0x4E7FCC64           // FMLA V4.2D, V3.2D, V31.2D
    WORD $0x4E7FCC85           // FMLA V5.2D, V4.2D, V31.2D
    WORD $0x4E65CCC0           // FMLA V0.2D, V6.2D, V5.2D

cubic_neon_remainder1:
    // Reduce vector FIRST before scalar ops
    WORD $0x7E70D800           // FADDP D0, V0.2D

    // Check for final single element
    AND $1, R5, R7
    CBZ R7, cubic_neon_done

    // Scalar path for single element
    FMOVD (R4), F2             // d
    FMOVD (R3), F3             // c
    FMOVD (R2), F4             // b
    FMOVD (R1), F5             // a
    FMOVD (R0), F6             // hist
    FMOVD x+120(FP), F7        // x

    // Horner's method scalar: coef = a + x*(b + x*(c + x*d))
    // Go FMADDD syntax: Fm, Fa, Fn, Fd -> Fd = Fn * Fm + Fa
    FMADDD F7, F3, F2, F3      // F3 = F2*F7 + F3 = d*x + c
    FMADDD F7, F4, F3, F4      // F4 = F3*F7 + F4 = (d*x+c)*x + b
    FMADDD F7, F5, F4, F5      // F5 = F4*F7 + F5 = coef
    FMADDD F5, F0, F6, F0      // F0 = F6*F5 + F0 = hist*coef + acc

cubic_neon_done:
    FMOVD F0, ret+128(FP)
    RET

// func sigmoidNEON64(dst, src []float64)
// Computes accurate sigmoid: sigmoid(x) = 1 / (1 + e^(-x)).
// Uses the same exp range reduction + degree-5 polynomial core as tanhNEON64,
// replacing the previous fast rational approximation (0.5 + 0.5*x/(1+|x|)),
// which was far less accurate than the f32 kernel. Inputs are clamped via
// z = -x in [-709, 709] so the 2^k reconstruction stays in range.
// Processes 2 elements per iteration (float64 uses D2 arrangement).
TEXT ·sigmoidNEON64(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD src_base+24(FP), R1

    // log2(e) = 1.4426950408889634 = 0x3FF71547652B82FE
    MOVD $0x3FF71547652B82FE, R10
    VMOV R10, V20.D[0]
    VDUP V20.D[0], V20.D2             // V20 = log2(e)

    // ln(2) = 0.6931471805599453 = 0x3FE62E42FEFA39EF
    MOVD $0x3FE62E42FEFA39EF, R10
    VMOV R10, V21.D[0]
    VDUP V21.D[0], V21.D2             // V21 = ln(2)

    // 1.0
    FMOVD $1.0, F22
    VDUP V22.D[0], V22.D2             // V22 = 1.0

    // c2 = 0.5
    FMOVD $0.5, F23
    VDUP V23.D[0], V23.D2             // V23 = c2 = 0.5

    // c3 = 1/6 = 0x3FC5555555555555
    MOVD $0x3FC5555555555555, R10
    VMOV R10, V24.D[0]
    VDUP V24.D[0], V24.D2             // V24 = c3 = 1/6

    // c4 = 1/24 = 0x3FA5555555555555
    MOVD $0x3FA5555555555555, R10
    VMOV R10, V25.D[0]
    VDUP V25.D[0], V25.D2             // V25 = c4 = 1/24

    // c5 = 1/120 = 0x3F81111111111111
    MOVD $0x3F81111111111111, R10
    VMOV R10, V26.D[0]
    VDUP V26.D[0], V26.D2             // V26 = c5 = 1/120

    // Clamp thresholds for z = -x: ±709.0 (matches exp; keeps 2^k in range)
    // 709.0 = 0x4086280000000000
    MOVD $0x4086280000000000, R10
    VMOV R10, V27.D[0]
    VDUP V27.D[0], V27.D2             // V27 = 709.0 (clamp_hi)

    // -709.0 = 0xC086280000000000
    MOVD $0xC086280000000000, R10
    VMOV R10, V28.D[0]
    VDUP V28.D[0], V28.D2             // V28 = -709.0 (clamp_lo)

    // Process 2 elements per iteration (float64 uses D2 arrangement)
    LSR $1, R3, R4
    CBZ R4, sigmoid64_neon_scalar

sigmoid64_neon_loop2:
    VLD1.P 16(R1), [V0.D2]            // V0 = x

    // Compute z = -x
    WORD $0x6EE0F800                  // FNEG V0.2D, V0.2D           V0 = -x = z

    // Clamp z to [-709, 709]
    WORD $0x4EFBF400                  // FMIN V0.2D, V0.2D, V27.2D   clamp upper to 709
    WORD $0x4E7CF400                  // FMAX V0.2D, V0.2D, V28.2D   clamp lower to -709

    // Range reduction: k = round(z * log2e), r = z - k * ln2
    WORD $0x6E74DC01                  // FMUL V1.2D, V0.2D, V20.2D   V1 = z * log2e
    WORD $0x4E618822                  // FRINTN V2.2D, V1.2D         V2 = k = round(V1)
    WORD $0x6E75DC44                  // FMUL V4.2D, V2.2D, V21.2D   V4 = k * ln2
    WORD $0x4EE4D403                  // FSUB V3.2D, V0.2D, V4.2D    V3 = r = z - k * ln2

    // Polynomial: exp(r) ≈ 1 + r*(1 + r*(c2 + r*(c3 + r*(c4 + r*c5))))
    // Horner's method
    WORD $0x6E7ADC64                  // FMUL V4.2D, V3.2D, V26.2D   V4 = r * c5
    WORD $0x4E79D484                  // FADD V4.2D, V4.2D, V25.2D   V4 = c4 + r*c5
    WORD $0x6E63DC84                  // FMUL V4.2D, V4.2D, V3.2D    V4 = r*(c4 + r*c5)
    WORD $0x4E78D484                  // FADD V4.2D, V4.2D, V24.2D   V4 = c3 + r*(...)
    WORD $0x6E63DC84                  // FMUL V4.2D, V4.2D, V3.2D    V4 = r*(c3 + ...)
    WORD $0x4E77D484                  // FADD V4.2D, V4.2D, V23.2D   V4 = c2 + r*(...)
    WORD $0x6E63DC84                  // FMUL V4.2D, V4.2D, V3.2D    V4 = r*(c2 + ...)
    WORD $0x4E76D484                  // FADD V4.2D, V4.2D, V22.2D   V4 = 1 + r*(...)
    WORD $0x6E63DC84                  // FMUL V4.2D, V4.2D, V3.2D    V4 = r*(1 + ...)
    WORD $0x4E76D484                  // FADD V4.2D, V4.2D, V22.2D   V4 = exp(r)

    // Reconstruct: exp(-x) = exp(r) * 2^k
    // For float64: shift by 52 bits (mantissa size), add 0x3FF0... (1.0's bits)
    WORD $0x4EE1B841                  // FCVTZS V1.2D, V2.2D         V1 = int(k)
    WORD $0x4F745421                  // SHL V1.2D, V1.2D, #52       V1 = k << 52
    WORD $0x4EF68421                  // ADD V1.2D, V1.2D, V22.2D    V1 = 2^k (add 1.0's bits)
    WORD $0x6E61DC84                  // FMUL V4.2D, V4.2D, V1.2D    V4 = e^(-x)

    // sigmoid(x) = 1 / (1 + e^(-x))
    WORD $0x4E64D6C6                  // FADD V6.2D, V22.2D, V4.2D   V6 = 1 + e^(-x)
    WORD $0x6E66FEC0                  // FDIV V0.2D, V22.2D, V6.2D   V0 = 1 / (1 + e^(-x))

    VST1.P [V0.D2], 16(R0)            // store result

    SUB $1, R4
    CBNZ R4, sigmoid64_neon_loop2

sigmoid64_neon_scalar:
    AND $1, R3
    CBZ R3, sigmoid64_neon_done

sigmoid64_neon_scalar_loop:
    // Scalar path for remaining element
    FMOVD (R1), F0                    // F0 = x
    FNEGD F0, F0                      // F0 = -x = z

    // Clamp to [-709, 709] using the hoisted bounds (F27=709, F28=-709)
    FMIND F27, F0, F0
    FMAXD F28, F0, F0

    // Range reduction using the hoisted constants (F20=log2e, F21=ln2)
    FMULD F20, F0, F1                 // F1 = z * log2e
    FRINTND F1, F2                    // F2 = k = round(F1)
    FMULD F21, F2, F3                 // F3 = k * ln2
    FSUBD F3, F0, F0                  // F0 = r = z - k * ln2

    // Horner's method using the hoisted coefficients
    // (F22=1.0, F23=c2, F24=c3, F25=c4, F26=c5)
    FMULD F0, F26, F4                 // F4 = r * c5
    FADDD F25, F4, F4                 // F4 = c4 + r*c5
    FMULD F0, F4, F4
    FADDD F24, F4, F4                 // F4 = c3 + r*(...)
    FMULD F0, F4, F4
    FADDD F23, F4, F4                 // F4 = c2 + r*(...)
    FMULD F0, F4, F4
    FADDD F22, F4, F4                 // F4 = 1 + r*(...)
    FMULD F0, F4, F4
    FADDD F22, F4, F4                 // F4 = exp(r)

    // Reconstruct 2^k (float64: shift by 52, add 0x3FF0000000000000)
    FCVTZSD F2, R10
    LSL $52, R10, R10
    MOVD $0x3FF0000000000000, R11
    ADD R11, R10, R10
    FMOVD R10, F5
    FMULD F5, F4, F4                  // F4 = e^(-x)

    // sigmoid(x) = 1 / (1 + e^(-x))
    FADDD F4, F22, F6                 // F6 = 1 + e^(-x)
    FDIVD F6, F22, F0                 // F0 = 1.0 / (1 + e^(-x))

    FMOVD F0, (R0)                    // store result

    ADD $8, R0
    ADD $8, R1
    SUB $1, R3
    CBNZ R3, sigmoid64_neon_scalar_loop

sigmoid64_neon_done:
    RET

// func reluNEON64(dst, src []float64)
// Computes ReLU: dst[i] = max(0, src[i])
TEXT ·reluNEON64(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD src_base+24(FP), R1

    // Create zero vector
    VEOR V30.B16, V30.B16, V30.B16    // V30 = {0, 0}

    // Process 2 elements per iteration (float64 uses 2D arrangement)
    LSR $1, R3, R4
    CBZ R4, relu64_neon_scalar

relu64_neon_loop2:
    VLD1.P 16(R1), [V0.D2]            // V0 = x (2x float64)
    WORD $0x4E7EF401                  // FMAX V1.2D, V0.2D, V30.2D -> V1 = max(x, 0)
    VST1.P [V1.D2], 16(R0)            // store result

    SUB $1, R4
    CBNZ R4, relu64_neon_loop2

relu64_neon_scalar:
    AND $1, R3
    CBZ R3, relu64_neon_done

relu64_neon_scalar_loop:
    FMOVD (R1), F0                    // F0 = x
    FMOVD $0.0, F1
    FMAXD F1, F0, F2                  // F2 = max(x, 0)
    FMOVD F2, (R0)                    // store result

    ADD $8, R0
    ADD $8, R1
    SUB $1, R3
    CBNZ R3, relu64_neon_scalar_loop

relu64_neon_done:
    RET

// func tanhNEON64(dst, src []float64)
// Computes accurate tanh: tanh(x) = (1 - e^(-2x)) / (1 + e^(-2x))
// Uses range reduction and polynomial approximation for exp.
TEXT ·tanhNEON64(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD src_base+24(FP), R1

    // Load constants into vector registers
    // 2.0 = 0x4000000000000000
    MOVD $0x4000000000000000, R10
    VMOV R10, V19.D[0]
    VDUP V19.D[0], V19.D2             // V19 = 2.0

    // log2(e) = 1.4426950408889634 = 0x3FF71547652B82FE
    MOVD $0x3FF71547652B82FE, R10
    VMOV R10, V20.D[0]
    VDUP V20.D[0], V20.D2             // V20 = log2(e)

    // ln(2) = 0.6931471805599453 = 0x3FE62E42FEFA39EF
    MOVD $0x3FE62E42FEFA39EF, R10
    VMOV R10, V21.D[0]
    VDUP V21.D[0], V21.D2             // V21 = ln(2)

    // 1.0 = 0x3FF0000000000000
    FMOVD $1.0, F22
    VDUP V22.D[0], V22.D2             // V22 = 1.0

    // Polynomial coefficients: c2=0.5, c3=1/6, c4=1/24, c5=1/120
    FMOVD $0.5, F23
    VDUP V23.D[0], V23.D2             // V23 = c2 = 0.5

    // c3 = 1/6 = 0x3FC5555555555555
    MOVD $0x3FC5555555555555, R10
    VMOV R10, V24.D[0]
    VDUP V24.D[0], V24.D2             // V24 = c3 = 1/6

    // c4 = 1/24 = 0x3FA5555555555555
    MOVD $0x3FA5555555555555, R10
    VMOV R10, V25.D[0]
    VDUP V25.D[0], V25.D2             // V25 = c4 = 1/24

    // c5 = 1/120 = 0x3F81111111111111
    MOVD $0x3F81111111111111, R10
    VMOV R10, V26.D[0]
    VDUP V26.D[0], V26.D2             // V26 = c5 = 1/120

    // Clamp thresholds for -2x: ±20.0 (tanh saturates at ~±10)
    // 20.0 = 0x4034000000000000
    MOVD $0x4034000000000000, R10
    VMOV R10, V27.D[0]
    VDUP V27.D[0], V27.D2             // V27 = 20.0 (clamp_hi)

    // -20.0 = 0xC034000000000000
    MOVD $0xC034000000000000, R10
    VMOV R10, V28.D[0]
    VDUP V28.D[0], V28.D2             // V28 = -20.0 (clamp_lo)

    // Process 2 elements per iteration (float64 uses D2 arrangement)
    LSR $1, R3, R4
    CBZ R4, tanh64_neon_scalar

tanh64_neon_loop2:
    VLD1.P 16(R1), [V0.D2]            // V0 = x

    // Compute -2x: negate then multiply by 2
    WORD $0x6EE0F800                  // FNEG V0.2D, V0.2D           V0 = -x
    WORD $0x6E73DC00                  // FMUL V0.2D, V0.2D, V19.2D   V0 = -2x

    // Clamp -2x to [-20, 20]
    WORD $0x4EFBF400                  // FMIN V0.2D, V0.2D, V27.2D   clamp upper to 20
    WORD $0x4E7CF400                  // FMAX V0.2D, V0.2D, V28.2D   clamp lower to -20

    // Range reduction: k = round(-2x * log2e), r = -2x - k * ln2
    WORD $0x6E74DC01                  // FMUL V1.2D, V0.2D, V20.2D   V1 = -2x * log2e
    WORD $0x4E618822                  // FRINTN V2.2D, V1.2D         V2 = k = round(V1)
    WORD $0x6E75DC44                  // FMUL V4.2D, V2.2D, V21.2D   V4 = k * ln2
    WORD $0x4EE4D403                  // FSUB V3.2D, V0.2D, V4.2D    V3 = r = -2x - k * ln2

    // Polynomial: exp(r) ≈ 1 + r*(1 + r*(c2 + r*(c3 + r*(c4 + r*c5))))
    // Horner's method
    WORD $0x6E7ADC64                  // FMUL V4.2D, V3.2D, V26.2D   V4 = r * c5
    WORD $0x4E79D484                  // FADD V4.2D, V4.2D, V25.2D   V4 = c4 + r*c5
    WORD $0x6E63DC84                  // FMUL V4.2D, V4.2D, V3.2D    V4 = r*(c4 + r*c5)
    WORD $0x4E78D484                  // FADD V4.2D, V4.2D, V24.2D   V4 = c3 + r*(...)
    WORD $0x6E63DC84                  // FMUL V4.2D, V4.2D, V3.2D    V4 = r*(c3 + ...)
    WORD $0x4E77D484                  // FADD V4.2D, V4.2D, V23.2D   V4 = c2 + r*(...)
    WORD $0x6E63DC84                  // FMUL V4.2D, V4.2D, V3.2D    V4 = r*(c2 + ...)
    WORD $0x4E76D484                  // FADD V4.2D, V4.2D, V22.2D   V4 = 1 + r*(...)
    WORD $0x6E63DC84                  // FMUL V4.2D, V4.2D, V3.2D    V4 = r*(1 + ...)
    WORD $0x4E76D484                  // FADD V4.2D, V4.2D, V22.2D   V4 = exp(r)

    // Reconstruct: exp(-2x) = exp(r) * 2^k
    // For float64: shift by 52 bits (mantissa size), add 0x3FF0... (1.0's bits)
    WORD $0x4EE1B841                  // FCVTZS V1.2D, V2.2D         V1 = int(k)
    WORD $0x4F745421                  // SHL V1.2D, V1.2D, #52       V1 = k << 52
    WORD $0x4EF68421                  // ADD V1.2D, V1.2D, V22.2D    V1 = 2^k (add 1.0's bits)
    WORD $0x6E61DC84                  // FMUL V4.2D, V4.2D, V1.2D    V4 = e^(-2x)

    // tanh(x) = (1 - e^(-2x)) / (1 + e^(-2x))
    WORD $0x4EE4D6C5                  // FSUB V5.2D, V22.2D, V4.2D   V5 = 1 - e^(-2x)
    WORD $0x4E64D6C6                  // FADD V6.2D, V22.2D, V4.2D   V6 = 1 + e^(-2x)
    WORD $0x6E66FCA0                  // FDIV V0.2D, V5.2D, V6.2D    V0 = tanh(x)

    VST1.P [V0.D2], 16(R0)            // store result

    SUB $1, R4
    CBNZ R4, tanh64_neon_loop2

tanh64_neon_scalar:
    AND $1, R3
    CBZ R3, tanh64_neon_done

tanh64_neon_scalar_loop:
    // Scalar path for remaining element
    FMOVD (R1), F0                    // F0 = x
    FNEGD F0, F0                      // F0 = -x

    // Multiply by 2: -2x
    FMOVD $2.0, F7
    FMULD F7, F0, F0                  // F0 = -2x

    // Clamp
    FMOVD $20.0, F1
    FMOVD $-20.0, F2
    FMIND F1, F0, F0
    FMAXD F2, F0, F0

    // Range reduction
    MOVD $0x3FF71547652B82FE, R10     // log2(e)
    FMOVD R10, F8
    FMULD F8, F0, F1                  // F1 = -2x * log2e
    FRINTND F1, F2                    // F2 = k = round(F1)

    MOVD $0x3FE62E42FEFA39EF, R10     // ln(2)
    FMOVD R10, F9
    FMULD F9, F2, F3                  // F3 = k * ln2
    FSUBD F3, F0, F0                  // F0 = r = -2x - k * ln2

    // Polynomial coefficients
    FMOVD $1.0, F10                   // c1 = 1.0
    FMOVD $0.5, F11                   // c2 = 0.5
    MOVD $0x3FC5555555555555, R10     // c3 = 1/6
    FMOVD R10, F12
    MOVD $0x3FA5555555555555, R10     // c4 = 1/24
    FMOVD R10, F13
    MOVD $0x3F81111111111111, R10     // c5 = 1/120
    FMOVD R10, F14

    // Horner's method
    FMULD F0, F14, F4                 // F4 = r * c5
    FADDD F13, F4, F4                 // F4 = c4 + r*c5
    FMULD F0, F4, F4
    FADDD F12, F4, F4                 // F4 = c3 + r*(...)
    FMULD F0, F4, F4
    FADDD F11, F4, F4                 // F4 = c2 + r*(...)
    FMULD F0, F4, F4
    FADDD F10, F4, F4                 // F4 = 1 + r*(...)
    FMULD F0, F4, F4
    FADDD F10, F4, F4                 // F4 = exp(r)

    // Reconstruct 2^k (float64: shift by 52, add 0x3FF0000000000000)
    FCVTZSD F2, R10
    LSL $52, R10, R10
    MOVD $0x3FF0000000000000, R11
    ADD R11, R10, R10
    FMOVD R10, F5
    FMULD F5, F4, F4                  // F4 = e^(-2x)

    // tanh(x) = (1 - e^(-2x)) / (1 + e^(-2x))
    FSUBD F4, F10, F5                 // F5 = 1 - e^(-2x)
    FADDD F4, F10, F6                 // F6 = 1 + e^(-2x)
    FDIVD F6, F5, F0                  // F0 = tanh(x)

    FMOVD F0, (R0)                    // store result

    ADD $8, R0
    ADD $8, R1
    SUB $1, R3
    CBNZ R3, tanh64_neon_scalar_loop

tanh64_neon_done:
    RET

// func expNEON64(dst, src []float64)
// Computes e^x using range reduction and a degree-5 polynomial, the same exp
// core as tanhNEON64 but without the -2x scaling and the tanh wrap. Inputs are
// clamped to [-709, 709] to match the pure-Go fallback: results stay finite
// and large-negative inputs underflow to 0. Processes 2 elements per iteration.
TEXT ·expNEON64(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD src_base+24(FP), R1

    // log2(e) = 1.4426950408889634 = 0x3FF71547652B82FE
    MOVD $0x3FF71547652B82FE, R10
    VMOV R10, V20.D[0]
    VDUP V20.D[0], V20.D2             // V20 = log2(e)

    // ln(2) = 0.6931471805599453 = 0x3FE62E42FEFA39EF
    MOVD $0x3FE62E42FEFA39EF, R10
    VMOV R10, V21.D[0]
    VDUP V21.D[0], V21.D2             // V21 = ln(2)

    // 1.0
    FMOVD $1.0, F22
    VDUP V22.D[0], V22.D2             // V22 = 1.0

    // c2 = 0.5
    FMOVD $0.5, F23
    VDUP V23.D[0], V23.D2             // V23 = c2 = 0.5

    // c3 = 1/6 = 0x3FC5555555555555
    MOVD $0x3FC5555555555555, R10
    VMOV R10, V24.D[0]
    VDUP V24.D[0], V24.D2             // V24 = c3 = 1/6

    // c4 = 1/24 = 0x3FA5555555555555
    MOVD $0x3FA5555555555555, R10
    VMOV R10, V25.D[0]
    VDUP V25.D[0], V25.D2             // V25 = c4 = 1/24

    // c5 = 1/120 = 0x3F81111111111111
    MOVD $0x3F81111111111111, R10
    VMOV R10, V26.D[0]
    VDUP V26.D[0], V26.D2             // V26 = c5 = 1/120

    // Clamp thresholds: ±709.0 = 0x4086280000000000 / 0xC086280000000000
    MOVD $0x4086280000000000, R10
    VMOV R10, V27.D[0]
    VDUP V27.D[0], V27.D2             // V27 = 709.0 (clamp_hi)

    MOVD $0xC086280000000000, R10
    VMOV R10, V28.D[0]
    VDUP V28.D[0], V28.D2             // V28 = -709.0 (clamp_lo)

    // Process 2 elements per iteration
    LSR $1, R3, R4
    CBZ R4, exp64_neon_scalar

exp64_neon_loop2:
    VLD1.P 16(R1), [V0.D2]            // V0 = x

    // Clamp x to [-709, 709]
    WORD $0x4EFBF400                  // FMIN V0.2D, V0.2D, V27.2D
    WORD $0x4E7CF400                  // FMAX V0.2D, V0.2D, V28.2D

    // Range reduction: k = round(x * log2e), r = x - k * ln2
    WORD $0x6E74DC01                  // FMUL V1.2D, V0.2D, V20.2D   V1 = x * log2e
    WORD $0x4E618822                  // FRINTN V2.2D, V1.2D         V2 = k = round(V1)
    WORD $0x6E75DC44                  // FMUL V4.2D, V2.2D, V21.2D   V4 = k * ln2
    WORD $0x4EE4D403                  // FSUB V3.2D, V0.2D, V4.2D    V3 = r = x - k * ln2

    // Polynomial: exp(r) ~= 1 + r*(1 + r*(c2 + r*(c3 + r*(c4 + r*c5))))
    WORD $0x6E7ADC64                  // FMUL V4.2D, V3.2D, V26.2D   V4 = r * c5
    WORD $0x4E79D484                  // FADD V4.2D, V4.2D, V25.2D   V4 = c4 + r*c5
    WORD $0x6E63DC84                  // FMUL V4.2D, V4.2D, V3.2D    V4 = r*(c4 + r*c5)
    WORD $0x4E78D484                  // FADD V4.2D, V4.2D, V24.2D   V4 = c3 + r*(...)
    WORD $0x6E63DC84                  // FMUL V4.2D, V4.2D, V3.2D    V4 = r*(c3 + ...)
    WORD $0x4E77D484                  // FADD V4.2D, V4.2D, V23.2D   V4 = c2 + r*(...)
    WORD $0x6E63DC84                  // FMUL V4.2D, V4.2D, V3.2D    V4 = r*(c2 + ...)
    WORD $0x4E76D484                  // FADD V4.2D, V4.2D, V22.2D   V4 = 1 + r*(...)
    WORD $0x6E63DC84                  // FMUL V4.2D, V4.2D, V3.2D    V4 = r*(1 + ...)
    WORD $0x4E76D484                  // FADD V4.2D, V4.2D, V22.2D   V4 = exp(r)

    // Reconstruct: exp(x) = exp(r) * 2^k (float64: shift by 52)
    WORD $0x4EE1B841                  // FCVTZS V1.2D, V2.2D         V1 = int(k)
    WORD $0x4F745421                  // SHL V1.2D, V1.2D, #52       V1 = k << 52
    WORD $0x4EF68421                  // ADD V1.2D, V1.2D, V22.2D    V1 = 2^k (add 1.0's bits)
    WORD $0x6E61DC84                  // FMUL V4.2D, V4.2D, V1.2D    V4 = exp(x)

    VST1.P [V4.D2], 16(R0)            // store result

    SUB $1, R4
    CBNZ R4, exp64_neon_loop2

exp64_neon_scalar:
    AND $1, R3
    CBZ R3, exp64_neon_done

exp64_neon_scalar_loop:
    FMOVD (R1), F0                    // F0 = x

    // Clamp to [-709, 709]
    MOVD $0x4086280000000000, R10
    FMOVD R10, F1
    MOVD $0xC086280000000000, R10
    FMOVD R10, F2
    FMIND F1, F0, F0
    FMAXD F2, F0, F0

    // Range reduction
    MOVD $0x3FF71547652B82FE, R10     // log2(e)
    FMOVD R10, F8
    FMULD F8, F0, F1                  // F1 = x * log2e
    FRINTND F1, F2                    // F2 = k = round(F1)

    MOVD $0x3FE62E42FEFA39EF, R10     // ln(2)
    FMOVD R10, F9
    FMULD F9, F2, F3                  // F3 = k * ln2
    FSUBD F3, F0, F0                  // F0 = r = x - k * ln2

    // Polynomial coefficients
    FMOVD $1.0, F10                   // c1 = 1.0
    FMOVD $0.5, F11                   // c2 = 0.5
    MOVD $0x3FC5555555555555, R10     // c3 = 1/6
    FMOVD R10, F12
    MOVD $0x3FA5555555555555, R10     // c4 = 1/24
    FMOVD R10, F13
    MOVD $0x3F81111111111111, R10     // c5 = 1/120
    FMOVD R10, F14

    // Horner's method
    FMULD F0, F14, F4                 // F4 = r * c5
    FADDD F13, F4, F4
    FMULD F0, F4, F4
    FADDD F12, F4, F4
    FMULD F0, F4, F4
    FADDD F11, F4, F4
    FMULD F0, F4, F4
    FADDD F10, F4, F4
    FMULD F0, F4, F4
    FADDD F10, F4, F4                 // F4 = exp(r)

    // Reconstruct 2^k (float64: shift by 52)
    FCVTZSD F2, R10
    LSL $52, R10, R10
    MOVD $0x3FF0000000000000, R11
    ADD R11, R10, R10
    FMOVD R10, F5
    FMULD F5, F4, F4                  // F4 = exp(x)
    FMOVD F4, (R0)                    // store result

    ADD $8, R0
    ADD $8, R1
    SUB $1, R3
    CBNZ R3, exp64_neon_scalar_loop

exp64_neon_done:
    RET

// func clampScaleNEON64(dst, src []float64, minVal, maxVal, scale float64)
// Performs fused clamp and scale: dst[i] = (clamp(src[i], minVal, maxVal) - minVal) * scale
TEXT ·clampScaleNEON64(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD src_base+24(FP), R1
    FMOVD minVal+48(FP), F4
    FMOVD maxVal+56(FP), F5
    FMOVD scale+64(FP), F6

    // Duplicate scalars to SIMD vectors
    WORD $0x4E080484                  // DUP V4.2D, V4.D[0] -> V4 = minVal
    WORD $0x4E0804A5                  // DUP V5.2D, V5.D[0] -> V5 = maxVal
    WORD $0x4E0804C6                  // DUP V6.2D, V6.D[0] -> V6 = scale

    // Process 2 elements per iteration
    LSR $1, R3, R4
    CBZ R4, clampscale64_neon_scalar

clampscale64_neon_loop2:
    VLD1.P 16(R1), [V0.D2]            // V0 = src[i]
    WORD $0x4E64F400                  // FMAX V0.2D, V0.2D, V4.2D -> clamp to min
    WORD $0x4EE5F400                  // FMIN V0.2D, V0.2D, V5.2D -> clamp to max
    WORD $0x4EE4D400                  // FSUB V0.2D, V0.2D, V4.2D -> subtract minVal
    WORD $0x6E66DC00                  // FMUL V0.2D, V0.2D, V6.2D -> multiply by scale
    VST1.P [V0.D2], 16(R0)            // store result
    SUB $1, R4
    CBNZ R4, clampscale64_neon_loop2

clampscale64_neon_scalar:
    AND $1, R3
    CBZ R3, clampscale64_neon_done

clampscale64_neon_scalar_loop:
    FMOVD (R1), F0                    // F0 = src[i]
    FMAXD F0, F4, F0                  // F0 = max(src[i], minVal)
    FMIND F0, F5, F0                  // F0 = min(max(src[i], minVal), maxVal)
    FSUBD F4, F0, F0                  // F0 = clamped - minVal
    FMULD F0, F6, F0                  // F0 = (clamped - minVal) * scale
    FMOVD F0, (R0)                    // store result
    ADD $8, R0
    ADD $8, R1
    SUB $1, R3
    CBNZ R3, clampscale64_neon_scalar_loop

clampscale64_neon_done:
    RET

// ============================================================================
// roundNEON: round-half-away-from-zero using FRINTA
// ============================================================================

// func roundNEON(dst, src []float64)
TEXT ·roundNEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R2
    MOVD src_base+24(FP), R1

    LSR $1, R2, R3
    CBZ R3, round_scalar

round_loop2:
    VLD1.P 16(R1), [V0.D2]
    WORD $0x6E618800           // FRINTA V0.2D, V0.2D
    VST1.P [V0.D2], 16(R0)
    SUB $1, R3
    CBNZ R3, round_loop2

round_scalar:
    AND $1, R2
    CBZ R2, round_done
    FMOVD (R1), F0
    WORD $0x1E664000           // FRINTA D0, D0
    FMOVD F0, (R0)

round_done:
    RET

// func convolveDecimateNEON(dst, signal, kernel []float64, factor, phase int)
//
// Fused decimating valid convolution. For each output it computes the dot
// product of signal[pos:pos+kLen] with kernel, then advances pos by factor.
// The inner dot replicates dotProductNEON exactly (dual accumulators, 4/2/scalar
// reduction) so results are bit-identical to a per-window DotProductUnsafe, except
// for a NaN (see convolveValid64). Outer state lives in R9-R15; the inner dot uses
// R0-R4 and V0-V5.
TEXT ·convolveDecimateNEON(SB), NOSPLIT, $0-88
    MOVD dst_base+0(FP), R9
    MOVD dst_len+8(FP), R10
    MOVD signal_base+24(FP), R11
    MOVD kernel_base+48(FP), R12
    MOVD kernel_len+56(FP), R13
    MOVD factor+72(FP), R14
    MOVD phase+80(FP), R15

    CBZ R10, cd_neon_done

cd_neon_outer:
    ADD R15<<3, R11, R0           // R0 = &signal[pos]
    MOVD R12, R1
    MOVD R13, R2                  // R2 = kLen

    VEOR V0.B16, V0.B16, V0.B16
    VEOR V1.B16, V1.B16, V1.B16

    LSR $2, R2, R3                // kLen / 4
    CBZ R3, cd_neon_rem2

cd_neon_loop4:
    VLD1.P 16(R0), [V2.D2]
    VLD1.P 16(R0), [V3.D2]
    VLD1.P 16(R1), [V4.D2]
    VLD1.P 16(R1), [V5.D2]
    WORD $0x4E64CC40             // FMLA V0.2D, V2.2D, V4.2D
    WORD $0x4E65CC61             // FMLA V1.2D, V3.2D, V5.2D
    SUB $1, R3
    CBNZ R3, cd_neon_loop4

    WORD $0x4E61D400            // FADD V0.2D, V0.2D, V1.2D

cd_neon_rem2:
    AND $3, R2, R3
    LSR $1, R3, R4
    CBZ R4, cd_neon_rem1

    VLD1.P 16(R0), [V2.D2]
    VLD1.P 16(R1), [V4.D2]
    WORD $0x4E64CC40            // FMLA V0.2D, V2.2D, V4.2D

cd_neon_rem1:
    AND $1, R3, R4
    CBZ R4, cd_neon_reduce

    // Reduce vector FIRST before scalar op (scalar ops zero upper V bits).
    WORD $0x7E70D800           // FADDP D0, V0.2D
    FMOVD (R0), F2
    FMOVD (R1), F4
    FMADDD F4, F0, F2, F0        // F0 = F2 * F4 + F0

    B cd_neon_store

cd_neon_reduce:
    WORD $0x7E70D800           // FADDP D0, V0.2D

cd_neon_store:
    FMOVD F0, (R9)
    ADD $8, R9
    ADD R14, R15
    SUB $1, R10
    CBNZ R10, cd_neon_outer

cd_neon_done:
    RET

// CONVOLVE8 computes 8 neighbouring outputs of a valid convolution. An output is the dot product of its
// window with the same 4 partial sums as dotProductNEON, added up in the same order with the same operand
// order, so it has the same bits.
//
// R1 is the signal at the first output, R2 the kernel and R3 the number of taps, at least 1. The outputs
// come back in V16 to V19. R5 to R7, V0 to V11 and V20 to V31 are overwritten. A TEXT can use the macro
// once, because of its labels.
//
// V16-V31 hold the partial sums, one lane per output and four registers per partial sum. V8-V11 hold taps.
// S(t) is the vector of 2 samples that starts at tap t of the first window: tap t multiplies S(t), S(t+2),
// S(t+4) and S(t+6) for the 8 outputs. So every vector serves four taps, and in the steps of 4 and 8 taps
// S(t) stays in register V(t mod 8) until the last of them.
//
// The steps of 8 and 4 taps add to all partial sums. Behind them 2 and 3 are added to 0 and 1, as after
// the loop of dotProductNEON, and 2 more taps go to 0 and 1. The reduction is sum 0 + sum 1, as FADDP does
// it for one output. A last tap is added to the result.
#define CONVOLVE8 \
    MOVD R1, R5 \
    MOVD R2, R6 \
    VEOR V16.B16, V16.B16, V16.B16 \
    VEOR V17.B16, V17.B16, V17.B16 \
    VEOR V18.B16, V18.B16, V18.B16 \
    VEOR V19.B16, V19.B16, V19.B16 \
    VEOR V20.B16, V20.B16, V20.B16 \
    VEOR V21.B16, V21.B16, V21.B16 \
    VEOR V22.B16, V22.B16, V22.B16 \
    VEOR V23.B16, V23.B16, V23.B16 \
    CMP $4, R3 \
    BLT cv8_rem2 \
    VEOR V24.B16, V24.B16, V24.B16 \
    VEOR V25.B16, V25.B16, V25.B16 \
    VEOR V26.B16, V26.B16, V26.B16 \
    VEOR V27.B16, V27.B16, V27.B16 \
    VEOR V28.B16, V28.B16, V28.B16 \
    VEOR V29.B16, V29.B16, V29.B16 \
    VEOR V30.B16, V30.B16, V30.B16 \
    VEOR V31.B16, V31.B16, V31.B16 \
    LSR $3, R3, R7 \ // passes of 8 taps
    CBZ R7, cv8_only4 \
    FMOVQ (R5), F0 \ // S0 to S5: tap t loads S(t+6), the last one that it uses
    FMOVQ 8(R5), F1 \
    FMOVQ 16(R5), F2 \
    FMOVQ 24(R5), F3 \
    FMOVQ 32(R5), F4 \
    FMOVQ 40(R5), F5 \
cv8_loop8: \
    VLD1.P 64(R6), [V8.D2, V9.D2, V10.D2, V11.D2] \
    FMOVQ 48(R5), F6 \
    WORD $0x4fc81010 \ // FMLA V16.2D, V0.2D, V8.D[0]
    WORD $0x4fc81051 \ // FMLA V17.2D, V2.2D, V8.D[0]
    WORD $0x4fc81092 \ // FMLA V18.2D, V4.2D, V8.D[0]
    WORD $0x4fc810d3 \ // FMLA V19.2D, V6.2D, V8.D[0]
    FMOVQ 56(R5), F7 \
    WORD $0x4fc81834 \ // FMLA V20.2D, V1.2D, V8.D[1]
    WORD $0x4fc81875 \ // FMLA V21.2D, V3.2D, V8.D[1]
    WORD $0x4fc818b6 \ // FMLA V22.2D, V5.2D, V8.D[1]
    WORD $0x4fc818f7 \ // FMLA V23.2D, V7.2D, V8.D[1]
    FMOVQ 64(R5), F0 \
    WORD $0x4fc91058 \ // FMLA V24.2D, V2.2D, V9.D[0]
    WORD $0x4fc91099 \ // FMLA V25.2D, V4.2D, V9.D[0]
    WORD $0x4fc910da \ // FMLA V26.2D, V6.2D, V9.D[0]
    WORD $0x4fc9101b \ // FMLA V27.2D, V0.2D, V9.D[0]
    FMOVQ 72(R5), F1 \
    WORD $0x4fc9187c \ // FMLA V28.2D, V3.2D, V9.D[1]
    WORD $0x4fc918bd \ // FMLA V29.2D, V5.2D, V9.D[1]
    WORD $0x4fc918fe \ // FMLA V30.2D, V7.2D, V9.D[1]
    WORD $0x4fc9183f \ // FMLA V31.2D, V1.2D, V9.D[1]
    FMOVQ 80(R5), F2 \
    WORD $0x4fca1090 \ // FMLA V16.2D, V4.2D, V10.D[0]
    WORD $0x4fca10d1 \ // FMLA V17.2D, V6.2D, V10.D[0]
    WORD $0x4fca1012 \ // FMLA V18.2D, V0.2D, V10.D[0]
    WORD $0x4fca1053 \ // FMLA V19.2D, V2.2D, V10.D[0]
    FMOVQ 88(R5), F3 \
    WORD $0x4fca18b4 \ // FMLA V20.2D, V5.2D, V10.D[1]
    WORD $0x4fca18f5 \ // FMLA V21.2D, V7.2D, V10.D[1]
    WORD $0x4fca1836 \ // FMLA V22.2D, V1.2D, V10.D[1]
    WORD $0x4fca1877 \ // FMLA V23.2D, V3.2D, V10.D[1]
    FMOVQ 96(R5), F4 \
    WORD $0x4fcb10d8 \ // FMLA V24.2D, V6.2D, V11.D[0]
    WORD $0x4fcb1019 \ // FMLA V25.2D, V0.2D, V11.D[0]
    WORD $0x4fcb105a \ // FMLA V26.2D, V2.2D, V11.D[0]
    WORD $0x4fcb109b \ // FMLA V27.2D, V4.2D, V11.D[0]
    FMOVQ 104(R5), F5 \
    WORD $0x4fcb18fc \ // FMLA V28.2D, V7.2D, V11.D[1]
    WORD $0x4fcb183d \ // FMLA V29.2D, V1.2D, V11.D[1]
    WORD $0x4fcb187e \ // FMLA V30.2D, V3.2D, V11.D[1]
    WORD $0x4fcb18bf \ // FMLA V31.2D, V5.2D, V11.D[1]
    ADD $64, R5 \
    SUB $1, R7 \
    CBNZ R7, cv8_loop8 \
    TBZ $2, R3, cv8_fold \ // 4 more taps, with S0 to S5 still in V0 to V5
    VLD1.P 32(R6), [V8.D2, V9.D2] \
    FMOVQ 48(R5), F6 \
    WORD $0x4fc81010 \ // FMLA V16.2D, V0.2D, V8.D[0]
    WORD $0x4fc81051 \ // FMLA V17.2D, V2.2D, V8.D[0]
    WORD $0x4fc81092 \ // FMLA V18.2D, V4.2D, V8.D[0]
    WORD $0x4fc810d3 \ // FMLA V19.2D, V6.2D, V8.D[0]
    FMOVQ 56(R5), F7 \
    WORD $0x4fc81834 \ // FMLA V20.2D, V1.2D, V8.D[1]
    WORD $0x4fc81875 \ // FMLA V21.2D, V3.2D, V8.D[1]
    WORD $0x4fc818b6 \ // FMLA V22.2D, V5.2D, V8.D[1]
    WORD $0x4fc818f7 \ // FMLA V23.2D, V7.2D, V8.D[1]
    FMOVQ 64(R5), F0 \
    WORD $0x4fc91058 \ // FMLA V24.2D, V2.2D, V9.D[0]
    WORD $0x4fc91099 \ // FMLA V25.2D, V4.2D, V9.D[0]
    WORD $0x4fc910da \ // FMLA V26.2D, V6.2D, V9.D[0]
    WORD $0x4fc9101b \ // FMLA V27.2D, V0.2D, V9.D[0]
    FMOVQ 72(R5), F1 \
    WORD $0x4fc9187c \ // FMLA V28.2D, V3.2D, V9.D[1]
    WORD $0x4fc918bd \ // FMLA V29.2D, V5.2D, V9.D[1]
    WORD $0x4fc918fe \ // FMLA V30.2D, V7.2D, V9.D[1]
    WORD $0x4fc9183f \ // FMLA V31.2D, V1.2D, V9.D[1]
    ADD $32, R5 \
    B cv8_fold \
cv8_only4: \
    VLD1.P 32(R6), [V8.D2, V9.D2] \ // 4 to 7 taps
    FMOVQ (R5), F0 \
    FMOVQ 8(R5), F1 \
    FMOVQ 16(R5), F2 \
    FMOVQ 24(R5), F3 \
    FMOVQ 32(R5), F4 \
    FMOVQ 40(R5), F5 \
    FMOVQ 48(R5), F6 \
    WORD $0x4fc81010 \ // FMLA V16.2D, V0.2D, V8.D[0]
    WORD $0x4fc81051 \ // FMLA V17.2D, V2.2D, V8.D[0]
    WORD $0x4fc81092 \ // FMLA V18.2D, V4.2D, V8.D[0]
    WORD $0x4fc810d3 \ // FMLA V19.2D, V6.2D, V8.D[0]
    FMOVQ 56(R5), F7 \
    WORD $0x4fc81834 \ // FMLA V20.2D, V1.2D, V8.D[1]
    WORD $0x4fc81875 \ // FMLA V21.2D, V3.2D, V8.D[1]
    WORD $0x4fc818b6 \ // FMLA V22.2D, V5.2D, V8.D[1]
    WORD $0x4fc818f7 \ // FMLA V23.2D, V7.2D, V8.D[1]
    FMOVQ 64(R5), F0 \
    WORD $0x4fc91058 \ // FMLA V24.2D, V2.2D, V9.D[0]
    WORD $0x4fc91099 \ // FMLA V25.2D, V4.2D, V9.D[0]
    WORD $0x4fc910da \ // FMLA V26.2D, V6.2D, V9.D[0]
    WORD $0x4fc9101b \ // FMLA V27.2D, V0.2D, V9.D[0]
    FMOVQ 72(R5), F1 \
    WORD $0x4fc9187c \ // FMLA V28.2D, V3.2D, V9.D[1]
    WORD $0x4fc918bd \ // FMLA V29.2D, V5.2D, V9.D[1]
    WORD $0x4fc918fe \ // FMLA V30.2D, V7.2D, V9.D[1]
    WORD $0x4fc9183f \ // FMLA V31.2D, V1.2D, V9.D[1]
    ADD $32, R5 \
cv8_fold: \
    WORD $0x4e78d610 \ // FADD V16.2D, V16.2D, V24.2D
    WORD $0x4e79d631 \ // FADD V17.2D, V17.2D, V25.2D
    WORD $0x4e7ad652 \ // FADD V18.2D, V18.2D, V26.2D
    WORD $0x4e7bd673 \ // FADD V19.2D, V19.2D, V27.2D
    WORD $0x4e7cd694 \ // FADD V20.2D, V20.2D, V28.2D
    WORD $0x4e7dd6b5 \ // FADD V21.2D, V21.2D, V29.2D
    WORD $0x4e7ed6d6 \ // FADD V22.2D, V22.2D, V30.2D
    WORD $0x4e7fd6f7 \ // FADD V23.2D, V23.2D, V31.2D
cv8_rem2: \
    TBZ $1, R3, cv8_reduce \
    VLD1.P 16(R6), [V8.D2] \
    FMOVQ (R5), F0 \
    FMOVQ 8(R5), F1 \
    FMOVQ 16(R5), F2 \
    FMOVQ 24(R5), F3 \
    FMOVQ 32(R5), F4 \
    FMOVQ 40(R5), F5 \
    FMOVQ 48(R5), F6 \
    FMOVQ 56(R5), F7 \
    WORD $0x4fc81010 \ // FMLA V16.2D, V0.2D, V8.D[0]
    WORD $0x4fc81051 \ // FMLA V17.2D, V2.2D, V8.D[0]
    WORD $0x4fc81092 \ // FMLA V18.2D, V4.2D, V8.D[0]
    WORD $0x4fc810d3 \ // FMLA V19.2D, V6.2D, V8.D[0]
    WORD $0x4fc81834 \ // FMLA V20.2D, V1.2D, V8.D[1]
    WORD $0x4fc81875 \ // FMLA V21.2D, V3.2D, V8.D[1]
    WORD $0x4fc818b6 \ // FMLA V22.2D, V5.2D, V8.D[1]
    WORD $0x4fc818f7 \ // FMLA V23.2D, V7.2D, V8.D[1]
    ADD $16, R5 \
cv8_reduce: \
    WORD $0x4e74d610 \ // FADD V16.2D, V16.2D, V20.2D
    WORD $0x4e75d631 \ // FADD V17.2D, V17.2D, V21.2D
    WORD $0x4e76d652 \ // FADD V18.2D, V18.2D, V22.2D
    WORD $0x4e77d673 \ // FADD V19.2D, V19.2D, V23.2D
    TBZ $0, R3, cv8_done \
    VLD1R (R6), [V8.D2] \
    VLD1 (R5), [V0.D2, V1.D2, V2.D2, V3.D2] \
    WORD $0x4fc81010 \ // FMLA V16.2D, V0.2D, V8.D[0]
    WORD $0x4fc81031 \ // FMLA V17.2D, V1.2D, V8.D[0]
    WORD $0x4fc81052 \ // FMLA V18.2D, V2.2D, V8.D[0]
    WORD $0x4fc81073 \ // FMLA V19.2D, V3.2D, V8.D[0]
cv8_done:

// func convolveValidMaxAbsNEON(signal, kernel []float64) float64
//
// The largest magnitude among the n = len(signal)-len(kernel)+1 outputs of the valid convolution. 8
// outputs at a time come from CONVOLVE8. If 3 to 7 are left behind the blocks, one more block ends with the
// last output and takes some of the outputs before it a second time. 1 or 2, or all outputs of a call with
// fewer than 8, come from a loop with the sums of dotProductNEON, so every output has the bits that
// convolveValidNEON gives it. A NaN output makes the result NaN: FMAX and FMAXP pass it on, their NM forms
// would drop it.
//
// The caller guarantees len(kernel) >= 1 and len(signal) >= len(kernel), so n >= 1.
TEXT ·convolveValidMaxAbsNEON(SB), NOSPLIT, $0-56
    LDP signal_base+0(FP), (R11, R10)  // R11 = &signal[pos], advances 8 bytes/output
    LDP kernel_base+24(FP), (R12, R13) // R13 = kLen

    SUB R13, R10                  // signal_len - kLen
    ADD $1, R10                   // R10 = n
    VEOR V6.B16, V6.B16, V6.B16   // running max F6 = 0

    CMP $8, R10
    BGE cvma_neon_blocks

cvma_neon_outer:
    MOVD R11, R0                  // R0 = &signal[pos]
    MOVD R12, R1                  // R1 = &kernel[0]
    MOVD R13, R2                  // R2 = kLen

    VEOR V0.B16, V0.B16, V0.B16
    VEOR V1.B16, V1.B16, V1.B16

    LSR $2, R2, R3                // kLen / 4
    CBZ R3, cvma_neon_rem2

cvma_neon_loop4:
    VLD1.P 16(R0), [V2.D2]
    VLD1.P 16(R0), [V3.D2]
    VLD1.P 16(R1), [V4.D2]
    VLD1.P 16(R1), [V5.D2]
    WORD $0x4E64CC40             // FMLA V0.2D, V2.2D, V4.2D
    WORD $0x4E65CC61             // FMLA V1.2D, V3.2D, V5.2D
    SUB $1, R3
    CBNZ R3, cvma_neon_loop4

    WORD $0x4E61D400            // FADD V0.2D, V0.2D, V1.2D

cvma_neon_rem2:
    AND $3, R2, R3
    LSR $1, R3, R4
    CBZ R4, cvma_neon_rem1

    VLD1.P 16(R0), [V2.D2]
    VLD1.P 16(R1), [V4.D2]
    WORD $0x4E64CC40            // FMLA V0.2D, V2.2D, V4.2D

cvma_neon_rem1:
    AND $1, R3, R4
    CBZ R4, cvma_neon_reduce

    // Reduce vector FIRST before scalar op (scalar ops zero upper V bits).
    WORD $0x7E70D800           // FADDP D0, V0.2D
    FMOVD (R0), F2
    FMOVD (R1), F4
    FMADDD F4, F0, F2, F0        // F0 = F2 * F4 + F0
    B cvma_neon_absmax

cvma_neon_reduce:
    WORD $0x7E70D800           // FADDP D0, V0.2D

cvma_neon_absmax:
    FABSD F0, F0
    FMAXD F0, F6, F6           // F6 = max(F6, |dot|)
    ADD $8, R11               // pos += 1
    SUB $1, R10
    CBNZ R10, cvma_neon_outer

cvma_neon_done:
    FMOVD F6, ret+48(FP)
    RET

cvma_neon_blocks:
    // Out of line, so that a call with fewer than 8 outputs falls through to its loop.
    MOVD R11, R1
    MOVD R12, R2
    MOVD R13, R3
    LSR $3, R10, R4                // blocks of 8 outputs
    VEOR V12.B16, V12.B16, V12.B16 // maximum of the blocks, per lane

cvma_neon_block:
    CONVOLVE8
    WORD $0x4ee0fa10             // FABS V16.2D, V16.2D
    WORD $0x4ee0fa31             // FABS V17.2D, V17.2D
    WORD $0x4ee0fa52             // FABS V18.2D, V18.2D
    WORD $0x4ee0fa73             // FABS V19.2D, V19.2D
    WORD $0x4e71f610             // FMAX V16.2D, V16.2D, V17.2D
    WORD $0x4e73f652             // FMAX V18.2D, V18.2D, V19.2D
    WORD $0x4e72f610             // FMAX V16.2D, V16.2D, V18.2D
    WORD $0x4e70f58c             // FMAX V12.2D, V12.2D, V16.2D
    ADD $64, R1
    SUB $1, R4
    CBNZ R4, cvma_neon_block
    AND $7, R10                    // outputs that are left
    CMP $const_convolveSingles, R10
    BGT cvma_neon_overlap
    WORD $0x7e70f986             // FMAXP D6, V12.2D
    MOVD R1, R11
    CBNZ R10, cvma_neon_outer
    B cvma_neon_done

cvma_neon_overlap:
    SUB $8, R10                    // R10 = -(outputs to go back)
    ADD R10<<3, R1
    MOVD $1, R4
    MOVD $0, R10
    B cvma_neon_block

// func autocorrStepNEON(acc, y, win *float64, n, regs int)
// acc[j] += y[i]*win[i+j] for j in 0..2*regs-1, i ascending from 0 to n-1, n >= 1 and
// regs in {1, 2, 4, 5, 7}. The sums are the lanes of V16 and up. Separate FMUL and FADD,
// never FMLA: the product rounds before the add, as in autocorrelateGo.
//
// From two registers up, the products of a sample (V1 and up) are added in the next
// iteration, between the multiplies of the next sample. Each loop then issues two vector
// operations per cycle on Cortex-A76, all that core has: close to regs cycles per sample.
// Two things cost speed there. An LD1R in place of FMUL by element takes 1.2 to 1.5 cycles
// per sample. A loop at an unlucky address falls into a slower rhythm, up to 12% at 4, 5
// and 7 registers, so the NOOPs give each loop the start that measured best.
TEXT ·autocorrStepNEON(SB), NOSPLIT, $0-40
    MOVD acc+0(FP), R0
    MOVD y+8(FP), R1
    MOVD win+16(FP), R2
    MOVD n+24(FP), R3
    MOVD regs+32(FP), R4
    CMP $2, R4
    BGT autocorr_neon_4plus
    BEQ autocorr_neon_2

    FMOVQ (R0), F16
    PCALIGN $32

autocorr_neon_1_loop:
    FMOVD.P 8(R1), F0
    FMOVQ (R2), F24
    ADD $8, R2
    WORD $0x4FC09301           // FMUL V1.2D, V24.2D, V0.D[0]
    WORD $0x4E61D610           // FADD V16.2D, V16.2D, V1.2D
    SUBS $1, R3
    BNE autocorr_neon_1_loop
    FMOVQ F16, (R0)
    RET

autocorr_neon_2:
    FLDPQ (R0), (F16, F17)
    FMOVD.P 8(R1), F0
    FLDPQ (R2), (F24, F25)
    ADD $8, R2
    WORD $0x4FC09301           // FMUL V1.2D, V24.2D, V0.D[0]
    WORD $0x4FC09322           // FMUL V2.2D, V25.2D, V0.D[0]
    SUBS $1, R3
    BEQ autocorr_neon_2_last
    PCALIGN $16
    NOOP
    NOOP

autocorr_neon_2_loop:
    FMOVD.P 8(R1), F0
    FLDPQ (R2), (F24, F25)
    ADD $8, R2
    WORD $0x4E61D610           // FADD V16.2D, V16.2D, V1.2D
    WORD $0x4FC09301           // FMUL V1.2D, V24.2D, V0.D[0]
    WORD $0x4E62D631           // FADD V17.2D, V17.2D, V2.2D
    WORD $0x4FC09322           // FMUL V2.2D, V25.2D, V0.D[0]
    SUBS $1, R3
    BNE autocorr_neon_2_loop

autocorr_neon_2_last:
    WORD $0x4E61D610           // FADD V16.2D, V16.2D, V1.2D
    WORD $0x4E62D631           // FADD V17.2D, V17.2D, V2.2D
    FSTPQ (F16, F17), (R0)
    RET

autocorr_neon_4plus:
    CMP $5, R4
    BGT autocorr_neon_7
    BEQ autocorr_neon_5
    FLDPQ (R0), (F16, F17)
    FLDPQ 32(R0), (F18, F19)
    FMOVD.P 8(R1), F0
    FLDPQ (R2), (F24, F25)
    FLDPQ 32(R2), (F26, F27)
    ADD $8, R2
    WORD $0x4FC09301           // FMUL V1.2D, V24.2D, V0.D[0]
    WORD $0x4FC09322           // FMUL V2.2D, V25.2D, V0.D[0]
    WORD $0x4FC09343           // FMUL V3.2D, V26.2D, V0.D[0]
    WORD $0x4FC09364           // FMUL V4.2D, V27.2D, V0.D[0]
    SUBS $1, R3
    BEQ autocorr_neon_4_last
    PCALIGN $16
    NOOP
    NOOP

autocorr_neon_4_loop:
    FMOVD.P 8(R1), F0
    FLDPQ (R2), (F24, F25)
    FLDPQ 32(R2), (F26, F27)
    ADD $8, R2
    WORD $0x4E61D610           // FADD V16.2D, V16.2D, V1.2D
    WORD $0x4FC09301           // FMUL V1.2D, V24.2D, V0.D[0]
    WORD $0x4E62D631           // FADD V17.2D, V17.2D, V2.2D
    WORD $0x4FC09322           // FMUL V2.2D, V25.2D, V0.D[0]
    WORD $0x4E63D652           // FADD V18.2D, V18.2D, V3.2D
    WORD $0x4FC09343           // FMUL V3.2D, V26.2D, V0.D[0]
    WORD $0x4E64D673           // FADD V19.2D, V19.2D, V4.2D
    WORD $0x4FC09364           // FMUL V4.2D, V27.2D, V0.D[0]
    SUBS $1, R3
    BNE autocorr_neon_4_loop

autocorr_neon_4_last:
    WORD $0x4E61D610           // FADD V16.2D, V16.2D, V1.2D
    WORD $0x4E62D631           // FADD V17.2D, V17.2D, V2.2D
    WORD $0x4E63D652           // FADD V18.2D, V18.2D, V3.2D
    WORD $0x4E64D673           // FADD V19.2D, V19.2D, V4.2D
    FSTPQ (F16, F17), (R0)
    FSTPQ (F18, F19), 32(R0)
    RET

autocorr_neon_5:
    FLDPQ (R0), (F16, F17)
    FLDPQ 32(R0), (F18, F19)
    FMOVQ 64(R0), F20
    FMOVD.P 8(R1), F0
    FMOVQ (R2), F24
    FMOVQ 16(R2), F25
    FMOVQ 32(R2), F26
    FMOVQ 48(R2), F27
    FMOVQ 64(R2), F28
    ADD $8, R2
    WORD $0x4FC09301           // FMUL V1.2D, V24.2D, V0.D[0]
    WORD $0x4FC09322           // FMUL V2.2D, V25.2D, V0.D[0]
    WORD $0x4FC09343           // FMUL V3.2D, V26.2D, V0.D[0]
    WORD $0x4FC09364           // FMUL V4.2D, V27.2D, V0.D[0]
    WORD $0x4FC09385           // FMUL V5.2D, V28.2D, V0.D[0]
    SUBS $1, R3
    BEQ autocorr_neon_5_last
    PCALIGN $16
    NOOP
    NOOP

autocorr_neon_5_loop:
    FMOVD.P 8(R1), F0
    FMOVQ (R2), F24
    FMOVQ 16(R2), F25
    FMOVQ 32(R2), F26
    FMOVQ 48(R2), F27
    FMOVQ 64(R2), F28
    ADD $8, R2
    WORD $0x4E61D610           // FADD V16.2D, V16.2D, V1.2D
    WORD $0x4E62D631           // FADD V17.2D, V17.2D, V2.2D
    WORD $0x4FC09301           // FMUL V1.2D, V24.2D, V0.D[0]
    WORD $0x4FC09322           // FMUL V2.2D, V25.2D, V0.D[0]
    WORD $0x4E63D652           // FADD V18.2D, V18.2D, V3.2D
    WORD $0x4E64D673           // FADD V19.2D, V19.2D, V4.2D
    WORD $0x4FC09343           // FMUL V3.2D, V26.2D, V0.D[0]
    WORD $0x4FC09364           // FMUL V4.2D, V27.2D, V0.D[0]
    WORD $0x4E65D694           // FADD V20.2D, V20.2D, V5.2D
    WORD $0x4FC09385           // FMUL V5.2D, V28.2D, V0.D[0]
    SUBS $1, R3
    BNE autocorr_neon_5_loop

autocorr_neon_5_last:
    WORD $0x4E61D610           // FADD V16.2D, V16.2D, V1.2D
    WORD $0x4E62D631           // FADD V17.2D, V17.2D, V2.2D
    WORD $0x4E63D652           // FADD V18.2D, V18.2D, V3.2D
    WORD $0x4E64D673           // FADD V19.2D, V19.2D, V4.2D
    WORD $0x4E65D694           // FADD V20.2D, V20.2D, V5.2D
    FSTPQ (F16, F17), (R0)
    FSTPQ (F18, F19), 32(R0)
    FMOVQ F20, 64(R0)
    RET

autocorr_neon_7:
    FLDPQ (R0), (F16, F17)
    FLDPQ 32(R0), (F18, F19)
    FLDPQ 64(R0), (F20, F21)
    FMOVQ 96(R0), F22
    FMOVD.P 8(R1), F0
    FMOVQ (R2), F24
    FMOVQ 16(R2), F25
    FMOVQ 32(R2), F26
    FMOVQ 48(R2), F27
    FMOVQ 64(R2), F28
    FMOVQ 80(R2), F29
    FMOVQ 96(R2), F30
    ADD $8, R2
    WORD $0x4FC09301           // FMUL V1.2D, V24.2D, V0.D[0]
    WORD $0x4FC09322           // FMUL V2.2D, V25.2D, V0.D[0]
    WORD $0x4FC09343           // FMUL V3.2D, V26.2D, V0.D[0]
    WORD $0x4FC09364           // FMUL V4.2D, V27.2D, V0.D[0]
    WORD $0x4FC09385           // FMUL V5.2D, V28.2D, V0.D[0]
    WORD $0x4FC093A6           // FMUL V6.2D, V29.2D, V0.D[0]
    WORD $0x4FC093C7           // FMUL V7.2D, V30.2D, V0.D[0]
    SUBS $1, R3
    BEQ autocorr_neon_7_last
    PCALIGN $16
    NOOP
    NOOP
    NOOP

autocorr_neon_7_loop:
    FMOVD.P 8(R1), F0
    FMOVQ (R2), F24
    FMOVQ 16(R2), F25
    FMOVQ 32(R2), F26
    FMOVQ 48(R2), F27
    FMOVQ 64(R2), F28
    FMOVQ 80(R2), F29
    FMOVQ 96(R2), F30
    ADD $8, R2
    WORD $0x4E61D610           // FADD V16.2D, V16.2D, V1.2D
    WORD $0x4E62D631           // FADD V17.2D, V17.2D, V2.2D
    WORD $0x4FC09301           // FMUL V1.2D, V24.2D, V0.D[0]
    WORD $0x4FC09322           // FMUL V2.2D, V25.2D, V0.D[0]
    WORD $0x4E63D652           // FADD V18.2D, V18.2D, V3.2D
    WORD $0x4E64D673           // FADD V19.2D, V19.2D, V4.2D
    WORD $0x4FC09343           // FMUL V3.2D, V26.2D, V0.D[0]
    WORD $0x4FC09364           // FMUL V4.2D, V27.2D, V0.D[0]
    WORD $0x4E65D694           // FADD V20.2D, V20.2D, V5.2D
    WORD $0x4E66D6B5           // FADD V21.2D, V21.2D, V6.2D
    WORD $0x4FC09385           // FMUL V5.2D, V28.2D, V0.D[0]
    WORD $0x4FC093A6           // FMUL V6.2D, V29.2D, V0.D[0]
    WORD $0x4E67D6D6           // FADD V22.2D, V22.2D, V7.2D
    WORD $0x4FC093C7           // FMUL V7.2D, V30.2D, V0.D[0]
    SUBS $1, R3
    BNE autocorr_neon_7_loop

autocorr_neon_7_last:
    WORD $0x4E61D610           // FADD V16.2D, V16.2D, V1.2D
    WORD $0x4E62D631           // FADD V17.2D, V17.2D, V2.2D
    WORD $0x4E63D652           // FADD V18.2D, V18.2D, V3.2D
    WORD $0x4E64D673           // FADD V19.2D, V19.2D, V4.2D
    WORD $0x4E65D694           // FADD V20.2D, V20.2D, V5.2D
    WORD $0x4E66D6B5           // FADD V21.2D, V21.2D, V6.2D
    WORD $0x4E67D6D6           // FADD V22.2D, V22.2D, V7.2D
    FSTPQ (F16, F17), (R0)
    FSTPQ (F18, F19), 32(R0)
    FSTPQ (F20, F21), 64(R0)
    FMOVQ F22, 96(R0)
    RET

// func dotProduct4NEON(results, row0, row1, row2, row3, vec *float64, n int)
// Scores four rows against the same vec, reusing each vec load across the group
// instead of reloading the query per row (parity with the f32 kernel, ported
// from .4S to .2D: 2 float64 per vector). Two accumulator banks per row
// (V0-V3 bank a, V4-V7 bank b) hide FMLA latency over a 4-element main loop;
// V16/V17 hold the two query chunks, V18-V21 the four row chunks.
// FMLA  Vd.2D, Vn.2D, Vm.2D: 0x4E60CC00 | (Vm << 16) | (Vn << 5) | Vd
// FADD  Vd.2D, Vn.2D, Vm.2D: 0x4E60D400 | (Vm << 16) | (Vn << 5) | Vd
// FADDP Dd, Vn.2D:           0x7E70D800 | (Vn << 5) | Vd
TEXT ·dotProduct4NEON(SB), NOSPLIT, $0-56
    MOVD results+0(FP), R0
    MOVD row0+8(FP), R1
    MOVD row1+16(FP), R2
    MOVD row2+24(FP), R3
    MOVD row3+32(FP), R4
    MOVD vec+40(FP), R5
    MOVD n+48(FP), R6

    VEOR V0.B16, V0.B16, V0.B16
    VEOR V1.B16, V1.B16, V1.B16
    VEOR V2.B16, V2.B16, V2.B16
    VEOR V3.B16, V3.B16, V3.B16
    VEOR V4.B16, V4.B16, V4.B16
    VEOR V5.B16, V5.B16, V5.B16
    VEOR V6.B16, V6.B16, V6.B16
    VEOR V7.B16, V7.B16, V7.B16

    // Process 4 elements per row (2 chunks of 2 doubles) per iteration.
    LSR $2, R6, R7             // R7 = n / 4
    CBZ R7, dot4d_rem2_check

dot4d_loop4:
    // chunk a: group the vec + 4 row loads, then the FMLAs into bank a (V0-V3),
    // so the load/store unit pipelines the loads instead of stalling each FMLA on
    // its just-loaded operand.
    VLD1.P 16(R5), [V16.D2]
    VLD1.P 16(R1), [V18.D2]
    VLD1.P 16(R2), [V19.D2]
    VLD1.P 16(R3), [V20.D2]
    VLD1.P 16(R4), [V21.D2]
    WORD $0x4E70CE40           // FMLA V0.2D, V18.2D, V16.2D
    WORD $0x4E70CE61           // FMLA V1.2D, V19.2D, V16.2D
    WORD $0x4E70CE82           // FMLA V2.2D, V20.2D, V16.2D
    WORD $0x4E70CEA3           // FMLA V3.2D, V21.2D, V16.2D
    // chunk b: same for bank b (V4-V7) with vec[2:4] -> V17
    VLD1.P 16(R5), [V17.D2]
    VLD1.P 16(R1), [V18.D2]
    VLD1.P 16(R2), [V19.D2]
    VLD1.P 16(R3), [V20.D2]
    VLD1.P 16(R4), [V21.D2]
    WORD $0x4E71CE44           // FMLA V4.2D, V18.2D, V17.2D
    WORD $0x4E71CE65           // FMLA V5.2D, V19.2D, V17.2D
    WORD $0x4E71CE86           // FMLA V6.2D, V20.2D, V17.2D
    WORD $0x4E71CEA7           // FMLA V7.2D, V21.2D, V17.2D
    SUB $1, R7
    CBNZ R7, dot4d_loop4

    // Fold bank b into bank a (only reached when the main loop ran).
    WORD $0x4E64D400           // FADD V0.2D, V0.2D, V4.2D
    WORD $0x4E65D421           // FADD V1.2D, V1.2D, V5.2D
    WORD $0x4E66D442           // FADD V2.2D, V2.2D, V6.2D
    WORD $0x4E67D463           // FADD V3.2D, V3.2D, V7.2D

dot4d_rem2_check:
    AND $3, R6, R8
    LSR $1, R8, R9             // R9 = (n & 3) / 2
    CBZ R9, dot4d_reduce

    // One 2-element chunk into bank a: group the loads, then the FMLAs.
    VLD1.P 16(R5), [V16.D2]
    VLD1.P 16(R1), [V18.D2]
    VLD1.P 16(R2), [V19.D2]
    VLD1.P 16(R3), [V20.D2]
    VLD1.P 16(R4), [V21.D2]
    WORD $0x4E70CE40           // FMLA V0.2D, V18.2D, V16.2D
    WORD $0x4E70CE61           // FMLA V1.2D, V19.2D, V16.2D
    WORD $0x4E70CE82           // FMLA V2.2D, V20.2D, V16.2D
    WORD $0x4E70CEA3           // FMLA V3.2D, V21.2D, V16.2D

dot4d_reduce:
    // Reduce each bank-a accumulator to a scalar (D0..D3) BEFORE any scalar FMA,
    // since scalar ops zero the upper lane of the V register.
    WORD $0x7E70D800           // FADDP D0, V0.2D
    WORD $0x7E70D821           // FADDP D1, V1.2D
    WORD $0x7E70D842           // FADDP D2, V2.2D
    WORD $0x7E70D863           // FADDP D3, V3.2D

    AND $1, R6, R8             // R8 = n & 1 (scalar tail count, 0 or 1)
    CBZ R8, dot4d_store

    FMOVD (R5), F18
    FMOVD (R1), F19
    FMADDD F18, F0, F19, F0    // F0 = F19 * F18 + F0
    FMOVD (R2), F19
    FMADDD F18, F1, F19, F1
    FMOVD (R3), F19
    FMADDD F18, F2, F19, F2
    FMOVD (R4), F19
    FMADDD F18, F3, F19, F3

dot4d_store:
    FMOVD F0, (R0)
    FMOVD F1, 8(R0)
    FMOVD F2, 16(R0)
    FMOVD F3, 24(R0)
    RET

// ============================================================================
// logNEON64 / powNEON64 / powElemNEON64: vectorized natural log core (#109)
// ============================================================================

// Exp-core constants for the pow kernels, loaded per iteration with one VLD1
// pair into working registers because the persistent V12-V31 budget is
// exhausted by the log-core constants: [ln(2), 0.5, 1/6, 1/24, 1/120], one
// lane pair each.
DATA log64neon_expc<>+0x00(SB)/8, $0x3FE62E42FEFA39EF
DATA log64neon_expc<>+0x08(SB)/8, $0x3FE62E42FEFA39EF
DATA log64neon_expc<>+0x10(SB)/8, $0x3FE0000000000000
DATA log64neon_expc<>+0x18(SB)/8, $0x3FE0000000000000
DATA log64neon_expc<>+0x20(SB)/8, $0x3FC5555555555555
DATA log64neon_expc<>+0x28(SB)/8, $0x3FC5555555555555
DATA log64neon_expc<>+0x30(SB)/8, $0x3FA5555555555555
DATA log64neon_expc<>+0x38(SB)/8, $0x3FA5555555555555
DATA log64neon_expc<>+0x40(SB)/8, $0x3F81111111111111
DATA log64neon_expc<>+0x48(SB)/8, $0x3F81111111111111
GLOBL log64neon_expc<>(SB), RODATA|NOPTR, $80

// SLEEF xlog_u1 minimax coefficients c1..c6 of the log core, one vector each. logNEON64 and the
// wide loops of the other kernels with a log core read them and keep c0 in a register.
DATA log64neon_c16<>+0x00(SB)/8, $0x3FC3872E67FE8E84  // c1 = 0.15256290510034287
DATA log64neon_c16<>+0x08(SB)/8, $0x3FC3872E67FE8E84
DATA log64neon_c16<>+0x10(SB)/8, $0x3FC747353A506035  // c2 = 0.1818605932937786
DATA log64neon_c16<>+0x18(SB)/8, $0x3FC747353A506035
DATA log64neon_c16<>+0x20(SB)/8, $0x3FCC71C0A65ECD8E  // c3 = 0.222221451983938
DATA log64neon_c16<>+0x28(SB)/8, $0x3FCC71C0A65ECD8E
DATA log64neon_c16<>+0x30(SB)/8, $0x3FD249249A68A245  // c4 = 0.28571429327942993
DATA log64neon_c16<>+0x38(SB)/8, $0x3FD249249A68A245
DATA log64neon_c16<>+0x40(SB)/8, $0x3FD99999998F92EA  // c5 = 0.3999999999635252
DATA log64neon_c16<>+0x48(SB)/8, $0x3FD99999998F92EA
DATA log64neon_c16<>+0x50(SB)/8, $0x3FE55555555557AE  // c6 = 0.66666666666673335
DATA log64neon_c16<>+0x58(SB)/8, $0x3FE55555555557AE
GLOBL log64neon_c16<>(SB), RODATA|NOPTR, $96

// The results of logNEON64 for special values.
DATA log64neon_special<>+0x00(SB)/8, $0x7FF0000000000000  // +Inf
DATA log64neon_special<>+0x08(SB)/8, $0x7FF0000000000000
DATA log64neon_special<>+0x10(SB)/8, $0xFFF0000000000000  // -Inf
DATA log64neon_special<>+0x18(SB)/8, $0xFFF0000000000000
DATA log64neon_special<>+0x20(SB)/8, $0x7FF8000000000000  // quiet NaN
DATA log64neon_special<>+0x28(SB)/8, $0x7FF8000000000000
GLOBL log64neon_special<>(SB), RODATA|NOPTR, $48

// func logNEON64(dst, src []float64, k1hi, k1lo, k2 float64)
// Shared kernel for Log, Log2, and Log10: per lane it computes
// result = e*k1hi + (lnm*k2 + e*k1lo), with x = m*2^e, m in
// [sqrt(2)/2, sqrt(2)) and lnm = ln(m) = 2s + s*t*P(t) for s = (m-1)/(m+1),
// t = s^2 (atanh form, SLEEF xlog_u1 minimax polynomial; same algorithm as
// the amd64 logAVX). Positive subnormal inputs are pre-scaled by 2^64
// (exponent bias -64). Special lanes are fixed up with BIT blends from the
// original input: +Inf -> +Inf, +-0 -> -Inf, x < 0 or NaN -> NaN, matching
// math.Log. 8 lanes per pass, then 2, then one at a time.
TEXT ·logNEON64(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD src_base+24(FP), R1
    MOVD $log64neon_c16<>(SB), R9     // c1..c6
    MOVD $log64neon_special<>(SB), R11
    MOVW $0x7fdfffff, R8              // hi(MaxFloat64) - hi(DBL_MIN)

    // Reduction constants (see logAVX for the algorithm notes)
    MOVD $0x3FE6A09E00000000, R10
    VDUP R10, V16.D2                  // V16 = reduction offset
    MOVD $0xFFF0000000000000, R10
    VDUP R10, V17.D2                  // V17 = exponent mask
    MOVD $0x0010000000000000, R10
    VDUP R10, V18.D2                  // V18 = DBL_MIN
    MOVD $0x43F0000000000000, R10
    VDUP R10, V19.D2                  // V19 = 2^64 (subnormal pre-scale)
    MOVD $0xC050000000000000, R10
    VDUP R10, V20.D2                  // V20 = -64.0 (exponent bias)
    FMOVD $1.0, F21
    VDUP V21.D[0], V21.D2             // V21 = 1.0

    // Reconstruction constants from the arguments
    FMOVD k1hi+48(FP), F22
    VDUP V22.D[0], V22.D2             // V22 = k1hi
    FMOVD k1lo+56(FP), F23
    VDUP V23.D[0], V23.D2             // V23 = k1lo
    FMOVD k2+64(FP), F24
    VDUP V24.D[0], V24.D2             // V24 = k2

    MOVD $0x3FC39C4F5407567E, R10
    VDUP R10, V25.D2                  // V25 = c0 = 0.15320769885027014

log64_neon_next:
    CMP $8, R3
    BLT log64_neon_rest
    MOVW $0x00100000, R10
    VDUP R10, V15.S4                  // V15 = hi(DBL_MIN); the 2 lane loop has the NaN there

    // Wide loop: 8 lanes per pass, as four groups of 2 lanes whose instructions take
    // turns, because one group is a single dependency chain. It takes positive normal
    // values only, which need no pre-scale and no blend. For those, each group does the
    // operations of the 2 lane loop below in the same order, except that one SCVTF makes e
    // from tmp & expmask, which is exact, so both give the same bits. A block with any other
    // value goes through the 2 lane loop. The groups use V0-V14 and V26-V30, five registers
    // each.
log64_neon_loop8:
    FMOVQ (R1), F0                    // x
    FMOVQ 16(R1), F5
    FMOVQ 32(R1), F10
    FMOVQ 48(R1), F26
    VUZP2 V5.S4, V0.S4, V3.S4         // the high words of x
    VUZP2 V26.S4, V10.S4, V8.S4
    WORD $0x6ef08402                  // SUB V2.2D, V0.2D, V16.2D           tmp
    WORD $0x6ef084a7                  // SUB V7.2D, V5.2D, V16.2D
    WORD $0x6ef0854c                  // SUB V12.2D, V10.2D, V16.2D
    WORD $0x6ef0875c                  // SUB V28.2D, V26.2D, V16.2D
    WORD $0x6eaf8463                  // SUB V3.4S, V3.4S, V15.4S           high words - hi(DBL_MIN)
    WORD $0x6eaf8508                  // SUB V8.4S, V8.4S, V15.4S
    WORD $0x6ea86463                  // UMAX V3.4S, V3.4S, V8.4S
    WORD $0x6eb0a863                  // UMAXV S3, V3.4S                    the largest of the 8
    WORD $0x4e311c42                  // AND V2.16B, V2.16B, V17.16B
    WORD $0x4e311ce7                  // AND V7.16B, V7.16B, V17.16B
    WORD $0x4e311d8c                  // AND V12.16B, V12.16B, V17.16B
    WORD $0x4e311f9c                  // AND V28.16B, V28.16B, V17.16B
    FMOVS F3, R7
    WORD $0x4f4ce441                  // SCVTF V1.2D, V2.2D, #52            e as float64: (e << 52) / 2^52
    WORD $0x4f4ce4e6                  // SCVTF V6.2D, V7.2D, #52
    WORD $0x4f4ce58b                  // SCVTF V11.2D, V12.2D, #52
    WORD $0x4f4ce79b                  // SCVTF V27.2D, V28.2D, #52
    WORD $0x6ee28400                  // SUB V0.2D, V0.2D, V2.2D            bits(m)
    WORD $0x6ee784a5                  // SUB V5.2D, V5.2D, V7.2D
    WORD $0x6eec854a                  // SUB V10.2D, V10.2D, V12.2D
    WORD $0x6efc875a                  // SUB V26.2D, V26.2D, V28.2D
    CMPW R8, R7
    BHI log64_neon_special8
    WORD $0x4ef5d402                  // FSUB V2.2D, V0.2D, V21.2D          m - 1
    WORD $0x4e75d400                  // FADD V0.2D, V0.2D, V21.2D          m + 1
    WORD $0x6e60fc40                  // FDIV V0.2D, V2.2D, V0.2D           s
    FMOVQ (R9), F3                    // c1
    WORD $0x4ef5d4a7                  // FSUB V7.2D, V5.2D, V21.2D
    WORD $0x4e75d4a5                  // FADD V5.2D, V5.2D, V21.2D
    WORD $0x6e65fce5                  // FDIV V5.2D, V7.2D, V5.2D
    FMOVQ (R9), F8
    WORD $0x4ef5d54c                  // FSUB V12.2D, V10.2D, V21.2D
    WORD $0x4e75d54a                  // FADD V10.2D, V10.2D, V21.2D
    WORD $0x6e6afd8a                  // FDIV V10.2D, V12.2D, V10.2D
    FMOVQ (R9), F13
    WORD $0x4ef5d75c                  // FSUB V28.2D, V26.2D, V21.2D
    WORD $0x4e75d75a                  // FADD V26.2D, V26.2D, V21.2D
    WORD $0x6e7aff9a                  // FDIV V26.2D, V28.2D, V26.2D
    FMOVQ (R9), F29
    WORD $0x6e60dc02                  // FMUL V2.2D, V0.2D, V0.2D           t
    WORD $0x6e65dca7                  // FMUL V7.2D, V5.2D, V5.2D
    WORD $0x6e6add4c                  // FMUL V12.2D, V10.2D, V10.2D
    WORD $0x6e7adf5c                  // FMUL V28.2D, V26.2D, V26.2D
    WORD $0x4e79cc43                  // FMLA V3.2D, V2.2D, V25.2D          c1 + c0*t
    WORD $0x4e79cce8                  // FMLA V8.2D, V7.2D, V25.2D
    WORD $0x4e79cd8d                  // FMLA V13.2D, V12.2D, V25.2D
    WORD $0x4e79cf9d                  // FMLA V29.2D, V28.2D, V25.2D
    FMOVQ 16(R9), F4                  // c2
    FMOVQ 16(R9), F9
    FMOVQ 16(R9), F14
    FMOVQ 16(R9), F30
    WORD $0x4e62cc64                  // FMLA V4.2D, V3.2D, V2.2D           c2 + acc*t
    WORD $0x4e67cd09                  // FMLA V9.2D, V8.2D, V7.2D
    WORD $0x4e6ccdae                  // FMLA V14.2D, V13.2D, V12.2D
    WORD $0x4e7ccfbe                  // FMLA V30.2D, V29.2D, V28.2D
    FMOVQ 32(R9), F3                  // c3
    FMOVQ 32(R9), F8
    FMOVQ 32(R9), F13
    FMOVQ 32(R9), F29
    WORD $0x4e62cc83                  // FMLA V3.2D, V4.2D, V2.2D           c3 + acc*t
    WORD $0x4e67cd28                  // FMLA V8.2D, V9.2D, V7.2D
    WORD $0x4e6ccdcd                  // FMLA V13.2D, V14.2D, V12.2D
    WORD $0x4e7ccfdd                  // FMLA V29.2D, V30.2D, V28.2D
    FMOVQ 48(R9), F4                  // c4
    FMOVQ 48(R9), F9
    FMOVQ 48(R9), F14
    FMOVQ 48(R9), F30
    WORD $0x4e62cc64                  // FMLA V4.2D, V3.2D, V2.2D           c4 + acc*t
    WORD $0x4e67cd09                  // FMLA V9.2D, V8.2D, V7.2D
    WORD $0x4e6ccdae                  // FMLA V14.2D, V13.2D, V12.2D
    WORD $0x4e7ccfbe                  // FMLA V30.2D, V29.2D, V28.2D
    FMOVQ 64(R9), F3                  // c5
    FMOVQ 64(R9), F8
    FMOVQ 64(R9), F13
    FMOVQ 64(R9), F29
    WORD $0x4e62cc83                  // FMLA V3.2D, V4.2D, V2.2D           c5 + acc*t
    WORD $0x4e67cd28                  // FMLA V8.2D, V9.2D, V7.2D
    WORD $0x4e6ccdcd                  // FMLA V13.2D, V14.2D, V12.2D
    WORD $0x4e7ccfdd                  // FMLA V29.2D, V30.2D, V28.2D
    FMOVQ 80(R9), F4                  // c6
    FMOVQ 80(R9), F9
    FMOVQ 80(R9), F14
    FMOVQ 80(R9), F30
    WORD $0x4e62cc64                  // FMLA V4.2D, V3.2D, V2.2D           P(t)
    WORD $0x4e67cd09                  // FMLA V9.2D, V8.2D, V7.2D
    WORD $0x4e6ccdae                  // FMLA V14.2D, V13.2D, V12.2D
    WORD $0x4e7ccfbe                  // FMLA V30.2D, V29.2D, V28.2D
    WORD $0x6e62dc02                  // FMUL V2.2D, V0.2D, V2.2D           s*t
    WORD $0x6e67dca7                  // FMUL V7.2D, V5.2D, V7.2D
    WORD $0x6e6cdd4c                  // FMUL V12.2D, V10.2D, V12.2D
    WORD $0x6e7cdf5c                  // FMUL V28.2D, V26.2D, V28.2D
    WORD $0x4e60d400                  // FADD V0.2D, V0.2D, V0.2D           2s
    WORD $0x4e65d4a5                  // FADD V5.2D, V5.2D, V5.2D
    WORD $0x4e6ad54a                  // FADD V10.2D, V10.2D, V10.2D
    WORD $0x4e7ad75a                  // FADD V26.2D, V26.2D, V26.2D
    WORD $0x4e64cc40                  // FMLA V0.2D, V2.2D, V4.2D           lnm
    WORD $0x4e69cce5                  // FMLA V5.2D, V7.2D, V9.2D
    WORD $0x4e6ecd8a                  // FMLA V10.2D, V12.2D, V14.2D
    WORD $0x4e7ecf9a                  // FMLA V26.2D, V28.2D, V30.2D
    WORD $0x6e77dc22                  // FMUL V2.2D, V1.2D, V23.2D          e * k1lo
    WORD $0x6e77dcc7                  // FMUL V7.2D, V6.2D, V23.2D
    WORD $0x6e77dd6c                  // FMUL V12.2D, V11.2D, V23.2D
    WORD $0x6e77df7c                  // FMUL V28.2D, V27.2D, V23.2D
    WORD $0x4e78cc02                  // FMLA V2.2D, V0.2D, V24.2D          += lnm * k2
    WORD $0x4e78cca7                  // FMLA V7.2D, V5.2D, V24.2D
    WORD $0x4e78cd4c                  // FMLA V12.2D, V10.2D, V24.2D
    WORD $0x4e78cf5c                  // FMLA V28.2D, V26.2D, V24.2D
    WORD $0x4e76cc22                  // FMLA V2.2D, V1.2D, V22.2D          += e * k1hi
    WORD $0x4e76ccc7                  // FMLA V7.2D, V6.2D, V22.2D
    WORD $0x4e76cd6c                  // FMLA V12.2D, V11.2D, V22.2D
    WORD $0x4e76cf7c                  // FMLA V28.2D, V27.2D, V22.2D
    FMOVQ.P F2, 16(R0)
    FMOVQ.P F7, 16(R0)
    FMOVQ.P F12, 16(R0)
    FMOVQ.P F28, 16(R0)

    ADD $64, R1
    SUB $8, R3
    CMP $8, R3
    BGE log64_neon_loop8
    CBZ R3, log64_neon_done

log64_neon_rest:
    LSR $1, R3, R4
    AND $1, R3

log64_neon_blocks:                    // R4 blocks of 2 lanes, R3 elements behind them
    VLD1 (R11), [V13.D2, V14.D2, V15.D2] // V13 = +Inf, V14 = -Inf, V15 = quiet NaN
    VLD1 (R9), [V26.D2, V27.D2, V28.D2, V29.D2] // V26-V29 = c1..c4
    FMOVQ 64(R9), F30                 // V30 = c5
    FMOVQ 80(R9), F31                 // V31 = c6
    CBZ R4, log64_neon_scalar

log64_neon_loop2:
    VLD1.P 16(R1), [V0.D2]            // V0 = x (kept for the special blends)

    // Subnormal pre-scale: lanes with x < DBL_MIN scaled by 2^64, bias -64
    WORD $0x6ee0e641                  // FCMGT V1.2D, V18.2D, V0.2D   mask: x < DBL_MIN
    WORD $0x6e73dc02                  // FMUL V2.2D, V0.2D, V19.2D    x * 2^64
    WORD $0x4ea11c23                  // MOV V3.16B, V1.16B           copy mask for BSL
    WORD $0x6e601c43                  // BSL V3.16B, V2.16B, V0.16B   xs = mask ? x*2^64 : x
    WORD $0x4e341c24                  // AND V4.16B, V1.16B, V20.16B  ebias = mask & -64.0

    // tmp = bits(xs) - OFF; bits(m) = bits(xs) - (tmp & expmask);
    // e = (tmp >> 52) + ebias, leaving m in [sqrt(2)/2, sqrt(2))
    WORD $0x6ef08465                  // SUB V5.2D, V3.2D, V16.2D     tmp
    WORD $0x4e311ca6                  // AND V6.16B, V5.16B, V17.16B  tmp & expmask
    WORD $0x6ee68466                  // SUB V6.2D, V3.2D, V6.2D      bits(m)
    WORD $0x4f4c04a5                  // SSHR V5.2D, V5.2D, #52       e (int64, arithmetic)
    WORD $0x4e61d8a5                  // SCVTF V5.2D, V5.2D           e as float64
    WORD $0x4e64d4a5                  // FADD V5.2D, V5.2D, V4.2D     e += ebias

    // s = (m-1)/(m+1), t = s^2
    WORD $0x4ef5d4c7                  // FSUB V7.2D, V6.2D, V21.2D    m - 1
    WORD $0x4e75d4c6                  // FADD V6.2D, V6.2D, V21.2D    m + 1
    WORD $0x6e66fce7                  // FDIV V7.2D, V7.2D, V6.2D     s
    WORD $0x6e67dce6                  // FMUL V6.2D, V7.2D, V7.2D     t

    // P(t), Horner ping-pong between V8/V9 with FMLA
    WORD $0x4eb91f28                  // MOV V8.16B, V25.16B          acc = c0
    WORD $0x4eba1f49                  // MOV V9.16B, V26.16B
    WORD $0x4e66cd09                  // FMLA V9.2D, V8.2D, V6.2D     c1 + acc*t
    WORD $0x4ebb1f68                  // MOV V8.16B, V27.16B
    WORD $0x4e66cd28                  // FMLA V8.2D, V9.2D, V6.2D     c2 + acc*t
    WORD $0x4ebc1f89                  // MOV V9.16B, V28.16B
    WORD $0x4e66cd09                  // FMLA V9.2D, V8.2D, V6.2D     c3 + acc*t
    WORD $0x4ebd1fa8                  // MOV V8.16B, V29.16B
    WORD $0x4e66cd28                  // FMLA V8.2D, V9.2D, V6.2D     c4 + acc*t
    WORD $0x4ebe1fc9                  // MOV V9.16B, V30.16B
    WORD $0x4e66cd09                  // FMLA V9.2D, V8.2D, V6.2D     c5 + acc*t
    WORD $0x4ebf1fe8                  // MOV V8.16B, V31.16B
    WORD $0x4e66cd28                  // FMLA V8.2D, V9.2D, V6.2D     P(t) = c6 + acc*t

    // lnm = 2s + s*t*P(t)
    WORD $0x6e66dcea                  // FMUL V10.2D, V7.2D, V6.2D    s*t
    WORD $0x4e67d4eb                  // FADD V11.2D, V7.2D, V7.2D    2s
    WORD $0x4e68cd4b                  // FMLA V11.2D, V10.2D, V8.2D   lnm

    // result = e*k1hi + (lnm*k2 + e*k1lo)
    WORD $0x6e77dcaa                  // FMUL V10.2D, V5.2D, V23.2D   e * k1lo
    WORD $0x4e78cd6a                  // FMLA V10.2D, V11.2D, V24.2D  += lnm * k2
    WORD $0x4e76ccaa                  // FMLA V10.2D, V5.2D, V22.2D   += e * k1hi

    // Special lanes from the original x: +Inf -> +Inf, +-0 -> -Inf,
    // x < 0 or NaN -> NaN
    WORD $0x4e6de401                  // FCMEQ V1.2D, V0.2D, V13.2D   mask: x == +Inf
    WORD $0x6ea11daa                  // BIT V10.16B, V13.16B, V1.16B
    WORD $0x4ee0d801                  // FCMEQ V1.2D, V0.2D, #0       mask: x == +-0
    WORD $0x6ea11dca                  // BIT V10.16B, V14.16B, V1.16B
    WORD $0x4ee0e802                  // FCMLT V2.2D, V0.2D, #0       mask: x < 0
    WORD $0x4e60e401                  // FCMEQ V1.2D, V0.2D, V0.2D    mask: x ordered
    WORD $0x4ee11c42                  // ORN V2.16B, V2.16B, V1.16B   (x < 0) | NaN
    WORD $0x6ea21dea                  // BIT V10.16B, V15.16B, V2.16B

    VST1.P [V10.D2], 16(R0)
    SUB $1, R4
    CBNZ R4, log64_neon_loop2

    CMP $2, R3                        // true only behind a block of the wide loop
    BGE log64_neon_next

log64_neon_scalar:
    CBZ R3, log64_neon_done

log64_neon_scalar_loop:
    MOVD (R1), R5                     // bits(x)
    FMOVD (R1), F0

    // Specials: FCMPD sets V for unordered, N for negative, Z for zero
    FCMPD $(0.0), F0
    BVS log64_neon_scalar_nan         // x is NaN
    BMI log64_neon_scalar_nan         // x < 0
    BEQ log64_neon_scalar_neginf      // x == +-0
    MOVD $0x7FF0000000000000, R6
    CMP R6, R5
    BEQ log64_neon_scalar_posinf

    // Subnormal pre-scale (x positive finite; bits compare as ints)
    MOVD $0, R9
    MOVD $0x0010000000000000, R6
    CMP R6, R5
    BGE log64_neon_scalar_normal
    MOVD $0x43F0000000000000, R7
    FMOVD R7, F2
    FMULD F2, F0, F0
    FMOVD F0, R5
    MOVD $-64, R9

log64_neon_scalar_normal:
    MOVD $0x3FE6A09E00000000, R6
    SUB R6, R5, R7                    // tmp = bits - OFF
    ASR $52, R7, R8                   // e
    ADD R9, R8, R8                    // e += bias
    MOVD $0xFFF0000000000000, R6
    AND R6, R7, R7
    SUB R7, R5, R5                    // bits(m)
    FMOVD R5, F1                      // m
    SCVTFD R8, F2                     // e as float64

    // s = (m-1)/(m+1), t = s^2 (F21 = 1.0 from the vector constants)
    FSUBD F21, F1, F3                 // m - 1
    FADDD F21, F1, F4                 // m + 1
    FDIVD F4, F3, F3                  // s
    FMULD F3, F3, F4                  // t

    // P(t): FMADDD Fm, Fa, Fn, Fd computes Fd = Fa + Fn*Fm
    FMADDD F4, F26, F25, F5           // c1 + c0*t
    FMADDD F4, F27, F5, F5            // c2 + acc*t
    FMADDD F4, F28, F5, F5            // c3 + acc*t
    FMADDD F4, F29, F5, F5            // c4 + acc*t
    FMADDD F4, F30, F5, F5            // c5 + acc*t
    FMADDD F4, F31, F5, F5            // P(t) = c6 + acc*t

    FMULD F4, F3, F4                  // s*t
    FADDD F3, F3, F3                  // 2s
    FMADDD F5, F3, F4, F3             // lnm = 2s + s*t*P(t)

    FMULD F23, F2, F4                 // e * k1lo
    FMADDD F24, F4, F3, F4            // += lnm * k2
    FMADDD F22, F4, F2, F4            // += e * k1hi
    FMOVD F4, (R0)
    B log64_neon_scalar_next

log64_neon_scalar_nan:
    MOVD $0x7FF8000000000000, R6
    MOVD R6, (R0)
    B log64_neon_scalar_next

log64_neon_scalar_neginf:
    MOVD $0xFFF0000000000000, R6
    MOVD R6, (R0)
    B log64_neon_scalar_next

log64_neon_scalar_posinf:
    MOVD $0x7FF0000000000000, R6
    MOVD R6, (R0)

log64_neon_scalar_next:
    ADD $8, R1
    ADD $8, R0
    SUB $1, R3
    CBNZ R3, log64_neon_scalar_loop

log64_neon_done:
    RET

log64_neon_special8:
    MOVD $4, R4
    SUB $8, R3
    B log64_neon_blocks

// The wide loops of powNEON64 and powElemNEON64 run 8 lanes per pass, as four groups of 2 lanes
// whose instructions take turns. One group is a single dependency chain that leaves the
// pipes idle most of the time. Each group does the operations of the 2 lane loop in the
// same order, so both give the same bits. The groups use V0-V19, five registers each.
//
// POW64_LN8 takes positive finite x and leaves ln(x) in V2, V7, V12 and V17. POW64_EXP8 takes
// y in V0, V5, V10 and V15 and writes exp(y). Constants: V20 = DBL_MIN, V21 = -64.0,
// V22 = reduction offset, V23 = exponent mask, V24 = 1.0, V25 = 710.0, V26 = -746.0,
// V27 = 0.5, and pow64neon_mul in V28-V31.
#define POW64_CONST8() \
    MOVD $log64neon_c16<>(SB), R8 \ // c1..c6
    MOVD $pow64neon_mul<>(SB), R10 \
    VLD1 (R10), [V28.D2, V29.D2, V30.D2, V31.D2] \ // 2^64, c0; ln2 lo, ln2 hi; log2(e), ln(2); 1/120, -
    MOVD $0x0010000000000000, R10 \
    VDUP R10, V20.D2 \ // V20 = DBL_MIN
    MOVD $0xC050000000000000, R10 \
    VDUP R10, V21.D2 \ // V21 = -64.0
    MOVD $0x3FE6A09E00000000, R10 \
    VDUP R10, V22.D2 \ // V22 = reduction offset
    MOVD $0xFFF0000000000000, R10 \
    VDUP R10, V23.D2 \ // V23 = exponent mask
    MOVD $0x3FF0000000000000, R10 \
    VDUP R10, V24.D2 \ // V24 = 1.0
    MOVD $0x4086300000000000, R10 \
    VDUP R10, V25.D2 \ // V25 = 710.0
    MOVD $0xC087500000000000, R10 \
    VDUP R10, V26.D2 \ // V26 = -746.0
    MOVD $0x3FE0000000000000, R10 \
    VDUP R10, V27.D2 // V27 = 0.5

#define POW64_LN8() \
    FMOVQ.P 16(R1), F0 \ // x (positive finite)
    FMOVQ.P 16(R1), F5 \
    FMOVQ.P 16(R1), F10 \
    FMOVQ.P 16(R1), F15 \
    WORD $0x6ee0e681 \ // FCMGT V1.2D, V20.2D, V0.2D         mask: x < DBL_MIN
    WORD $0x6ee5e686 \ // FCMGT V6.2D, V20.2D, V5.2D
    WORD $0x6eeae68b \ // FCMGT V11.2D, V20.2D, V10.2D
    WORD $0x6eefe690 \ // FCMGT V16.2D, V20.2D, V15.2D
    WORD $0x4fdc9002 \ // FMUL V2.2D, V0.2D, V28.D[0]        x * 2^64
    WORD $0x4fdc90a7 \ // FMUL V7.2D, V5.2D, V28.D[0]
    WORD $0x4fdc914c \ // FMUL V12.2D, V10.2D, V28.D[0]
    WORD $0x4fdc91f1 \ // FMUL V17.2D, V15.2D, V28.D[0]
    WORD $0x4e351c23 \ // AND V3.16B, V1.16B, V21.16B        ebias
    WORD $0x4e351cc8 \ // AND V8.16B, V6.16B, V21.16B
    WORD $0x4e351d6d \ // AND V13.16B, V11.16B, V21.16B
    WORD $0x4e351e12 \ // AND V18.16B, V16.16B, V21.16B
    WORD $0x6e601c41 \ // BSL V1.16B, V2.16B, V0.16B         xs
    WORD $0x6e651ce6 \ // BSL V6.16B, V7.16B, V5.16B
    WORD $0x6e6a1d8b \ // BSL V11.16B, V12.16B, V10.16B
    WORD $0x6e6f1e30 \ // BSL V16.16B, V17.16B, V15.16B
    WORD $0x6ef68420 \ // SUB V0.2D, V1.2D, V22.2D           tmp
    WORD $0x6ef684c5 \ // SUB V5.2D, V6.2D, V22.2D
    WORD $0x6ef6856a \ // SUB V10.2D, V11.2D, V22.2D
    WORD $0x6ef6860f \ // SUB V15.2D, V16.2D, V22.2D
    WORD $0x4e371c02 \ // AND V2.16B, V0.16B, V23.16B
    WORD $0x4e371ca7 \ // AND V7.16B, V5.16B, V23.16B
    WORD $0x4e371d4c \ // AND V12.16B, V10.16B, V23.16B
    WORD $0x4e371df1 \ // AND V17.16B, V15.16B, V23.16B
    WORD $0x6ee28421 \ // SUB V1.2D, V1.2D, V2.2D            bits(m)
    WORD $0x6ee784c6 \ // SUB V6.2D, V6.2D, V7.2D
    WORD $0x6eec856b \ // SUB V11.2D, V11.2D, V12.2D
    WORD $0x6ef18610 \ // SUB V16.2D, V16.2D, V17.2D
    WORD $0x4f4ce440 \ // SCVTF V0.2D, V2.2D, #52            e as float64: (e << 52) / 2^52
    WORD $0x4f4ce4e5 \ // SCVTF V5.2D, V7.2D, #52
    WORD $0x4f4ce58a \ // SCVTF V10.2D, V12.2D, #52
    WORD $0x4f4ce62f \ // SCVTF V15.2D, V17.2D, #52
    WORD $0x4e63d403 \ // FADD V3.2D, V0.2D, V3.2D           e = e + ebias
    WORD $0x4e68d4a8 \ // FADD V8.2D, V5.2D, V8.2D
    WORD $0x4e6dd54d \ // FADD V13.2D, V10.2D, V13.2D
    WORD $0x4e72d5f2 \ // FADD V18.2D, V15.2D, V18.2D
    WORD $0x4ef8d420 \ // FSUB V0.2D, V1.2D, V24.2D          m - 1
    WORD $0x4e78d421 \ // FADD V1.2D, V1.2D, V24.2D          m + 1
    WORD $0x6e61fc00 \ // FDIV V0.2D, V0.2D, V1.2D           s
    FMOVQ (R8), F2 \ // c1
    WORD $0x4ef8d4c5 \ // FSUB V5.2D, V6.2D, V24.2D
    WORD $0x4e78d4c6 \ // FADD V6.2D, V6.2D, V24.2D
    WORD $0x6e66fca5 \ // FDIV V5.2D, V5.2D, V6.2D
    FMOVQ (R8), F7 \
    WORD $0x4ef8d56a \ // FSUB V10.2D, V11.2D, V24.2D
    WORD $0x4e78d56b \ // FADD V11.2D, V11.2D, V24.2D
    WORD $0x6e6bfd4a \ // FDIV V10.2D, V10.2D, V11.2D
    FMOVQ (R8), F12 \
    WORD $0x4ef8d60f \ // FSUB V15.2D, V16.2D, V24.2D
    WORD $0x4e78d610 \ // FADD V16.2D, V16.2D, V24.2D
    WORD $0x6e70fdef \ // FDIV V15.2D, V15.2D, V16.2D
    FMOVQ (R8), F17 \
    WORD $0x6e60dc01 \ // FMUL V1.2D, V0.2D, V0.2D           t
    WORD $0x6e65dca6 \ // FMUL V6.2D, V5.2D, V5.2D
    WORD $0x6e6add4b \ // FMUL V11.2D, V10.2D, V10.2D
    WORD $0x6e6fddf0 \ // FMUL V16.2D, V15.2D, V15.2D
    WORD $0x4fdc1822 \ // FMLA V2.2D, V1.2D, V28.D[1]        c1 + c0*t
    WORD $0x4fdc18c7 \ // FMLA V7.2D, V6.2D, V28.D[1]
    WORD $0x4fdc196c \ // FMLA V12.2D, V11.2D, V28.D[1]
    WORD $0x4fdc1a11 \ // FMLA V17.2D, V16.2D, V28.D[1]
    FMOVQ 16(R8), F4 \ // c2
    FMOVQ 16(R8), F9 \
    FMOVQ 16(R8), F14 \
    FMOVQ 16(R8), F19 \
    WORD $0x4e61cc44 \ // FMLA V4.2D, V2.2D, V1.2D           c2 + acc*t
    WORD $0x4e66cce9 \ // FMLA V9.2D, V7.2D, V6.2D
    WORD $0x4e6bcd8e \ // FMLA V14.2D, V12.2D, V11.2D
    WORD $0x4e70ce33 \ // FMLA V19.2D, V17.2D, V16.2D
    FMOVQ 32(R8), F2 \ // c3
    FMOVQ 32(R8), F7 \
    FMOVQ 32(R8), F12 \
    FMOVQ 32(R8), F17 \
    WORD $0x4e61cc82 \ // FMLA V2.2D, V4.2D, V1.2D           c3 + acc*t
    WORD $0x4e66cd27 \ // FMLA V7.2D, V9.2D, V6.2D
    WORD $0x4e6bcdcc \ // FMLA V12.2D, V14.2D, V11.2D
    WORD $0x4e70ce71 \ // FMLA V17.2D, V19.2D, V16.2D
    FMOVQ 48(R8), F4 \ // c4
    FMOVQ 48(R8), F9 \
    FMOVQ 48(R8), F14 \
    FMOVQ 48(R8), F19 \
    WORD $0x4e61cc44 \ // FMLA V4.2D, V2.2D, V1.2D           c4 + acc*t
    WORD $0x4e66cce9 \ // FMLA V9.2D, V7.2D, V6.2D
    WORD $0x4e6bcd8e \ // FMLA V14.2D, V12.2D, V11.2D
    WORD $0x4e70ce33 \ // FMLA V19.2D, V17.2D, V16.2D
    FMOVQ 64(R8), F2 \ // c5
    FMOVQ 64(R8), F7 \
    FMOVQ 64(R8), F12 \
    FMOVQ 64(R8), F17 \
    WORD $0x4e61cc82 \ // FMLA V2.2D, V4.2D, V1.2D           c5 + acc*t
    WORD $0x4e66cd27 \ // FMLA V7.2D, V9.2D, V6.2D
    WORD $0x4e6bcdcc \ // FMLA V12.2D, V14.2D, V11.2D
    WORD $0x4e70ce71 \ // FMLA V17.2D, V19.2D, V16.2D
    FMOVQ 80(R8), F4 \ // c6
    FMOVQ 80(R8), F9 \
    FMOVQ 80(R8), F14 \
    FMOVQ 80(R8), F19 \
    WORD $0x4e61cc44 \ // FMLA V4.2D, V2.2D, V1.2D           P(t)
    WORD $0x4e66cce9 \ // FMLA V9.2D, V7.2D, V6.2D
    WORD $0x4e6bcd8e \ // FMLA V14.2D, V12.2D, V11.2D
    WORD $0x4e70ce33 \ // FMLA V19.2D, V17.2D, V16.2D
    WORD $0x6e61dc01 \ // FMUL V1.2D, V0.2D, V1.2D           s*t
    WORD $0x6e66dca6 \ // FMUL V6.2D, V5.2D, V6.2D
    WORD $0x6e6bdd4b \ // FMUL V11.2D, V10.2D, V11.2D
    WORD $0x6e70ddf0 \ // FMUL V16.2D, V15.2D, V16.2D
    WORD $0x4e60d400 \ // FADD V0.2D, V0.2D, V0.2D           2s
    WORD $0x4e65d4a5 \ // FADD V5.2D, V5.2D, V5.2D
    WORD $0x4e6ad54a \ // FADD V10.2D, V10.2D, V10.2D
    WORD $0x4e6fd5ef \ // FADD V15.2D, V15.2D, V15.2D
    WORD $0x4e64cc20 \ // FMLA V0.2D, V1.2D, V4.2D           lnm
    WORD $0x4e69ccc5 \ // FMLA V5.2D, V6.2D, V9.2D
    WORD $0x4e6ecd6a \ // FMLA V10.2D, V11.2D, V14.2D
    WORD $0x4e73ce0f \ // FMLA V15.2D, V16.2D, V19.2D
    WORD $0x4fdd9062 \ // FMUL V2.2D, V3.2D, V29.D[0]        e * ln2lo
    WORD $0x4fdd9107 \ // FMUL V7.2D, V8.2D, V29.D[0]
    WORD $0x4fdd91ac \ // FMUL V12.2D, V13.2D, V29.D[0]
    WORD $0x4fdd9251 \ // FMUL V17.2D, V18.2D, V29.D[0]
    WORD $0x4e60d442 \ // FADD V2.2D, V2.2D, V0.2D           + lnm
    WORD $0x4e65d4e7 \ // FADD V7.2D, V7.2D, V5.2D
    WORD $0x4e6ad58c \ // FADD V12.2D, V12.2D, V10.2D
    WORD $0x4e6fd631 \ // FADD V17.2D, V17.2D, V15.2D
    WORD $0x4fdd1862 \ // FMLA V2.2D, V3.2D, V29.D[1]        ln(x) = that + e * ln2hi
    WORD $0x4fdd1907 \ // FMLA V7.2D, V8.2D, V29.D[1]
    WORD $0x4fdd19ac \ // FMLA V12.2D, V13.2D, V29.D[1]
    WORD $0x4fdd1a51 // FMLA V17.2D, V18.2D, V29.D[1]

#define POW64_EXP8() \
    WORD $0x4ef9f400 \ // FMIN V0.2D, V0.2D, V25.2D
    WORD $0x4ef9f4a5 \ // FMIN V5.2D, V5.2D, V25.2D
    WORD $0x4ef9f54a \ // FMIN V10.2D, V10.2D, V25.2D
    WORD $0x4ef9f5ef \ // FMIN V15.2D, V15.2D, V25.2D
    WORD $0x4e7af400 \ // FMAX V0.2D, V0.2D, V26.2D
    WORD $0x4e7af4a5 \ // FMAX V5.2D, V5.2D, V26.2D
    WORD $0x4e7af54a \ // FMAX V10.2D, V10.2D, V26.2D
    WORD $0x4e7af5ef \ // FMAX V15.2D, V15.2D, V26.2D
    WORD $0x4fde9001 \ // FMUL V1.2D, V0.2D, V30.D[0]        y * log2e
    WORD $0x4fde90a6 \ // FMUL V6.2D, V5.2D, V30.D[0]
    WORD $0x4fde914b \ // FMUL V11.2D, V10.2D, V30.D[0]
    WORD $0x4fde91f0 \ // FMUL V16.2D, V15.2D, V30.D[0]
    WORD $0x4e618821 \ // FRINTN V1.2D, V1.2D                k
    WORD $0x4e6188c6 \ // FRINTN V6.2D, V6.2D
    WORD $0x4e61896b \ // FRINTN V11.2D, V11.2D
    WORD $0x4e618a10 \ // FRINTN V16.2D, V16.2D
    WORD $0x4fde9822 \ // FMUL V2.2D, V1.2D, V30.D[1]        k * ln2
    WORD $0x4fde98c7 \ // FMUL V7.2D, V6.2D, V30.D[1]
    WORD $0x4fde996c \ // FMUL V12.2D, V11.2D, V30.D[1]
    WORD $0x4fde9a11 \ // FMUL V17.2D, V16.2D, V30.D[1]
    WORD $0x4ee2d400 \ // FSUB V0.2D, V0.2D, V2.2D           r
    WORD $0x4ee7d4a5 \ // FSUB V5.2D, V5.2D, V7.2D
    WORD $0x4eecd54a \ // FSUB V10.2D, V10.2D, V12.2D
    WORD $0x4ef1d5ef \ // FSUB V15.2D, V15.2D, V17.2D
    WORD $0x4ee1b821 \ // FCVTZS V1.2D, V1.2D                int(k)
    WORD $0x4ee1b8c6 \ // FCVTZS V6.2D, V6.2D
    WORD $0x4ee1b96b \ // FCVTZS V11.2D, V11.2D
    WORD $0x4ee1ba10 \ // FCVTZS V16.2D, V16.2D
    FMOVQ 48(R5), F3 \ // 1/24
    WORD $0x4fdf9002 \ // FMUL V2.2D, V0.2D, V31.D[0]        r * 1/120
    WORD $0x4fdf90a7 \ // FMUL V7.2D, V5.2D, V31.D[0]
    WORD $0x4fdf914c \ // FMUL V12.2D, V10.2D, V31.D[0]
    WORD $0x4fdf91f1 \ // FMUL V17.2D, V15.2D, V31.D[0]
    WORD $0x4e63d442 \ // FADD V2.2D, V2.2D, V3.2D           + 1/24
    WORD $0x4e63d4e7 \ // FADD V7.2D, V7.2D, V3.2D
    WORD $0x4e63d58c \ // FADD V12.2D, V12.2D, V3.2D
    WORD $0x4e63d631 \ // FADD V17.2D, V17.2D, V3.2D
    FMOVQ 32(R5), F3 \ // 1/6
    WORD $0x6e60dc42 \ // FMUL V2.2D, V2.2D, V0.2D
    WORD $0x6e65dce7 \ // FMUL V7.2D, V7.2D, V5.2D
    WORD $0x6e6add8c \ // FMUL V12.2D, V12.2D, V10.2D
    WORD $0x6e6fde31 \ // FMUL V17.2D, V17.2D, V15.2D
    WORD $0x4e63d442 \ // FADD V2.2D, V2.2D, V3.2D           + 1/6
    WORD $0x4e63d4e7 \ // FADD V7.2D, V7.2D, V3.2D
    WORD $0x4e63d58c \ // FADD V12.2D, V12.2D, V3.2D
    WORD $0x4e63d631 \ // FADD V17.2D, V17.2D, V3.2D
    WORD $0x4f7f0423 \ // SSHR V3.2D, V1.2D, #1              k1 = k >> 1
    WORD $0x4f7f04c8 \ // SSHR V8.2D, V6.2D, #1
    WORD $0x4f7f056d \ // SSHR V13.2D, V11.2D, #1
    WORD $0x4f7f0612 \ // SSHR V18.2D, V16.2D, #1
    WORD $0x6e60dc42 \ // FMUL V2.2D, V2.2D, V0.2D
    WORD $0x6e65dce7 \ // FMUL V7.2D, V7.2D, V5.2D
    WORD $0x6e6add8c \ // FMUL V12.2D, V12.2D, V10.2D
    WORD $0x6e6fde31 \ // FMUL V17.2D, V17.2D, V15.2D
    WORD $0x4e7bd442 \ // FADD V2.2D, V2.2D, V27.2D          + 0.5
    WORD $0x4e7bd4e7 \ // FADD V7.2D, V7.2D, V27.2D
    WORD $0x4e7bd58c \ // FADD V12.2D, V12.2D, V27.2D
    WORD $0x4e7bd631 \ // FADD V17.2D, V17.2D, V27.2D
    WORD $0x6ee38421 \ // SUB V1.2D, V1.2D, V3.2D            k2 = k - k1
    WORD $0x6ee884c6 \ // SUB V6.2D, V6.2D, V8.2D
    WORD $0x6eed856b \ // SUB V11.2D, V11.2D, V13.2D
    WORD $0x6ef28610 \ // SUB V16.2D, V16.2D, V18.2D
    WORD $0x6e60dc42 \ // FMUL V2.2D, V2.2D, V0.2D
    WORD $0x6e65dce7 \ // FMUL V7.2D, V7.2D, V5.2D
    WORD $0x6e6add8c \ // FMUL V12.2D, V12.2D, V10.2D
    WORD $0x6e6fde31 \ // FMUL V17.2D, V17.2D, V15.2D
    WORD $0x4e78d442 \ // FADD V2.2D, V2.2D, V24.2D          + 1
    WORD $0x4e78d4e7 \ // FADD V7.2D, V7.2D, V24.2D
    WORD $0x4e78d58c \ // FADD V12.2D, V12.2D, V24.2D
    WORD $0x4e78d631 \ // FADD V17.2D, V17.2D, V24.2D
    WORD $0x4f745463 \ // SHL V3.2D, V3.2D, #52
    WORD $0x4f745508 \ // SHL V8.2D, V8.2D, #52
    WORD $0x4f7455ad \ // SHL V13.2D, V13.2D, #52
    WORD $0x4f745652 \ // SHL V18.2D, V18.2D, #52
    WORD $0x6e60dc42 \ // FMUL V2.2D, V2.2D, V0.2D
    WORD $0x6e65dce7 \ // FMUL V7.2D, V7.2D, V5.2D
    WORD $0x6e6add8c \ // FMUL V12.2D, V12.2D, V10.2D
    WORD $0x6e6fde31 \ // FMUL V17.2D, V17.2D, V15.2D
    WORD $0x4e78d442 \ // FADD V2.2D, V2.2D, V24.2D          exp(r)
    WORD $0x4e78d4e7 \ // FADD V7.2D, V7.2D, V24.2D
    WORD $0x4e78d58c \ // FADD V12.2D, V12.2D, V24.2D
    WORD $0x4e78d631 \ // FADD V17.2D, V17.2D, V24.2D
    WORD $0x4ef88463 \ // ADD V3.2D, V3.2D, V24.2D           2^k1 bits
    WORD $0x4ef88508 \ // ADD V8.2D, V8.2D, V24.2D
    WORD $0x4ef885ad \ // ADD V13.2D, V13.2D, V24.2D
    WORD $0x4ef88652 \ // ADD V18.2D, V18.2D, V24.2D
    WORD $0x4f745421 \ // SHL V1.2D, V1.2D, #52
    WORD $0x4f7454c6 \ // SHL V6.2D, V6.2D, #52
    WORD $0x4f74556b \ // SHL V11.2D, V11.2D, #52
    WORD $0x4f745610 \ // SHL V16.2D, V16.2D, #52
    WORD $0x6e63dc42 \ // FMUL V2.2D, V2.2D, V3.2D           exp(r) * 2^k1
    WORD $0x6e68dce7 \ // FMUL V7.2D, V7.2D, V8.2D
    WORD $0x6e6ddd8c \ // FMUL V12.2D, V12.2D, V13.2D
    WORD $0x6e72de31 \ // FMUL V17.2D, V17.2D, V18.2D
    WORD $0x4ef88421 \ // ADD V1.2D, V1.2D, V24.2D           2^k2 bits
    WORD $0x4ef884c6 \ // ADD V6.2D, V6.2D, V24.2D
    WORD $0x4ef8856b \ // ADD V11.2D, V11.2D, V24.2D
    WORD $0x4ef88610 \ // ADD V16.2D, V16.2D, V24.2D
    WORD $0x6e61dc42 \ // FMUL V2.2D, V2.2D, V1.2D           * 2^k2 = exp(y)
    WORD $0x6e66dce7 \ // FMUL V7.2D, V7.2D, V6.2D
    WORD $0x6e6bdd8c \ // FMUL V12.2D, V12.2D, V11.2D
    WORD $0x6e70de31 \ // FMUL V17.2D, V17.2D, V16.2D
    FMOVQ.P F2, 16(R0) \
    FMOVQ.P F7, 16(R0) \
    FMOVQ.P F12, 16(R0) \
    FMOVQ.P F17, 16(R0)

// The constants of the 8 lane loops of powNEON64 and powElemNEON64 that are used one lane
// at a time. powNEON64 puts p into the last one.
DATA pow64neon_mul<>+0x00(SB)/8, $0x43F0000000000000  // 2^64
DATA pow64neon_mul<>+0x08(SB)/8, $0x3FC39C4F5407567E  // c0
DATA pow64neon_mul<>+0x10(SB)/8, $0x3DEA39EF35793C76  // ln2 lo
DATA pow64neon_mul<>+0x18(SB)/8, $0x3FE62E42FEE00000  // ln2 hi
DATA pow64neon_mul<>+0x20(SB)/8, $0x3FF71547652B82FE  // log2(e)
DATA pow64neon_mul<>+0x28(SB)/8, $0x3FE62E42FEFA39EF  // ln(2)
DATA pow64neon_mul<>+0x30(SB)/8, $0x3F81111111111111  // 1/120
DATA pow64neon_mul<>+0x38(SB)/8, $0
GLOBL pow64neon_mul<>(SB), RODATA|NOPTR, $64

// func posFiniteNEON(a []float64) bool
// Reports whether every element is positive and finite, for len(a) >= 2. Such a float64
// has bits 1 to 0x7fefffffffffffff, so bits-1 is below 0x7fefffffffffffff, unsigned, for
// it and for no other one. The last block overlaps the one before it.
TEXT ·posFiniteNEON(SB), NOSPLIT, $0-25
    MOVD a_base+0(FP), R0
    MOVD a_len+8(FP), R1
    VMOVI $255, V3.B16                // V3 = -1
    MOVD $0x7fefffffffffffff, R4
    VDUP R4, V4.D2
    ADD R1<<3, R0, R2
    SUB $16, R2
    FMOVQ (R2), F0                    // last block
    VADD V3.D2, V0.D2, V0.D2
    WORD $0x6ee03480                  // CMHI V0.2D, V4.2D, V0.2D     V0 = and of all masks
    SUBS $2, R1
    BLE posfinite64_neon_done

posfinite64_neon_loop2:
    FMOVQ.P 16(R0), F1
    VADD V3.D2, V1.D2, V1.D2
    WORD $0x6ee13481                  // CMHI V1.2D, V4.2D, V1.2D
    VAND V1.B16, V0.B16, V0.B16
    SUBS $2, R1
    BGT posfinite64_neon_loop2

posfinite64_neon_done:
    VMOV V0.D[0], R3
    VMOV V0.D[1], R4
    AND R4, R3, R3
    AND $1, R3, R3
    MOVB R3, ret+24(FP)
    RET

// func allFiniteNEON(a []float64) bool
// Reports whether every element is finite, for len(a) >= 2. Without the sign bit, such a
// float64 has bits below those of +Inf. The last block overlaps the one before it.
TEXT ·allFiniteNEON(SB), NOSPLIT, $0-25
    MOVD a_base+0(FP), R0
    MOVD a_len+8(FP), R1
    MOVD $0xffe0000000000000, R4      // 2*bits(+Inf)
    VDUP R4, V4.D2
    ADD R1<<3, R0, R2
    SUB $16, R2
    FMOVQ (R2), F0                    // last block
    VADD V0.D2, V0.D2, V0.D2          // 2*bits, which drops the sign
    WORD $0x6ee03480                  // CMHI V0.2D, V4.2D, V0.2D     V0 = and of all masks
    SUBS $2, R1
    BLE allfinite64_neon_done

allfinite64_neon_loop2:
    FMOVQ.P 16(R0), F1
    VADD V1.D2, V1.D2, V1.D2
    WORD $0x6ee13481                  // CMHI V1.2D, V4.2D, V1.2D
    VAND V1.B16, V0.B16, V0.B16
    SUBS $2, R1
    BGT allfinite64_neon_loop2

allfinite64_neon_done:
    VMOV V0.D[0], R3
    VMOV V0.D[1], R4
    AND R4, R3, R3
    AND $1, R3, R3
    MOVB R3, ret+24(FP)
    RET

// func powNEON64(dst, src []float64, exp float64)
// Fused pow(x, p) = exp(p*ln(x)) for slices whose elements are all positive
// and finite (the dispatcher guarantees this, see posFinite64). The log core
// matches logNEON64; the exp core matches expNEON64 except y = p*ln(x) is
// clamped to [-746, 710] (past ln(MaxFloat64) and ln of the smallest
// subnormal) and the 2^k reconstruction is split into
// 2^(k>>1) * 2^(k-(k>>1)), so overflow goes to +Inf and underflow degrades
// gradually through subnormals to 0, matching math.Pow's result classes
// (see powAVX). Accuracy is bounded by the exp core's degree-5 polynomial
// (~3e-6 relative). 8 lanes per pass, then 2, then one at a time.
TEXT ·powNEON64(SB), NOSPLIT, $0-56
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD src_base+24(FP), R1
    MOVD $log64neon_expc<>(SB), R5    // exp-core constant table
    ADD $64, R5, R6                   // second VLD1 base (c5 = 1/120)

    CMP $8, R3
    BLT pow64_neon_rest

    // Wide loop, see POW64_LN8
    POW64_CONST8()
    MOVD exp+48(FP), R10
    VMOV R10, V31.D[1]                // p

pow64_neon_loop8:
    POW64_LN8()
    WORD $0x4fdf9840                  // FMUL V0.2D, V2.2D, V31.D[1]        y = p * ln(x)
    WORD $0x4fdf98e5                  // FMUL V5.2D, V7.2D, V31.D[1]
    WORD $0x4fdf998a                  // FMUL V10.2D, V12.2D, V31.D[1]
    WORD $0x4fdf9a2f                  // FMUL V15.2D, V17.2D, V31.D[1]
    POW64_EXP8()
    SUB $8, R3
    CMP $8, R3
    BGE pow64_neon_loop8
    CBZ R3, pow64_neon_done

pow64_neon_rest:
    FMOVD exp+48(FP), F12
    VDUP V12.D[0], V12.D2             // V12 = p

    // Pow clamp bounds: wider than Exp's +-709 because the split 2^k
    // reconstruction covers the full result range (see powAVX)
    MOVD $0x4086300000000000, R10
    VDUP R10, V13.D2                  // V13 = 710.0
    MOVD $0xC087500000000000, R10
    VDUP R10, V14.D2                  // V14 = -746.0

    // Log-core reduction constants (see logNEON64)
    MOVD $0x3FE6A09E00000000, R10
    VDUP R10, V16.D2                  // V16 = reduction offset
    MOVD $0xFFF0000000000000, R10
    VDUP R10, V17.D2                  // V17 = exponent mask
    MOVD $0x0010000000000000, R10
    VDUP R10, V18.D2                  // V18 = DBL_MIN
    MOVD $0x43F0000000000000, R10
    VDUP R10, V19.D2                  // V19 = 2^64
    MOVD $0xC050000000000000, R10
    VDUP R10, V20.D2                  // V20 = -64.0
    FMOVD $1.0, F21
    VDUP V21.D[0], V21.D2             // V21 = 1.0

    // fdlibm ln(2) hi/lo split and log2(e)
    MOVD $0x3FE62E42FEE00000, R10
    VDUP R10, V22.D2                  // V22 = ln2 hi
    MOVD $0x3DEA39EF35793C76, R10
    VDUP R10, V23.D2                  // V23 = ln2 lo
    MOVD $0x3FF71547652B82FE, R10
    VDUP R10, V24.D2                  // V24 = log2(e)

    // SLEEF xlog_u1 minimax coefficients c0..c6
    MOVD $0x3FC39C4F5407567E, R10
    VDUP R10, V25.D2                  // V25 = c0
    MOVD $0x3FC3872E67FE8E84, R10
    VDUP R10, V26.D2                  // V26 = c1
    MOVD $0x3FC747353A506035, R10
    VDUP R10, V27.D2                  // V27 = c2
    MOVD $0x3FCC71C0A65ECD8E, R10
    VDUP R10, V28.D2                  // V28 = c3
    MOVD $0x3FD249249A68A245, R10
    VDUP R10, V29.D2                  // V29 = c4
    MOVD $0x3FD99999998F92EA, R10
    VDUP R10, V30.D2                  // V30 = c5
    MOVD $0x3FE55555555557AE, R10
    VDUP R10, V31.D2                  // V31 = c6

    LSR $1, R3, R4
    CBZ R4, pow64_neon_scalar

pow64_neon_loop2:
    VLD1.P 16(R1), [V0.D2]            // V0 = x (positive finite)

    // --- log core (see logNEON64) ---
    WORD $0x6ee0e641                  // FCMGT V1.2D, V18.2D, V0.2D   mask: x < DBL_MIN
    WORD $0x6e73dc02                  // FMUL V2.2D, V0.2D, V19.2D    x * 2^64
    WORD $0x4ea11c23                  // MOV V3.16B, V1.16B
    WORD $0x6e601c43                  // BSL V3.16B, V2.16B, V0.16B   xs
    WORD $0x4e341c24                  // AND V4.16B, V1.16B, V20.16B  ebias
    WORD $0x6ef08465                  // SUB V5.2D, V3.2D, V16.2D     tmp
    WORD $0x4e311ca6                  // AND V6.16B, V5.16B, V17.16B
    WORD $0x6ee68466                  // SUB V6.2D, V3.2D, V6.2D      bits(m)
    WORD $0x4f4c04a5                  // SSHR V5.2D, V5.2D, #52       e (int64)
    WORD $0x4e61d8a5                  // SCVTF V5.2D, V5.2D           e as float64
    WORD $0x4e64d4a5                  // FADD V5.2D, V5.2D, V4.2D     e += ebias
    WORD $0x4ef5d4c7                  // FSUB V7.2D, V6.2D, V21.2D    m - 1
    WORD $0x4e75d4c6                  // FADD V6.2D, V6.2D, V21.2D    m + 1
    WORD $0x6e66fce7                  // FDIV V7.2D, V7.2D, V6.2D     s
    WORD $0x6e67dce6                  // FMUL V6.2D, V7.2D, V7.2D     t
    WORD $0x4eb91f28                  // MOV V8.16B, V25.16B          acc = c0
    WORD $0x4eba1f49                  // MOV V9.16B, V26.16B
    WORD $0x4e66cd09                  // FMLA V9.2D, V8.2D, V6.2D     c1 + acc*t
    WORD $0x4ebb1f68                  // MOV V8.16B, V27.16B
    WORD $0x4e66cd28                  // FMLA V8.2D, V9.2D, V6.2D     c2 + acc*t
    WORD $0x4ebc1f89                  // MOV V9.16B, V28.16B
    WORD $0x4e66cd09                  // FMLA V9.2D, V8.2D, V6.2D     c3 + acc*t
    WORD $0x4ebd1fa8                  // MOV V8.16B, V29.16B
    WORD $0x4e66cd28                  // FMLA V8.2D, V9.2D, V6.2D     c4 + acc*t
    WORD $0x4ebe1fc9                  // MOV V9.16B, V30.16B
    WORD $0x4e66cd09                  // FMLA V9.2D, V8.2D, V6.2D     c5 + acc*t
    WORD $0x4ebf1fe8                  // MOV V8.16B, V31.16B
    WORD $0x4e66cd28                  // FMLA V8.2D, V9.2D, V6.2D     P(t)
    WORD $0x6e66dcea                  // FMUL V10.2D, V7.2D, V6.2D    s*t
    WORD $0x4e67d4eb                  // FADD V11.2D, V7.2D, V7.2D    2s
    WORD $0x4e68cd4b                  // FMLA V11.2D, V10.2D, V8.2D   lnm

    // ln(x) = e*ln2hi + (e*ln2lo + lnm)
    WORD $0x6e77dcaa                  // FMUL V10.2D, V5.2D, V23.2D   e * ln2lo
    WORD $0x4e6bd54a                  // FADD V10.2D, V10.2D, V11.2D  + lnm
    WORD $0x4e76ccaa                  // FMLA V10.2D, V5.2D, V22.2D   += e * ln2hi

    // y = p*ln(x), clamped to [-746, 710]
    WORD $0x6e6cdd40                  // FMUL V0.2D, V10.2D, V12.2D   y
    WORD $0x4eedf400                  // FMIN V0.2D, V0.2D, V13.2D
    WORD $0x4e6ef400                  // FMAX V0.2D, V0.2D, V14.2D

    // --- exp core (see expNEON64); constants from the table ---
    VLD1 (R5), [V1.D2, V2.D2, V3.D2, V4.D2] // ln2, 0.5, 1/6, 1/24
    VLD1 (R6), [V5.D2]                      // 1/120
    WORD $0x6e78dc07                  // FMUL V7.2D, V0.2D, V24.2D    y * log2e
    WORD $0x4e6188e7                  // FRINTN V7.2D, V7.2D          k
    WORD $0x6e61dce8                  // FMUL V8.2D, V7.2D, V1.2D     k * ln2
    WORD $0x4ee8d408                  // FSUB V8.2D, V0.2D, V8.2D     r
    WORD $0x6e65dd09                  // FMUL V9.2D, V8.2D, V5.2D     r * c5
    WORD $0x4e64d529                  // FADD V9.2D, V9.2D, V4.2D     + 1/24
    WORD $0x6e68dd29                  // FMUL V9.2D, V9.2D, V8.2D
    WORD $0x4e63d529                  // FADD V9.2D, V9.2D, V3.2D     + 1/6
    WORD $0x6e68dd29                  // FMUL V9.2D, V9.2D, V8.2D
    WORD $0x4e62d529                  // FADD V9.2D, V9.2D, V2.2D     + 0.5
    WORD $0x6e68dd29                  // FMUL V9.2D, V9.2D, V8.2D
    WORD $0x4e75d529                  // FADD V9.2D, V9.2D, V21.2D    + 1
    WORD $0x6e68dd29                  // FMUL V9.2D, V9.2D, V8.2D
    WORD $0x4e75d529                  // FADD V9.2D, V9.2D, V21.2D    exp(r)
    // Split 2^k reconstruction: k reaches past the biased exponent range
    // (down to -1076), so build 2^(k>>1) and 2^(k-(k>>1)) separately; the
    // double multiply overflows to +Inf / underflows through subnormals to
    // 0 exactly where math.Pow does.
    WORD $0x4ee1b8e7                  // FCVTZS V7.2D, V7.2D          int(k)
    WORD $0x4f7f04e8                  // SSHR V8.2D, V7.2D, #1        k1 = k >> 1
    WORD $0x6ee884e7                  // SUB V7.2D, V7.2D, V8.2D      k2 = k - k1
    WORD $0x4f745508                  // SHL V8.2D, V8.2D, #52
    WORD $0x4ef58508                  // ADD V8.2D, V8.2D, V21.2D     2^k1 bits
    WORD $0x6e68dd29                  // FMUL V9.2D, V9.2D, V8.2D     exp(r) * 2^k1
    WORD $0x4f7454e7                  // SHL V7.2D, V7.2D, #52
    WORD $0x4ef584e7                  // ADD V7.2D, V7.2D, V21.2D     2^k2 bits
    WORD $0x6e67dd29                  // FMUL V9.2D, V9.2D, V7.2D     * 2^k2 = exp(y)

    VST1.P [V9.D2], 16(R0)
    SUB $1, R4
    CBNZ R4, pow64_neon_loop2

pow64_neon_scalar:
    AND $1, R3
    CBZ R3, pow64_neon_done

pow64_neon_scalar_loop:
    MOVD (R1), R7                     // bits(x)
    FMOVD (R1), F0

    // log core, scalar (x positive finite; see logNEON64 tail)
    MOVD $0, R9
    MOVD $0x0010000000000000, R8
    CMP R8, R7
    BGE pow64_neon_scalar_normal
    MOVD $0x43F0000000000000, R10
    FMOVD R10, F2
    FMULD F2, F0, F0
    FMOVD F0, R7
    MOVD $-64, R9

pow64_neon_scalar_normal:
    MOVD $0x3FE6A09E00000000, R8
    SUB R8, R7, R10                   // tmp
    ASR $52, R10, R11                 // e
    ADD R9, R11, R11
    MOVD $0xFFF0000000000000, R8
    AND R8, R10, R10
    SUB R10, R7, R7                   // bits(m)
    FMOVD R7, F1                      // m
    SCVTFD R11, F2                    // e

    FSUBD F21, F1, F3                 // m - 1
    FADDD F21, F1, F4                 // m + 1
    FDIVD F4, F3, F3                  // s
    FMULD F3, F3, F4                  // t
    FMADDD F4, F26, F25, F5           // c1 + c0*t
    FMADDD F4, F27, F5, F5
    FMADDD F4, F28, F5, F5
    FMADDD F4, F29, F5, F5
    FMADDD F4, F30, F5, F5
    FMADDD F4, F31, F5, F5            // P(t)
    FMULD F4, F3, F4                  // s*t
    FADDD F3, F3, F3                  // 2s
    FMADDD F5, F3, F4, F3             // lnm
    FMULD F23, F2, F4                 // e * ln2lo
    FADDD F3, F4, F4                  // + lnm
    FMADDD F22, F4, F2, F4            // += e * ln2hi -> ln(x)

    // y = p*ln(x), clamped to [-746, 710]
    FMULD F12, F4, F0
    FMIND F13, F0, F0
    FMAXD F14, F0, F0

    // exp core, scalar (see expNEON64 tail; F24 = log2e, F21 = 1.0)
    FMULD F24, F0, F1
    FRINTND F1, F2                    // k
    MOVD $0x3FE62E42FEFA39EF, R8      // ln(2)
    FMOVD R8, F3
    FMULD F3, F2, F3
    FSUBD F3, F0, F0                  // r
    MOVD $0x3F81111111111111, R8      // 1/120
    FMOVD R8, F4
    FMULD F0, F4, F4
    MOVD $0x3FA5555555555555, R8      // 1/24
    FMOVD R8, F5
    FADDD F5, F4, F4
    FMULD F0, F4, F4
    MOVD $0x3FC5555555555555, R8      // 1/6
    FMOVD R8, F5
    FADDD F5, F4, F4
    FMULD F0, F4, F4
    FMOVD $0.5, F5
    FADDD F5, F4, F4
    FMULD F0, F4, F4
    FADDD F21, F4, F4
    FMULD F0, F4, F4
    FADDD F21, F4, F4                 // exp(r)
    // Split 2^k reconstruction (see the vector body)
    FCVTZSD F2, R8                    // k
    ASR $1, R8, R10                   // k1 = k >> 1
    SUB R10, R8, R8                   // k2 = k - k1
    MOVD $0x3FF0000000000000, R11
    LSL $52, R10, R10
    ADD R11, R10, R10
    FMOVD R10, F5
    FMULD F5, F4, F4                  // exp(r) * 2^k1
    LSL $52, R8, R8
    ADD R11, R8, R8
    FMOVD R8, F5
    FMULD F5, F4, F4                  // * 2^k2 = exp(y)
    FMOVD F4, (R0)
    ADD $8, R1
    ADD $8, R0
    SUB $1, R3
    CBNZ R3, pow64_neon_scalar_loop

pow64_neon_done:
    RET

// func powElemNEON64(dst, base, exp []float64)
// Elementwise pow(base[i], exp[i]) = exp(exp[i]*ln(base[i])). Same cores and
// preconditions as powNEON64 (all bases positive finite, all exponents
// finite), with the exponent loaded per lane instead of broadcast. 8 lanes per
// pass, then 2, then one at a time.
TEXT ·powElemNEON64(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD base_base+24(FP), R1
    MOVD exp_base+48(FP), R2
    MOVD $log64neon_expc<>(SB), R5    // exp-core constant table
    ADD $64, R5, R6                   // second VLD1 base (c5 = 1/120)

    CMP $8, R3
    BLT powelem64_neon_rest

    // Wide loop, see POW64_LN8
    POW64_CONST8()

powelem64_neon_loop8:
    POW64_LN8()
    FMOVQ.P 16(R2), F3                // exponents (finite)
    FMOVQ.P 16(R2), F8
    FMOVQ.P 16(R2), F13
    FMOVQ.P 16(R2), F18
    WORD $0x6e63dc40                  // FMUL V0.2D, V2.2D, V3.2D           y = exp[i] * ln(base[i])
    WORD $0x6e68dce5                  // FMUL V5.2D, V7.2D, V8.2D
    WORD $0x6e6ddd8a                  // FMUL V10.2D, V12.2D, V13.2D
    WORD $0x6e72de2f                  // FMUL V15.2D, V17.2D, V18.2D
    POW64_EXP8()
    SUB $8, R3
    CMP $8, R3
    BGE powelem64_neon_loop8
    CBZ R3, powelem64_neon_done

powelem64_neon_rest:
    // Pow clamp bounds: wider than Exp's +-709 because the split 2^k
    // reconstruction covers the full result range (see powAVX)
    MOVD $0x4086300000000000, R10
    VDUP R10, V13.D2                  // V13 = 710.0
    MOVD $0xC087500000000000, R10
    VDUP R10, V14.D2                  // V14 = -746.0

    // Log-core reduction constants (see logNEON64)
    MOVD $0x3FE6A09E00000000, R10
    VDUP R10, V16.D2                  // V16 = reduction offset
    MOVD $0xFFF0000000000000, R10
    VDUP R10, V17.D2                  // V17 = exponent mask
    MOVD $0x0010000000000000, R10
    VDUP R10, V18.D2                  // V18 = DBL_MIN
    MOVD $0x43F0000000000000, R10
    VDUP R10, V19.D2                  // V19 = 2^64
    MOVD $0xC050000000000000, R10
    VDUP R10, V20.D2                  // V20 = -64.0
    FMOVD $1.0, F21
    VDUP V21.D[0], V21.D2             // V21 = 1.0

    // fdlibm ln(2) hi/lo split and log2(e)
    MOVD $0x3FE62E42FEE00000, R10
    VDUP R10, V22.D2                  // V22 = ln2 hi
    MOVD $0x3DEA39EF35793C76, R10
    VDUP R10, V23.D2                  // V23 = ln2 lo
    MOVD $0x3FF71547652B82FE, R10
    VDUP R10, V24.D2                  // V24 = log2(e)

    // SLEEF xlog_u1 minimax coefficients c0..c6
    MOVD $0x3FC39C4F5407567E, R10
    VDUP R10, V25.D2                  // V25 = c0
    MOVD $0x3FC3872E67FE8E84, R10
    VDUP R10, V26.D2                  // V26 = c1
    MOVD $0x3FC747353A506035, R10
    VDUP R10, V27.D2                  // V27 = c2
    MOVD $0x3FCC71C0A65ECD8E, R10
    VDUP R10, V28.D2                  // V28 = c3
    MOVD $0x3FD249249A68A245, R10
    VDUP R10, V29.D2                  // V29 = c4
    MOVD $0x3FD99999998F92EA, R10
    VDUP R10, V30.D2                  // V30 = c5
    MOVD $0x3FE55555555557AE, R10
    VDUP R10, V31.D2                  // V31 = c6

    LSR $1, R3, R4
    CBZ R4, powelem64_neon_scalar

powelem64_neon_loop2:
    VLD1.P 16(R1), [V0.D2]            // V0 = base (positive finite)

    // --- log core (see logNEON64) ---
    WORD $0x6ee0e641                  // FCMGT V1.2D, V18.2D, V0.2D   mask: x < DBL_MIN
    WORD $0x6e73dc02                  // FMUL V2.2D, V0.2D, V19.2D    x * 2^64
    WORD $0x4ea11c23                  // MOV V3.16B, V1.16B
    WORD $0x6e601c43                  // BSL V3.16B, V2.16B, V0.16B   xs
    WORD $0x4e341c24                  // AND V4.16B, V1.16B, V20.16B  ebias
    WORD $0x6ef08465                  // SUB V5.2D, V3.2D, V16.2D     tmp
    WORD $0x4e311ca6                  // AND V6.16B, V5.16B, V17.16B
    WORD $0x6ee68466                  // SUB V6.2D, V3.2D, V6.2D      bits(m)
    WORD $0x4f4c04a5                  // SSHR V5.2D, V5.2D, #52       e (int64)
    WORD $0x4e61d8a5                  // SCVTF V5.2D, V5.2D           e as float64
    WORD $0x4e64d4a5                  // FADD V5.2D, V5.2D, V4.2D     e += ebias
    WORD $0x4ef5d4c7                  // FSUB V7.2D, V6.2D, V21.2D    m - 1
    WORD $0x4e75d4c6                  // FADD V6.2D, V6.2D, V21.2D    m + 1
    WORD $0x6e66fce7                  // FDIV V7.2D, V7.2D, V6.2D     s
    WORD $0x6e67dce6                  // FMUL V6.2D, V7.2D, V7.2D     t
    WORD $0x4eb91f28                  // MOV V8.16B, V25.16B          acc = c0
    WORD $0x4eba1f49                  // MOV V9.16B, V26.16B
    WORD $0x4e66cd09                  // FMLA V9.2D, V8.2D, V6.2D     c1 + acc*t
    WORD $0x4ebb1f68                  // MOV V8.16B, V27.16B
    WORD $0x4e66cd28                  // FMLA V8.2D, V9.2D, V6.2D     c2 + acc*t
    WORD $0x4ebc1f89                  // MOV V9.16B, V28.16B
    WORD $0x4e66cd09                  // FMLA V9.2D, V8.2D, V6.2D     c3 + acc*t
    WORD $0x4ebd1fa8                  // MOV V8.16B, V29.16B
    WORD $0x4e66cd28                  // FMLA V8.2D, V9.2D, V6.2D     c4 + acc*t
    WORD $0x4ebe1fc9                  // MOV V9.16B, V30.16B
    WORD $0x4e66cd09                  // FMLA V9.2D, V8.2D, V6.2D     c5 + acc*t
    WORD $0x4ebf1fe8                  // MOV V8.16B, V31.16B
    WORD $0x4e66cd28                  // FMLA V8.2D, V9.2D, V6.2D     P(t)
    WORD $0x6e66dcea                  // FMUL V10.2D, V7.2D, V6.2D    s*t
    WORD $0x4e67d4eb                  // FADD V11.2D, V7.2D, V7.2D    2s
    WORD $0x4e68cd4b                  // FMLA V11.2D, V10.2D, V8.2D   lnm

    // ln(base) = e*ln2hi + (e*ln2lo + lnm); the exponent load is issued
    // first so it overlaps the dependent FMUL/FADD/FMLA chain
    VLD1.P 16(R2), [V12.D2]           // V12 = exponents (finite)
    WORD $0x6e77dcaa                  // FMUL V10.2D, V5.2D, V23.2D   e * ln2lo
    WORD $0x4e6bd54a                  // FADD V10.2D, V10.2D, V11.2D  + lnm
    WORD $0x4e76ccaa                  // FMLA V10.2D, V5.2D, V22.2D   += e * ln2hi

    // y = exp[i]*ln(base[i]), clamped to [-746, 710]
    WORD $0x6e6cdd40                  // FMUL V0.2D, V10.2D, V12.2D   y
    WORD $0x4eedf400                  // FMIN V0.2D, V0.2D, V13.2D
    WORD $0x4e6ef400                  // FMAX V0.2D, V0.2D, V14.2D

    // --- exp core (see expNEON64); constants from the table ---
    VLD1 (R5), [V1.D2, V2.D2, V3.D2, V4.D2] // ln2, 0.5, 1/6, 1/24
    VLD1 (R6), [V5.D2]                      // 1/120
    WORD $0x6e78dc07                  // FMUL V7.2D, V0.2D, V24.2D    y * log2e
    WORD $0x4e6188e7                  // FRINTN V7.2D, V7.2D          k
    WORD $0x6e61dce8                  // FMUL V8.2D, V7.2D, V1.2D     k * ln2
    WORD $0x4ee8d408                  // FSUB V8.2D, V0.2D, V8.2D     r
    WORD $0x6e65dd09                  // FMUL V9.2D, V8.2D, V5.2D     r * c5
    WORD $0x4e64d529                  // FADD V9.2D, V9.2D, V4.2D     + 1/24
    WORD $0x6e68dd29                  // FMUL V9.2D, V9.2D, V8.2D
    WORD $0x4e63d529                  // FADD V9.2D, V9.2D, V3.2D     + 1/6
    WORD $0x6e68dd29                  // FMUL V9.2D, V9.2D, V8.2D
    WORD $0x4e62d529                  // FADD V9.2D, V9.2D, V2.2D     + 0.5
    WORD $0x6e68dd29                  // FMUL V9.2D, V9.2D, V8.2D
    WORD $0x4e75d529                  // FADD V9.2D, V9.2D, V21.2D    + 1
    WORD $0x6e68dd29                  // FMUL V9.2D, V9.2D, V8.2D
    WORD $0x4e75d529                  // FADD V9.2D, V9.2D, V21.2D    exp(r)
    // Split 2^k reconstruction: k reaches past the biased exponent range
    // (down to -1076), so build 2^(k>>1) and 2^(k-(k>>1)) separately; the
    // double multiply overflows to +Inf / underflows through subnormals to
    // 0 exactly where math.Pow does.
    WORD $0x4ee1b8e7                  // FCVTZS V7.2D, V7.2D          int(k)
    WORD $0x4f7f04e8                  // SSHR V8.2D, V7.2D, #1        k1 = k >> 1
    WORD $0x6ee884e7                  // SUB V7.2D, V7.2D, V8.2D      k2 = k - k1
    WORD $0x4f745508                  // SHL V8.2D, V8.2D, #52
    WORD $0x4ef58508                  // ADD V8.2D, V8.2D, V21.2D     2^k1 bits
    WORD $0x6e68dd29                  // FMUL V9.2D, V9.2D, V8.2D     exp(r) * 2^k1
    WORD $0x4f7454e7                  // SHL V7.2D, V7.2D, #52
    WORD $0x4ef584e7                  // ADD V7.2D, V7.2D, V21.2D     2^k2 bits
    WORD $0x6e67dd29                  // FMUL V9.2D, V9.2D, V7.2D     * 2^k2 = exp(y)

    VST1.P [V9.D2], 16(R0)
    SUB $1, R4
    CBNZ R4, powelem64_neon_loop2

powelem64_neon_scalar:
    AND $1, R3
    CBZ R3, powelem64_neon_done

powelem64_neon_scalar_loop:
    MOVD (R1), R7                     // bits(base)
    FMOVD (R1), F0

    // log core, scalar (base positive finite; see logNEON64 tail)
    MOVD $0, R9
    MOVD $0x0010000000000000, R8
    CMP R8, R7
    BGE powelem64_neon_scalar_normal
    MOVD $0x43F0000000000000, R10
    FMOVD R10, F2
    FMULD F2, F0, F0
    FMOVD F0, R7
    MOVD $-64, R9

powelem64_neon_scalar_normal:
    MOVD $0x3FE6A09E00000000, R8
    SUB R8, R7, R10                   // tmp
    ASR $52, R10, R11                 // e
    ADD R9, R11, R11
    MOVD $0xFFF0000000000000, R8
    AND R8, R10, R10
    SUB R10, R7, R7                   // bits(m)
    FMOVD R7, F1                      // m
    SCVTFD R11, F2                    // e

    FSUBD F21, F1, F3                 // m - 1
    FADDD F21, F1, F4                 // m + 1
    FDIVD F4, F3, F3                  // s
    FMULD F3, F3, F4                  // t
    FMADDD F4, F26, F25, F5           // c1 + c0*t
    FMADDD F4, F27, F5, F5
    FMADDD F4, F28, F5, F5
    FMADDD F4, F29, F5, F5
    FMADDD F4, F30, F5, F5
    FMADDD F4, F31, F5, F5            // P(t)
    FMULD F4, F3, F4                  // s*t
    FADDD F3, F3, F3                  // 2s
    FMADDD F5, F3, F4, F3             // lnm
    FMULD F23, F2, F4                 // e * ln2lo
    FADDD F3, F4, F4                  // + lnm
    FMADDD F22, F4, F2, F4            // += e * ln2hi -> ln(base)

    // y = exp[i]*ln(base[i]), clamped to [-746, 710]
    FMOVD (R2), F12                   // p
    FMULD F12, F4, F0
    FMIND F13, F0, F0
    FMAXD F14, F0, F0

    // exp core, scalar (see expNEON64 tail; F24 = log2e, F21 = 1.0)
    FMULD F24, F0, F1
    FRINTND F1, F2                    // k
    MOVD $0x3FE62E42FEFA39EF, R8      // ln(2)
    FMOVD R8, F3
    FMULD F3, F2, F3
    FSUBD F3, F0, F0                  // r
    MOVD $0x3F81111111111111, R8      // 1/120
    FMOVD R8, F4
    FMULD F0, F4, F4
    MOVD $0x3FA5555555555555, R8      // 1/24
    FMOVD R8, F5
    FADDD F5, F4, F4
    FMULD F0, F4, F4
    MOVD $0x3FC5555555555555, R8      // 1/6
    FMOVD R8, F5
    FADDD F5, F4, F4
    FMULD F0, F4, F4
    FMOVD $0.5, F5
    FADDD F5, F4, F4
    FMULD F0, F4, F4
    FADDD F21, F4, F4
    FMULD F0, F4, F4
    FADDD F21, F4, F4                 // exp(r)
    // Split 2^k reconstruction (see the vector body)
    FCVTZSD F2, R8                    // k
    ASR $1, R8, R10                   // k1 = k >> 1
    SUB R10, R8, R8                   // k2 = k - k1
    MOVD $0x3FF0000000000000, R11
    LSL $52, R10, R10
    ADD R11, R10, R10
    FMOVD R10, F5
    FMULD F5, F4, F4                  // exp(r) * 2^k1
    LSL $52, R8, R8
    ADD R11, R8, R8
    FMOVD R8, F5
    FMULD F5, F4, F4                  // * 2^k2 = exp(y)
    FMOVD F4, (R0)
    ADD $8, R1
    ADD $8, R2
    ADD $8, R0
    SUB $1, R3
    CBNZ R3, powelem64_neon_scalar_loop

powelem64_neon_done:
    RET

// func butterflyComplexNEON(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm []float64)
// Computes FFT butterfly with twiddle factor multiply using split arrays, the
// float64 counterpart of f32's butterflyComplexNEON: 2 float64 lanes (.2D) per
// vector register instead of 4 float32 (.4S), so the 16-byte stride is identical
// while the loop counter halves.
//   temp_re = lower_re[i]*tw_re[i] - lower_im[i]*tw_im[i]
//   temp_im = lower_re[i]*tw_im[i] + lower_im[i]*tw_re[i]
//   upper_re[i], lower_re[i] = upper_re[i]+temp_re, upper_re[i]-temp_re
//   upper_im[i], lower_im[i] = upper_im[i]+temp_im, upper_im[i]-temp_im
// Frame: upperRe(24) + upperIm(24) + lowerRe(24) + lowerIm(24) + twRe(24) + twIm(24) = 144 bytes
TEXT ·butterflyComplexNEON(SB), NOSPLIT, $0-144
    MOVD upperRe_base+0(FP), R0      // R0 = upperRe pointer
    MOVD upperRe_len+8(FP), R3       // R3 = length
    MOVD upperIm_base+24(FP), R1     // R1 = upperIm pointer
    MOVD lowerRe_base+48(FP), R4     // R4 = lowerRe pointer
    MOVD lowerIm_base+72(FP), R5     // R5 = lowerIm pointer
    MOVD twRe_base+96(FP), R6        // R6 = twRe pointer
    MOVD twIm_base+120(FP), R7       // R7 = twIm pointer

    // Process 2 float64 per iteration
    LSR $1, R3, R8
    CBZ R8, butterfly_neon_scalar

butterfly_neon_loop2:
    // Load inputs
    VLD1.P 16(R0), [V0.D2]           // V0 = upperRe[0:2]
    VLD1.P 16(R1), [V1.D2]           // V1 = upperIm[0:2]
    VLD1.P 16(R4), [V2.D2]           // V2 = lowerRe[0:2]
    VLD1.P 16(R5), [V3.D2]           // V3 = lowerIm[0:2]
    VLD1.P 16(R6), [V4.D2]           // V4 = twRe[0:2]
    VLD1.P 16(R7), [V5.D2]           // V5 = twIm[0:2]

    // tempRe = lowerRe*twRe - lowerIm*twIm
    WORD $0x6E64DC46                  // FMUL V6.2D, V2.2D, V4.2D  (lowerRe * twRe)
    WORD $0x4EE5CC66                  // FMLS V6.2D, V3.2D, V5.2D  (V6 -= lowerIm * twIm)

    // tempIm = lowerRe*twIm + lowerIm*twRe
    WORD $0x6E65DC47                  // FMUL V7.2D, V2.2D, V5.2D  (lowerRe * twIm)
    WORD $0x4E64CC67                  // FMLA V7.2D, V3.2D, V4.2D  (V7 += lowerIm * twRe)

    // new upperRe = upperRe + tempRe, new lowerRe = upperRe - tempRe
    WORD $0x4E66D408                  // FADD V8.2D, V0.2D, V6.2D  (upperRe + tempRe)
    WORD $0x4EE6D40A                  // FSUB V10.2D, V0.2D, V6.2D (upperRe - tempRe)

    // new upperIm = upperIm + tempIm, new lowerIm = upperIm - tempIm
    WORD $0x4E67D429                  // FADD V9.2D, V1.2D, V7.2D  (upperIm + tempIm)
    WORD $0x4EE7D42B                  // FSUB V11.2D, V1.2D, V7.2D (upperIm - tempIm)

    // Store results (need to rewind pointers since we post-incremented during load)
    SUB $16, R0
    SUB $16, R1
    SUB $16, R4
    SUB $16, R5
    VST1.P [V8.D2], 16(R0)           // Store new upperRe
    VST1.P [V9.D2], 16(R1)           // Store new upperIm
    VST1.P [V10.D2], 16(R4)          // Store new lowerRe
    VST1.P [V11.D2], 16(R5)          // Store new lowerIm

    SUB $1, R8
    CBNZ R8, butterfly_neon_loop2

butterfly_neon_scalar:
    AND $1, R3
    CBZ R3, butterfly_neon_done

butterfly_neon_scalar_loop:
    // Load scalar values
    FMOVD (R0), F0                   // F0 = upperRe
    FMOVD (R1), F1                   // F1 = upperIm
    FMOVD (R4), F2                   // F2 = lowerRe
    FMOVD (R5), F3                   // F3 = lowerIm
    FMOVD (R6), F4                   // F4 = twRe
    FMOVD (R7), F5                   // F5 = twIm

    // tempRe = lowerRe*twRe - lowerIm*twIm
    FMULD F2, F4, F6                 // F6 = lowerRe * twRe
    FMULD F3, F5, F7                 // F7 = lowerIm * twIm
    FSUBD F7, F6, F6                 // F6 = tempRe (F6 - F7)

    // tempIm = lowerRe*twIm + lowerIm*twRe
    FMULD F2, F5, F7                 // F7 = lowerRe * twIm
    FMULD F3, F4, F8                 // F8 = lowerIm * twRe
    FADDD F7, F8, F7                 // F7 = tempIm

    // Butterfly: upper' = upper + temp, lower' = upper - temp
    FADDD F0, F6, F8                 // F8 = new upperRe
    FSUBD F6, F0, F9                 // F9 = new lowerRe (F0 - F6)
    FADDD F1, F7, F10                // F10 = new upperIm
    FSUBD F7, F1, F11                // F11 = new lowerIm (F1 - F7)

    // Store results
    FMOVD F8, (R0)
    FMOVD F10, (R1)
    FMOVD F9, (R4)
    FMOVD F11, (R5)

    ADD $8, R0
    ADD $8, R1
    ADD $8, R4
    ADD $8, R5
    ADD $8, R6
    ADD $8, R7
    SUB $1, R3
    CBNZ R3, butterfly_neon_scalar_loop

butterfly_neon_done:
    RET

// func butterflyComplexStageNEON(re, im []float64, span, blocks int, twRe, twIm []float64)
// One complete radix-2 decimation-in-time stage, in place over split-complex
// float64. For every block k in steps of 2*span and every j in [0, span), the
// butterfly at (k+j, k+span+j) with twiddle tw[j]. The arithmetic is exactly
// butterflyComplexStage64Go's: four separately rounded products (FMUL, never
// FMLA/FMLS), temp_re = lr*tr - li*ti, temp_im = lr*ti + li*tr, then upper+temp
// and upper-temp, in the vector body and in the scalar tail alike. Every path
// (this kernel, the AVX and SSE2 kernels and the Go fallback) therefore produces
// the same bits, NaN bit patterns aside. This is NOT the arithmetic of
// butterflyComplexNEON, which still fuses, so a stage and a per-block loop
// through that kernel can differ in the last bit.
//
// Two vectorization axes, picked by span. span >= 2 vectorizes across j, where
// the twiddles and both halves of a block are contiguous, and the block loop is
// folded into the kernel so short runs no longer pay a call each. span == 1
// cannot fill a .2D vector along j at all (there is exactly one butterfly per
// block), so it vectorizes across blocks: UZP1/UZP2 split two interleaved [u,l]
// pairs into an upper and a lower vector, and ZIP1/ZIP2 put them back.
//
// Registers, span >= 2 path: R0/R1 re+im block bases, R2/R3 twiddle bases,
// R4 span, R5 blocks, R6/R7 upper pointers, R8 span/2 and R9 span&1 (both
// invariant across the block loop, so both are hoisted above it), R19/R20
// lower pointers, R21/R22 twiddle pointers, R23 inner counter, R24 span bytes,
// R25 block bytes. The span == 1 path uses R0/R1 as the running re+im cursors,
// R6/R7 as the second block's addresses, V12/V13 as the splat twiddle and R23
// as the block-pair counter; it never writes R8, R9, R19-R22, R24 or R25. The
// unfused products need two extra scratch vectors: V12/V13 in the span >= 2 body
// (free there), V16/V17 in the span == 1 body (V12/V13 hold the twiddle).
// Frame: re(24)+im(24)+span(8)+blocks(8)+twRe(24)+twIm(24) = 112 bytes.
TEXT ·butterflyComplexStageNEON(SB), NOSPLIT, $0-112
    MOVD re_base+0(FP), R0           // R0 = re block base
    MOVD im_base+24(FP), R1          // R1 = im block base
    MOVD span+48(FP), R4             // R4 = span
    MOVD blocks+56(FP), R5           // R5 = block count
    MOVD twRe_base+64(FP), R2        // R2 = twRe base
    MOVD twIm_base+88(FP), R3        // R3 = twIm base

    CBZ  R5, bfstage_neon_done
    CMP  $1, R4
    BEQ  bfstage_neon_span1

    // ----------------------------------------------------------------------
    // span >= 2: vectorize across j, two lanes per iteration, scalar tail when
    // span is odd. Pointers are reset from the block bases on every block.
    // ----------------------------------------------------------------------
    LSL  $3, R4, R24                 // R24 = span*8 = upper->lower byte offset
    LSL  $4, R4, R25                 // R25 = span*16 = block stride in bytes
    LSR  $1, R4, R8                  // R8 = span/2 = vector iterations per block
    AND  $1, R4, R9                  // R9 = span&1, the odd-span scalar butterfly

bfstage_neon_block:
    MOVD R0, R6                      // R6 = upper re
    MOVD R1, R7                      // R7 = upper im
    ADD  R24, R0, R19                // R19 = lower re
    ADD  R24, R1, R20                // R20 = lower im
    MOVD R2, R21                     // R21 = twRe
    MOVD R3, R22                     // R22 = twIm
    MOVD R8, R23                     // R23 = working copy of the vector count
    CBZ  R23, bfstage_neon_tail_pre

bfstage_neon_vec:
    VLD1   (R19), [V2.D2]            // V2 = lowerRe[j:j+2]
    VLD1   (R20), [V3.D2]            // V3 = lowerIm[j:j+2]
    VLD1.P 16(R21), [V4.D2]          // V4 = twRe[j:j+2]
    VLD1.P 16(R22), [V5.D2]          // V5 = twIm[j:j+2]
    VLD1   (R6), [V0.D2]             // V0 = upperRe[j:j+2]
    VLD1   (R7), [V1.D2]             // V1 = upperIm[j:j+2]

    // tempRe = lowerRe*twRe - lowerIm*twIm
    WORD $0x6E64DC46                 // FMUL V6.2D, V2.2D, V4.2D
    WORD $0x6E65DC6C                 // FMUL V12.2D, V3.2D, V5.2D
    WORD $0x4EECD4C6                 // FSUB V6.2D, V6.2D, V12.2D

    // tempIm = lowerRe*twIm + lowerIm*twRe
    WORD $0x6E65DC47                 // FMUL V7.2D, V2.2D, V5.2D
    WORD $0x6E64DC6D                 // FMUL V13.2D, V3.2D, V4.2D
    WORD $0x4E6DD4E7                 // FADD V7.2D, V7.2D, V13.2D

    WORD $0x4E66D408                 // FADD V8.2D, V0.2D, V6.2D  (new upperRe)
    WORD $0x4EE6D40A                 // FSUB V10.2D, V0.2D, V6.2D (new lowerRe)
    WORD $0x4E67D429                 // FADD V9.2D, V1.2D, V7.2D  (new upperIm)
    WORD $0x4EE7D42B                 // FSUB V11.2D, V1.2D, V7.2D (new lowerIm)

    VST1.P [V8.D2], 16(R6)
    VST1.P [V9.D2], 16(R7)
    VST1.P [V10.D2], 16(R19)
    VST1.P [V11.D2], 16(R20)

    SUB  $1, R23
    CBNZ R23, bfstage_neon_vec

bfstage_neon_tail_pre:
    CBZ  R9, bfstage_neon_next       // even span: no scalar butterfly left

    FMOVD (R19), F2                  // lowerRe
    FMOVD (R20), F3                  // lowerIm
    FMOVD (R21), F4                  // twRe
    FMOVD (R22), F5                  // twIm
    FMULD F2, F4, F6
    FMULD F3, F5, F7
    FSUBD F7, F6, F6                 // F6 = tempRe
    FMULD F2, F5, F7
    FMULD F3, F4, F8
    FADDD F7, F8, F7                 // F7 = tempIm
    FMOVD (R6), F0                   // upperRe
    FMOVD (R7), F1                   // upperIm
    FADDD F0, F6, F8
    FSUBD F6, F0, F9
    FADDD F1, F7, F10
    FSUBD F7, F1, F11
    FMOVD F8, (R6)
    FMOVD F10, (R7)
    FMOVD F9, (R19)
    FMOVD F11, (R20)

bfstage_neon_next:
    ADD  R25, R0, R0
    ADD  R25, R1, R1
    SUB  $1, R5
    CBNZ R5, bfstage_neon_block
    RET

    // ----------------------------------------------------------------------
    // span == 1: every block is one [u, l] pair, so re/im are fully
    // interleaved. Take 2 blocks (4 float64) per iteration, UZP1/UZP2 to
    // separate the uppers from the lowers, ZIP1/ZIP2 to re-interleave on the
    // way out. The twiddle is the single tw[0], splatted once.
    //
    // The loop body's four loads, the two ADDs that address them, and its four
    // stores could be two multi-register loads and two multi-register stores
    // instead (VLD1 (R0), [V0.D2, V1.D2] and VST1.P [V0.D2, V1.D2], 32(R0)),
    // dropping 6 of its instructions. Measured on a Cortex-A76, on the earlier
    // fused 28 instruction body, over span 1 of a 1024-point stage, in paired
    // interleaved rounds: under 1%, which is
    // not worth rewriting a hot kernel for. Neither throughput floor binds here
    // (about 13 cycles per iteration against a decode floor of 7 and an ASIMD
    // floor of 8), and none of the six removed instructions is ASIMD, so the
    // shorter form cannot move the higher of the two. See #206.
    // ----------------------------------------------------------------------
bfstage_neon_span1:
    FMOVD (R2), F12
    VDUP  V12.D[0], V12.D2           // V12 = twRe[0] in both lanes
    FMOVD (R3), F13
    VDUP  V13.D[0], V13.D2           // V13 = twIm[0] in both lanes

    LSR  $1, R5, R23                 // R23 = blocks/2 = 2-block iterations
    CBZ  R23, bfstage_neon_span1_tail_pre

bfstage_neon_span1_vec:
    VLD1 (R0), [V0.D2]               // V0 = [u0, l0] re
    ADD  $16, R0, R6
    VLD1 (R6), [V1.D2]               // V1 = [u1, l1] re
    VLD1 (R1), [V4.D2]               // V4 = [u0, l0] im
    ADD  $16, R1, R7
    VLD1 (R7), [V5.D2]               // V5 = [u1, l1] im

    WORD $0x4EC11802                 // UZP1 V2.2D, V0.2D, V1.2D -> upperRe [u0,u1]
    WORD $0x4EC15803                 // UZP2 V3.2D, V0.2D, V1.2D -> lowerRe [l0,l1]
    WORD $0x4EC51886                 // UZP1 V6.2D, V4.2D, V5.2D -> upperIm
    WORD $0x4EC55887                 // UZP2 V7.2D, V4.2D, V5.2D -> lowerIm

    // tempRe = lowerRe*twRe - lowerIm*twIm
    WORD $0x6E6CDC68                 // FMUL V8.2D, V3.2D, V12.2D
    WORD $0x6E6DDCF0                 // FMUL V16.2D, V7.2D, V13.2D
    WORD $0x4EF0D508                 // FSUB V8.2D, V8.2D, V16.2D

    // tempIm = lowerRe*twIm + lowerIm*twRe
    WORD $0x6E6DDC69                 // FMUL V9.2D, V3.2D, V13.2D
    WORD $0x6E6CDCF1                 // FMUL V17.2D, V7.2D, V12.2D
    WORD $0x4E71D529                 // FADD V9.2D, V9.2D, V17.2D

    WORD $0x4E68D44A                 // FADD V10.2D, V2.2D, V8.2D  (new upperRe)
    WORD $0x4EE8D44B                 // FSUB V11.2D, V2.2D, V8.2D  (new lowerRe)
    WORD $0x4E69D4CE                 // FADD V14.2D, V6.2D, V9.2D  (new upperIm)
    WORD $0x4EE9D4CF                 // FSUB V15.2D, V6.2D, V9.2D  (new lowerIm)

    WORD $0x4ECB3940                 // ZIP1 V0.2D, V10.2D, V11.2D -> [U0,L0] re
    WORD $0x4ECB7941                 // ZIP2 V1.2D, V10.2D, V11.2D -> [U1,L1] re
    WORD $0x4ECF39C4                 // ZIP1 V4.2D, V14.2D, V15.2D -> [U0,L0] im
    WORD $0x4ECF79C5                 // ZIP2 V5.2D, V14.2D, V15.2D -> [U1,L1] im

    VST1.P [V0.D2], 16(R0)
    VST1.P [V1.D2], 16(R0)
    VST1.P [V4.D2], 16(R1)
    VST1.P [V5.D2], 16(R1)

    SUB  $1, R23
    CBNZ R23, bfstage_neon_span1_vec

bfstage_neon_span1_tail_pre:
    AND  $1, R5, R23                 // one leftover block at most
    CBZ  R23, bfstage_neon_done

    FMOVD 8(R0), F2                  // lowerRe
    FMOVD 8(R1), F3                  // lowerIm
    // The twiddle is already in registers: F12/F13 alias lane 0 of the V12/V13
    // splats built at bfstage_neon_span1, and the vector loop above only ever
    // reads V12/V13 (they are sources of the FMUL words, never
    // destinations), so lane 0 still holds twRe[0]/twIm[0]. Reloading them from
    // (R2)/(R3) would be two redundant loads.
    FMULD F2, F12, F6
    FMULD F3, F13, F7
    FSUBD F7, F6, F6                 // F6 = tempRe
    FMULD F2, F13, F7
    FMULD F3, F12, F8
    FADDD F7, F8, F7                 // F7 = tempIm
    FMOVD (R0), F0                   // upperRe
    FMOVD (R1), F1                   // upperIm
    FADDD F0, F6, F8
    FSUBD F6, F0, F9
    FADDD F1, F7, F10
    FSUBD F7, F1, F11
    FMOVD F8, (R0)
    FMOVD F10, (R1)
    FMOVD F9, 8(R0)
    FMOVD F11, 8(R1)

bfstage_neon_done:
    RET

// func butterflyComplexStage4NEON(re, im []float64, span, blocks int, tw1Re, tw1Im, tw2Re, tw2Im, tw3Re, tw3Im []float64)
// One complete radix-4 decimation-in-time stage, in place over split-complex
// float64. For every block k in steps of 4*span and every j in [0, span), the
// four sub-vectors x0..x3 at (k+j, k+span+j, k+2*span+j, k+3*span+j) are combined
// with twiddles tw1[j], tw2[j], tw3[j]:
//   t1 = x1*tw1; t2 = x2*tw2; t3 = x3*tw3    (FMUL+FMLS for re, FMUL+FMLA for im)
//   a = x0+t1; b = x0-t1; c = t2+t3; d = t2-t3
//   y0 = a+c; y1 = b - i*d; y2 = a-c; y3 = b + i*d
// where -i*(dr,di) = (di,-dr) and +i*(dr,di) = (-di,dr). Unlike
// butterflyComplexStageNEON, which no longer fuses, this kernel does (FMUL+FMLS,
// FMUL+FMLA), so the two are tolerance-equal rather than bit-identical.
//
// Two vectorization axes, picked by span. span >= 2 vectorizes across j, two lanes
// (.2D) per iteration with a scalar tail for odd span; the four sub-vector cursors
// (R6..R13) and six twiddle cursors (R19..R24) walk their runs, the block bases
// R0/R1 advance by 4*span*8 per block. span == 1 has one butterfly per block, so
// it vectorizes across blocks: UZP1/UZP2 split two interleaved [x0,x1,x2,x3] blocks
// into x0..x3 rows, the butterfly runs with the three twiddles splatted (VDUP),
// and ZIP1/ZIP2 re-interleave the results. A radix-4 Cooley-Tukey schedule never
// lands on span 2, so there is no dedicated span-2 path; span 2 is correct through
// the j-axis path (a single 2-lane iteration, with no scalar tail since span is
// even).
//
// The .2D FMUL/FADD/FSUB/FMLA/FMLS and the UZP1/UZP2/ZIP1/ZIP2 permutes are
// hand-encoded WORDs; the trailing comment on each is cross-checked against arm64asm
// by asmcheck_test.go. VLD1/VST1, VDUP and the scalar F-register tail use native
// mnemonics.
//
// Registers: R0/R1 re+im block bases, R2 span, R3 block count, R4 span*8, R5 inner
// counter, R6..R9 x0..x3 re cursors, R10..R13 x0..x3 im cursors, R19..R24 the six
// twiddle cursors, R25 block stride (4*span*8). The span == 1 path reuses R0/R1 as
// running cursors, R5 as the block-pair counter, R6/R7 as the second block's
// addresses, and V16..V21 as the splatted twiddles. Neither path touches R16/R17/
// R18/R27/R28. Frame: re(24)+im(24)+span(8)+blocks(8)+tw1Re(24)+tw1Im(24)+tw2Re(24)
// +tw2Im(24)+tw3Re(24)+tw3Im(24) = 208 bytes.
TEXT ·butterflyComplexStage4NEON(SB), NOSPLIT, $0-208
    MOVD re_base+0(FP), R0
    MOVD im_base+24(FP), R1
    MOVD span+48(FP), R2
    MOVD blocks+56(FP), R3
    MOVD tw1Re_base+64(FP), R19
    MOVD tw1Im_base+88(FP), R20
    MOVD tw2Re_base+112(FP), R21
    MOVD tw2Im_base+136(FP), R22
    MOVD tw3Re_base+160(FP), R23
    MOVD tw3Im_base+184(FP), R24

    CBZ  R3, bfstage4_neon_done
    CMP  $1, R2
    BEQ  bfstage4_neon_span1

    // ----------------------------------------------------------------------
    // span >= 2: vectorize across j, two lanes per iteration, scalar tail when
    // span is odd. The four re/im sub-vector cursors are reset from the block
    // bases every block; the twiddle cursors are reloaded from the frame.
    // ----------------------------------------------------------------------
    LSL  $3, R2, R4                  // R4 = span*8
    LSL  $5, R2, R25                 // R25 = span*32 = 4*span*8 block stride

bfstage4_neon_block:
    MOVD R0, R6                      // x0re
    ADD  R4, R0, R7                  // x1re
    ADD  R4, R7, R8                  // x2re
    ADD  R4, R8, R9                  // x3re
    MOVD R1, R10                     // x0im
    ADD  R4, R1, R11                 // x1im
    ADD  R4, R11, R12                // x2im
    ADD  R4, R12, R13                // x3im
    MOVD tw1Re_base+64(FP), R19
    MOVD tw1Im_base+88(FP), R20
    MOVD tw2Re_base+112(FP), R21
    MOVD tw2Im_base+136(FP), R22
    MOVD tw3Re_base+160(FP), R23
    MOVD tw3Im_base+184(FP), R24
    LSR  $1, R2, R5                  // R5 = span/2 vector iterations
    CBZ  R5, bfstage4_neon_tail_pre

bfstage4_neon_vec:
    VLD1 (R6), [V0.D2]               // x0re[j:j+2]
    VLD1 (R7), [V1.D2]               // x1re
    VLD1 (R8), [V2.D2]               // x2re
    VLD1 (R9), [V3.D2]               // x3re
    VLD1 (R10), [V4.D2]              // x0im
    VLD1 (R11), [V5.D2]              // x1im
    VLD1 (R12), [V6.D2]              // x2im
    VLD1 (R13), [V7.D2]              // x3im
    VLD1.P 16(R19), [V16.D2]         // tw1re
    VLD1.P 16(R20), [V17.D2]         // tw1im
    VLD1.P 16(R21), [V18.D2]         // tw2re
    VLD1.P 16(R22), [V19.D2]         // tw2im
    VLD1.P 16(R23), [V20.D2]         // tw3re
    VLD1.P 16(R24), [V21.D2]         // tw3im

    WORD $0x6E70DC36                 // FMUL V22.2D, V1.2D, V16.2D   t1re = x1re*tw1re
    WORD $0x4EF1CCB6                 // FMLS V22.2D, V5.2D, V17.2D        - x1im*tw1im
    WORD $0x6E71DC37                 // FMUL V23.2D, V1.2D, V17.2D   t1im = x1re*tw1im
    WORD $0x4E70CCB7                 // FMLA V23.2D, V5.2D, V16.2D        + x1im*tw1re
    WORD $0x6E72DC58                 // FMUL V24.2D, V2.2D, V18.2D   t2re
    WORD $0x4EF3CCD8                 // FMLS V24.2D, V6.2D, V19.2D
    WORD $0x6E73DC59                 // FMUL V25.2D, V2.2D, V19.2D   t2im
    WORD $0x4E72CCD9                 // FMLA V25.2D, V6.2D, V18.2D
    WORD $0x6E74DC7A                 // FMUL V26.2D, V3.2D, V20.2D   t3re
    WORD $0x4EF5CCFA                 // FMLS V26.2D, V7.2D, V21.2D
    WORD $0x6E75DC7B                 // FMUL V27.2D, V3.2D, V21.2D   t3im
    WORD $0x4E74CCFB                 // FMLA V27.2D, V7.2D, V20.2D
    WORD $0x4E7AD71C                 // FADD V28.2D, V24.2D, V26.2D  cre = t2re+t3re
    WORD $0x4E7BD73D                 // FADD V29.2D, V25.2D, V27.2D  cim
    WORD $0x4EFAD71E                 // FSUB V30.2D, V24.2D, V26.2D  dre = t2re-t3re
    WORD $0x4EFBD73F                 // FSUB V31.2D, V25.2D, V27.2D  dim
    WORD $0x4E76D408                 // FADD V8.2D, V0.2D, V22.2D    are = x0re+t1re
    WORD $0x4EF6D409                 // FSUB V9.2D, V0.2D, V22.2D    bre = x0re-t1re
    WORD $0x4E77D48A                 // FADD V10.2D, V4.2D, V23.2D   aim
    WORD $0x4EF7D48B                 // FSUB V11.2D, V4.2D, V23.2D   bim

    WORD $0x4E7CD50C                 // FADD V12.2D, V8.2D, V28.2D   y0re = are+cre
    WORD $0x4E7DD54D                 // FADD V13.2D, V10.2D, V29.2D  y0im = aim+cim
    VST1.P [V12.D2], 16(R6)
    VST1.P [V13.D2], 16(R10)
    WORD $0x4EFCD50C                 // FSUB V12.2D, V8.2D, V28.2D   y2re = are-cre
    WORD $0x4EFDD54D                 // FSUB V13.2D, V10.2D, V29.2D  y2im = aim-cim
    VST1.P [V12.D2], 16(R8)
    VST1.P [V13.D2], 16(R12)
    WORD $0x4E7FD52C                 // FADD V12.2D, V9.2D, V31.2D   y1re = bre+dim
    WORD $0x4EFED56D                 // FSUB V13.2D, V11.2D, V30.2D  y1im = bim-dre
    VST1.P [V12.D2], 16(R7)
    VST1.P [V13.D2], 16(R11)
    WORD $0x4EFFD52C                 // FSUB V12.2D, V9.2D, V31.2D   y3re = bre-dim
    WORD $0x4E7ED56D                 // FADD V13.2D, V11.2D, V30.2D  y3im = bim+dre
    VST1.P [V12.D2], 16(R9)
    VST1.P [V13.D2], 16(R13)

    SUB  $1, R5
    CBNZ R5, bfstage4_neon_vec

bfstage4_neon_tail_pre:
    AND  $1, R2, R5                  // R5 = span & 1
    CBZ  R5, bfstage4_neon_next

    FMOVD (R6), F0                   // x0re
    FMOVD (R7), F1                   // x1re
    FMOVD (R8), F2                   // x2re
    FMOVD (R9), F3                   // x3re
    FMOVD (R10), F4                  // x0im
    FMOVD (R11), F5                  // x1im
    FMOVD (R12), F6                  // x2im
    FMOVD (R13), F7                  // x3im
    FMOVD (R19), F16                 // tw1re
    FMOVD (R20), F17                 // tw1im
    FMOVD (R21), F18                 // tw2re
    FMOVD (R22), F19                 // tw2im
    FMOVD (R23), F20                 // tw3re
    FMOVD (R24), F21                 // tw3im

    FMULD F1, F16, F22
    FMULD F5, F17, F23
    FSUBD F23, F22, F22              // t1re
    FMULD F1, F17, F23
    FMULD F5, F16, F24
    FADDD F23, F24, F23              // t1im
    FMULD F2, F18, F24
    FMULD F6, F19, F25
    FSUBD F25, F24, F24              // t2re
    FMULD F2, F19, F25
    FMULD F6, F18, F26
    FADDD F25, F26, F25              // t2im
    FMULD F3, F20, F26
    FMULD F7, F21, F27
    FSUBD F27, F26, F26              // t3re
    FMULD F3, F21, F27
    FMULD F7, F20, F28
    FADDD F27, F28, F27              // t3im
    FADDD F24, F26, F28              // cre
    FADDD F25, F27, F29              // cim
    FSUBD F26, F24, F30              // dre
    FSUBD F27, F25, F31              // dim
    FADDD F0, F22, F1                // are
    FSUBD F22, F0, F2                // bre
    FADDD F4, F23, F5                // aim
    FSUBD F23, F4, F6                // bim
    FADDD F1, F28, F0                // y0re
    FMOVD F0, (R6)
    FADDD F5, F29, F0                // y0im
    FMOVD F0, (R10)
    FSUBD F28, F1, F0                // y2re
    FMOVD F0, (R8)
    FSUBD F29, F5, F0                // y2im
    FMOVD F0, (R12)
    FADDD F2, F31, F0                // y1re = bre+dim
    FMOVD F0, (R7)
    FSUBD F30, F6, F0                // y1im = bim-dre
    FMOVD F0, (R11)
    FSUBD F31, F2, F0                // y3re = bre-dim
    FMOVD F0, (R9)
    FADDD F30, F6, F0                // y3im = bim+dre
    FMOVD F0, (R13)

bfstage4_neon_next:
    ADD  R25, R0, R0
    ADD  R25, R1, R1
    SUB  $1, R3
    CBNZ R3, bfstage4_neon_block
    RET

    // ----------------------------------------------------------------------
    // span == 1: each block is [x0,x1,x2,x3] contiguous. Take two blocks per
    // iteration; UZP1/UZP2 gather x0..x3 one-per-lane, the butterfly runs with the
    // three twiddles splatted, ZIP1/ZIP2 re-interleave. One leftover block scalar.
    // ----------------------------------------------------------------------
bfstage4_neon_span1:
    FMOVD (R19), F16
    VDUP  V16.D[0], V16.D2           // tw1re[0] in both lanes
    FMOVD (R20), F17
    VDUP  V17.D[0], V17.D2           // tw1im[0]
    FMOVD (R21), F18
    VDUP  V18.D[0], V18.D2           // tw2re[0]
    FMOVD (R22), F19
    VDUP  V19.D[0], V19.D2           // tw2im[0]
    FMOVD (R23), F20
    VDUP  V20.D[0], V20.D2           // tw3re[0]
    FMOVD (R24), F21
    VDUP  V21.D[0], V21.D2           // tw3im[0]

    LSR  $1, R3, R5                  // R5 = blocks/2 = 2-block iterations
    CBZ  R5, bfstage4_neon_span1_tail_pre

bfstage4_neon_span1_vec:
    ADD  $32, R0, R6
    ADD  $32, R1, R7
    VLD1 (R0), [V0.D2, V1.D2]        // block0 re = [x0,x1],[x2,x3]
    VLD1 (R6), [V2.D2, V3.D2]        // block1 re
    VLD1 (R1), [V4.D2, V5.D2]        // block0 im
    VLD1 (R7), [V6.D2, V7.D2]        // block1 im

    WORD $0x4EC21808                 // UZP1 V8.2D, V0.2D, V2.2D     X0re = [x0_b0,x0_b1]
    WORD $0x4EC25809                 // UZP2 V9.2D, V0.2D, V2.2D     X1re
    WORD $0x4EC3182A                 // UZP1 V10.2D, V1.2D, V3.2D    X2re
    WORD $0x4EC3582B                 // UZP2 V11.2D, V1.2D, V3.2D    X3re
    WORD $0x4EC6188C                 // UZP1 V12.2D, V4.2D, V6.2D    X0im
    WORD $0x4EC6588D                 // UZP2 V13.2D, V4.2D, V6.2D    X1im
    WORD $0x4EC718AE                 // UZP1 V14.2D, V5.2D, V7.2D    X2im
    WORD $0x4EC758AF                 // UZP2 V15.2D, V5.2D, V7.2D    X3im

    WORD $0x6E70DD36                 // FMUL V22.2D, V9.2D, V16.2D   t1re
    WORD $0x4EF1CDB6                 // FMLS V22.2D, V13.2D, V17.2D
    WORD $0x6E71DD37                 // FMUL V23.2D, V9.2D, V17.2D   t1im
    WORD $0x4E70CDB7                 // FMLA V23.2D, V13.2D, V16.2D
    WORD $0x6E72DD58                 // FMUL V24.2D, V10.2D, V18.2D  t2re
    WORD $0x4EF3CDD8                 // FMLS V24.2D, V14.2D, V19.2D
    WORD $0x6E73DD59                 // FMUL V25.2D, V10.2D, V19.2D  t2im
    WORD $0x4E72CDD9                 // FMLA V25.2D, V14.2D, V18.2D
    WORD $0x6E74DD7A                 // FMUL V26.2D, V11.2D, V20.2D  t3re
    WORD $0x4EF5CDFA                 // FMLS V26.2D, V15.2D, V21.2D
    WORD $0x6E75DD7B                 // FMUL V27.2D, V11.2D, V21.2D  t3im
    WORD $0x4E74CDFB                 // FMLA V27.2D, V15.2D, V20.2D
    WORD $0x4E7AD71C                 // FADD V28.2D, V24.2D, V26.2D  cre
    WORD $0x4E7BD73D                 // FADD V29.2D, V25.2D, V27.2D  cim
    WORD $0x4EFAD71E                 // FSUB V30.2D, V24.2D, V26.2D  dre
    WORD $0x4EFBD73F                 // FSUB V31.2D, V25.2D, V27.2D  dim
    WORD $0x4E76D500                 // FADD V0.2D, V8.2D, V22.2D    are
    WORD $0x4EF6D501                 // FSUB V1.2D, V8.2D, V22.2D    bre
    WORD $0x4E77D582                 // FADD V2.2D, V12.2D, V23.2D   aim
    WORD $0x4EF7D583                 // FSUB V3.2D, V12.2D, V23.2D   bim
    WORD $0x4E7CD404                 // FADD V4.2D, V0.2D, V28.2D    X0re' = are+cre
    WORD $0x4EFCD406                 // FSUB V6.2D, V0.2D, V28.2D    X2re' = are-cre
    WORD $0x4E7FD425                 // FADD V5.2D, V1.2D, V31.2D    X1re' = bre+dim
    WORD $0x4EFFD427                 // FSUB V7.2D, V1.2D, V31.2D    X3re' = bre-dim
    WORD $0x4E7DD448                 // FADD V8.2D, V2.2D, V29.2D    X0im' = aim+cim
    WORD $0x4EFDD44A                 // FSUB V10.2D, V2.2D, V29.2D   X2im' = aim-cim
    WORD $0x4EFED469                 // FSUB V9.2D, V3.2D, V30.2D    X1im' = bim-dre
    WORD $0x4E7ED46B                 // FADD V11.2D, V3.2D, V30.2D   X3im' = bim+dre

    WORD $0x4EC53880                 // ZIP1 V0.2D, V4.2D, V5.2D     block0 re [x0',x1']
    WORD $0x4EC738C1                 // ZIP1 V1.2D, V6.2D, V7.2D     block0 re [x2',x3']
    WORD $0x4EC57882                 // ZIP2 V2.2D, V4.2D, V5.2D     block1 re [x0',x1']
    WORD $0x4EC778C3                 // ZIP2 V3.2D, V6.2D, V7.2D     block1 re [x2',x3']
    VST1 [V0.D2, V1.D2], (R0)        // block0 re
    VST1 [V2.D2, V3.D2], (R6)        // block1 re
    WORD $0x4EC93900                 // ZIP1 V0.2D, V8.2D, V9.2D     block0 im [x0',x1']
    WORD $0x4ECB3941                 // ZIP1 V1.2D, V10.2D, V11.2D   block0 im [x2',x3']
    WORD $0x4EC97902                 // ZIP2 V2.2D, V8.2D, V9.2D     block1 im [x0',x1']
    WORD $0x4ECB7943                 // ZIP2 V3.2D, V10.2D, V11.2D   block1 im [x2',x3']
    VST1 [V0.D2, V1.D2], (R1)        // block0 im
    VST1 [V2.D2, V3.D2], (R7)        // block1 im

    ADD  $64, R0, R0
    ADD  $64, R1, R1
    SUB  $1, R5
    CBNZ R5, bfstage4_neon_span1_vec

bfstage4_neon_span1_tail_pre:
    AND  $1, R3, R5                  // one leftover block at most
    CBZ  R5, bfstage4_neon_done

    FMOVD (R0), F0                   // x0re
    FMOVD 8(R0), F1                  // x1re
    FMOVD 16(R0), F2                 // x2re
    FMOVD 24(R0), F3                 // x3re
    FMOVD (R1), F4                   // x0im
    FMOVD 8(R1), F5                  // x1im
    FMOVD 16(R1), F6                 // x2im
    FMOVD 24(R1), F7                 // x3im
    // F16..F21 still hold the splatted twiddles (lane 0 of V16..V21, only read
    // by the vector loop above), so no reload is needed.
    FMULD F1, F16, F22
    FMULD F5, F17, F23
    FSUBD F23, F22, F22              // t1re
    FMULD F1, F17, F23
    FMULD F5, F16, F24
    FADDD F23, F24, F23              // t1im
    FMULD F2, F18, F24
    FMULD F6, F19, F25
    FSUBD F25, F24, F24              // t2re
    FMULD F2, F19, F25
    FMULD F6, F18, F26
    FADDD F25, F26, F25              // t2im
    FMULD F3, F20, F26
    FMULD F7, F21, F27
    FSUBD F27, F26, F26              // t3re
    FMULD F3, F21, F27
    FMULD F7, F20, F28
    FADDD F27, F28, F27              // t3im
    FADDD F24, F26, F28              // cre
    FADDD F25, F27, F29              // cim
    FSUBD F26, F24, F30              // dre
    FSUBD F27, F25, F31              // dim
    FADDD F0, F22, F1                // are
    FSUBD F22, F0, F2                // bre
    FADDD F4, F23, F5                // aim
    FSUBD F23, F4, F6                // bim
    FADDD F1, F28, F0                // y0re
    FMOVD F0, (R0)
    FADDD F5, F29, F0                // y0im
    FMOVD F0, (R1)
    FSUBD F28, F1, F0                // y2re
    FMOVD F0, 16(R0)
    FSUBD F29, F5, F0                // y2im
    FMOVD F0, 16(R1)
    FADDD F2, F31, F0                // y1re = bre+dim
    FMOVD F0, 8(R0)
    FSUBD F30, F6, F0                // y1im = bim-dre
    FMOVD F0, 8(R1)
    FSUBD F31, F2, F0                // y3re = bre-dim
    FMOVD F0, 24(R0)
    FADDD F30, F6, F0                // y3im = bim+dre
    FMOVD F0, 24(R1)

bfstage4_neon_done:
    RET

// func realFFTUnpackNEON(outRe, outIm, zRe, zIm, twRe, twIm []float64, n int)
// Real-FFT unpack step, 2 float64 lanes (.2D) per vector register, the float64
// counterpart of f32's realFFTUnpackNEON: 2 lanes/iter instead of 4, so the
// 16-byte stride is identical while the loop counter halves. For k in
// [1, len(outRe)-1], at most n-1, with nk = n-k:
//   znk    = conj(Z[nk]) = (zRe[nk], -zIm[nk])
//   even   = 0.5*(Z[k] + znk) ; diff = Z[k] - znk
//   oddRe  = 0.5*(wr*diffIm + wi*diffRe) ; oddIm = 0.5*(wi*diffIm - wr*diffRe)
//   X[k]   = even + odd
// The mirror slice is read in reverse; EXT #8 swaps the two f64 lanes, which is
// the full reverse for 2 doubles (REV64 has no .2D form and is not used here).
// Frame: outRe(24)+outIm(24)+zRe(24)+zIm(24)+twRe(24)+twIm(24)+n(8) = 152 bytes.
TEXT ·realFFTUnpackNEON(SB), NOSPLIT, $0-152
    // Load parameters
    MOVD outRe_base+0(FP), R0        // R0 = outRe pointer
    MOVD outIm_base+24(FP), R1       // R1 = outIm pointer
    MOVD zRe_base+48(FP), R2         // R2 = zRe pointer (forward)
    MOVD zIm_base+72(FP), R3         // R3 = zIm pointer (forward)
    MOVD twRe_base+96(FP), R4        // R4 = twRe pointer
    MOVD twIm_base+120(FP), R5       // R5 = twIm pointer
    MOVD n+144(FP), R6               // R6 = n

    // Bins to write: k = 1 to end-1, with end = len(outRe)
    MOVD outRe_len+8(FP), R7
    SUB $1, R7                       // R7 = end - 1
    MOVD R7, R14                     // R14 = end - 1 (save for remainder; R14 is a temp on arm64, g is R28)
    LSR $1, R7                       // R7 = (end-1) / 2 = number of SIMD iterations
    // Zero full blocks means an end of 1 or 2. realFFTUnpack64 requires at least
    // 3, which the overlapping remainder below needs to anchor at k = end-2; for 1 and 2
    // the memory-safe answer is to write nothing.
    CBZ R7, realfft64_neon_done

    // Set up reverse pointers: zRe[n-2], zIm[n-2]
    SUB $2, R6, R8                   // R8 = n - 2
    LSL $3, R8                       // R8 = (n-2) * 8 = byte offset
    MOVD zRe_base+48(FP), R9
    ADD R8, R9                       // R9 = &zRe[n-2]
    MOVD zIm_base+72(FP), R10
    ADD R8, R10                      // R10 = &zIm[n-2]

    // Offset forward pointers to start at index 1
    ADD $8, R2                       // R2 = &zRe[1]
    ADD $8, R3                       // R3 = &zIm[1]
    ADD $8, R0                       // R0 = &outRe[1]
    ADD $8, R1                       // R1 = &outIm[1]

    // Load 0.5 constant into V30
    MOVD $0x3FE0000000000000, R11    // 0.5 in IEEE 754 double
    FMOVD R11, F30
    WORD $0x4E0807DE                 // DUP V30.2D, V30.D[0]

realfft64_neon_loop2:
    // Load forward Z[k:k+2]
    VLD1.P 16(R2), [V0.D2]           // V0 = zRe[k:k+2] (forward)
    VLD1.P 16(R3), [V1.D2]           // V1 = zIm[k:k+2] (forward)

    // Load reverse Z[n-k-1:n-k+1] and reverse the order
    VLD1 (R9), [V2.D2]               // V2 = zRe[n-k-1:n-k+1] (to be reversed)
    VLD1 (R10), [V3.D2]              // V3 = zIm[n-k-1:n-k+1] (to be reversed)

    // Reverse V2 and V3: swap the two f64 lanes ([0,1] -> [1,0]) via EXT #8
    WORD $0x6E024042                 // EXT V2.16B, V2.16B, V2.16B, #8
    WORD $0x6E034063                 // EXT V3.16B, V3.16B, V3.16B, #8

    // For conjugate: znkIm = -zIm[n-k]
    WORD $0x6EE0F863                 // FNEG V3.2D, V3.2D  (negate for conjugate)

    // Compute even = 0.5 * (Z[k] + conj(Z[n-k]))
    // evenRe = 0.5 * (zkRe + znkRe)
    WORD $0x4E62D404                 // FADD V4.2D, V0.2D, V2.2D  (zkRe + znkRe)
    WORD $0x6E7EDC84                 // FMUL V4.2D, V4.2D, V30.2D  (evenRe)

    // evenIm = 0.5 * (zkIm + znkIm)
    WORD $0x4E63D425                 // FADD V5.2D, V1.2D, V3.2D  (zkIm + znkIm)
    WORD $0x6E7EDCA5                 // FMUL V5.2D, V5.2D, V30.2D  (evenIm)

    // Compute diff = Z[k] - conj(Z[n-k])
    // diffRe = zkRe - znkRe
    WORD $0x4EE2D406                 // FSUB V6.2D, V0.2D, V2.2D  (diffRe)
    // diffIm = zkIm - znkIm
    WORD $0x4EE3D427                 // FSUB V7.2D, V1.2D, V3.2D  (diffIm)

    // Load twiddles W[k] (not post-increment, need them for computation first)
    VLD1.P 16(R4), [V8.D2]           // V8 = twRe (wr)
    VLD1.P 16(R5), [V9.D2]           // V9 = twIm (wi)

    // Compute odd = W[k] * (-0.5i) * diff
    // oddRe = 0.5 * (wr*diffIm + wi*diffRe)
    WORD $0x6E67DD0A                 // FMUL V10.2D, V8.2D, V7.2D   (wr * diffIm)
    WORD $0x4E66CD2A                 // FMLA V10.2D, V9.2D, V6.2D   (V10 += wi * diffRe)
    WORD $0x6E7EDD4A                 // FMUL V10.2D, V10.2D, V30.2D (oddRe)

    // oddIm = 0.5 * (wi*diffIm - wr*diffRe)
    WORD $0x6E67DD2B                 // FMUL V11.2D, V9.2D, V7.2D   (wi * diffIm)
    WORD $0x4EE6CD0B                 // FMLS V11.2D, V8.2D, V6.2D   (V11 -= wr * diffRe)
    WORD $0x6E7EDD6B                 // FMUL V11.2D, V11.2D, V30.2D (oddIm)

    // Compute output X[k] = even + odd
    WORD $0x4E6AD480                 // FADD V0.2D, V4.2D, V10.2D  (outRe)
    WORD $0x4E6BD4A1                 // FADD V1.2D, V5.2D, V11.2D  (outIm)

    // Store results
    VST1.P [V0.D2], 16(R0)           // Store outRe[k:k+2]
    VST1.P [V1.D2], 16(R1)           // Store outIm[k:k+2]

    // Move reverse pointers backward
    SUB $16, R9                      // reverse zRe -= 2
    SUB $16, R10                     // reverse zIm -= 2

    SUB $1, R7
    CBNZ R7, realfft64_neon_loop2

realfft64_neon_remainder:
    // An odd end-1 leaves one bin. One more FULL 2-wide block anchored at
    // k = end-2 takes it, overlapping the block just written. Bin k reads inputs
    // only (z at k and the mirror n-k, twiddles at k-1), so the other bin is stored
    // again with the same bits.
    // Idempotence needs the inputs to still be the inputs, which is why
    // RealFFTUnpack documents that the output must not overlap zRe/zIm. See #215.
    AND $1, R14
    CBZ R14, realfft64_neon_done

    // Zero the leftover count before re-entering the loop: the block below ends on
    // the loop's own SUB/CBNZ and falls through here a second time, where it must
    // find nothing left to do.
    MOVD ZR, R14

    // Reload the six slice bases the main loop advanced.
    MOVD outRe_base+0(FP), R0
    MOVD outIm_base+24(FP), R1
    MOVD zRe_base+48(FP), R2
    MOVD zIm_base+72(FP), R3
    MOVD twRe_base+96(FP), R4
    MOVD twIm_base+120(FP), R5
    MOVD n+144(FP), R6

    // Mirror pointers first, while R2/R3 still hold the bases. At k = end-2 the
    // block reads z[n-k-1 .. n-k] = z[n-end+1 .. n-end+2].
    MOVD outRe_len+8(FP), R8         // R8 = end
    SUB R8, R6, R7                   // R7 = n - end
    ADD $1, R7                       // R7 = n - end + 1
    ADD R7<<3, R2, R9                // R9 = &zRe[n-end+1]
    ADD R7<<3, R3, R10               // R10 = &zIm[n-end+1]

    // Forward and output pointers to the anchor k = end-2.
    SUB $2, R8                       // R8 = end - 2 = k
    LSL $3, R8                       // R8 = k * 8 = byte offset
    ADD R8, R2                       // R2 = &zRe[k]
    ADD R8, R3                       // R3 = &zIm[k]
    ADD R8, R0                       // R0 = &outRe[k]
    ADD R8, R1                       // R1 = &outIm[k]

    // Twiddles are indexed k-1.
    SUB $8, R8                       // R8 = (k-1) * 8
    ADD R8, R4                       // R4 = &twRe[k-1]
    ADD R8, R5                       // R5 = &twIm[k-1]

    // V30 still holds 0.5: the main loop above always ran and its body reads V30 but
    // never writes it, so no reload is needed.
    MOVD $1, R7                      // exactly one more iteration
    B    realfft64_neon_loop2

realfft64_neon_done:
    RET

// func realFFTPowerNEON(dst, zRe, zIm, twRe, twIm []float64, n int)
// Real-FFT power step, 2 float64 lanes (.2D). It unpacks bin X[k] exactly as
// realFFTUnpackNEON does, then writes dst[k] = X[k].re^2 + X[k].im^2 with a fused
// multiply-add, so the complex bins are never stored. For k in
// [1, len(dst)-1], at most n-1, with nk = n-k:
//   znk    = conj(Z[nk]) = (zRe[nk], -zIm[nk])
//   even   = 0.5*(Z[k] + znk) ; diff = Z[k] - znk
//   oddRe  = 0.5*(wr*diffIm + wi*diffRe) ; oddIm = 0.5*(wi*diffIm - wr*diffRe)
//   X[k]   = even + odd ; dst[k] = X[k].re^2 + X[k].im^2
// The mirror slice is read in reverse; EXT #8 swaps the two f64 lanes.
// Frame: dst(24)+zRe(24)+zIm(24)+twRe(24)+twIm(24)+n(8) = 128 bytes.
TEXT ·realFFTPowerNEON(SB), NOSPLIT, $0-128
    // Load parameters
    MOVD dst_base+0(FP), R0          // R0 = dst pointer
    MOVD zRe_base+24(FP), R2         // R2 = zRe pointer (forward)
    MOVD zIm_base+48(FP), R3         // R3 = zIm pointer (forward)
    MOVD twRe_base+72(FP), R4        // R4 = twRe pointer
    MOVD twIm_base+96(FP), R5        // R5 = twIm pointer
    MOVD n+120(FP), R6               // R6 = n

    // Bins to write: k = 1 to end-1, with end = len(dst)
    MOVD dst_len+8(FP), R7
    SUB $1, R7                       // R7 = end - 1
    MOVD R7, R14                     // R14 = end - 1 (save for remainder; R14 is a temp on arm64, g is R28)
    LSR $1, R7                       // R7 = (end-1) / 2 = number of SIMD iterations
    // Zero full blocks means an end of 1 or 2. realFFTPower64 requires at least
    // 3, which the overlapping remainder below needs to anchor at k = end-2; for 1 and 2
    // the memory-safe answer is to write nothing.
    CBZ R7, realfftpow64_neon_done

    // Set up reverse pointers: zRe[n-2], zIm[n-2]
    SUB $2, R6, R8                   // R8 = n - 2
    LSL $3, R8                       // R8 = (n-2) * 8 = byte offset
    MOVD zRe_base+24(FP), R9
    ADD R8, R9                       // R9 = &zRe[n-2]
    MOVD zIm_base+48(FP), R10
    ADD R8, R10                      // R10 = &zIm[n-2]

    // Offset forward and output pointers to start at index 1
    ADD $8, R2                       // R2 = &zRe[1]
    ADD $8, R3                       // R3 = &zIm[1]
    ADD $8, R0                       // R0 = &dst[1]

    // Load 0.5 constant into V30
    MOVD $0x3FE0000000000000, R11    // 0.5 in IEEE 754 double
    FMOVD R11, F30
    WORD $0x4E0807DE                 // DUP V30.2D, V30.D[0]

realfftpow64_neon_loop2:
    // Load forward Z[k:k+2]
    VLD1.P 16(R2), [V0.D2]           // V0 = zRe[k:k+2] (forward)
    VLD1.P 16(R3), [V1.D2]           // V1 = zIm[k:k+2] (forward)

    // Load reverse Z[n-k-1:n-k+1] and reverse the order
    VLD1 (R9), [V2.D2]               // V2 = zRe[n-k-1:n-k+1] (to be reversed)
    VLD1 (R10), [V3.D2]              // V3 = zIm[n-k-1:n-k+1] (to be reversed)

    // Reverse V2 and V3: swap the two f64 lanes ([0,1] -> [1,0]) via EXT #8
    WORD $0x6E024042                 // EXT V2.16B, V2.16B, V2.16B, #8
    WORD $0x6E034063                 // EXT V3.16B, V3.16B, V3.16B, #8

    // For conjugate: znkIm = -zIm[n-k]
    WORD $0x6EE0F863                 // FNEG V3.2D, V3.2D  (negate for conjugate)

    // Compute even = 0.5 * (Z[k] + conj(Z[n-k]))
    WORD $0x4E62D404                 // FADD V4.2D, V0.2D, V2.2D  (zkRe + znkRe)
    WORD $0x6E7EDC84                 // FMUL V4.2D, V4.2D, V30.2D  (evenRe)
    WORD $0x4E63D425                 // FADD V5.2D, V1.2D, V3.2D  (zkIm + znkIm)
    WORD $0x6E7EDCA5                 // FMUL V5.2D, V5.2D, V30.2D  (evenIm)

    // Compute diff = Z[k] - conj(Z[n-k])
    WORD $0x4EE2D406                 // FSUB V6.2D, V0.2D, V2.2D  (diffRe)
    WORD $0x4EE3D427                 // FSUB V7.2D, V1.2D, V3.2D  (diffIm)

    // Load twiddles W[k]
    VLD1.P 16(R4), [V8.D2]           // V8 = twRe (wr)
    VLD1.P 16(R5), [V9.D2]           // V9 = twIm (wi)

    // oddRe = 0.5 * (wr*diffIm + wi*diffRe)
    WORD $0x6E67DD0A                 // FMUL V10.2D, V8.2D, V7.2D   (wr * diffIm)
    WORD $0x4E66CD2A                 // FMLA V10.2D, V9.2D, V6.2D   (V10 += wi * diffRe)
    WORD $0x6E7EDD4A                 // FMUL V10.2D, V10.2D, V30.2D (oddRe)

    // oddIm = 0.5 * (wi*diffIm - wr*diffRe)
    WORD $0x6E67DD2B                 // FMUL V11.2D, V9.2D, V7.2D   (wi * diffIm)
    WORD $0x4EE6CD0B                 // FMLS V11.2D, V8.2D, V6.2D   (V11 -= wr * diffRe)
    WORD $0x6E7EDD6B                 // FMUL V11.2D, V11.2D, V30.2D (oddIm)

    // Compute output X[k] = even + odd
    WORD $0x4E6AD480                 // FADD V0.2D, V4.2D, V10.2D  (outRe)
    WORD $0x4E6BD4A1                 // FADD V1.2D, V5.2D, V11.2D  (outIm)

    // dst[k] = outRe^2 + outIm^2 (fused magnitude-squared)
    WORD $0x6E60DC0C                 // FMUL V12.2D, V0.2D, V0.2D  (outRe^2)
    WORD $0x4E61CC2C                 // FMLA V12.2D, V1.2D, V1.2D  (V12 += outIm^2)
    VST1.P [V12.D2], 16(R0)          // Store power[k:k+2]

    // Move reverse pointers backward
    SUB $16, R9                      // reverse zRe -= 2
    SUB $16, R10                     // reverse zIm -= 2

    SUB $1, R7
    CBNZ R7, realfftpow64_neon_loop2

realfftpow64_neon_remainder:
    // An odd end-1 leaves one bin. One more FULL 2-wide block anchored at
    // k = end-2 takes it, overlapping the block just written. Bin k reads inputs
    // only (z at k and the mirror n-k, twiddles at k-1), so the other bin is stored
    // again with the same bits.
    // This relies on dst not overlapping the inputs. See #215.
    AND $1, R14
    CBZ R14, realfftpow64_neon_done

    // Zero the leftover count before re-entering the loop: the block below ends on
    // the loop's own SUB/CBNZ and falls through here a second time, where it must
    // find nothing left to do.
    MOVD ZR, R14

    // Reload the five slice bases the main loop advanced.
    MOVD dst_base+0(FP), R0
    MOVD zRe_base+24(FP), R2
    MOVD zIm_base+48(FP), R3
    MOVD twRe_base+72(FP), R4
    MOVD twIm_base+96(FP), R5
    MOVD n+120(FP), R6

    // Mirror pointers first, while R2/R3 still hold the bases. At k = end-2 the
    // block reads z[n-k-1 .. n-k] = z[n-end+1 .. n-end+2].
    MOVD dst_len+8(FP), R8           // R8 = end
    SUB R8, R6, R7                   // R7 = n - end
    ADD $1, R7                       // R7 = n - end + 1
    ADD R7<<3, R2, R9                // R9 = &zRe[n-end+1]
    ADD R7<<3, R3, R10               // R10 = &zIm[n-end+1]

    // Forward and output pointers to the anchor k = end-2.
    SUB $2, R8                       // R8 = end - 2 = k
    LSL $3, R8                       // R8 = k * 8 = byte offset
    ADD R8, R2                       // R2 = &zRe[k]
    ADD R8, R3                       // R3 = &zIm[k]
    ADD R8, R0                       // R0 = &dst[k]

    // Twiddles are indexed k-1.
    SUB $8, R8                       // R8 = (k-1) * 8
    ADD R8, R4                       // R4 = &twRe[k-1]
    ADD R8, R5                       // R5 = &twIm[k-1]

    // V30 still holds 0.5: the main loop above always ran and its body reads V30 but
    // never writes it, so no reload is needed.
    MOVD $1, R7                      // exactly one more iteration
    B    realfftpow64_neon_loop2

realfftpow64_neon_done:
    RET

// func int32ToFloat64MulNEON(dst []float64, src []int32, b []float64)
// dst[i] = float64(src[i]) * b[i] for i in 0..len(dst)-1. The conversion is exact, the
// product rounds once. Each block is loaded before it is stored and no block overlaps
// another, so dst may be b.
TEXT ·int32ToFloat64MulNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD src_base+24(FP), R1
    MOVD b_base+48(FP), R2
    LSR $2, R3, R4
    CBZ R4, i32mul_neon_tail2

i32mul_neon_loop4:
    VLD1.P 16(R1), [V0.S4]
    VLD1.P 32(R2), [V4.D2, V5.D2]
    WORD $0x0F20A410           // SXTL V16.2D, V0.2S
    WORD $0x4F20A411           // SXTL2 V17.2D, V0.4S
    WORD $0x4E61DA10           // SCVTF V16.2D, V16.2D
    WORD $0x4E61DA31           // SCVTF V17.2D, V17.2D
    WORD $0x6E64DE10           // FMUL V16.2D, V16.2D, V4.2D
    WORD $0x6E65DE31           // FMUL V17.2D, V17.2D, V5.2D
    VST1.P [V16.D2, V17.D2], 32(R0)
    SUB $1, R4
    CBNZ R4, i32mul_neon_loop4

i32mul_neon_tail2:
    TBZ $1, R3, i32mul_neon_tail1
    VLD1.P 8(R1), [V0.S2]
    VLD1.P 16(R2), [V4.D2]
    WORD $0x0F20A410           // SXTL V16.2D, V0.2S
    WORD $0x4E61DA10           // SCVTF V16.2D, V16.2D
    WORD $0x6E64DE10           // FMUL V16.2D, V16.2D, V4.2D
    VST1.P [V16.D2], 16(R0)

i32mul_neon_tail1:
    TBZ $0, R3, i32mul_neon_done
    MOVW (R1), R5
    SCVTFWD R5, F0
    FMOVD (R2), F1
    FMULD F1, F0, F0
    FMOVD F0, (R0)

i32mul_neon_done:
    RET

// func vecMatBlock16NEON(dst, x, m []float64, stride int)
// dst[0:16] = sum over r in [0, len(x)) of x[r]*m[r*stride+0:16]. Requires len(x) >= 1,
// len(dst) >= 16 and m covering 16 columns of every row. Lane per output column:
// each accumulator is zeroed (+0.0), then every row adds x[r] times the row's
// contiguous columns, in ascending r. Separate FMUL and FADD (WORD encoded), never
// FMLA, to keep the double rounding of the scalar sum. FPCR is not touched.
//
// The loop has the schedule that autocorrStepNEON uses from two registers up: x[r]
// is a scalar for FMUL by element instead of an LD1R, and the products of a row (V1
// and up) are added to the sums (V16 and up) in the next iteration, between the
// multiplies of the next row. NOOPs before the loop measured no better here. The
// kernels for 4 and 2 columns keep the simple loop, because the split one is slower
// for some shapes with 1 to 3 rows.
TEXT ·vecMatBlock16NEON(SB), NOSPLIT, $0-80
    MOVD dst_base+0(FP), R0
    MOVD x_base+24(FP), R1
    MOVD x_len+32(FP), R2
    MOVD m_base+48(FP), R3
    MOVD stride+72(FP), R4
    LSL $3, R4, R4
    VEOR V16.B16, V16.B16, V16.B16
    VEOR V17.B16, V17.B16, V17.B16
    VEOR V18.B16, V18.B16, V18.B16
    VEOR V19.B16, V19.B16, V19.B16
    VEOR V20.B16, V20.B16, V20.B16
    VEOR V21.B16, V21.B16, V21.B16
    VEOR V22.B16, V22.B16, V22.B16
    VEOR V23.B16, V23.B16, V23.B16

    FMOVD.P 8(R1), F0
    FLDPQ (R3), (F24, F25)
    FLDPQ 32(R3), (F26, F27)
    FLDPQ 64(R3), (F28, F29)
    FLDPQ 96(R3), (F30, F31)
    ADD R4, R3, R3
    WORD $0x4FC09301           // FMUL V1.2D, V24.2D, V0.D[0]
    WORD $0x4FC09322           // FMUL V2.2D, V25.2D, V0.D[0]
    WORD $0x4FC09343           // FMUL V3.2D, V26.2D, V0.D[0]
    WORD $0x4FC09364           // FMUL V4.2D, V27.2D, V0.D[0]
    WORD $0x4FC09385           // FMUL V5.2D, V28.2D, V0.D[0]
    WORD $0x4FC093A6           // FMUL V6.2D, V29.2D, V0.D[0]
    WORD $0x4FC093C7           // FMUL V7.2D, V30.2D, V0.D[0]
    WORD $0x4FC093E8           // FMUL V8.2D, V31.2D, V0.D[0]
    SUBS $1, R2
    BEQ vecMatBlock16NEON_last
    PCALIGN $16

vecMatBlock16NEON_row:
    FMOVD.P 8(R1), F0
    FLDPQ (R3), (F24, F25)
    FLDPQ 32(R3), (F26, F27)
    FLDPQ 64(R3), (F28, F29)
    FLDPQ 96(R3), (F30, F31)
    ADD R4, R3, R3
    WORD $0x4E61D610           // FADD V16.2D, V16.2D, V1.2D
    WORD $0x4FC09301           // FMUL V1.2D, V24.2D, V0.D[0]
    WORD $0x4E62D631           // FADD V17.2D, V17.2D, V2.2D
    WORD $0x4FC09322           // FMUL V2.2D, V25.2D, V0.D[0]
    WORD $0x4E63D652           // FADD V18.2D, V18.2D, V3.2D
    WORD $0x4FC09343           // FMUL V3.2D, V26.2D, V0.D[0]
    WORD $0x4E64D673           // FADD V19.2D, V19.2D, V4.2D
    WORD $0x4FC09364           // FMUL V4.2D, V27.2D, V0.D[0]
    WORD $0x4E65D694           // FADD V20.2D, V20.2D, V5.2D
    WORD $0x4FC09385           // FMUL V5.2D, V28.2D, V0.D[0]
    WORD $0x4E66D6B5           // FADD V21.2D, V21.2D, V6.2D
    WORD $0x4FC093A6           // FMUL V6.2D, V29.2D, V0.D[0]
    WORD $0x4E67D6D6           // FADD V22.2D, V22.2D, V7.2D
    WORD $0x4FC093C7           // FMUL V7.2D, V30.2D, V0.D[0]
    WORD $0x4E68D6F7           // FADD V23.2D, V23.2D, V8.2D
    WORD $0x4FC093E8           // FMUL V8.2D, V31.2D, V0.D[0]
    SUBS $1, R2
    BNE vecMatBlock16NEON_row

vecMatBlock16NEON_last:
    WORD $0x4E61D610           // FADD V16.2D, V16.2D, V1.2D
    WORD $0x4E62D631           // FADD V17.2D, V17.2D, V2.2D
    WORD $0x4E63D652           // FADD V18.2D, V18.2D, V3.2D
    WORD $0x4E64D673           // FADD V19.2D, V19.2D, V4.2D
    WORD $0x4E65D694           // FADD V20.2D, V20.2D, V5.2D
    WORD $0x4E66D6B5           // FADD V21.2D, V21.2D, V6.2D
    WORD $0x4E67D6D6           // FADD V22.2D, V22.2D, V7.2D
    WORD $0x4E68D6F7           // FADD V23.2D, V23.2D, V8.2D
    FSTPQ (F16, F17), (R0)
    FSTPQ (F18, F19), 32(R0)
    FSTPQ (F20, F21), 64(R0)
    FSTPQ (F22, F23), 96(R0)
    RET

// func vecMatBlock8NEON(dst, x, m []float64, stride int)
// dst[0:8] = sum over r in [0, len(x)) of x[r]*m[r*stride+0:8]. Requires len(x) >= 1,
// len(dst) >= 8 and m covering 8 columns of every row. Lane per output column:
// each accumulator is zeroed (+0.0), then every row adds x[r] times the row's
// contiguous columns, in ascending r. Separate FMUL and FADD (WORD encoded), never
// FMLA, to keep the double rounding of the scalar sum. FPCR is not touched.
//
// x[r] is a scalar for FMUL by element, as in vecMatBlock16NEON. The split loop of that
// kernel gains nothing here on a Cortex-A53 and A72, and on an A76 only from about 12 rows.
TEXT ·vecMatBlock8NEON(SB), NOSPLIT, $0-80
    MOVD dst_base+0(FP), R0
    MOVD x_base+24(FP), R1
    MOVD x_len+32(FP), R2
    MOVD m_base+48(FP), R3
    MOVD stride+72(FP), R4
    LSL $3, R4, R4
    VEOR V16.B16, V16.B16, V16.B16
    VEOR V17.B16, V17.B16, V17.B16
    VEOR V18.B16, V18.B16, V18.B16
    VEOR V19.B16, V19.B16, V19.B16

vecMatBlock8NEON_row:
    FMOVD.P 8(R1), F0
    FLDPQ (R3), (F24, F25)
    FLDPQ 32(R3), (F26, F27)
    ADD R4, R3, R3
    WORD $0x4FC09301           // FMUL V1.2D, V24.2D, V0.D[0]
    WORD $0x4FC09322           // FMUL V2.2D, V25.2D, V0.D[0]
    WORD $0x4FC09343           // FMUL V3.2D, V26.2D, V0.D[0]
    WORD $0x4FC09364           // FMUL V4.2D, V27.2D, V0.D[0]
    WORD $0x4E61D610           // FADD V16.2D, V16.2D, V1.2D
    WORD $0x4E62D631           // FADD V17.2D, V17.2D, V2.2D
    WORD $0x4E63D652           // FADD V18.2D, V18.2D, V3.2D
    WORD $0x4E64D673           // FADD V19.2D, V19.2D, V4.2D
    SUB $1, R2, R2
    CBNZ R2, vecMatBlock8NEON_row

    FSTPQ (F16, F17), (R0)
    FSTPQ (F18, F19), 32(R0)
    RET

// func vecMatBlock4NEON(dst, x, m []float64, stride int)
// dst[0:4] = sum over r in [0, len(x)) of x[r]*m[r*stride+0:4]. Requires len(x) >= 1,
// len(dst) >= 4 and m covering 4 columns of every row. Lane per output column:
// each accumulator is zeroed (+0.0), then every row adds broadcast(x[r]) times the
// row's contiguous columns, in ascending r. Separate FMUL and FADD (WORD encoded),
// never FMLA, to keep the double rounding of the scalar sum. FPCR is not touched.
TEXT ·vecMatBlock4NEON(SB), NOSPLIT, $0-80
    MOVD dst_base+0(FP), R0
    MOVD x_base+24(FP), R1
    MOVD x_len+32(FP), R2
    MOVD m_base+48(FP), R3
    MOVD stride+72(FP), R4
    LSL $3, R4, R4
    VEOR V0.B16, V0.B16, V0.B16
    VEOR V1.B16, V1.B16, V1.B16

vecMatBlock4NEON_row:
    VLD1R.P 8(R1), [V8.D2]
    VLD1 (R3), [V16.D2, V17.D2]
    WORD $0x6E68DE10           // FMUL V16.2D, V16.2D, V8.2D
    WORD $0x4E70D400           // FADD V0.2D, V0.2D, V16.2D
    WORD $0x6E68DE31           // FMUL V17.2D, V17.2D, V8.2D
    WORD $0x4E71D421           // FADD V1.2D, V1.2D, V17.2D
    ADD R4, R3, R3
    SUB $1, R2, R2
    CBNZ R2, vecMatBlock4NEON_row

    VST1 [V0.D2, V1.D2], (R0)
    RET

// func vecMatBlock2NEON(dst, x, m []float64, stride int)
// dst[0:2] = sum over r in [0, len(x)) of x[r]*m[r*stride+0:2]. Requires len(x) >= 1,
// len(dst) >= 2 and m covering 2 columns of every row. Lane per output column:
// each accumulator is zeroed (+0.0), then every row adds broadcast(x[r]) times the
// row's contiguous columns, in ascending r. Separate FMUL and FADD (WORD encoded),
// never FMLA, to keep the double rounding of the scalar sum. FPCR is not touched.
TEXT ·vecMatBlock2NEON(SB), NOSPLIT, $0-80
    MOVD dst_base+0(FP), R0
    MOVD x_base+24(FP), R1
    MOVD x_len+32(FP), R2
    MOVD m_base+48(FP), R3
    MOVD stride+72(FP), R4
    LSL $3, R4, R4
    VEOR V0.B16, V0.B16, V0.B16

vecMatBlock2NEON_row:
    VLD1R.P 8(R1), [V8.D2]
    VLD1 (R3), [V16.D2]
    WORD $0x6E68DE10           // FMUL V16.2D, V16.2D, V8.2D
    WORD $0x4E70D400           // FADD V0.2D, V0.2D, V16.2D
    ADD R4, R3, R3
    SUB $1, R2, R2
    CBNZ R2, vecMatBlock2NEON_row

    VST1 [V0.D2], (R0)
    RET

// func vecMatRowPairNEON(dst, a, b []float64, xa, xb float64)
// dst[j] = (dst[j] + xa*a[j]) + xb*b[j] for j in [0, len(dst)): adds two rows of VecMat to the sums
// in dst. Requires a and b of at least len(dst) elements. Separate multiplies and adds, never
// FMLA, to keep the double rounding of the scalar sum. FPCR is not touched.
TEXT ·vecMatRowPairNEON(SB), NOSPLIT, $0-88
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVD b_base+48(FP), R2
    FMOVD xa+72(FP), F0
    FMOVD xb+80(FP), F1
    SUBS $8, R3
    BLT vecMatRowPairNEON_pairs
    PCALIGN $16

vecMatRowPairNEON_loop8:
    FLDPQ (R1), (F16, F17)
    FLDPQ 32(R1), (F18, F19)
    FLDPQ (R2), (F20, F21)
    FLDPQ 32(R2), (F22, F23)
    FLDPQ (R0), (F4, F5)
    FLDPQ 32(R0), (F6, F7)
    ADD $64, R1, R1
    ADD $64, R2, R2
    WORD $0x4FC09210           // FMUL V16.2D, V16.2D, V0.D[0]
    WORD $0x4FC09231           // FMUL V17.2D, V17.2D, V0.D[0]
    WORD $0x4FC09252           // FMUL V18.2D, V18.2D, V0.D[0]
    WORD $0x4FC09273           // FMUL V19.2D, V19.2D, V0.D[0]
    WORD $0x4FC19294           // FMUL V20.2D, V20.2D, V1.D[0]
    WORD $0x4FC192B5           // FMUL V21.2D, V21.2D, V1.D[0]
    WORD $0x4FC192D6           // FMUL V22.2D, V22.2D, V1.D[0]
    WORD $0x4FC192F7           // FMUL V23.2D, V23.2D, V1.D[0]
    WORD $0x4E70D484           // FADD V4.2D, V4.2D, V16.2D
    WORD $0x4E71D4A5           // FADD V5.2D, V5.2D, V17.2D
    WORD $0x4E72D4C6           // FADD V6.2D, V6.2D, V18.2D
    WORD $0x4E73D4E7           // FADD V7.2D, V7.2D, V19.2D
    WORD $0x4E74D484           // FADD V4.2D, V4.2D, V20.2D
    WORD $0x4E75D4A5           // FADD V5.2D, V5.2D, V21.2D
    WORD $0x4E76D4C6           // FADD V6.2D, V6.2D, V22.2D
    WORD $0x4E77D4E7           // FADD V7.2D, V7.2D, V23.2D
    FSTPQ (F4, F5), (R0)
    FSTPQ (F6, F7), 32(R0)
    ADD $64, R0, R0
    SUBS $8, R3
    BGE vecMatRowPairNEON_loop8

vecMatRowPairNEON_pairs:
    ADDS $6, R3, R3            // len(dst) % 8 - 2
    BLT vecMatRowPairNEON_one

vecMatRowPairNEON_loop2:
    FMOVQ.P 16(R1), F16
    FMOVQ.P 16(R2), F20
    FMOVQ (R0), F4
    WORD $0x4FC09210           // FMUL V16.2D, V16.2D, V0.D[0]
    WORD $0x4FC19294           // FMUL V20.2D, V20.2D, V1.D[0]
    WORD $0x4E70D484           // FADD V4.2D, V4.2D, V16.2D
    WORD $0x4E74D484           // FADD V4.2D, V4.2D, V20.2D
    FMOVQ.P F4, 16(R0)
    SUBS $2, R3
    BGE vecMatRowPairNEON_loop2

vecMatRowPairNEON_one:
    TBZ $0, R3, vecMatRowPairNEON_done
    FMOVD (R1), F16
    FMOVD (R2), F20
    FMOVD (R0), F4
    FMULD F0, F16, F16
    FMULD F1, F20, F20
    FADDD F16, F4, F4
    FADDD F20, F4, F4
    FMOVD F4, (R0)

vecMatRowPairNEON_done:
    RET

// ---------------------------------------------------------------------------
// QuantizePow34Bands: banded power-law quantizer to int32 (see f64.go).
//
// func quantizePow34BandsNEON(dst []int32, src []float64, widths []int, scales []float64, rounding, limit, z float64)
//
// Per line: t = |x|*scale; n = sqrt(t*sqrt(t)) + rounding; m = int32(min(n, limit));
// negated when x < 0. Every operation is a separate rounding (no FMA). FMINNM
// returns the number when one operand is a quiet NaN, so a NaN chain takes
// limit; the sign comes from the ordered compare x < 0, which is false for NaN
// of either sign and for -0. Inside the parameter domain the clamped, signed
// value is within +-(2^31-1), so FCVTZS .2D then XTN is exact.
//
// A pair whose two t are below z (FCMGT is false for NaN) is stored as zeros
// without the square roots. A pair with exactly one such line stores the zero
// and runs the other line through the same chain with scalar instructions, so
// it pays for one square root chain instead of two (a two-lane FSQRT costs about
// two scalar ones). A band's last odd line takes the scalar chain too.
//
// The go1.26 floor assembles none of the vector float mnemonics used here, so
// they are WORD encodings; the decoded form is in the comment (checked by
// TestArm64WordEncodings).
//
// V27 = z, V28 = scale, V29 = rounding, V30 = limit, V31 = sign mask.
TEXT ·quantizePow34BandsNEON(SB), NOSPLIT, $0-120
	MOVD   dst_base+0(FP), R1
	MOVD   src_base+24(FP), R0
	MOVD   widths_base+48(FP), R3
	MOVD   widths_len+56(FP), R4
	MOVD   scales_base+72(FP), R2
	MOVD   $rounding+96(FP), R5
	VLD1R  (R5), [V29.D2]
	MOVD   $limit+104(FP), R5
	VLD1R  (R5), [V30.D2]
	MOVD   $z+112(FP), R5
	VLD1R  (R5), [V27.D2]
	MOVD   $0x8000000000000000, R5
	VDUP   R5, V31.D2
	CBZ    R4, q34neon_done

q34neon_band:
	VLD1R  (R2), [V28.D2]
	MOVD   (R3), R6

q34neon_pair:
	CMP    $2, R6
	BLT    q34neon_single
	VLD1.P 16(R0), [V0.D2]
	WORD   $0x4EE0F802         // FABS V2.2D, V0.2D
	WORD   $0x6E7CDC42         // FMUL V2.2D, V2.2D, V28.2D
	WORD   $0x6EE2E766         // FCMGT V6.2D, V27.2D, V2.2D
	WORD   $0x6EB0A8C7         // UMAXV S7, V6.4S
	FMOVS  F7, R7
	CBNZW  R7, q34neon_pairlow
	WORD   $0x6EE1F844         // FSQRT V4.2D, V2.2D
	WORD   $0x6E64DC44         // FMUL V4.2D, V2.2D, V4.2D
	WORD   $0x6EE1F884         // FSQRT V4.2D, V4.2D
	WORD   $0x4E7DD484         // FADD V4.2D, V4.2D, V29.2D
	WORD   $0x4EFEC484         // FMINNM V4.2D, V4.2D, V30.2D
	WORD   $0x4EE0E806         // FCMLT V6.2D, V0.2D, #0
	VAND   V31.B16, V6.B16, V6.B16
	VEOR   V6.B16, V4.B16, V4.B16
	WORD   $0x4EE1B884         // FCVTZS V4.2D, V4.2D
	WORD   $0x0EA12884         // XTN V4.2S, V4.2D
	VST1.P [V4.S2], 8(R1)
	SUB    $2, R6
	B      q34neon_pair

q34neon_pairlow:
	WORD   $0x6EB1A8C7         // UMINV S7, V6.4S
	FMOVS  F7, R7
	CBNZW  R7, q34neon_pairzero
	VMOV   V6.D[0], R7
	CBNZ   R7, q34neon_pairhi
	FSQRTD F2, F4
	FMULD  F4, F2, F4
	FSQRTD F4, F4
	FADDD  F29, F4, F4
	FMINNMD F30, F4, F4
	FCVTZSDW F4, R8
	FCMPD  $(0.0), F0
	CNEGW  MI, R8, R8
	MOVW   R8, (R1)
	MOVW   ZR, 4(R1)
	ADD    $8, R1
	SUB    $2, R6
	B      q34neon_pair

q34neon_pairhi:
	VDUP   V2.D[1], V8.D2
	VDUP   V0.D[1], V9.D2
	FSQRTD F8, F4
	FMULD  F4, F8, F4
	FSQRTD F4, F4
	FADDD  F29, F4, F4
	FMINNMD F30, F4, F4
	FCVTZSDW F4, R8
	FCMPD  $(0.0), F9
	CNEGW  MI, R8, R8
	MOVW   ZR, (R1)
	MOVW   R8, 4(R1)
	ADD    $8, R1
	SUB    $2, R6
	B      q34neon_pair

q34neon_pairzero:
	MOVD.P ZR, 8(R1)
	SUB    $2, R6
	B      q34neon_pair

q34neon_single:
	CBZ    R6, q34neon_next
	FMOVD.P 8(R0), F0
	FABSD  F0, F2
	FMULD  F28, F2, F2
	FCMPD  F27, F2
	BMI    q34neon_singlezero
	FSQRTD F2, F4
	FMULD  F4, F2, F4
	FSQRTD F4, F4
	FADDD  F29, F4, F4
	FMINNMD F30, F4, F4
	FCVTZSDW F4, R8
	FCMPD  $(0.0), F0
	CNEGW  MI, R8, R8
	MOVW.P R8, 4(R1)
	B      q34neon_next

q34neon_singlezero:
	MOVW.P ZR, 4(R1)

q34neon_next:
	ADD    $8, R2
	ADD    $8, R3
	SUBS   $1, R4, R4
	BNE    q34neon_band

q34neon_done:
	RET

// func convolveValidNEON(dst, signal, kernel []float64)
//
// Valid convolution in blocks of 8 outputs, see CONVOLVE8. R0 is dst, R4 the number of blocks left and R8 the
// number of outputs behind them. One more block computes these. It ends with the last output, so it starts in
// the block before it and computes some of its outputs again.
//
// The caller guarantees len(dst) >= 8, len(kernel) >= 1 and len(signal) >= len(dst)+len(kernel)-1.
TEXT ·convolveValidNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R4
    MOVD signal_base+24(FP), R1
    MOVD kernel_base+48(FP), R2
    MOVD kernel_len+56(FP), R3
    AND $7, R4, R8
    LSR $3, R4                     // blocks of 8 outputs

cv_neon_block:
    CONVOLVE8

    VST1.P [V16.D2, V17.D2, V18.D2, V19.D2], 64(R0)
    ADD $64, R1
    SUB $1, R4
    CBNZ R4, cv_neon_block
    CBZ R8, cv_neon_done

    SUB $8, R8                     // R8 = -(outputs to go back)
    ADD R8<<3, R0
    ADD R8<<3, R1
    MOVD $1, R4
    MOVD $0, R8
    B cv_neon_block

cv_neon_done:
    RET
