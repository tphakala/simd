//go:build amd64

#include "textflag.h"

// Constants for abs (sign bit mask)
DATA absf64mask<>+0x00(SB)/8, $0x7fffffffffffffff
DATA absf64mask<>+0x08(SB)/8, $0x7fffffffffffffff
DATA absf64mask<>+0x10(SB)/8, $0x7fffffffffffffff
DATA absf64mask<>+0x18(SB)/8, $0x7fffffffffffffff
DATA absf64mask<>+0x20(SB)/8, $0x7fffffffffffffff
DATA absf64mask<>+0x28(SB)/8, $0x7fffffffffffffff
DATA absf64mask<>+0x30(SB)/8, $0x7fffffffffffffff
DATA absf64mask<>+0x38(SB)/8, $0x7fffffffffffffff
GLOBL absf64mask<>(SB), RODATA|NOPTR, $64

// Constants for Round (half away from zero): result = trunc(x) + copysign(1, x)
// when |x - trunc(x)| >= 0.5, otherwise result = trunc(x). Ties (|frac|==0.5)
// round away from zero, matching math.Round.
DATA roundf64_signmask<>+0x00(SB)/8, $0x8000000000000000
DATA roundf64_signmask<>+0x08(SB)/8, $0x8000000000000000
DATA roundf64_signmask<>+0x10(SB)/8, $0x8000000000000000
DATA roundf64_signmask<>+0x18(SB)/8, $0x8000000000000000
GLOBL roundf64_signmask<>(SB), RODATA|NOPTR, $32

DATA roundf64_absmask<>+0x00(SB)/8, $0x7fffffffffffffff
DATA roundf64_absmask<>+0x08(SB)/8, $0x7fffffffffffffff
DATA roundf64_absmask<>+0x10(SB)/8, $0x7fffffffffffffff
DATA roundf64_absmask<>+0x18(SB)/8, $0x7fffffffffffffff
GLOBL roundf64_absmask<>(SB), RODATA|NOPTR, $32

DATA roundf64_half<>+0x00(SB)/8, $0x3fe0000000000000
DATA roundf64_half<>+0x08(SB)/8, $0x3fe0000000000000
DATA roundf64_half<>+0x10(SB)/8, $0x3fe0000000000000
DATA roundf64_half<>+0x18(SB)/8, $0x3fe0000000000000
GLOBL roundf64_half<>(SB), RODATA|NOPTR, $32

DATA roundf64_one<>+0x00(SB)/8, $0x3ff0000000000000
DATA roundf64_one<>+0x08(SB)/8, $0x3ff0000000000000
DATA roundf64_one<>+0x10(SB)/8, $0x3ff0000000000000
DATA roundf64_one<>+0x18(SB)/8, $0x3ff0000000000000
GLOBL roundf64_one<>(SB), RODATA|NOPTR, $32

// ============================================================================
// AVX+FMA IMPLEMENTATIONS (256-bit, 4x float64 per iteration)
// ============================================================================

// func dotProductAVX(a, b []float64) float64
// Optimized with 4 independent accumulators to hide FMA latency (4 cycles).
// Processes 16 doubles per iteration for better instruction-level parallelism.
// Handles mismatched slice lengths: uses min(len(a), len(b)).
TEXT ·dotProductAVX(SB), NOSPLIT, $0-56
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX
    MOVQ b_len+32(FP), AX
    CMPQ AX, CX
    CMOVQLT AX, CX             // CX = min(len(a), len(b))
    MOVQ b_base+24(FP), DI

    // Initialize 4 independent accumulators
    VXORPD Y0, Y0, Y0          // acc0
    VXORPD Y3, Y3, Y3          // acc1
    VXORPD Y4, Y4, Y4          // acc2
    VXORPD Y5, Y5, Y5          // acc3

    // Process 16 elements per iteration (4 vectors × 4 doubles)
    MOVQ CX, AX
    SHRQ $4, AX                // len / 16
    JZ   dot_avx_loop4_check

dot_avx_loop16:
    // Load and FMA for acc0
    VMOVUPD (SI), Y1
    VMOVUPD (DI), Y2
    VFMADD231PD Y1, Y2, Y0

    // Load and FMA for acc1
    VMOVUPD 32(SI), Y1
    VMOVUPD 32(DI), Y2
    VFMADD231PD Y1, Y2, Y3

    // Load and FMA for acc2
    VMOVUPD 64(SI), Y1
    VMOVUPD 64(DI), Y2
    VFMADD231PD Y1, Y2, Y4

    // Load and FMA for acc3
    VMOVUPD 96(SI), Y1
    VMOVUPD 96(DI), Y2
    VFMADD231PD Y1, Y2, Y5

    ADDQ $128, SI
    ADDQ $128, DI
    DECQ AX
    JNZ  dot_avx_loop16

    // Combine accumulators: Y0 = Y0 + Y3 + Y4 + Y5
    VADDPD Y3, Y0, Y0
    VADDPD Y4, Y0, Y0
    VADDPD Y5, Y0, Y0

dot_avx_loop4_check:
    // Handle remaining 4-element chunks
    ANDQ $15, CX
    MOVQ CX, AX
    SHRQ $2, AX
    JZ   dot_avx_remainder

dot_avx_loop4:
    VMOVUPD (SI), Y1
    VMOVUPD (DI), Y2
    VFMADD231PD Y1, Y2, Y0
    ADDQ $32, SI
    ADDQ $32, DI
    DECQ AX
    JNZ  dot_avx_loop4

dot_avx_remainder:
    // Reduce Y0 to scalar
    VEXTRACTF128 $1, Y0, X1
    VADDPD X1, X0, X0
    VHADDPD X0, X0, X0

    // Handle remaining 1-3 elements
    ANDQ $3, CX
    JZ   dot_avx_done

dot_avx_scalar:
    VMOVSD (SI), X1
    VMOVSD (DI), X2
    VFMADD231SD X1, X2, X0
    ADDQ $8, SI
    ADDQ $8, DI
    DECQ CX
    JNZ  dot_avx_scalar

dot_avx_done:
    VMOVSD X0, ret+48(FP)
    VZEROUPPER
    RET

// func addAVX(dst, a, b []float64)
TEXT ·addAVX(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVQ b_base+48(FP), DI

    MOVQ CX, AX
    SHRQ $2, AX
    JZ   add_avx_remainder

add_avx_loop4:
    VMOVUPD (SI), Y0
    VMOVUPD (DI), Y1
    VADDPD Y0, Y1, Y2
    VMOVUPD Y2, (DX)
    ADDQ $32, SI
    ADDQ $32, DI
    ADDQ $32, DX
    DECQ AX
    JNZ  add_avx_loop4

add_avx_remainder:
    ANDQ $3, CX
    JZ   add_avx_done

add_avx_scalar:
    VMOVSD (SI), X0
    VADDSD (DI), X0, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DI
    ADDQ $8, DX
    DECQ CX
    JNZ  add_avx_scalar

add_avx_done:
    VZEROUPPER
    RET

// func subAVX(dst, a, b []float64)
TEXT ·subAVX(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVQ b_base+48(FP), DI

    MOVQ CX, AX
    SHRQ $2, AX
    JZ   sub_avx_remainder

sub_avx_loop4:
    VMOVUPD (SI), Y0
    VMOVUPD (DI), Y1
    VSUBPD Y1, Y0, Y2
    VMOVUPD Y2, (DX)
    ADDQ $32, SI
    ADDQ $32, DI
    ADDQ $32, DX
    DECQ AX
    JNZ  sub_avx_loop4

sub_avx_remainder:
    ANDQ $3, CX
    JZ   sub_avx_done

sub_avx_scalar:
    VMOVSD (SI), X0
    VSUBSD (DI), X0, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DI
    ADDQ $8, DX
    DECQ CX
    JNZ  sub_avx_scalar

sub_avx_done:
    VZEROUPPER
    RET

// func mulAVX(dst, a, b []float64)
TEXT ·mulAVX(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVQ b_base+48(FP), DI

    MOVQ CX, AX
    SHRQ $2, AX
    JZ   mul_avx_remainder

mul_avx_loop4:
    VMOVUPD (SI), Y0
    VMOVUPD (DI), Y1
    VMULPD Y0, Y1, Y2
    VMOVUPD Y2, (DX)
    ADDQ $32, SI
    ADDQ $32, DI
    ADDQ $32, DX
    DECQ AX
    JNZ  mul_avx_loop4

mul_avx_remainder:
    ANDQ $3, CX
    JZ   mul_avx_done

mul_avx_scalar:
    VMOVSD (SI), X0
    VMULSD (DI), X0, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DI
    ADDQ $8, DX
    DECQ CX
    JNZ  mul_avx_scalar

mul_avx_done:
    VZEROUPPER
    RET

// func divAVX(dst, a, b []float64)
//
// Division Latency Hiding via 4x Loop Unrolling
// =============================================
// VDIVPD has high latency (~13 cycles) but good throughput (~8 cycles).
// This means the CPU can have multiple divisions in-flight simultaneously.
// By issuing 4 independent VDIVPD instructions per iteration, we allow
// the CPU's out-of-order execution to overlap their execution, achieving
// closer to the theoretical throughput limit.
//
// Without unrolling: Each iteration waits for previous VDIVPD to complete
// With 4x unrolling: 4 VDIVPDs can execute in parallel across iterations
//
// Timing (Alder Lake P-core, from uops.info):
//   - VDIVPD YMM latency: ≤13 cycles
//   - VDIVPD YMM throughput: 8.00 cycles (can start new div every 8 cycles)
//
TEXT ·divAVX(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVQ b_base+48(FP), DI

    // Process 16 elements per iteration (4 vectors × 4 doubles)
    // This allows 4 independent VDIVPD operations to be in-flight
    MOVQ CX, AX
    SHRQ $4, AX                // len / 16
    JZ   div_avx_loop4_check

div_avx_loop16:
    // Load 4 vectors from a (128 bytes total)
    VMOVUPD 0(SI), Y0
    VMOVUPD 32(SI), Y2
    VMOVUPD 64(SI), Y4
    VMOVUPD 96(SI), Y6
    // Load 4 vectors from b (128 bytes total)
    VMOVUPD 0(DI), Y1
    VMOVUPD 32(DI), Y3
    VMOVUPD 64(DI), Y5
    VMOVUPD 96(DI), Y7
    // Issue 4 independent divisions - no data dependencies between them
    // CPU can execute these in parallel using pipelined divider unit
    VDIVPD Y1, Y0, Y0
    VDIVPD Y3, Y2, Y2
    VDIVPD Y5, Y4, Y4
    VDIVPD Y7, Y6, Y6
    // Store results (128 bytes total)
    VMOVUPD Y0, 0(DX)
    VMOVUPD Y2, 32(DX)
    VMOVUPD Y4, 64(DX)
    VMOVUPD Y6, 96(DX)
    ADDQ $128, SI
    ADDQ $128, DI
    ADDQ $128, DX
    DECQ AX
    JNZ  div_avx_loop16

div_avx_loop4_check:
    // Handle remaining 4-element chunks
    ANDQ $15, CX
    MOVQ CX, AX
    SHRQ $2, AX
    JZ   div_avx_remainder

div_avx_loop4:
    VMOVUPD (SI), Y0
    VMOVUPD (DI), Y1
    VDIVPD Y1, Y0, Y2
    VMOVUPD Y2, (DX)
    ADDQ $32, SI
    ADDQ $32, DI
    ADDQ $32, DX
    DECQ AX
    JNZ  div_avx_loop4

div_avx_remainder:
    ANDQ $3, CX
    JZ   div_avx_done

div_avx_scalar:
    VMOVSD (SI), X0
    VDIVSD (DI), X0, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DI
    ADDQ $8, DX
    DECQ CX
    JNZ  div_avx_scalar

div_avx_done:
    VZEROUPPER
    RET

// func scaleAVX(dst, a []float64, s float64)
TEXT ·scaleAVX(SB), NOSPLIT, $0-56
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    VBROADCASTSD s+48(FP), Y1

    MOVQ CX, AX
    SHRQ $2, AX
    JZ   scale_avx_remainder

scale_avx_loop4:
    VMOVUPD (SI), Y0
    VMULPD Y0, Y1, Y2
    VMOVUPD Y2, (DX)
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ AX
    JNZ  scale_avx_loop4

scale_avx_remainder:
    ANDQ $3, CX
    JZ   scale_avx_done
    VMOVSD s+48(FP), X1

scale_avx_scalar:
    VMOVSD (SI), X0
    VMULSD X0, X1, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  scale_avx_scalar

scale_avx_done:
    VZEROUPPER
    RET

// func addScalarAVX(dst, a []float64, s float64)
TEXT ·addScalarAVX(SB), NOSPLIT, $0-56
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    VBROADCASTSD s+48(FP), Y1

    MOVQ CX, AX
    SHRQ $2, AX
    JZ   addsc_avx_remainder

addsc_avx_loop4:
    VMOVUPD (SI), Y0
    VADDPD Y0, Y1, Y2
    VMOVUPD Y2, (DX)
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ AX
    JNZ  addsc_avx_loop4

addsc_avx_remainder:
    ANDQ $3, CX
    JZ   addsc_avx_done
    VMOVSD s+48(FP), X1

addsc_avx_scalar:
    VMOVSD (SI), X0
    VADDSD X0, X1, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  addsc_avx_scalar

addsc_avx_done:
    VZEROUPPER
    RET

// func affineAVX(dst, a []float64, alpha, beta float64)
// dst[i] = alpha*a[i] + beta. Split rounding (VMULPD then VADDPD, two roundings),
// bit-identical to scaleAVX then addScalarAVX. Never fuse to VFMADD: this kernel is
// behind hasAVX, which CPUs without FMA3 have, so it must stay FMA-free, and
// the two-rounding result is a numeric contract (mirrors the f32 #156 no-fuse guard).
TEXT ·affineAVX(SB), NOSPLIT, $0-64
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    VBROADCASTSD alpha+48(FP), Y1
    VBROADCASTSD beta+56(FP), Y2

    MOVQ CX, AX
    SHRQ $2, AX
    JZ   affine_avx_remainder

affine_avx_loop4:
    VMOVUPD (SI), Y0
    VMULPD Y0, Y1, Y0
    VADDPD Y0, Y2, Y0
    VMOVUPD Y0, (DX)
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ AX
    JNZ  affine_avx_loop4

affine_avx_remainder:
    ANDQ $3, CX
    JZ   affine_avx_done
    VMOVSD alpha+48(FP), X1
    VMOVSD beta+56(FP), X2

affine_avx_scalar:
    VMOVSD (SI), X0
    VMULSD X0, X1, X0
    VADDSD X0, X2, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  affine_avx_scalar

affine_avx_done:
    VZEROUPPER
    RET

// func sumAVX(a []float64) float64
// Optimized with 4 independent accumulators to hide ADD latency (4 cycles).
TEXT ·sumAVX(SB), NOSPLIT, $0-32
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX

    // Initialize 4 independent accumulators
    VXORPD Y0, Y0, Y0          // acc0
    VXORPD Y3, Y3, Y3          // acc1
    VXORPD Y4, Y4, Y4          // acc2
    VXORPD Y5, Y5, Y5          // acc3

    // Process 16 elements per iteration (4 vectors × 4 doubles)
    MOVQ CX, AX
    SHRQ $4, AX                // len / 16
    JZ   sum_avx_loop4_check

sum_avx_loop16:
    VADDPD (SI), Y0, Y0
    VADDPD 32(SI), Y3, Y3
    VADDPD 64(SI), Y4, Y4
    VADDPD 96(SI), Y5, Y5
    ADDQ $128, SI
    DECQ AX
    JNZ  sum_avx_loop16

    // Combine accumulators
    VADDPD Y3, Y0, Y0
    VADDPD Y4, Y0, Y0
    VADDPD Y5, Y0, Y0

sum_avx_loop4_check:
    // Handle remaining 4-element chunks
    ANDQ $15, CX
    MOVQ CX, AX
    SHRQ $2, AX
    JZ   sum_avx_remainder

sum_avx_loop4:
    VADDPD (SI), Y0, Y0
    ADDQ $32, SI
    DECQ AX
    JNZ  sum_avx_loop4

sum_avx_remainder:
    VEXTRACTF128 $1, Y0, X1
    VADDPD X1, X0, X0
    VHADDPD X0, X0, X0

    ANDQ $3, CX
    JZ   sum_avx_done

sum_avx_scalar:
    VMOVSD (SI), X1
    VADDSD X0, X1, X0
    ADDQ $8, SI
    DECQ CX
    JNZ  sum_avx_scalar

sum_avx_done:
    VMOVSD X0, ret+24(FP)
    VZEROUPPER
    RET

// func minAVX(a []float64) float64
TEXT ·minAVX(SB), NOSPLIT, $0-32
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX

    VMOVUPD (SI), Y0
    ADDQ $32, SI
    SUBQ $4, CX

    MOVQ CX, AX
    SHRQ $2, AX
    JZ   min_avx_reduce

min_avx_loop4:
    VMOVUPD (SI), Y1
    VMINPD Y0, Y1, Y0
    ADDQ $32, SI
    DECQ AX
    JNZ  min_avx_loop4

min_avx_reduce:
    VEXTRACTF128 $1, Y0, X1
    VMINPD X0, X1, X0
    VPERMILPD $1, X0, X1
    VMINSD X0, X1, X0

    ANDQ $3, CX
    JZ   min_avx_done

min_avx_scalar:
    VMOVSD (SI), X1
    VMINSD X0, X1, X0
    ADDQ $8, SI
    DECQ CX
    JNZ  min_avx_scalar

min_avx_done:
    VMOVSD X0, ret+24(FP)
    VZEROUPPER
    RET

// func maxAVX(a []float64) float64
TEXT ·maxAVX(SB), NOSPLIT, $0-32
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX

    VMOVUPD (SI), Y0
    ADDQ $32, SI
    SUBQ $4, CX

    MOVQ CX, AX
    SHRQ $2, AX
    JZ   max_avx_reduce

max_avx_loop4:
    VMOVUPD (SI), Y1
    VMAXPD Y0, Y1, Y0
    ADDQ $32, SI
    DECQ AX
    JNZ  max_avx_loop4

max_avx_reduce:
    VEXTRACTF128 $1, Y0, X1
    VMAXPD X0, X1, X0
    VPERMILPD $1, X0, X1
    VMAXSD X0, X1, X0

    ANDQ $3, CX
    JZ   max_avx_done

max_avx_scalar:
    VMOVSD (SI), X1
    VMAXSD X0, X1, X0
    ADDQ $8, SI
    DECQ CX
    JNZ  max_avx_scalar

max_avx_done:
    VMOVSD X0, ret+24(FP)
    VZEROUPPER
    RET

// func maxAbsAVX(a []float64) float64
// max_i |a[i]|. Mirrors maxAVX with the sign bit cleared (VANDPD absf64mask)
// on each loaded vector and the scalar tail before the running max.
TEXT ·maxAbsAVX(SB), NOSPLIT, $0-32
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX

    VMOVUPD absf64mask<>(SB), Y2   // Y2 = abs mask (X2 = low 128 for the tail)
    VMOVUPD (SI), Y0
    VANDPD Y0, Y2, Y0             // Y0 = |a[0:4]|
    ADDQ $32, SI
    SUBQ $4, CX

    MOVQ CX, AX
    SHRQ $2, AX
    JZ   maxabs_avx_reduce

maxabs_avx_loop4:
    VMOVUPD (SI), Y1
    VANDPD Y1, Y2, Y1
    VMAXPD Y0, Y1, Y0
    ADDQ $32, SI
    DECQ AX
    JNZ  maxabs_avx_loop4

maxabs_avx_reduce:
    VEXTRACTF128 $1, Y0, X1
    VMAXPD X0, X1, X0
    VPERMILPD $1, X0, X1
    VMAXSD X0, X1, X0

    ANDQ $3, CX
    JZ   maxabs_avx_done

maxabs_avx_scalar:
    VMOVSD (SI), X1
    VANDPD X1, X2, X1
    VMAXSD X0, X1, X0
    ADDQ $8, SI
    DECQ CX
    JNZ  maxabs_avx_scalar

maxabs_avx_done:
    VMOVSD X0, ret+24(FP)
    VZEROUPPER
    RET

// func absAVX(dst, a []float64)
TEXT ·absAVX(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI

    VMOVUPD absf64mask<>(SB), Y2

    MOVQ CX, AX
    SHRQ $2, AX
    JZ   abs_avx_remainder

abs_avx_loop4:
    VMOVUPD (SI), Y0
    VANDPD Y0, Y2, Y1
    VMOVUPD Y1, (DX)
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ AX
    JNZ  abs_avx_loop4

abs_avx_remainder:
    ANDQ $3, CX
    JZ   abs_avx_done

abs_avx_scalar:
    VMOVSD (SI), X0
    VANDPD X0, X2, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  abs_avx_scalar

abs_avx_done:
    VZEROUPPER
    RET

// func negAVX(dst, a []float64)
TEXT ·negAVX(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI

    VXORPD Y2, Y2, Y2

    MOVQ CX, AX
    SHRQ $2, AX
    JZ   neg_avx_remainder

neg_avx_loop4:
    VMOVUPD (SI), Y0
    VSUBPD Y0, Y2, Y1
    VMOVUPD Y1, (DX)
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ AX
    JNZ  neg_avx_loop4

neg_avx_remainder:
    ANDQ $3, CX
    JZ   neg_avx_done

neg_avx_scalar:
    VMOVSD (SI), X0
    VSUBSD X0, X2, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  neg_avx_scalar

neg_avx_done:
    VZEROUPPER
    RET

// func fmaAVX(dst, a, b, c []float64)
TEXT ·fmaAVX(SB), NOSPLIT, $0-96
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVQ b_base+48(FP), DI
    MOVQ c_base+72(FP), R8

    MOVQ CX, AX
    SHRQ $2, AX
    JZ   fma_avx_remainder

fma_avx_loop4:
    VMOVUPD (SI), Y0
    VMOVUPD (DI), Y1
    VMOVUPD (R8), Y2
    VFMADD213PD Y2, Y1, Y0
    VMOVUPD Y0, (DX)
    ADDQ $32, SI
    ADDQ $32, DI
    ADDQ $32, R8
    ADDQ $32, DX
    DECQ AX
    JNZ  fma_avx_loop4

fma_avx_remainder:
    ANDQ $3, CX
    JZ   fma_avx_done

fma_avx_scalar:
    VMOVSD (SI), X0
    VMOVSD (DI), X1
    VMOVSD (R8), X2
    VFMADD213SD X2, X1, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DI
    ADDQ $8, R8
    ADDQ $8, DX
    DECQ CX
    JNZ  fma_avx_scalar

fma_avx_done:
    VZEROUPPER
    RET

// func clampAVX(dst, a []float64, minVal, maxVal float64)
TEXT ·clampAVX(SB), NOSPLIT, $0-64
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    VBROADCASTSD minVal+48(FP), Y1
    VBROADCASTSD maxVal+56(FP), Y2

    MOVQ CX, AX
    SHRQ $2, AX
    JZ   clamp_avx_remainder

clamp_avx_loop4:
    VMOVUPD (SI), Y0
    VMAXPD Y0, Y1, Y0
    VMINPD Y0, Y2, Y0
    VMOVUPD Y0, (DX)
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ AX
    JNZ  clamp_avx_loop4

clamp_avx_remainder:
    ANDQ $3, CX
    JZ   clamp_avx_done
    VMOVSD minVal+48(FP), X1
    VMOVSD maxVal+56(FP), X2

clamp_avx_scalar:
    VMOVSD (SI), X0
    VMAXSD X0, X1, X0
    VMINSD X0, X2, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  clamp_avx_scalar

clamp_avx_done:
    VZEROUPPER
    RET

// func sqrtAVX(dst, a []float64)
//
// Square Root Latency Hiding via 4x Loop Unrolling
// =================================================
// VSQRTPD has high latency (~13 cycles) but good throughput (~9 cycles).
// Similar to division, we can have multiple sqrt operations in-flight.
// By issuing 4 independent VSQRTPD instructions per iteration, the CPU's
// pipelined execution unit can process them concurrently.
//
// Timing (Alder Lake P-core, from uops.info):
//   - VSQRTPD YMM latency: ≤13 cycles
//   - VSQRTPD YMM throughput: 9.00 cycles (can start new sqrt every 9 cycles)
//
TEXT ·sqrtAVX(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI

    // Process 16 elements per iteration (4 vectors × 4 doubles)
    // This allows 4 independent VSQRTPD operations to overlap
    MOVQ CX, AX
    SHRQ $4, AX                // len / 16
    JZ   sqrt_avx_loop4_check

sqrt_avx_loop16:
    // Load 4 vectors from source (128 bytes total)
    VMOVUPD 0(SI), Y0
    VMOVUPD 32(SI), Y2
    VMOVUPD 64(SI), Y4
    VMOVUPD 96(SI), Y6
    // Issue 4 independent sqrts - no data dependencies between them
    // CPU can execute these in parallel using pipelined sqrt unit
    VSQRTPD Y0, Y0
    VSQRTPD Y2, Y2
    VSQRTPD Y4, Y4
    VSQRTPD Y6, Y6
    // Store results (128 bytes total)
    VMOVUPD Y0, 0(DX)
    VMOVUPD Y2, 32(DX)
    VMOVUPD Y4, 64(DX)
    VMOVUPD Y6, 96(DX)
    ADDQ $128, SI
    ADDQ $128, DX
    DECQ AX
    JNZ  sqrt_avx_loop16

sqrt_avx_loop4_check:
    // Handle remaining 4-element chunks
    ANDQ $15, CX
    MOVQ CX, AX
    SHRQ $2, AX
    JZ   sqrt_avx_remainder

sqrt_avx_loop4:
    VMOVUPD (SI), Y0
    VSQRTPD Y0, Y1
    VMOVUPD Y1, (DX)
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ AX
    JNZ  sqrt_avx_loop4

sqrt_avx_remainder:
    ANDQ $3, CX
    JZ   sqrt_avx_done

sqrt_avx_scalar:
    VMOVSD (SI), X0
    VSQRTSD X0, X0, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  sqrt_avx_scalar

sqrt_avx_done:
    VZEROUPPER
    RET

// 1.0 in IEEE 754 double precision, the broadcast source for reciprocalAVX.
// It lives in memory rather than being materialized in a register because
// VBROADCASTSD only takes an m64 source under AVX1; the register-source
// (ymm, xmm) form was added by AVX2. This kernel is selected by BOTH the AVX+FMA
// tier and the AVX-without-FMA tier, which is what made it the widest of the
// five: an AVX1-only part reaches it, meaning Sandy Bridge, Ivy Bridge, and
// original Bulldozer (which has AVX and FMA4 but neither FMA3 nor AVX2). See
// #197.
//
// A dedicated 8-byte symbol rather than the first quadword of the existing
// 32-byte roundf64_one<>/sigmoid_one64<> splats: those belong to other kernels,
// and sharing would make this kernel's correctness depend on a constant it does
// not own. Broadcast source only, so 8 bytes is the whole symbol; do not turn it
// into a 256-bit load.
DATA recip64_one<>+0x00(SB)/8, $0x3FF0000000000000
GLOBL recip64_one<>(SB), RODATA|NOPTR, $8

// func reciprocalAVX(dst, a []float64)
//
// Reciprocal via Division with Latency Hiding
// ============================================
// Computes 1.0/a[i] using VDIVPD. While approximate reciprocal instructions
// exist (VRCPPS for float32), they only provide ~12-bit precision. For full
// IEEE 754 precision, we use actual division with 1.0 as the dividend.
//
// Same latency hiding strategy as divAVX: 4x unrolling allows 4 independent
// VDIVPD operations to overlap, hiding the ~13 cycle latency.
//
// Timing (Alder Lake P-core, from uops.info):
//   - VDIVPD YMM latency: ≤13 cycles
//   - VDIVPD YMM throughput: 8.00 cycles
//
TEXT ·reciprocalAVX(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI

    // Broadcast 1.0 to Y3 (preserved across all iterations).
    // AVX1 encoding: m64 source, not the AVX2-only register source.
    VBROADCASTSD recip64_one<>(SB), Y3

    // Process 16 elements per iteration (4 vectors × 4 doubles)
    // This allows 4 independent VDIVPD operations to be in-flight
    MOVQ CX, AX
    SHRQ $4, AX                // len / 16
    JZ   recip_avx_loop4_check

recip_avx_loop16:
    // Load 4 vectors from source (128 bytes total)
    VMOVUPD 0(SI), Y0
    VMOVUPD 32(SI), Y1
    VMOVUPD 64(SI), Y2
    VMOVUPD 96(SI), Y4
    // Issue 4 independent divisions: dst[i] = 1.0 / a[i]
    // No data dependencies - CPU can execute in parallel
    VDIVPD Y0, Y3, Y0
    VDIVPD Y1, Y3, Y1
    VDIVPD Y2, Y3, Y2
    VDIVPD Y4, Y3, Y4
    // Store results (128 bytes total)
    VMOVUPD Y0, 0(DX)
    VMOVUPD Y1, 32(DX)
    VMOVUPD Y2, 64(DX)
    VMOVUPD Y4, 96(DX)
    ADDQ $128, SI
    ADDQ $128, DX
    DECQ AX
    JNZ  recip_avx_loop16

recip_avx_loop4_check:
    // Handle remaining 4-element chunks
    ANDQ $15, CX
    MOVQ CX, AX
    SHRQ $2, AX
    JZ   recip_avx_remainder

recip_avx_loop4:
    VMOVUPD (SI), Y0
    VDIVPD Y0, Y3, Y1
    VMOVUPD Y1, (DX)
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ AX
    JNZ  recip_avx_loop4

recip_avx_remainder:
    ANDQ $3, CX
    JZ   recip_avx_done

recip_avx_scalar:
    VMOVSD (SI), X0
    VDIVSD X0, X3, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  recip_avx_scalar

recip_avx_done:
    VZEROUPPER
    RET

// func varianceAVX(a []float64, mean float64) float64
// Uses 4 accumulators to avoid FMA dependency chain stalls
TEXT ·varianceAVX(SB), NOSPLIT, $0-40
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX
    VBROADCASTSD mean+24(FP), Y2

    // Initialize 4 accumulators for parallel reduction
    VXORPD Y0, Y0, Y0
    VXORPD Y3, Y3, Y3
    VXORPD Y4, Y4, Y4
    VXORPD Y5, Y5, Y5

    // Process 16 elements (4 vectors) per iteration
    MOVQ CX, AX
    SHRQ $4, AX           // len / 16
    JZ   var_avx_loop4

var_avx_loop16:
    VMOVUPD 0(SI), Y1
    VSUBPD Y2, Y1, Y1
    VFMADD231PD Y1, Y1, Y0

    VMOVUPD 32(SI), Y1
    VSUBPD Y2, Y1, Y1
    VFMADD231PD Y1, Y1, Y3

    VMOVUPD 64(SI), Y1
    VSUBPD Y2, Y1, Y1
    VFMADD231PD Y1, Y1, Y4

    VMOVUPD 96(SI), Y1
    VSUBPD Y2, Y1, Y1
    VFMADD231PD Y1, Y1, Y5

    ADDQ $128, SI
    DECQ AX
    JNZ  var_avx_loop16

    // Combine accumulators
    VADDPD Y3, Y0, Y0
    VADDPD Y5, Y4, Y4
    VADDPD Y4, Y0, Y0

var_avx_loop4:
    // Handle remaining groups of 4
    MOVQ CX, AX
    ANDQ $12, AX          // (len % 16) & ~3 = remaining complete vectors
    SHRQ $2, AX
    JZ   var_avx_remainder

var_avx_loop4_inner:
    VMOVUPD (SI), Y1
    VSUBPD Y2, Y1, Y1
    VFMADD231PD Y1, Y1, Y0
    ADDQ $32, SI
    DECQ AX
    JNZ  var_avx_loop4_inner

var_avx_remainder:
    VEXTRACTF128 $1, Y0, X1
    VADDPD X1, X0, X0
    VHADDPD X0, X0, X0

    ANDQ $3, CX
    JZ   var_avx_divide
    VMOVSD mean+24(FP), X2

var_avx_scalar:
    VMOVSD (SI), X1
    VSUBSD X2, X1, X1
    VFMADD231SD X1, X1, X0
    ADDQ $8, SI
    DECQ CX
    JNZ  var_avx_scalar

var_avx_divide:
    // Divide by n. VEX convert, not CVTSQ2SD. The upper YMM halves are always
    // dirty here: VBROADCASTSD and the VXORPD accumulator init run
    // unconditionally at entry and the kernel's only VZEROUPPER is below, so the
    // legacy-SSE write to X1 paid an AVX-SSE transition. MEASURED at 2
    // assists.sse_avx_mix per call on an i7-1260P, at eight lengths from 0 to
    // 4096, and 0 after this change. X1's bits 127:64 are dead (VDIVSD takes
    // them from X0), so the merge source is free; X1 keeps this a
    // one-instruction drop-in. See #214.
    MOVQ a_len+8(FP), CX
    VCVTSI2SDQ CX, X1, X1
    VDIVSD X1, X0, X0
    VMOVSD X0, ret+32(FP)
    VZEROUPPER
    RET

// func euclideanDistanceAVX(a, b []float64) float64
// Optimized with 4 independent accumulators to hide FMA latency (4 cycles).
TEXT ·euclideanDistanceAVX(SB), NOSPLIT, $0-56
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX
    MOVQ b_base+24(FP), DI

    // Initialize 4 independent accumulators
    VXORPD Y0, Y0, Y0          // acc0
    VXORPD Y3, Y3, Y3          // acc1
    VXORPD Y4, Y4, Y4          // acc2
    VXORPD Y5, Y5, Y5          // acc3

    // Process 16 elements per iteration
    MOVQ CX, AX
    SHRQ $4, AX                // len / 16
    JZ   euclid_avx_loop4_check

euclid_avx_loop16:
    VMOVUPD (SI), Y1
    VMOVUPD (DI), Y2
    VSUBPD Y2, Y1, Y1
    VFMADD231PD Y1, Y1, Y0

    VMOVUPD 32(SI), Y1
    VMOVUPD 32(DI), Y2
    VSUBPD Y2, Y1, Y1
    VFMADD231PD Y1, Y1, Y3

    VMOVUPD 64(SI), Y1
    VMOVUPD 64(DI), Y2
    VSUBPD Y2, Y1, Y1
    VFMADD231PD Y1, Y1, Y4

    VMOVUPD 96(SI), Y1
    VMOVUPD 96(DI), Y2
    VSUBPD Y2, Y1, Y1
    VFMADD231PD Y1, Y1, Y5

    ADDQ $128, SI
    ADDQ $128, DI
    DECQ AX
    JNZ  euclid_avx_loop16

    // Combine accumulators
    VADDPD Y3, Y0, Y0
    VADDPD Y4, Y0, Y0
    VADDPD Y5, Y0, Y0

euclid_avx_loop4_check:
    ANDQ $15, CX
    MOVQ CX, AX
    SHRQ $2, AX
    JZ   euclid_avx_remainder

euclid_avx_loop4:
    VMOVUPD (SI), Y1
    VMOVUPD (DI), Y2
    VSUBPD Y2, Y1, Y1
    VFMADD231PD Y1, Y1, Y0
    ADDQ $32, SI
    ADDQ $32, DI
    DECQ AX
    JNZ  euclid_avx_loop4

euclid_avx_remainder:
    VEXTRACTF128 $1, Y0, X1
    VADDPD X1, X0, X0
    VHADDPD X0, X0, X0

    ANDQ $3, CX
    JZ   euclid_avx_sqrt

euclid_avx_scalar:
    VMOVSD (SI), X1
    VMOVSD (DI), X2
    VSUBSD X2, X1, X1
    VFMADD231SD X1, X1, X0
    ADDQ $8, SI
    ADDQ $8, DI
    DECQ CX
    JNZ  euclid_avx_scalar

euclid_avx_sqrt:
    VSQRTSD X0, X0, X0
    VMOVSD X0, ret+48(FP)
    VZEROUPPER
    RET

// ============================================================================
// AVX-512 IMPLEMENTATIONS (512-bit, 8x float64 per iteration)
// ============================================================================

// func dotProductAVX512(a, b []float64) float64
// Optimized with 4 independent accumulators to hide FMA latency.
// Processes 32 doubles per iteration (4 vectors × 8 doubles).
// Handles mismatched slice lengths: uses min(len(a), len(b)).
TEXT ·dotProductAVX512(SB), NOSPLIT, $0-56
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX
    MOVQ b_len+32(FP), AX
    CMPQ AX, CX
    CMOVQLT AX, CX             // CX = min(len(a), len(b))
    MOVQ b_base+24(FP), DI

    // Initialize 4 independent accumulators
    VPXORQ Z0, Z0, Z0          // acc0
    VPXORQ Z3, Z3, Z3          // acc1
    VPXORQ Z4, Z4, Z4          // acc2
    VPXORQ Z5, Z5, Z5          // acc3

    // Process 32 elements per iteration (4 vectors × 8 doubles)
    MOVQ CX, AX
    SHRQ $5, AX                // len / 32
    JZ   dot_512_loop8_check

dot_512_loop32:
    // Load and FMA for acc0
    VMOVUPD (SI), Z1
    VMOVUPD (DI), Z2
    VFMADD231PD Z1, Z2, Z0

    // Load and FMA for acc1
    VMOVUPD 64(SI), Z1
    VMOVUPD 64(DI), Z2
    VFMADD231PD Z1, Z2, Z3

    // Load and FMA for acc2
    VMOVUPD 128(SI), Z1
    VMOVUPD 128(DI), Z2
    VFMADD231PD Z1, Z2, Z4

    // Load and FMA for acc3
    VMOVUPD 192(SI), Z1
    VMOVUPD 192(DI), Z2
    VFMADD231PD Z1, Z2, Z5

    ADDQ $256, SI
    ADDQ $256, DI
    DECQ AX
    JNZ  dot_512_loop32

    // Combine accumulators: Z0 = Z0 + Z3 + Z4 + Z5
    VADDPD Z3, Z0, Z0
    VADDPD Z4, Z0, Z0
    VADDPD Z5, Z0, Z0

dot_512_loop8_check:
    // Handle remaining 8-element chunks
    ANDQ $31, CX
    MOVQ CX, AX
    SHRQ $3, AX
    JZ   dot_512_remainder

dot_512_loop8:
    VMOVUPD (SI), Z1
    VMOVUPD (DI), Z2
    VFMADD231PD Z1, Z2, Z0
    ADDQ $64, SI
    ADDQ $64, DI
    DECQ AX
    JNZ  dot_512_loop8

dot_512_remainder:
    // Reduce Z0 to scalar
    VEXTRACTF64X4 $1, Z0, Y1
    VADDPD Y1, Y0, Y0
    VEXTRACTF128 $1, Y0, X1
    VADDPD X1, X0, X0
    VHADDPD X0, X0, X0

    ANDQ $7, CX
    JZ   dot_512_done

dot_512_scalar:
    VMOVSD (SI), X1
    VMOVSD (DI), X2
    VFMADD231SD X1, X2, X0
    ADDQ $8, SI
    ADDQ $8, DI
    DECQ CX
    JNZ  dot_512_scalar

dot_512_done:
    VMOVSD X0, ret+48(FP)
    VZEROUPPER
    RET

// func dotProduct4AVX(results, row0, row1, row2, row3, vec *float64, n int)
// Computes four dot products against the same vec, reusing each vec load.
// Two accumulator banks per row (a/b) hide FMA latency; 16 doubles per row per
// main iteration (4 chunks of 4 lanes). Tail reuses dotProductAVX's reduction.
TEXT ·dotProduct4AVX(SB), NOSPLIT, $0-56
    MOVQ results+0(FP), DX
    MOVQ row0+8(FP), SI
    MOVQ row1+16(FP), R8
    MOVQ row2+24(FP), R9
    MOVQ row3+32(FP), R10
    MOVQ vec+40(FP), DI
    MOVQ n+48(FP), CX

    VXORPD Y0, Y0, Y0          // acc0a
    VXORPD Y3, Y3, Y3          // acc1a
    VXORPD Y4, Y4, Y4          // acc2a
    VXORPD Y5, Y5, Y5          // acc3a
    VXORPD Y6, Y6, Y6          // acc0b
    VXORPD Y7, Y7, Y7          // acc1b
    VXORPD Y8, Y8, Y8          // acc2b
    VXORPD Y9, Y9, Y9          // acc3b

    MOVQ CX, AX
    SHRQ $4, AX                // n / 16
    JZ   dot4_avx_loop4_check

dot4_avx_loop16:
    VMOVUPD (DI), Y1
    VMOVUPD (SI), Y2
    VFMADD231PD Y1, Y2, Y0
    VMOVUPD (R8), Y2
    VFMADD231PD Y1, Y2, Y3
    VMOVUPD (R9), Y2
    VFMADD231PD Y1, Y2, Y4
    VMOVUPD (R10), Y2
    VFMADD231PD Y1, Y2, Y5

    VMOVUPD 32(DI), Y1
    VMOVUPD 32(SI), Y2
    VFMADD231PD Y1, Y2, Y6
    VMOVUPD 32(R8), Y2
    VFMADD231PD Y1, Y2, Y7
    VMOVUPD 32(R9), Y2
    VFMADD231PD Y1, Y2, Y8
    VMOVUPD 32(R10), Y2
    VFMADD231PD Y1, Y2, Y9

    VMOVUPD 64(DI), Y1
    VMOVUPD 64(SI), Y2
    VFMADD231PD Y1, Y2, Y0
    VMOVUPD 64(R8), Y2
    VFMADD231PD Y1, Y2, Y3
    VMOVUPD 64(R9), Y2
    VFMADD231PD Y1, Y2, Y4
    VMOVUPD 64(R10), Y2
    VFMADD231PD Y1, Y2, Y5

    VMOVUPD 96(DI), Y1
    VMOVUPD 96(SI), Y2
    VFMADD231PD Y1, Y2, Y6
    VMOVUPD 96(R8), Y2
    VFMADD231PD Y1, Y2, Y7
    VMOVUPD 96(R9), Y2
    VFMADD231PD Y1, Y2, Y8
    VMOVUPD 96(R10), Y2
    VFMADD231PD Y1, Y2, Y9

    ADDQ $128, DI
    ADDQ $128, SI
    ADDQ $128, R8
    ADDQ $128, R9
    ADDQ $128, R10
    DECQ AX
    JNZ  dot4_avx_loop16

dot4_avx_loop4_check:
    ANDQ $15, CX
    MOVQ CX, AX
    SHRQ $2, AX
    JZ   dot4_avx_reduce

dot4_avx_loop4:
    VMOVUPD (DI), Y1
    VMOVUPD (SI), Y2
    VFMADD231PD Y1, Y2, Y0
    VMOVUPD (R8), Y2
    VFMADD231PD Y1, Y2, Y3
    VMOVUPD (R9), Y2
    VFMADD231PD Y1, Y2, Y4
    VMOVUPD (R10), Y2
    VFMADD231PD Y1, Y2, Y5
    ADDQ $32, DI
    ADDQ $32, SI
    ADDQ $32, R8
    ADDQ $32, R9
    ADDQ $32, R10
    DECQ AX
    JNZ  dot4_avx_loop4

dot4_avx_reduce:
    VADDPD Y6, Y0, Y0
    VADDPD Y7, Y3, Y3
    VADDPD Y8, Y4, Y4
    VADDPD Y9, Y5, Y5

    // Reduce acc0 into X0.
    VEXTRACTF128 $1, Y0, X1
    VADDPD X1, X0, X0
    VHADDPD X0, X0, X0

    // Reduce acc1 into X3.
    VEXTRACTF128 $1, Y3, X1
    VADDPD X1, X3, X3
    VHADDPD X3, X3, X3

    // Reduce acc2 into X4.
    VEXTRACTF128 $1, Y4, X1
    VADDPD X1, X4, X4
    VHADDPD X4, X4, X4

    // Reduce acc3 into X5.
    VEXTRACTF128 $1, Y5, X1
    VADDPD X1, X5, X5
    VHADDPD X5, X5, X5

    ANDQ $3, CX
    JZ   dot4_avx_done

dot4_avx_scalar:
    VMOVSD (DI), X1
    VMOVSD (SI), X2
    VFMADD231SD X1, X2, X0
    VMOVSD (R8), X2
    VFMADD231SD X1, X2, X3
    VMOVSD (R9), X2
    VFMADD231SD X1, X2, X4
    VMOVSD (R10), X2
    VFMADD231SD X1, X2, X5
    ADDQ $8, DI
    ADDQ $8, SI
    ADDQ $8, R8
    ADDQ $8, R9
    ADDQ $8, R10
    DECQ CX
    JNZ  dot4_avx_scalar

dot4_avx_done:
    VMOVSD X0, (DX)
    VMOVSD X3, 8(DX)
    VMOVSD X4, 16(DX)
    VMOVSD X5, 24(DX)
    VZEROUPPER
    RET

// func autocorrStep4AVX(acc, y, win *float64, n int)
// acc[j] += y[i]*win[i+j] for j in 0..3, i ascending from 0 to n-1, n >= 1. The four
// sums are the lanes of Y0. Separate VMULPD and VADDPD, never a VFMADD: the product
// rounds before the add, as in autocorrelateGo. The memory-source broadcast is AVX1.
TEXT ·autocorrStep4AVX(SB), NOSPLIT, $0-32
    MOVQ acc+0(FP), DI
    MOVQ y+8(FP), SI
    MOVQ win+16(FP), DX
    MOVQ n+24(FP), CX
    VMOVUPD 0(DI), Y0
    LEAQ (SI)(CX*8), SI        // index from the ends, CX counts up to zero
    LEAQ (DX)(CX*8), DX
    NEGQ CX

autocorrStep4AVX_loop:
    VBROADCASTSD (SI)(CX*8), Y8
    VMULPD 0(DX)(CX*8), Y8, Y9
    VADDPD Y9, Y0, Y0
    INCQ CX
    JNZ  autocorrStep4AVX_loop

    VMOVUPD Y0, 0(DI)
    VZEROUPPER
    RET

// func autocorrStep16AVX(acc, y, win *float64, n int)
// autocorrStep4AVX for j in 0..15, with the sums in Y0..Y3. Four independent chains of
// additions overlap, so this loop costs far less than four 4-lane ones.
TEXT ·autocorrStep16AVX(SB), NOSPLIT, $0-32
    MOVQ acc+0(FP), DI
    MOVQ y+8(FP), SI
    MOVQ win+16(FP), DX
    MOVQ n+24(FP), CX
    VMOVUPD 0(DI), Y0
    VMOVUPD 32(DI), Y1
    VMOVUPD 64(DI), Y2
    VMOVUPD 96(DI), Y3
    LEAQ (SI)(CX*8), SI        // index from the ends, CX counts up to zero
    LEAQ (DX)(CX*8), DX
    NEGQ CX

autocorrStep16AVX_loop:
    VBROADCASTSD (SI)(CX*8), Y8
    VMULPD 0(DX)(CX*8), Y8, Y9
    VADDPD Y9, Y0, Y0
    VMULPD 32(DX)(CX*8), Y8, Y10
    VADDPD Y10, Y1, Y1
    VMULPD 64(DX)(CX*8), Y8, Y11
    VADDPD Y11, Y2, Y2
    VMULPD 96(DX)(CX*8), Y8, Y12
    VADDPD Y12, Y3, Y3
    INCQ CX
    JNZ  autocorrStep16AVX_loop

    VMOVUPD Y0, 0(DI)
    VMOVUPD Y1, 32(DI)
    VMOVUPD Y2, 64(DI)
    VMOVUPD Y3, 96(DI)
    VZEROUPPER
    RET

// func dotProduct4AVX512(results, row0, row1, row2, row3, vec *float64, n int)
// Computes four dot products against the same vec, reusing each vec load.
// Two accumulator banks per row (a/b); 32 doubles per row per main iteration
// (4 chunks of 8 lanes). Reduction stays on AVX512F (VEXTRACTF64X4, no DQ),
// matching the AVX512F+VL dispatch gate.
TEXT ·dotProduct4AVX512(SB), NOSPLIT, $0-56
    MOVQ results+0(FP), DX
    MOVQ row0+8(FP), SI
    MOVQ row1+16(FP), R8
    MOVQ row2+24(FP), R9
    MOVQ row3+32(FP), R10
    MOVQ vec+40(FP), DI
    MOVQ n+48(FP), CX

    VPXORQ Z0, Z0, Z0          // acc0a
    VPXORQ Z3, Z3, Z3          // acc1a
    VPXORQ Z4, Z4, Z4          // acc2a
    VPXORQ Z5, Z5, Z5          // acc3a
    VPXORQ Z6, Z6, Z6          // acc0b
    VPXORQ Z7, Z7, Z7          // acc1b
    VPXORQ Z8, Z8, Z8          // acc2b
    VPXORQ Z9, Z9, Z9          // acc3b

    MOVQ CX, AX
    SHRQ $5, AX                // n / 32
    JZ   dot4_512_loop8_check

dot4_512_loop32:
    VMOVUPD (DI), Z1
    VMOVUPD (SI), Z2
    VFMADD231PD Z1, Z2, Z0
    VMOVUPD (R8), Z2
    VFMADD231PD Z1, Z2, Z3
    VMOVUPD (R9), Z2
    VFMADD231PD Z1, Z2, Z4
    VMOVUPD (R10), Z2
    VFMADD231PD Z1, Z2, Z5

    VMOVUPD 64(DI), Z1
    VMOVUPD 64(SI), Z2
    VFMADD231PD Z1, Z2, Z6
    VMOVUPD 64(R8), Z2
    VFMADD231PD Z1, Z2, Z7
    VMOVUPD 64(R9), Z2
    VFMADD231PD Z1, Z2, Z8
    VMOVUPD 64(R10), Z2
    VFMADD231PD Z1, Z2, Z9

    VMOVUPD 128(DI), Z1
    VMOVUPD 128(SI), Z2
    VFMADD231PD Z1, Z2, Z0
    VMOVUPD 128(R8), Z2
    VFMADD231PD Z1, Z2, Z3
    VMOVUPD 128(R9), Z2
    VFMADD231PD Z1, Z2, Z4
    VMOVUPD 128(R10), Z2
    VFMADD231PD Z1, Z2, Z5

    VMOVUPD 192(DI), Z1
    VMOVUPD 192(SI), Z2
    VFMADD231PD Z1, Z2, Z6
    VMOVUPD 192(R8), Z2
    VFMADD231PD Z1, Z2, Z7
    VMOVUPD 192(R9), Z2
    VFMADD231PD Z1, Z2, Z8
    VMOVUPD 192(R10), Z2
    VFMADD231PD Z1, Z2, Z9

    ADDQ $256, DI
    ADDQ $256, SI
    ADDQ $256, R8
    ADDQ $256, R9
    ADDQ $256, R10
    DECQ AX
    JNZ  dot4_512_loop32

dot4_512_loop8_check:
    ANDQ $31, CX
    MOVQ CX, AX
    SHRQ $3, AX
    JZ   dot4_512_reduce

dot4_512_loop8:
    VMOVUPD (DI), Z1
    VMOVUPD (SI), Z2
    VFMADD231PD Z1, Z2, Z0
    VMOVUPD (R8), Z2
    VFMADD231PD Z1, Z2, Z3
    VMOVUPD (R9), Z2
    VFMADD231PD Z1, Z2, Z4
    VMOVUPD (R10), Z2
    VFMADD231PD Z1, Z2, Z5
    ADDQ $64, DI
    ADDQ $64, SI
    ADDQ $64, R8
    ADDQ $64, R9
    ADDQ $64, R10
    DECQ AX
    JNZ  dot4_512_loop8

dot4_512_reduce:
    VADDPD Z6, Z0, Z0
    VADDPD Z7, Z3, Z3
    VADDPD Z8, Z4, Z4
    VADDPD Z9, Z5, Z5

    // Reduce acc0 into X0. VEXTRACTF64X4 (AVX512F) keeps the upper-256 extract
    // off the AVX512DQ path, matching the AVX512F+VL dispatch gate.
    VEXTRACTF64X4 $1, Z0, Y1
    VADDPD Y1, Y0, Y0
    VEXTRACTF128 $1, Y0, X1
    VADDPD X1, X0, X0
    VHADDPD X0, X0, X0

    // Reduce acc1 into X3.
    VEXTRACTF64X4 $1, Z3, Y1
    VADDPD Y1, Y3, Y3
    VEXTRACTF128 $1, Y3, X1
    VADDPD X1, X3, X3
    VHADDPD X3, X3, X3

    // Reduce acc2 into X4.
    VEXTRACTF64X4 $1, Z4, Y1
    VADDPD Y1, Y4, Y4
    VEXTRACTF128 $1, Y4, X1
    VADDPD X1, X4, X4
    VHADDPD X4, X4, X4

    // Reduce acc3 into X5.
    VEXTRACTF64X4 $1, Z5, Y1
    VADDPD Y1, Y5, Y5
    VEXTRACTF128 $1, Y5, X1
    VADDPD X1, X5, X5
    VHADDPD X5, X5, X5

    ANDQ $7, CX
    JZ   dot4_512_done

dot4_512_scalar:
    VMOVSD (DI), X1
    VMOVSD (SI), X2
    VFMADD231SD X1, X2, X0
    VMOVSD (R8), X2
    VFMADD231SD X1, X2, X3
    VMOVSD (R9), X2
    VFMADD231SD X1, X2, X4
    VMOVSD (R10), X2
    VFMADD231SD X1, X2, X5
    ADDQ $8, DI
    ADDQ $8, SI
    ADDQ $8, R8
    ADDQ $8, R9
    ADDQ $8, R10
    DECQ CX
    JNZ  dot4_512_scalar

dot4_512_done:
    VMOVSD X0, (DX)
    VMOVSD X3, 8(DX)
    VMOVSD X4, 16(DX)
    VMOVSD X5, 24(DX)
    VZEROUPPER
    RET

// func addAVX512(dst, a, b []float64)
TEXT ·addAVX512(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVQ b_base+48(FP), DI

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   add_512_remainder

add_512_loop8:
    VMOVUPD (SI), Z0
    VMOVUPD (DI), Z1
    VADDPD Z0, Z1, Z2
    VMOVUPD Z2, (DX)
    ADDQ $64, SI
    ADDQ $64, DI
    ADDQ $64, DX
    DECQ AX
    JNZ  add_512_loop8

add_512_remainder:
    ANDQ $7, CX
    JZ   add_512_done

add_512_scalar:
    VMOVSD (SI), X0
    VADDSD (DI), X0, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DI
    ADDQ $8, DX
    DECQ CX
    JNZ  add_512_scalar

add_512_done:
    VZEROUPPER
    RET

// func subAVX512(dst, a, b []float64)
TEXT ·subAVX512(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVQ b_base+48(FP), DI

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   sub_512_remainder

sub_512_loop8:
    VMOVUPD (SI), Z0
    VMOVUPD (DI), Z1
    VSUBPD Z1, Z0, Z2
    VMOVUPD Z2, (DX)
    ADDQ $64, SI
    ADDQ $64, DI
    ADDQ $64, DX
    DECQ AX
    JNZ  sub_512_loop8

sub_512_remainder:
    ANDQ $7, CX
    JZ   sub_512_done

sub_512_scalar:
    VMOVSD (SI), X0
    VSUBSD (DI), X0, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DI
    ADDQ $8, DX
    DECQ CX
    JNZ  sub_512_scalar

sub_512_done:
    VZEROUPPER
    RET

// func mulAVX512(dst, a, b []float64)
TEXT ·mulAVX512(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVQ b_base+48(FP), DI

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   mul_512_remainder

mul_512_loop8:
    VMOVUPD (SI), Z0
    VMOVUPD (DI), Z1
    VMULPD Z0, Z1, Z2
    VMOVUPD Z2, (DX)
    ADDQ $64, SI
    ADDQ $64, DI
    ADDQ $64, DX
    DECQ AX
    JNZ  mul_512_loop8

mul_512_remainder:
    ANDQ $7, CX
    JZ   mul_512_done

mul_512_scalar:
    VMOVSD (SI), X0
    VMULSD (DI), X0, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DI
    ADDQ $8, DX
    DECQ CX
    JNZ  mul_512_scalar

mul_512_done:
    VZEROUPPER
    RET

// func divAVX512(dst, a, b []float64)
// Optimized with 4x unrolling to hide VDIVPD latency.
TEXT ·divAVX512(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVQ b_base+48(FP), DI

    // Process 32 elements per iteration (4 vectors × 8 doubles)
    MOVQ CX, AX
    SHRQ $5, AX                // len / 32
    JZ   div_512_loop8_check

div_512_loop32:
    // Load 4 vectors from a
    VMOVUPD 0(SI), Z0
    VMOVUPD 64(SI), Z2
    VMOVUPD 128(SI), Z4
    VMOVUPD 192(SI), Z6
    // Load 4 vectors from b
    VMOVUPD 0(DI), Z1
    VMOVUPD 64(DI), Z3
    VMOVUPD 128(DI), Z5
    VMOVUPD 192(DI), Z7
    // Issue 4 independent divisions
    VDIVPD Z1, Z0, Z0
    VDIVPD Z3, Z2, Z2
    VDIVPD Z5, Z4, Z4
    VDIVPD Z7, Z6, Z6
    // Store results
    VMOVUPD Z0, 0(DX)
    VMOVUPD Z2, 64(DX)
    VMOVUPD Z4, 128(DX)
    VMOVUPD Z6, 192(DX)
    ADDQ $256, SI
    ADDQ $256, DI
    ADDQ $256, DX
    DECQ AX
    JNZ  div_512_loop32

div_512_loop8_check:
    // Handle remaining 8-element chunks
    ANDQ $31, CX
    MOVQ CX, AX
    SHRQ $3, AX
    JZ   div_512_remainder

div_512_loop8:
    VMOVUPD (SI), Z0
    VMOVUPD (DI), Z1
    VDIVPD Z1, Z0, Z2
    VMOVUPD Z2, (DX)
    ADDQ $64, SI
    ADDQ $64, DI
    ADDQ $64, DX
    DECQ AX
    JNZ  div_512_loop8

div_512_remainder:
    ANDQ $7, CX
    JZ   div_512_done

div_512_scalar:
    VMOVSD (SI), X0
    VDIVSD (DI), X0, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DI
    ADDQ $8, DX
    DECQ CX
    JNZ  div_512_scalar

div_512_done:
    VZEROUPPER
    RET

// func scaleAVX512(dst, a []float64, s float64)
TEXT ·scaleAVX512(SB), NOSPLIT, $0-56
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    VBROADCASTSD s+48(FP), Z1

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   scale_512_remainder

scale_512_loop8:
    VMOVUPD (SI), Z0
    VMULPD Z0, Z1, Z2
    VMOVUPD Z2, (DX)
    ADDQ $64, SI
    ADDQ $64, DX
    DECQ AX
    JNZ  scale_512_loop8

scale_512_remainder:
    ANDQ $7, CX
    JZ   scale_512_done
    VMOVSD s+48(FP), X1

scale_512_scalar:
    VMOVSD (SI), X0
    VMULSD X0, X1, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  scale_512_scalar

scale_512_done:
    VZEROUPPER
    RET

// func addScalarAVX512(dst, a []float64, s float64)
TEXT ·addScalarAVX512(SB), NOSPLIT, $0-56
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    VBROADCASTSD s+48(FP), Z1

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   addsc_512_remainder

addsc_512_loop8:
    VMOVUPD (SI), Z0
    VADDPD Z0, Z1, Z2
    VMOVUPD Z2, (DX)
    ADDQ $64, SI
    ADDQ $64, DX
    DECQ AX
    JNZ  addsc_512_loop8

addsc_512_remainder:
    ANDQ $7, CX
    JZ   addsc_512_done
    VMOVSD s+48(FP), X1

addsc_512_scalar:
    VMOVSD (SI), X0
    VADDSD X0, X1, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  addsc_512_scalar

addsc_512_done:
    VZEROUPPER
    RET

// func affineAVX512(dst, a []float64, alpha, beta float64)
// Split rounding (VMULPD then VADDPD); never fuse to VFMADD (mirrors the f32 #156 guard).
TEXT ·affineAVX512(SB), NOSPLIT, $0-64
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    VBROADCASTSD alpha+48(FP), Z1
    VBROADCASTSD beta+56(FP), Z2

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   affine_512_remainder

affine_512_loop8:
    VMOVUPD (SI), Z0
    VMULPD Z0, Z1, Z0
    VADDPD Z0, Z2, Z0
    VMOVUPD Z0, (DX)
    ADDQ $64, SI
    ADDQ $64, DX
    DECQ AX
    JNZ  affine_512_loop8

affine_512_remainder:
    ANDQ $7, CX
    JZ   affine_512_done
    VMOVSD alpha+48(FP), X1
    VMOVSD beta+56(FP), X2

affine_512_scalar:
    VMOVSD (SI), X0
    VMULSD X0, X1, X0
    VADDSD X0, X2, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  affine_512_scalar

affine_512_done:
    VZEROUPPER
    RET

// func sumAVX512(a []float64) float64
// Optimized with 4 independent accumulators to hide ADD latency (4 cycles).
TEXT ·sumAVX512(SB), NOSPLIT, $0-32
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX

    // Initialize 4 independent accumulators
    VPXORQ Z0, Z0, Z0          // acc0
    VPXORQ Z3, Z3, Z3          // acc1
    VPXORQ Z4, Z4, Z4          // acc2
    VPXORQ Z5, Z5, Z5          // acc3

    // Process 32 elements per iteration (4 vectors × 8 doubles)
    MOVQ CX, AX
    SHRQ $5, AX                // len / 32
    JZ   sum_512_loop8_check

sum_512_loop32:
    VADDPD (SI), Z0, Z0
    VADDPD 64(SI), Z3, Z3
    VADDPD 128(SI), Z4, Z4
    VADDPD 192(SI), Z5, Z5
    ADDQ $256, SI
    DECQ AX
    JNZ  sum_512_loop32

    // Combine accumulators
    VADDPD Z3, Z0, Z0
    VADDPD Z4, Z0, Z0
    VADDPD Z5, Z0, Z0

sum_512_loop8_check:
    ANDQ $31, CX
    MOVQ CX, AX
    SHRQ $3, AX
    JZ   sum_512_remainder

sum_512_loop8:
    VADDPD (SI), Z0, Z0
    ADDQ $64, SI
    DECQ AX
    JNZ  sum_512_loop8

sum_512_remainder:
    VEXTRACTF64X4 $1, Z0, Y1
    VADDPD Y1, Y0, Y0
    VEXTRACTF128 $1, Y0, X1
    VADDPD X1, X0, X0
    VHADDPD X0, X0, X0

    ANDQ $7, CX
    JZ   sum_512_done

sum_512_scalar:
    VMOVSD (SI), X1
    VADDSD X0, X1, X0
    ADDQ $8, SI
    DECQ CX
    JNZ  sum_512_scalar

sum_512_done:
    VMOVSD X0, ret+24(FP)
    VZEROUPPER
    RET

// func minAVX512(a []float64) float64
TEXT ·minAVX512(SB), NOSPLIT, $0-32
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX

    VMOVUPD (SI), Z0
    ADDQ $64, SI
    SUBQ $8, CX

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   min_512_reduce

min_512_loop8:
    VMOVUPD (SI), Z1
    VMINPD Z0, Z1, Z0
    ADDQ $64, SI
    DECQ AX
    JNZ  min_512_loop8

min_512_reduce:
    VEXTRACTF64X4 $1, Z0, Y1
    VMINPD Y0, Y1, Y0
    VEXTRACTF128 $1, Y0, X1
    VMINPD X0, X1, X0
    VPERMILPD $1, X0, X1
    VMINSD X0, X1, X0

    ANDQ $7, CX
    JZ   min_512_done

min_512_scalar:
    VMOVSD (SI), X1
    VMINSD X0, X1, X0
    ADDQ $8, SI
    DECQ CX
    JNZ  min_512_scalar

min_512_done:
    VMOVSD X0, ret+24(FP)
    VZEROUPPER
    RET

// func maxAVX512(a []float64) float64
TEXT ·maxAVX512(SB), NOSPLIT, $0-32
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX

    VMOVUPD (SI), Z0
    ADDQ $64, SI
    SUBQ $8, CX

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   max_512_reduce

max_512_loop8:
    VMOVUPD (SI), Z1
    VMAXPD Z0, Z1, Z0
    ADDQ $64, SI
    DECQ AX
    JNZ  max_512_loop8

max_512_reduce:
    VEXTRACTF64X4 $1, Z0, Y1
    VMAXPD Y0, Y1, Y0
    VEXTRACTF128 $1, Y0, X1
    VMAXPD X0, X1, X0
    VPERMILPD $1, X0, X1
    VMAXSD X0, X1, X0

    ANDQ $7, CX
    JZ   max_512_done

max_512_scalar:
    VMOVSD (SI), X1
    VMAXSD X0, X1, X0
    ADDQ $8, SI
    DECQ CX
    JNZ  max_512_scalar

max_512_done:
    VMOVSD X0, ret+24(FP)
    VZEROUPPER
    RET

// func absAVX512(dst, a []float64)
TEXT ·absAVX512(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI

    VMOVUPD absf64mask<>(SB), Z2

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   abs_512_remainder

abs_512_loop8:
    VMOVUPD (SI), Z0
    // VPANDQ (AVX512F) integer-domain AND: identical bits to VANDPD (AVX512DQ), no DQ dep.
    VPANDQ Z0, Z2, Z1
    VMOVUPD Z1, (DX)
    ADDQ $64, SI
    ADDQ $64, DX
    DECQ AX
    JNZ  abs_512_loop8

abs_512_remainder:
    ANDQ $7, CX
    JZ   abs_512_done

abs_512_scalar:
    VMOVSD (SI), X0
    VANDPD X0, X2, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  abs_512_scalar

abs_512_done:
    VZEROUPPER
    RET

// func negAVX512(dst, a []float64)
TEXT ·negAVX512(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI

    VPXORQ Z2, Z2, Z2

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   neg_512_remainder

neg_512_loop8:
    VMOVUPD (SI), Z0
    VSUBPD Z0, Z2, Z1
    VMOVUPD Z1, (DX)
    ADDQ $64, SI
    ADDQ $64, DX
    DECQ AX
    JNZ  neg_512_loop8

neg_512_remainder:
    ANDQ $7, CX
    JZ   neg_512_done

neg_512_scalar:
    VMOVSD (SI), X0
    VSUBSD X0, X2, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  neg_512_scalar

neg_512_done:
    VZEROUPPER
    RET

// func fmaAVX512(dst, a, b, c []float64)
TEXT ·fmaAVX512(SB), NOSPLIT, $0-96
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVQ b_base+48(FP), DI
    MOVQ c_base+72(FP), R8

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   fma_512_remainder

fma_512_loop8:
    VMOVUPD (SI), Z0
    VMOVUPD (DI), Z1
    VMOVUPD (R8), Z2
    VFMADD213PD Z2, Z1, Z0
    VMOVUPD Z0, (DX)
    ADDQ $64, SI
    ADDQ $64, DI
    ADDQ $64, R8
    ADDQ $64, DX
    DECQ AX
    JNZ  fma_512_loop8

fma_512_remainder:
    ANDQ $7, CX
    JZ   fma_512_done

fma_512_scalar:
    VMOVSD (SI), X0
    VMOVSD (DI), X1
    VMOVSD (R8), X2
    VFMADD213SD X2, X1, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DI
    ADDQ $8, R8
    ADDQ $8, DX
    DECQ CX
    JNZ  fma_512_scalar

fma_512_done:
    VZEROUPPER
    RET

// func clampAVX512(dst, a []float64, minVal, maxVal float64)
TEXT ·clampAVX512(SB), NOSPLIT, $0-64
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    VBROADCASTSD minVal+48(FP), Z1
    VBROADCASTSD maxVal+56(FP), Z2

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   clamp_512_remainder

clamp_512_loop8:
    VMOVUPD (SI), Z0
    VMAXPD Z0, Z1, Z0
    VMINPD Z0, Z2, Z0
    VMOVUPD Z0, (DX)
    ADDQ $64, SI
    ADDQ $64, DX
    DECQ AX
    JNZ  clamp_512_loop8

clamp_512_remainder:
    ANDQ $7, CX
    JZ   clamp_512_done
    VMOVSD minVal+48(FP), X1
    VMOVSD maxVal+56(FP), X2

clamp_512_scalar:
    VMOVSD (SI), X0
    VMAXSD X0, X1, X0
    VMINSD X0, X2, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  clamp_512_scalar

clamp_512_done:
    VZEROUPPER
    RET

// func sqrtAVX512(dst, a []float64)
// Optimized with 4x unrolling to hide VSQRTPD latency.
TEXT ·sqrtAVX512(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI

    // Process 32 elements per iteration (4 vectors × 8 doubles)
    MOVQ CX, AX
    SHRQ $5, AX                // len / 32
    JZ   sqrt_512_loop8_check

sqrt_512_loop32:
    // Load 4 vectors
    VMOVUPD 0(SI), Z0
    VMOVUPD 64(SI), Z2
    VMOVUPD 128(SI), Z4
    VMOVUPD 192(SI), Z6
    // Issue 4 independent sqrts
    VSQRTPD Z0, Z0
    VSQRTPD Z2, Z2
    VSQRTPD Z4, Z4
    VSQRTPD Z6, Z6
    // Store results
    VMOVUPD Z0, 0(DX)
    VMOVUPD Z2, 64(DX)
    VMOVUPD Z4, 128(DX)
    VMOVUPD Z6, 192(DX)
    ADDQ $256, SI
    ADDQ $256, DX
    DECQ AX
    JNZ  sqrt_512_loop32

sqrt_512_loop8_check:
    // Handle remaining 8-element chunks
    ANDQ $31, CX
    MOVQ CX, AX
    SHRQ $3, AX
    JZ   sqrt_512_remainder

sqrt_512_loop8:
    VMOVUPD (SI), Z0
    VSQRTPD Z0, Z1
    VMOVUPD Z1, (DX)
    ADDQ $64, SI
    ADDQ $64, DX
    DECQ AX
    JNZ  sqrt_512_loop8

sqrt_512_remainder:
    ANDQ $7, CX
    JZ   sqrt_512_done

sqrt_512_scalar:
    VMOVSD (SI), X0
    VSQRTSD X0, X0, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  sqrt_512_scalar

sqrt_512_done:
    VZEROUPPER
    RET

// func reciprocalAVX512(dst, a []float64)
// Optimized with 4x unrolling to hide VDIVPD latency.
TEXT ·reciprocalAVX512(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI

    // Load 1.0 for division
    MOVQ $0x3FF0000000000000, AX
    MOVQ AX, X3
    VBROADCASTSD X3, Z3

    // Process 32 elements per iteration (4 vectors × 8 doubles)
    MOVQ CX, AX
    SHRQ $5, AX                // len / 32
    JZ   recip_512_loop8_check

recip_512_loop32:
    // Load 4 vectors
    VMOVUPD 0(SI), Z0
    VMOVUPD 64(SI), Z1
    VMOVUPD 128(SI), Z2
    VMOVUPD 192(SI), Z4
    // Issue 4 independent divisions
    VDIVPD Z0, Z3, Z0
    VDIVPD Z1, Z3, Z1
    VDIVPD Z2, Z3, Z2
    VDIVPD Z4, Z3, Z4
    // Store results
    VMOVUPD Z0, 0(DX)
    VMOVUPD Z1, 64(DX)
    VMOVUPD Z2, 128(DX)
    VMOVUPD Z4, 192(DX)
    ADDQ $256, SI
    ADDQ $256, DX
    DECQ AX
    JNZ  recip_512_loop32

recip_512_loop8_check:
    // Handle remaining 8-element chunks
    ANDQ $31, CX
    MOVQ CX, AX
    SHRQ $3, AX
    JZ   recip_512_remainder

recip_512_loop8:
    VMOVUPD (SI), Z0
    VDIVPD Z0, Z3, Z1
    VMOVUPD Z1, (DX)
    ADDQ $64, SI
    ADDQ $64, DX
    DECQ AX
    JNZ  recip_512_loop8

recip_512_remainder:
    ANDQ $7, CX
    JZ   recip_512_done

recip_512_scalar:
    VMOVSD (SI), X0
    VDIVSD X0, X3, X0
    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  recip_512_scalar

recip_512_done:
    VZEROUPPER
    RET

// func varianceAVX512(a []float64, mean float64) float64
// Uses 4 accumulators to avoid FMA dependency chain stalls
TEXT ·varianceAVX512(SB), NOSPLIT, $0-40
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX
    VBROADCASTSD mean+24(FP), Z2

    // Initialize 4 accumulators for parallel reduction
    VPXORQ Z0, Z0, Z0
    VPXORQ Z3, Z3, Z3
    VPXORQ Z4, Z4, Z4
    VPXORQ Z5, Z5, Z5

    // Process 32 elements (4 vectors of 8) per iteration
    MOVQ CX, AX
    SHRQ $5, AX           // len / 32
    JZ   var_512_loop8

var_512_loop32:
    VMOVUPD 0(SI), Z1
    VSUBPD Z2, Z1, Z1
    VFMADD231PD Z1, Z1, Z0

    VMOVUPD 64(SI), Z1
    VSUBPD Z2, Z1, Z1
    VFMADD231PD Z1, Z1, Z3

    VMOVUPD 128(SI), Z1
    VSUBPD Z2, Z1, Z1
    VFMADD231PD Z1, Z1, Z4

    VMOVUPD 192(SI), Z1
    VSUBPD Z2, Z1, Z1
    VFMADD231PD Z1, Z1, Z5

    ADDQ $256, SI
    DECQ AX
    JNZ  var_512_loop32

    // Combine accumulators
    VADDPD Z3, Z0, Z0
    VADDPD Z5, Z4, Z4
    VADDPD Z4, Z0, Z0

var_512_loop8:
    // Handle remaining groups of 8
    MOVQ CX, AX
    ANDQ $24, AX          // (len % 32) & ~7 = remaining complete vectors
    SHRQ $3, AX
    JZ   var_512_remainder

var_512_loop8_inner:
    VMOVUPD (SI), Z1
    VSUBPD Z2, Z1, Z1
    VFMADD231PD Z1, Z1, Z0
    ADDQ $64, SI
    DECQ AX
    JNZ  var_512_loop8_inner

var_512_remainder:
    VEXTRACTF64X4 $1, Z0, Y1
    VADDPD Y1, Y0, Y0
    VEXTRACTF128 $1, Y0, X1
    VADDPD X1, X0, X0
    VHADDPD X0, X0, X0

    ANDQ $7, CX
    JZ   var_512_divide
    VMOVSD mean+24(FP), X2

var_512_scalar:
    VMOVSD (SI), X1
    VSUBSD X2, X1, X1
    VFMADD231SD X1, X1, X0
    ADDQ $8, SI
    DECQ CX
    JNZ  var_512_scalar

var_512_divide:
    // The same legacy-SSE write in the same position as var_avx_divide, fixed
    // the same way; X1's bits 127:64 are dead here too, so the merge source is
    // free. The assembler emits the VEX form of VCVTSI2SDQ (c4 e1 f3 2a c9,
    // checked with objdump), which every AVX-512 CPU supports, so the kernel's
    // tier does not change. NOT MEASURED: no AVX-512 hardware is available to
    // this project (#75/#96), so unlike var_avx_divide the assist count and the
    // bit-for-bit output of this kernel are unverified. See #214.
    MOVQ a_len+8(FP), CX
    VCVTSI2SDQ CX, X1, X1
    VDIVSD X1, X0, X0
    VMOVSD X0, ret+32(FP)
    VZEROUPPER
    RET

// func euclideanDistanceAVX512(a, b []float64) float64
// Optimized with 4 independent accumulators to hide FMA latency (4 cycles).
TEXT ·euclideanDistanceAVX512(SB), NOSPLIT, $0-56
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX
    MOVQ b_base+24(FP), DI

    // Initialize 4 independent accumulators
    VPXORQ Z0, Z0, Z0          // acc0
    VPXORQ Z3, Z3, Z3          // acc1
    VPXORQ Z4, Z4, Z4          // acc2
    VPXORQ Z5, Z5, Z5          // acc3

    // Process 32 elements per iteration
    MOVQ CX, AX
    SHRQ $5, AX                // len / 32
    JZ   euclid_512_loop8_check

euclid_512_loop32:
    VMOVUPD (SI), Z1
    VMOVUPD (DI), Z2
    VSUBPD Z2, Z1, Z1
    VFMADD231PD Z1, Z1, Z0

    VMOVUPD 64(SI), Z1
    VMOVUPD 64(DI), Z2
    VSUBPD Z2, Z1, Z1
    VFMADD231PD Z1, Z1, Z3

    VMOVUPD 128(SI), Z1
    VMOVUPD 128(DI), Z2
    VSUBPD Z2, Z1, Z1
    VFMADD231PD Z1, Z1, Z4

    VMOVUPD 192(SI), Z1
    VMOVUPD 192(DI), Z2
    VSUBPD Z2, Z1, Z1
    VFMADD231PD Z1, Z1, Z5

    ADDQ $256, SI
    ADDQ $256, DI
    DECQ AX
    JNZ  euclid_512_loop32

    // Combine accumulators
    VADDPD Z3, Z0, Z0
    VADDPD Z4, Z0, Z0
    VADDPD Z5, Z0, Z0

euclid_512_loop8_check:
    ANDQ $31, CX
    MOVQ CX, AX
    SHRQ $3, AX
    JZ   euclid_512_remainder

euclid_512_loop8:
    VMOVUPD (SI), Z1
    VMOVUPD (DI), Z2
    VSUBPD Z2, Z1, Z1
    VFMADD231PD Z1, Z1, Z0
    ADDQ $64, SI
    ADDQ $64, DI
    DECQ AX
    JNZ  euclid_512_loop8

euclid_512_remainder:
    VEXTRACTF64X4 $1, Z0, Y1
    VADDPD Y1, Y0, Y0
    VEXTRACTF128 $1, Y0, X1
    VADDPD X1, X0, X0
    VHADDPD X0, X0, X0

    ANDQ $7, CX
    JZ   euclid_512_sqrt

euclid_512_scalar:
    VMOVSD (SI), X1
    VMOVSD (DI), X2
    VSUBSD X2, X1, X1
    VFMADD231SD X1, X1, X0
    ADDQ $8, SI
    ADDQ $8, DI
    DECQ CX
    JNZ  euclid_512_scalar

euclid_512_sqrt:
    VSQRTSD X0, X0, X0
    VMOVSD X0, ret+48(FP)
    VZEROUPPER
    RET

// ============================================================================
// SSE2 IMPLEMENTATIONS (128-bit, 2x float64 per iteration)
// ============================================================================

// func dotProductSSE2(a, b []float64) float64
// Handles mismatched slice lengths: uses min(len(a), len(b)).
TEXT ·dotProductSSE2(SB), NOSPLIT, $0-56
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX
    MOVQ b_len+32(FP), AX
    CMPQ AX, CX
    CMOVQLT AX, CX             // CX = min(len(a), len(b))
    MOVQ b_base+24(FP), DI

    XORPD X0, X0

    MOVQ CX, AX
    SHRQ $1, AX
    JZ   dot_sse2_remainder

dot_sse2_loop2:
    MOVUPD (SI), X1
    MOVUPD (DI), X2
    MULPD X2, X1
    ADDPD X1, X0
    ADDQ $16, SI
    ADDQ $16, DI
    DECQ AX
    JNZ  dot_sse2_loop2

dot_sse2_remainder:
    // Reduce X0
    MOVAPD X0, X1
    SHUFPD $1, X1, X1
    ADDSD X1, X0

    ANDQ $1, CX
    JZ   dot_sse2_done

    MOVSD (SI), X1
    MOVSD (DI), X2
    MULSD X2, X1
    ADDSD X1, X0

dot_sse2_done:
    MOVSD X0, ret+48(FP)
    RET

// func addSSE2(dst, a, b []float64)
TEXT ·addSSE2(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVQ b_base+48(FP), DI

    MOVQ CX, AX
    SHRQ $1, AX
    JZ   add_sse2_remainder

add_sse2_loop2:
    MOVUPD (SI), X0
    MOVUPD (DI), X1
    ADDPD X1, X0
    MOVUPD X0, (DX)
    ADDQ $16, SI
    ADDQ $16, DI
    ADDQ $16, DX
    DECQ AX
    JNZ  add_sse2_loop2

add_sse2_remainder:
    ANDQ $1, CX
    JZ   add_sse2_done

    MOVSD (SI), X0
    ADDSD (DI), X0
    MOVSD X0, (DX)

add_sse2_done:
    RET

// func subSSE2(dst, a, b []float64)
TEXT ·subSSE2(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVQ b_base+48(FP), DI

    MOVQ CX, AX
    SHRQ $1, AX
    JZ   sub_sse2_remainder

sub_sse2_loop2:
    MOVUPD (SI), X0
    MOVUPD (DI), X1
    SUBPD X1, X0
    MOVUPD X0, (DX)
    ADDQ $16, SI
    ADDQ $16, DI
    ADDQ $16, DX
    DECQ AX
    JNZ  sub_sse2_loop2

sub_sse2_remainder:
    ANDQ $1, CX
    JZ   sub_sse2_done

    MOVSD (SI), X0
    SUBSD (DI), X0
    MOVSD X0, (DX)

sub_sse2_done:
    RET

// func mulSSE2(dst, a, b []float64)
TEXT ·mulSSE2(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVQ b_base+48(FP), DI

    MOVQ CX, AX
    SHRQ $1, AX
    JZ   mul_sse2_remainder

mul_sse2_loop2:
    MOVUPD (SI), X0
    MOVUPD (DI), X1
    MULPD X1, X0
    MOVUPD X0, (DX)
    ADDQ $16, SI
    ADDQ $16, DI
    ADDQ $16, DX
    DECQ AX
    JNZ  mul_sse2_loop2

mul_sse2_remainder:
    ANDQ $1, CX
    JZ   mul_sse2_done

    MOVSD (SI), X0
    MULSD (DI), X0
    MOVSD X0, (DX)

mul_sse2_done:
    RET

// func divSSE2(dst, a, b []float64)
TEXT ·divSSE2(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVQ b_base+48(FP), DI

    MOVQ CX, AX
    SHRQ $1, AX
    JZ   div_sse2_remainder

div_sse2_loop2:
    MOVUPD (SI), X0
    MOVUPD (DI), X1
    DIVPD X1, X0
    MOVUPD X0, (DX)
    ADDQ $16, SI
    ADDQ $16, DI
    ADDQ $16, DX
    DECQ AX
    JNZ  div_sse2_loop2

div_sse2_remainder:
    ANDQ $1, CX
    JZ   div_sse2_done

    MOVSD (SI), X0
    DIVSD (DI), X0
    MOVSD X0, (DX)

div_sse2_done:
    RET

// func scaleSSE2(dst, a []float64, s float64)
TEXT ·scaleSSE2(SB), NOSPLIT, $0-56
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVSD s+48(FP), X1
    SHUFPD $0, X1, X1  // Broadcast to both lanes

    MOVQ CX, AX
    SHRQ $1, AX
    JZ   scale_sse2_remainder

scale_sse2_loop2:
    MOVUPD (SI), X0
    MULPD X1, X0
    MOVUPD X0, (DX)
    ADDQ $16, SI
    ADDQ $16, DX
    DECQ AX
    JNZ  scale_sse2_loop2

scale_sse2_remainder:
    ANDQ $1, CX
    JZ   scale_sse2_done

    MOVSD (SI), X0
    MULSD X1, X0
    MOVSD X0, (DX)

scale_sse2_done:
    RET

// func addScalarSSE2(dst, a []float64, s float64)
TEXT ·addScalarSSE2(SB), NOSPLIT, $0-56
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVSD s+48(FP), X1
    SHUFPD $0, X1, X1

    MOVQ CX, AX
    SHRQ $1, AX
    JZ   addsc_sse2_remainder

addsc_sse2_loop2:
    MOVUPD (SI), X0
    ADDPD X1, X0
    MOVUPD X0, (DX)
    ADDQ $16, SI
    ADDQ $16, DX
    DECQ AX
    JNZ  addsc_sse2_loop2

addsc_sse2_remainder:
    ANDQ $1, CX
    JZ   addsc_sse2_done

    MOVSD (SI), X0
    ADDSD X1, X0
    MOVSD X0, (DX)

addsc_sse2_done:
    RET

// func affineSSE2(dst, a []float64, alpha, beta float64)
// Split rounding (MULPD then ADDPD); never fuse (mirrors the f32 #156 guard).
TEXT ·affineSSE2(SB), NOSPLIT, $0-64
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVSD alpha+48(FP), X1
    SHUFPD $0, X1, X1
    MOVSD beta+56(FP), X2
    SHUFPD $0, X2, X2

    MOVQ CX, AX
    SHRQ $1, AX
    JZ   affine_sse2_remainder

affine_sse2_loop2:
    MOVUPD (SI), X0
    MULPD X1, X0
    ADDPD X2, X0
    MOVUPD X0, (DX)
    ADDQ $16, SI
    ADDQ $16, DX
    DECQ AX
    JNZ  affine_sse2_loop2

affine_sse2_remainder:
    ANDQ $1, CX
    JZ   affine_sse2_done

    MOVSD (SI), X0
    MULSD X1, X0
    ADDSD X2, X0
    MOVSD X0, (DX)

affine_sse2_done:
    RET

// func sumSSE2(a []float64) float64
TEXT ·sumSSE2(SB), NOSPLIT, $0-32
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX

    XORPD X0, X0

    MOVQ CX, AX
    SHRQ $1, AX
    JZ   sum_sse2_remainder

sum_sse2_loop2:
    MOVUPD (SI), X1
    ADDPD X1, X0
    ADDQ $16, SI
    DECQ AX
    JNZ  sum_sse2_loop2

sum_sse2_remainder:
    MOVAPD X0, X1
    SHUFPD $1, X1, X1
    ADDSD X1, X0

    ANDQ $1, CX
    JZ   sum_sse2_done

    MOVSD (SI), X1
    ADDSD X1, X0

sum_sse2_done:
    MOVSD X0, ret+24(FP)
    RET

// func minSSE2(a []float64) float64
TEXT ·minSSE2(SB), NOSPLIT, $0-32
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX

    MOVUPD (SI), X0
    ADDQ $16, SI
    SUBQ $2, CX

    MOVQ CX, AX
    SHRQ $1, AX
    JZ   min_sse2_reduce

min_sse2_loop2:
    MOVUPD (SI), X1
    MINPD X1, X0
    ADDQ $16, SI
    DECQ AX
    JNZ  min_sse2_loop2

min_sse2_reduce:
    MOVAPD X0, X1
    SHUFPD $1, X1, X1
    MINSD X1, X0

    ANDQ $1, CX
    JZ   min_sse2_done

    MOVSD (SI), X1
    MINSD X1, X0

min_sse2_done:
    MOVSD X0, ret+24(FP)
    RET

// func maxSSE2(a []float64) float64
TEXT ·maxSSE2(SB), NOSPLIT, $0-32
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX

    MOVUPD (SI), X0
    ADDQ $16, SI
    SUBQ $2, CX

    MOVQ CX, AX
    SHRQ $1, AX
    JZ   max_sse2_reduce

max_sse2_loop2:
    MOVUPD (SI), X1
    MAXPD X1, X0
    ADDQ $16, SI
    DECQ AX
    JNZ  max_sse2_loop2

max_sse2_reduce:
    MOVAPD X0, X1
    SHUFPD $1, X1, X1
    MAXSD X1, X0

    ANDQ $1, CX
    JZ   max_sse2_done

    MOVSD (SI), X1
    MAXSD X1, X0

max_sse2_done:
    MOVSD X0, ret+24(FP)
    RET

// func maxAbsSSE2(a []float64) float64
// max_i |a[i]|. Mirrors maxSSE2 with ANDPD absf64mask folded into each load.
TEXT ·maxAbsSSE2(SB), NOSPLIT, $0-32
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX

    MOVUPD absf64mask<>(SB), X2
    MOVUPD (SI), X0
    ANDPD X2, X0                 // X0 = |a[0:2]|
    ADDQ $16, SI
    SUBQ $2, CX

    MOVQ CX, AX
    SHRQ $1, AX
    JZ   maxabs_sse2_reduce

maxabs_sse2_loop2:
    MOVUPD (SI), X1
    ANDPD X2, X1
    MAXPD X1, X0
    ADDQ $16, SI
    DECQ AX
    JNZ  maxabs_sse2_loop2

maxabs_sse2_reduce:
    MOVAPD X0, X1
    SHUFPD $1, X1, X1
    MAXSD X1, X0

    ANDQ $1, CX
    JZ   maxabs_sse2_done

    MOVSD (SI), X1
    ANDPD X2, X1
    MAXSD X1, X0

maxabs_sse2_done:
    MOVSD X0, ret+24(FP)
    RET

// func absSSE2(dst, a []float64)
TEXT ·absSSE2(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI

    MOVUPD absf64mask<>(SB), X2

    MOVQ CX, AX
    SHRQ $1, AX
    JZ   abs_sse2_remainder

abs_sse2_loop2:
    MOVUPD (SI), X0
    ANDPD X2, X0
    MOVUPD X0, (DX)
    ADDQ $16, SI
    ADDQ $16, DX
    DECQ AX
    JNZ  abs_sse2_loop2

abs_sse2_remainder:
    ANDQ $1, CX
    JZ   abs_sse2_done

    MOVSD (SI), X0
    ANDPD X2, X0
    MOVSD X0, (DX)

abs_sse2_done:
    RET

// func negSSE2(dst, a []float64)
TEXT ·negSSE2(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI

    XORPD X2, X2

    MOVQ CX, AX
    SHRQ $1, AX
    JZ   neg_sse2_remainder

neg_sse2_loop2:
    MOVUPD (SI), X0
    MOVAPD X2, X1
    SUBPD X0, X1
    MOVUPD X1, (DX)
    ADDQ $16, SI
    ADDQ $16, DX
    DECQ AX
    JNZ  neg_sse2_loop2

neg_sse2_remainder:
    ANDQ $1, CX
    JZ   neg_sse2_done

    MOVSD (SI), X0
    MOVAPD X2, X1
    SUBSD X0, X1
    MOVSD X1, (DX)

neg_sse2_done:
    RET

// func fmaSSE2(dst, a, b, c []float64) - emulated, no hardware FMA
TEXT ·fmaSSE2(SB), NOSPLIT, $0-96
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVQ b_base+48(FP), DI
    MOVQ c_base+72(FP), R8

    MOVQ CX, AX
    SHRQ $1, AX
    JZ   fma_sse2_remainder

fma_sse2_loop2:
    MOVUPD (SI), X0
    MOVUPD (DI), X1
    MOVUPD (R8), X2
    MULPD X1, X0
    ADDPD X2, X0
    MOVUPD X0, (DX)
    ADDQ $16, SI
    ADDQ $16, DI
    ADDQ $16, R8
    ADDQ $16, DX
    DECQ AX
    JNZ  fma_sse2_loop2

fma_sse2_remainder:
    ANDQ $1, CX
    JZ   fma_sse2_done

    MOVSD (SI), X0
    MOVSD (DI), X1
    MOVSD (R8), X2
    MULSD X1, X0
    ADDSD X2, X0
    MOVSD X0, (DX)

fma_sse2_done:
    RET

// func clampSSE2(dst, a []float64, minVal, maxVal float64)
// MAXPD and MINPD return the source for a NaN, so the bound is the destination in both.
TEXT ·clampSSE2(SB), NOSPLIT, $0-64
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVSD minVal+48(FP), X1
    MOVSD maxVal+56(FP), X2
    SHUFPD $0, X1, X1
    SHUFPD $0, X2, X2

    MOVQ CX, AX
    SHRQ $1, AX
    JZ   clamp_sse2_remainder

clamp_sse2_loop2:
    MOVUPD (SI), X0
    MOVAPD X1, X3
    MAXPD X0, X3
    MOVAPD X2, X0
    MINPD X3, X0
    MOVUPD X0, (DX)
    ADDQ $16, SI
    ADDQ $16, DX
    DECQ AX
    JNZ  clamp_sse2_loop2

clamp_sse2_remainder:
    ANDQ $1, CX
    JZ   clamp_sse2_done

    MOVSD (SI), X0
    MAXSD X0, X1
    MINSD X1, X2
    MOVSD X2, (DX)

clamp_sse2_done:
    RET

// func sqrtSSE2(dst, a []float64)
TEXT ·sqrtSSE2(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI

    MOVQ CX, AX
    SHRQ $1, AX
    JZ   sqrt_sse2_remainder

sqrt_sse2_loop2:
    MOVUPD (SI), X0
    SQRTPD X0, X1
    MOVUPD X1, (DX)
    ADDQ $16, SI
    ADDQ $16, DX
    DECQ AX
    JNZ  sqrt_sse2_loop2

sqrt_sse2_remainder:
    ANDQ $1, CX
    JZ   sqrt_sse2_done

    MOVSD (SI), X0
    SQRTSD X0, X0
    MOVSD X0, (DX)

sqrt_sse2_done:
    RET

// func reciprocalSSE2(dst, a []float64)
TEXT ·reciprocalSSE2(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI

    MOVQ $0x3FF0000000000000, AX
    MOVQ AX, X3
    SHUFPD $0, X3, X3

    MOVQ CX, AX
    SHRQ $1, AX
    JZ   recip_sse2_remainder

recip_sse2_loop2:
    MOVUPD (SI), X0
    MOVAPD X3, X1
    DIVPD X0, X1
    MOVUPD X1, (DX)
    ADDQ $16, SI
    ADDQ $16, DX
    DECQ AX
    JNZ  recip_sse2_loop2

recip_sse2_remainder:
    ANDQ $1, CX
    JZ   recip_sse2_done

    MOVSD (SI), X0
    MOVAPD X3, X1
    DIVSD X0, X1
    MOVSD X1, (DX)

recip_sse2_done:
    RET

// func varianceSSE2(a []float64, mean float64) float64
// Uses 4 accumulators to avoid dependency chain stalls
TEXT ·varianceSSE2(SB), NOSPLIT, $0-40
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX
    MOVSD mean+24(FP), X2
    SHUFPD $0, X2, X2

    // Initialize 4 accumulators for parallel reduction
    XORPD X0, X0
    XORPD X3, X3
    XORPD X4, X4
    XORPD X5, X5

    // Process 8 elements (4 vectors of 2) per iteration
    MOVQ CX, AX
    SHRQ $3, AX           // len / 8
    JZ   var_sse2_loop2

var_sse2_loop8:
    MOVUPD 0(SI), X1
    SUBPD X2, X1
    MULPD X1, X1
    ADDPD X1, X0

    MOVUPD 16(SI), X1
    SUBPD X2, X1
    MULPD X1, X1
    ADDPD X1, X3

    MOVUPD 32(SI), X1
    SUBPD X2, X1
    MULPD X1, X1
    ADDPD X1, X4

    MOVUPD 48(SI), X1
    SUBPD X2, X1
    MULPD X1, X1
    ADDPD X1, X5

    ADDQ $64, SI
    DECQ AX
    JNZ  var_sse2_loop8

    // Combine accumulators
    ADDPD X3, X0
    ADDPD X5, X4
    ADDPD X4, X0

var_sse2_loop2:
    // Handle remaining groups of 2
    MOVQ CX, AX
    ANDQ $6, AX           // (len % 8) & ~1 = remaining complete vectors
    SHRQ $1, AX
    JZ   var_sse2_remainder

var_sse2_loop2_inner:
    MOVUPD (SI), X1
    SUBPD X2, X1
    MULPD X1, X1
    ADDPD X1, X0
    ADDQ $16, SI
    DECQ AX
    JNZ  var_sse2_loop2_inner

var_sse2_remainder:
    MOVAPD X0, X1
    SHUFPD $1, X1, X1
    ADDSD X1, X0

    ANDQ $1, CX
    JZ   var_sse2_divide

    MOVSD (SI), X1
    MOVSD mean+24(FP), X2
    SUBSD X2, X1
    MULSD X1, X1
    ADDSD X1, X0

var_sse2_divide:
    // Keep the legacy CVTSQ2SD. Do not copy the VEX convert from
    // var_avx_divide above: varianceSSE2 is dispatched on CPUs without AVX,
    // where VCVTSI2SDQ is a SIGILL. TestAmd64KernelISALevel will not stop you.
    // It gives varianceSSE2 the AVX floor, and VCVTSI2SDQ classifies at that
    // same floor, so the mutant leaves it green, while a genuine AVX2
    // instruction here does fail it. Both MEASURED. What does catch it is the
    // cross-isa CI, where the Conroe and qemu64 SSE2 legs die on this line.
    MOVQ a_len+8(FP), CX
    CVTSQ2SD CX, X1
    DIVSD X1, X0
    MOVSD X0, ret+32(FP)
    RET

// func euclideanDistanceSSE2(a, b []float64) float64
TEXT ·euclideanDistanceSSE2(SB), NOSPLIT, $0-56
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX
    MOVQ b_base+24(FP), DI

    XORPD X0, X0

    MOVQ CX, AX
    SHRQ $1, AX
    JZ   euclid_sse2_remainder

euclid_sse2_loop2:
    MOVUPD (SI), X1
    MOVUPD (DI), X2
    SUBPD X2, X1
    MULPD X1, X1
    ADDPD X1, X0
    ADDQ $16, SI
    ADDQ $16, DI
    DECQ AX
    JNZ  euclid_sse2_loop2

euclid_sse2_remainder:
    MOVAPD X0, X1
    SHUFPD $1, X1, X1
    ADDSD X1, X0

    ANDQ $1, CX
    JZ   euclid_sse2_sqrt

    MOVSD (SI), X1
    MOVSD (DI), X2
    SUBSD X2, X1
    MULSD X1, X1
    ADDSD X1, X0

euclid_sse2_sqrt:
    SQRTSD X0, X0
    MOVSD X0, ret+48(FP)
    RET

// ============================================================================
// INTERLEAVE/DEINTERLEAVE IMPLEMENTATIONS
// ============================================================================

// func interleave2AVX(dst, a, b []float64)
// Interleaves two slices: dst[0]=a[0], dst[1]=b[0], dst[2]=a[1], dst[3]=b[1], ...
// Input a has n elements, b has n elements, dst has 2n elements
TEXT ·interleave2AVX(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX    // dst pointer
    MOVQ a_base+24(FP), SI     // a pointer
    MOVQ a_len+32(FP), CX      // n = len(a)
    MOVQ b_base+48(FP), DI     // b pointer

    // Process 4 pairs at a time (8 output elements)
    MOVQ CX, AX
    SHRQ $2, AX                // AX = n / 4
    JZ   interleave2_avx_remainder

interleave2_avx_loop4:
    // Load 4 from a: Y0 = [a0, a1, a2, a3]
    VMOVUPD (SI), Y0
    // Load 4 from b: Y1 = [b0, b1, b2, b3]
    VMOVUPD (DI), Y1

    // Unpack within 128-bit lanes
    // VUNPCKLPD: Y2 = [a0, b0, a2, b2]
    VUNPCKLPD Y1, Y0, Y2
    // VUNPCKHPD: Y3 = [a1, b1, a3, b3]
    VUNPCKHPD Y1, Y0, Y3

    // Permute to get final order
    // Y4 = [a0, b0, a1, b1] (low halves)
    VPERM2F128 $0x20, Y3, Y2, Y4
    // Y5 = [a2, b2, a3, b3] (high halves)
    VPERM2F128 $0x31, Y3, Y2, Y5

    // Store 8 elements to dst
    VMOVUPD Y4, (DX)
    VMOVUPD Y5, 32(DX)

    ADDQ $32, SI               // a += 4 * 8
    ADDQ $32, DI               // b += 4 * 8
    ADDQ $64, DX               // dst += 8 * 8
    DECQ AX
    JNZ  interleave2_avx_loop4

interleave2_avx_remainder:
    ANDQ $3, CX
    JZ   interleave2_avx_done

interleave2_avx_scalar:
    VMOVSD (SI), X0
    VMOVSD (DI), X1
    VMOVSD X0, (DX)
    VMOVSD X1, 8(DX)
    ADDQ $8, SI
    ADDQ $8, DI
    ADDQ $16, DX
    DECQ CX
    JNZ  interleave2_avx_scalar

interleave2_avx_done:
    VZEROUPPER
    RET

// func deinterleave2AVX(a, b, src []float64)
// Deinterleaves: a[0]=src[0], b[0]=src[1], a[1]=src[2], b[1]=src[3], ...
TEXT ·deinterleave2AVX(SB), NOSPLIT, $0-72
    MOVQ a_base+0(FP), DX      // a pointer
    MOVQ a_len+8(FP), CX       // n = len(a)
    MOVQ b_base+24(FP), R8     // b pointer
    MOVQ src_base+48(FP), SI   // src pointer

    // Process 4 pairs at a time
    MOVQ CX, AX
    SHRQ $2, AX
    JZ   deinterleave2_avx_remainder

deinterleave2_avx_loop4:
    // Load 8 interleaved elements
    // Y0 = [a0, b0, a1, b1]
    VMOVUPD (SI), Y0
    // Y1 = [a2, b2, a3, b3]
    VMOVUPD 32(SI), Y1

    // Permute to group a's and b's
    // Y2 = [a0, b0, a2, b2] (low halves of Y0 and Y1)
    VPERM2F128 $0x20, Y1, Y0, Y2
    // Y3 = [a1, b1, a3, b3] (high halves of Y0 and Y1)
    VPERM2F128 $0x31, Y1, Y0, Y3

    // Unpack to separate a's and b's
    // Y4 = [a0, a1, a2, a3]
    VUNPCKLPD Y3, Y2, Y4
    // Y5 = [b0, b1, b2, b3]
    VUNPCKHPD Y3, Y2, Y5

    // Store results
    VMOVUPD Y4, (DX)
    VMOVUPD Y5, (R8)

    ADDQ $64, SI               // src += 8 * 8
    ADDQ $32, DX               // a += 4 * 8
    ADDQ $32, R8               // b += 4 * 8
    DECQ AX
    JNZ  deinterleave2_avx_loop4

deinterleave2_avx_remainder:
    ANDQ $3, CX
    JZ   deinterleave2_avx_done

deinterleave2_avx_scalar:
    VMOVSD (SI), X0
    VMOVSD 8(SI), X1
    VMOVSD X0, (DX)
    VMOVSD X1, (R8)
    ADDQ $16, SI
    ADDQ $8, DX
    ADDQ $8, R8
    DECQ CX
    JNZ  deinterleave2_avx_scalar

deinterleave2_avx_done:
    VZEROUPPER
    RET

// func interleave2SSE2(dst, a, b []float64)
TEXT ·interleave2SSE2(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ a_base+24(FP), SI
    MOVQ a_len+32(FP), CX
    MOVQ b_base+48(FP), DI

    // Process 2 pairs at a time (4 output elements)
    MOVQ CX, AX
    SHRQ $1, AX
    JZ   interleave2_sse2_remainder

interleave2_sse2_loop2:
    // X0 = [a0, a1]
    MOVUPD (SI), X0
    // X1 = [b0, b1]
    MOVUPD (DI), X1

    // X2 = [a0, b0]
    MOVAPD X0, X2
    UNPCKLPD X1, X2
    // X3 = [a1, b1]
    MOVAPD X0, X3
    UNPCKHPD X1, X3

    MOVUPD X2, (DX)
    MOVUPD X3, 16(DX)

    ADDQ $16, SI
    ADDQ $16, DI
    ADDQ $32, DX
    DECQ AX
    JNZ  interleave2_sse2_loop2

interleave2_sse2_remainder:
    ANDQ $1, CX
    JZ   interleave2_sse2_done

    MOVSD (SI), X0
    MOVSD (DI), X1
    MOVSD X0, (DX)
    MOVSD X1, 8(DX)

interleave2_sse2_done:
    RET

// func deinterleave2SSE2(a, b, src []float64)
TEXT ·deinterleave2SSE2(SB), NOSPLIT, $0-72
    MOVQ a_base+0(FP), DX
    MOVQ a_len+8(FP), CX
    MOVQ b_base+24(FP), R8
    MOVQ src_base+48(FP), SI

    // Process 2 pairs at a time
    MOVQ CX, AX
    SHRQ $1, AX
    JZ   deinterleave2_sse2_remainder

deinterleave2_sse2_loop2:
    // X0 = [a0, b0]
    MOVUPD (SI), X0
    // X1 = [a1, b1]
    MOVUPD 16(SI), X1

    // X2 = [a0, a1]
    MOVAPD X0, X2
    UNPCKLPD X1, X2
    // X3 = [b0, b1]
    MOVAPD X0, X3
    UNPCKHPD X1, X3

    MOVUPD X2, (DX)
    MOVUPD X3, (R8)

    ADDQ $32, SI
    ADDQ $16, DX
    ADDQ $16, R8
    DECQ AX
    JNZ  deinterleave2_sse2_loop2

deinterleave2_sse2_remainder:
    ANDQ $1, CX
    JZ   deinterleave2_sse2_done

    MOVSD (SI), X0
    MOVSD 8(SI), X1
    MOVSD X0, (DX)
    MOVSD X1, (R8)

deinterleave2_sse2_done:
    RET

// func interleave4AVX(dst, s0, s1, s2, s3 []float64, n int)
// Interleaves 4 planar streams (dst[i*4+c] = s_c[i]) via a 4x4 transpose of
// YMM registers (4 doubles each), 4 frames per iteration. n is a multiple of 4
// (the caller handles the tail).
TEXT ·interleave4AVX(SB), NOSPLIT, $0-128
    MOVQ dst_base+0(FP), DI
    MOVQ s0_base+24(FP), AX
    MOVQ s1_base+48(FP), BX
    MOVQ s2_base+72(FP), CX
    MOVQ s3_base+96(FP), DX
    MOVQ n+120(FP), SI
    SHRQ $2, SI                // SI = n/4 blocks
    TESTQ SI, SI
    JZ interleave4_avx_done

interleave4_avx_loop:
    VMOVUPD (AX), Y0           // r0 = s0[i:i+4]
    VMOVUPD (BX), Y1           // r1 = s1[i:i+4]
    VMOVUPD (CX), Y2           // r2 = s2[i:i+4]
    VMOVUPD (DX), Y3           // r3 = s3[i:i+4]
    VUNPCKLPD Y1, Y0, Y4       // [r0.0,r1.0,r0.2,r1.2]
    VUNPCKHPD Y1, Y0, Y5       // [r0.1,r1.1,r0.3,r1.3]
    VUNPCKLPD Y3, Y2, Y6       // [r2.0,r3.0,r2.2,r3.2]
    VUNPCKHPD Y3, Y2, Y7       // [r2.1,r3.1,r2.3,r3.3]
    VPERM2F128 $0x20, Y6, Y4, Y8   // frame0 = [r0.0,r1.0,r2.0,r3.0]
    VPERM2F128 $0x20, Y7, Y5, Y9   // frame1 = [r0.1,r1.1,r2.1,r3.1]
    VPERM2F128 $0x31, Y6, Y4, Y10  // frame2 = [r0.2,r1.2,r2.2,r3.2]
    VPERM2F128 $0x31, Y7, Y5, Y11  // frame3 = [r0.3,r1.3,r2.3,r3.3]
    VMOVUPD Y8, (DI)
    VMOVUPD Y9, 32(DI)
    VMOVUPD Y10, 64(DI)
    VMOVUPD Y11, 96(DI)
    ADDQ $32, AX
    ADDQ $32, BX
    ADDQ $32, CX
    ADDQ $32, DX
    ADDQ $128, DI
    DECQ SI
    JNZ interleave4_avx_loop

interleave4_avx_done:
    VZEROUPPER
    RET

// func deinterleave4AVX(d0, d1, d2, d3, src []float64, n int)
// Splits an interleaved 4-stream buffer (d_c[i] = src[i*4+c]) via a 4x4
// transpose, 4 frames per iteration. n is a multiple of 4.
TEXT ·deinterleave4AVX(SB), NOSPLIT, $0-128
    MOVQ d0_base+0(FP), AX
    MOVQ d1_base+24(FP), BX
    MOVQ d2_base+48(FP), CX
    MOVQ d3_base+72(FP), DX
    MOVQ src_base+96(FP), SI
    MOVQ n+120(FP), DI
    SHRQ $2, DI                // DI = n/4 blocks
    TESTQ DI, DI
    JZ deinterleave4_avx_done

deinterleave4_avx_loop:
    VMOVUPD (SI), Y0           // frame0 = src[0:4]
    VMOVUPD 32(SI), Y1         // frame1
    VMOVUPD 64(SI), Y2         // frame2
    VMOVUPD 96(SI), Y3         // frame3
    VUNPCKLPD Y1, Y0, Y4       // [f0c0,f1c0,f0c2,f1c2]
    VUNPCKHPD Y1, Y0, Y5       // [f0c1,f1c1,f0c3,f1c3]
    VUNPCKLPD Y3, Y2, Y6       // [f2c0,f3c0,f2c2,f3c2]
    VUNPCKHPD Y3, Y2, Y7       // [f2c1,f3c1,f2c3,f3c3]
    VPERM2F128 $0x20, Y6, Y4, Y8   // chan0 = [f0c0,f1c0,f2c0,f3c0]
    VPERM2F128 $0x20, Y7, Y5, Y9   // chan1
    VPERM2F128 $0x31, Y6, Y4, Y10  // chan2
    VPERM2F128 $0x31, Y7, Y5, Y11  // chan3
    VMOVUPD Y8, (AX)
    VMOVUPD Y9, (BX)
    VMOVUPD Y10, (CX)
    VMOVUPD Y11, (DX)
    ADDQ $32, AX
    ADDQ $32, BX
    ADDQ $32, CX
    ADDQ $32, DX
    ADDQ $128, SI
    DECQ DI
    JNZ deinterleave4_avx_loop

deinterleave4_avx_done:
    VZEROUPPER
    RET

// func interleave3AVX(dst, s0, s1, s2 []float64, n int)
// Interleaves 3 planar streams (dst[i*3+c] = s_c[i]) into 12 contiguous doubles
// per 4 frames via per-stream VPERMPD gathers + VBLENDPD merges (3 streams do
// not map onto a clean register transpose like N=4 does). n is a multiple of 4
// (the caller handles the tail). Requires AVX2.
//
// Per 4-frame block, with a=s0/b=s1/c=s2, the 3 output rows (4 doubles each) are
//   O0 = [a0,b0,c0,a1]  O1 = [b1,c1,a2,b2]  O2 = [c2,a3,b3,c3].
// VPERMPD imm bits [2k+1:2k] pick output lane k's source lane; VBLENDPD imm
// bit k selects the first source operand for lane k (the gathered value).
TEXT ·interleave3AVX(SB), NOSPLIT, $0-104
    MOVQ dst_base+0(FP), DI
    MOVQ s0_base+24(FP), AX
    MOVQ s1_base+48(FP), BX
    MOVQ s2_base+72(FP), CX
    MOVQ n+96(FP), SI
    SHRQ $2, SI                // SI = n/4 blocks
    TESTQ SI, SI
    JZ interleave3_avx_done

interleave3_avx_loop:
    VMOVUPD (AX), Y0           // A = s0[i:i+4]
    VMOVUPD (BX), Y1           // B = s1[i:i+4]
    VMOVUPD (CX), Y2           // C = s2[i:i+4]
    VPERMPD $0x40, Y0, Y3      // O0 base: [a0,a0,a0,a1]
    VPERMPD $0x00, Y1, Y4      // [b0,b0,b0,b0]
    VPERMPD $0x00, Y2, Y5      // [c0,c0,c0,c0]
    VBLENDPD $0x2, Y4, Y3, Y3  // lane1 <- b0
    VBLENDPD $0x4, Y5, Y3, Y3  // lane2 <- c0
    VMOVUPD Y3, (DI)           // O0 = [a0,b0,c0,a1]
    VPERMPD $0x81, Y1, Y4      // O1 base: [b1,b0,b0,b2]
    VPERMPD $0x04, Y2, Y5      // [c0,c1,c0,c0]
    VPERMPD $0x20, Y0, Y3      // [a0,a0,a2,a0]
    VBLENDPD $0x2, Y5, Y4, Y4  // lane1 <- c1
    VBLENDPD $0x4, Y3, Y4, Y4  // lane2 <- a2
    VMOVUPD Y4, 32(DI)         // O1 = [b1,c1,a2,b2]
    VPERMPD $0xC2, Y2, Y5      // O2 base: [c2,c0,c0,c3]
    VPERMPD $0x0C, Y0, Y3      // [a0,a3,a0,a0]
    VPERMPD $0x30, Y1, Y4      // [b0,b0,b3,b0]
    VBLENDPD $0x2, Y3, Y5, Y5  // lane1 <- a3
    VBLENDPD $0x4, Y4, Y5, Y5  // lane2 <- b3
    VMOVUPD Y5, 64(DI)         // O2 = [c2,a3,b3,c3]
    ADDQ $32, AX
    ADDQ $32, BX
    ADDQ $32, CX
    ADDQ $96, DI
    DECQ SI
    JNZ interleave3_avx_loop

interleave3_avx_done:
    VZEROUPPER
    RET

// func deinterleave3AVX(d0, d1, d2, src []float64, n int)
// Splits a 3-stream interleaved buffer (d_c[i] = src[i*3+c]) into planar streams,
// 4 frames per iteration, via per-stream VPERMPD gathers + VBLENDPD merges. n is
// a multiple of 4 (the caller handles the tail). Requires AVX2.
//
// Per block the 3 input rows are S0=[a0,b0,c0,a1] S1=[b1,c1,a2,b2] S2=[c2,a3,b3,c3]
// and the planar outputs are A=[a0,a1,a2,a3] B=[b0,b1,b2,b3] C=[c0,c1,c2,c3].
TEXT ·deinterleave3AVX(SB), NOSPLIT, $0-104
    MOVQ d0_base+0(FP), AX
    MOVQ d1_base+24(FP), BX
    MOVQ d2_base+48(FP), CX
    MOVQ src_base+72(FP), SI
    MOVQ n+96(FP), DI
    SHRQ $2, DI                // DI = n/4 blocks
    TESTQ DI, DI
    JZ deinterleave3_avx_done

deinterleave3_avx_loop:
    VMOVUPD (SI), Y0           // S0 = src[0:4]
    VMOVUPD 32(SI), Y1         // S1 = src[4:8]
    VMOVUPD 64(SI), Y2         // S2 = src[8:12]
    VPERMPD $0x0C, Y0, Y3      // A base: [a0,a1,a0,a0]
    VPERMPD $0x20, Y1, Y4      // [.,.,a2,.]
    VPERMPD $0x40, Y2, Y5      // [.,.,.,a3]
    VBLENDPD $0x4, Y4, Y3, Y3  // lane2 <- a2
    VBLENDPD $0x8, Y5, Y3, Y3  // lane3 <- a3
    VMOVUPD Y3, (AX)           // A = [a0,a1,a2,a3]
    VPERMPD $0x01, Y0, Y3      // B base: [b0,a0,a0,a0]
    VPERMPD $0x30, Y1, Y4      // [b1,b1,b2,.]
    VPERMPD $0x80, Y2, Y5      // [.,.,.,b3]
    VBLENDPD $0x6, Y4, Y3, Y3  // lanes1,2 <- b1,b2
    VBLENDPD $0x8, Y5, Y3, Y3  // lane3 <- b3
    VMOVUPD Y3, (BX)           // B = [b0,b1,b2,b3]
    VPERMPD $0x02, Y0, Y3      // C base: [c0,.,.,.]
    VPERMPD $0x04, Y1, Y4      // [.,c1,.,.]
    VPERMPD $0xC0, Y2, Y5      // [c2,.,c2,c3]
    VBLENDPD $0x2, Y4, Y3, Y3  // lane1 <- c1
    VBLENDPD $0xC, Y5, Y3, Y3  // lanes2,3 <- c2,c3
    VMOVUPD Y3, (CX)           // C = [c0,c1,c2,c3]
    ADDQ $96, SI
    ADDQ $32, AX
    ADDQ $32, BX
    ADDQ $32, CX
    DECQ DI
    JNZ deinterleave3_avx_loop

deinterleave3_avx_done:
    VZEROUPPER
    RET

// func interleave8AVX(dst []float64, srcs [][]float64, n int)
// Interleaves 8 planar streams (dst[i*8+c] = srcs[c][i]) into 32 doubles per 4
// frames. A YMM holds 4 doubles, so each output frame spans two YMM rows; the
// kernel runs two independent 4x4 transposes (interleave4AVX's algorithm):
// streams 0-3 produce each frame's low YMM, streams 4-7 the high YMM. n is a
// multiple of 4 (the caller handles the tail). srcs must have exactly 8 elements.
TEXT ·interleave8AVX(SB), NOSPLIT, $0-56
    MOVQ srcs_base+24(FP), R12   // R12 = &srcs[0] (array of slice headers)
    MOVQ 0(R12), AX              // srcs[0].ptr
    MOVQ 24(R12), BX             // srcs[1].ptr
    MOVQ 48(R12), CX             // srcs[2].ptr
    MOVQ 72(R12), DX             // srcs[3].ptr
    MOVQ 96(R12), R8             // srcs[4].ptr
    MOVQ 120(R12), R9            // srcs[5].ptr
    MOVQ 144(R12), R10           // srcs[6].ptr
    MOVQ 168(R12), R11           // srcs[7].ptr
    MOVQ dst_base+0(FP), DI
    MOVQ n+48(FP), SI
    SHRQ $2, SI                  // SI = n/4 blocks
    TESTQ SI, SI
    JZ interleave8_avx_done

interleave8_avx_loop:
    // streams 0-3 -> low YMM of frames 0..3
    VMOVUPD (AX), Y0             // s0[i:i+4]
    VMOVUPD (BX), Y1             // s1
    VMOVUPD (CX), Y2             // s2
    VMOVUPD (DX), Y3             // s3
    VUNPCKLPD Y1, Y0, Y4         // [s0.0,s1.0,s0.2,s1.2]
    VUNPCKHPD Y1, Y0, Y5         // [s0.1,s1.1,s0.3,s1.3]
    VUNPCKLPD Y3, Y2, Y6         // [s2.0,s3.0,s2.2,s3.2]
    VUNPCKHPD Y3, Y2, Y7         // [s2.1,s3.1,s2.3,s3.3]
    VPERM2F128 $0x20, Y6, Y4, Y8    // f0 lo = [s0.0,s1.0,s2.0,s3.0]
    VPERM2F128 $0x20, Y7, Y5, Y9    // f1 lo
    VPERM2F128 $0x31, Y6, Y4, Y10   // f2 lo
    VPERM2F128 $0x31, Y7, Y5, Y11   // f3 lo
    VMOVUPD Y8, (DI)             // dst[0:4]
    VMOVUPD Y9, 64(DI)           // dst[8:12]
    VMOVUPD Y10, 128(DI)         // dst[16:20]
    VMOVUPD Y11, 192(DI)         // dst[24:28]
    // streams 4-7 -> high YMM of frames 0..3
    VMOVUPD (R8), Y0             // s4
    VMOVUPD (R9), Y1             // s5
    VMOVUPD (R10), Y2            // s6
    VMOVUPD (R11), Y3            // s7
    VUNPCKLPD Y1, Y0, Y4
    VUNPCKHPD Y1, Y0, Y5
    VUNPCKLPD Y3, Y2, Y6
    VUNPCKHPD Y3, Y2, Y7
    VPERM2F128 $0x20, Y6, Y4, Y8    // f0 hi = [s4.0,s5.0,s6.0,s7.0]
    VPERM2F128 $0x20, Y7, Y5, Y9    // f1 hi
    VPERM2F128 $0x31, Y6, Y4, Y10   // f2 hi
    VPERM2F128 $0x31, Y7, Y5, Y11   // f3 hi
    VMOVUPD Y8, 32(DI)           // dst[4:8]
    VMOVUPD Y9, 96(DI)           // dst[12:16]
    VMOVUPD Y10, 160(DI)         // dst[20:24]
    VMOVUPD Y11, 224(DI)         // dst[28:32]
    ADDQ $32, AX
    ADDQ $32, BX
    ADDQ $32, CX
    ADDQ $32, DX
    ADDQ $32, R8
    ADDQ $32, R9
    ADDQ $32, R10
    ADDQ $32, R11
    ADDQ $256, DI
    DECQ SI
    JNZ interleave8_avx_loop

interleave8_avx_done:
    VZEROUPPER
    RET

// func deinterleave8AVX(dsts [][]float64, src []float64, n int)
// Splits an interleaved 8-stream buffer (dsts[c][i] = src[i*8+c]) into planar
// streams, 4 frames per iteration. Each frame spans two YMM rows; the low rows
// (src[f*8:f*8+4]) transpose into streams 0-3 and the high rows
// (src[f*8+4:f*8+8]) into streams 4-7. n is a multiple of 4 (the caller handles
// the tail). dsts must have exactly 8 elements.
TEXT ·deinterleave8AVX(SB), NOSPLIT, $0-56
    MOVQ dsts_base+0(FP), R12    // R12 = &dsts[0] (array of slice headers)
    MOVQ 0(R12), AX              // dsts[0].ptr
    MOVQ 24(R12), BX             // dsts[1].ptr
    MOVQ 48(R12), CX             // dsts[2].ptr
    MOVQ 72(R12), DX             // dsts[3].ptr
    MOVQ 96(R12), R8             // dsts[4].ptr
    MOVQ 120(R12), R9            // dsts[5].ptr
    MOVQ 144(R12), R10           // dsts[6].ptr
    MOVQ 168(R12), R11           // dsts[7].ptr
    MOVQ src_base+24(FP), SI
    MOVQ n+48(FP), DI
    SHRQ $2, DI                  // DI = n/4 blocks
    TESTQ DI, DI
    JZ deinterleave8_avx_done

deinterleave8_avx_loop:
    // low rows of frames 0..3 -> streams 0-3
    VMOVUPD (SI), Y0             // f0 lo = [s0.0,s1.0,s2.0,s3.0]
    VMOVUPD 64(SI), Y1           // f1 lo
    VMOVUPD 128(SI), Y2          // f2 lo
    VMOVUPD 192(SI), Y3          // f3 lo
    VUNPCKLPD Y1, Y0, Y4
    VUNPCKHPD Y1, Y0, Y5
    VUNPCKLPD Y3, Y2, Y6
    VUNPCKHPD Y3, Y2, Y7
    VPERM2F128 $0x20, Y6, Y4, Y8    // s0 = [s0.0,s0.1,s0.2,s0.3]
    VPERM2F128 $0x20, Y7, Y5, Y9    // s1
    VPERM2F128 $0x31, Y6, Y4, Y10   // s2
    VPERM2F128 $0x31, Y7, Y5, Y11   // s3
    VMOVUPD Y8, (AX)
    VMOVUPD Y9, (BX)
    VMOVUPD Y10, (CX)
    VMOVUPD Y11, (DX)
    // high rows of frames 0..3 -> streams 4-7
    VMOVUPD 32(SI), Y0           // f0 hi = [s4.0,s5.0,s6.0,s7.0]
    VMOVUPD 96(SI), Y1           // f1 hi
    VMOVUPD 160(SI), Y2          // f2 hi
    VMOVUPD 224(SI), Y3          // f3 hi
    VUNPCKLPD Y1, Y0, Y4
    VUNPCKHPD Y1, Y0, Y5
    VUNPCKLPD Y3, Y2, Y6
    VUNPCKHPD Y3, Y2, Y7
    VPERM2F128 $0x20, Y6, Y4, Y8    // s4
    VPERM2F128 $0x20, Y7, Y5, Y9    // s5
    VPERM2F128 $0x31, Y6, Y4, Y10   // s6
    VPERM2F128 $0x31, Y7, Y5, Y11   // s7
    VMOVUPD Y8, (R8)
    VMOVUPD Y9, (R9)
    VMOVUPD Y10, (R10)
    VMOVUPD Y11, (R11)
    ADDQ $32, AX
    ADDQ $32, BX
    ADDQ $32, CX
    ADDQ $32, DX
    ADDQ $32, R8
    ADDQ $32, R9
    ADDQ $32, R10
    ADDQ $32, R11
    ADDQ $256, SI
    DECQ DI
    JNZ deinterleave8_avx_loop

deinterleave8_avx_done:
    VZEROUPPER
    RET

// func interleave6AVX(dst, s0, s1, s2, s3, s4, s5 []float64, n int)
// Interleaves 6 planar streams (dst[i*6+c] = s_c[i]) into 24 contiguous doubles
// per 4 frames. N=6 has no clean register transpose, so the kernel zips each
// stream pair (s0,s1)(s2,s3)(s4,s5) into a 128-bit pair stream via VUNPCKLPD/
// VUNPCKHPD + VPERM2F128, then interleaves the three pair-streams at 128-bit lane
// granularity with VPERM2F128 (the f64 analogue of the f32 N=6 zip, working on
// 2-double pairs instead of 2-float pairs). n is a multiple of 4 (the caller
// handles the tail). Requires AVX2.
//
// PA pairs hold (s0[k],s1[k]); PB (s2,s3); PC (s4,s5). The 6 output rows of 2
// pairs each, [A0,B0] [C0,A1] [B1,C1] [A2,B2] [C2,A3] [B3,C3], lay the six
// streams down frame-by-frame.
TEXT ·interleave6AVX(SB), NOSPLIT, $0-176
    MOVQ dst_base+0(FP), DI
    MOVQ s0_base+24(FP), AX
    MOVQ s1_base+48(FP), BX
    MOVQ s2_base+72(FP), CX
    MOVQ s3_base+96(FP), DX
    MOVQ s4_base+120(FP), R8
    MOVQ s5_base+144(FP), R9
    MOVQ n+168(FP), SI
    SHRQ $2, SI                  // SI = n/4 blocks
    TESTQ SI, SI
    JZ interleave6_avx_done

interleave6_avx_loop:
    VMOVUPD (AX), Y0             // s0[i:i+4]
    VMOVUPD (BX), Y1             // s1
    VMOVUPD (CX), Y2             // s2
    VMOVUPD (DX), Y3             // s3
    VMOVUPD (R8), Y4             // s4
    VMOVUPD (R9), Y5             // s5
    VUNPCKLPD Y1, Y0, Y6         // zip (s0,s1): [a0,b0|a2,b2]
    VUNPCKHPD Y1, Y0, Y7         // [a1,b1|a3,b3]
    VPERM2F128 $0x20, Y7, Y6, Y8 // PA_lo=[a0,b0,a1,b1] pairs (frames 0,1)
    VPERM2F128 $0x31, Y7, Y6, Y9 // PA_hi=[a2,b2,a3,b3] pairs (frames 2,3)
    VUNPCKLPD Y3, Y2, Y6         // zip (s2,s3)
    VUNPCKHPD Y3, Y2, Y7
    VPERM2F128 $0x20, Y7, Y6, Y10 // PB_lo
    VPERM2F128 $0x31, Y7, Y6, Y11 // PB_hi
    VUNPCKLPD Y5, Y4, Y6         // zip (s4,s5)
    VUNPCKHPD Y5, Y4, Y7
    VPERM2F128 $0x20, Y7, Y6, Y12 // PC_lo
    VPERM2F128 $0x31, Y7, Y6, Y13 // PC_hi
    VPERM2F128 $0x20, Y10, Y8, Y0  // [A0,B0]
    VPERM2F128 $0x30, Y8, Y12, Y1  // [C0,A1]
    VPERM2F128 $0x31, Y12, Y10, Y2 // [B1,C1]
    VPERM2F128 $0x20, Y11, Y9, Y3  // [A2,B2]
    VPERM2F128 $0x30, Y9, Y13, Y4  // [C2,A3]
    VPERM2F128 $0x31, Y13, Y11, Y5 // [B3,C3]
    VMOVUPD Y0, (DI)
    VMOVUPD Y1, 32(DI)
    VMOVUPD Y2, 64(DI)
    VMOVUPD Y3, 96(DI)
    VMOVUPD Y4, 128(DI)
    VMOVUPD Y5, 160(DI)
    ADDQ $32, AX
    ADDQ $32, BX
    ADDQ $32, CX
    ADDQ $32, DX
    ADDQ $32, R8
    ADDQ $32, R9
    ADDQ $192, DI
    DECQ SI
    JNZ interleave6_avx_loop

interleave6_avx_done:
    VZEROUPPER
    RET

// func deinterleave6AVX(d0, d1, d2, d3, d4, d5, src []float64, n int)
// Splits a 6-stream interleaved buffer (d_c[i] = src[i*6+c]) into planar streams,
// 4 frames per iteration. The inverse of interleave6AVX: VPERM2F128 regroups the
// six input rows into the three 128-bit pair-streams PA/PB/PC, then VUNPCKLPD/
// VUNPCKHPD + VPERMPD unzip each pair back into its two float64 planar streams. n
// is a multiple of 4 (the caller handles the tail). Requires AVX2.
TEXT ·deinterleave6AVX(SB), NOSPLIT, $0-176
    MOVQ d0_base+0(FP), AX
    MOVQ d1_base+24(FP), BX
    MOVQ d2_base+48(FP), CX
    MOVQ d3_base+72(FP), DX
    MOVQ d4_base+96(FP), R8
    MOVQ d5_base+120(FP), R9
    MOVQ src_base+144(FP), SI
    MOVQ n+168(FP), DI
    SHRQ $2, DI                  // DI = n/4 blocks
    TESTQ DI, DI
    JZ deinterleave6_avx_done

deinterleave6_avx_loop:
    VMOVUPD (SI), Y0             // [A0,B0]
    VMOVUPD 32(SI), Y1           // [C0,A1]
    VMOVUPD 64(SI), Y2           // [B1,C1]
    VMOVUPD 96(SI), Y3           // [A2,B2]
    VMOVUPD 128(SI), Y4          // [C2,A3]
    VMOVUPD 160(SI), Y5          // [B3,C3]
    VPERM2F128 $0x30, Y1, Y0, Y8  // PA_lo=[A0,A1]
    VPERM2F128 $0x30, Y4, Y3, Y9  // PA_hi=[A2,A3]
    VPERM2F128 $0x21, Y2, Y0, Y10 // PB_lo=[B0,B1]
    VPERM2F128 $0x21, Y5, Y3, Y11 // PB_hi=[B2,B3]
    VPERM2F128 $0x30, Y2, Y1, Y12 // PC_lo=[C0,C1]
    VPERM2F128 $0x30, Y5, Y4, Y13 // PC_hi=[C2,C3]
    // unzip pair-streams back to planar float64 (a even lanes, b odd lanes)
    VUNPCKLPD Y9, Y8, Y6         // [a0,a2,a1,a3]
    VPERMPD $0xD8, Y6, Y0        // s0=[a0,a1,a2,a3]
    VUNPCKHPD Y9, Y8, Y7         // [b0,b2,b1,b3]
    VPERMPD $0xD8, Y7, Y1        // s1=[b0,b1,b2,b3]
    VMOVUPD Y0, (AX)
    VMOVUPD Y1, (BX)
    VUNPCKLPD Y11, Y10, Y6
    VPERMPD $0xD8, Y6, Y2        // s2
    VUNPCKHPD Y11, Y10, Y7
    VPERMPD $0xD8, Y7, Y6        // s3
    VMOVUPD Y2, (CX)
    VMOVUPD Y6, (DX)
    VUNPCKLPD Y13, Y12, Y6
    VPERMPD $0xD8, Y6, Y3        // s4
    VUNPCKHPD Y13, Y12, Y7
    VPERMPD $0xD8, Y7, Y7        // s5
    VMOVUPD Y3, (R8)
    VMOVUPD Y7, (R9)
    ADDQ $192, SI
    ADDQ $32, AX
    ADDQ $32, BX
    ADDQ $32, CX
    ADDQ $32, DX
    ADDQ $32, R8
    ADDQ $32, R9
    DECQ DI
    JNZ deinterleave6_avx_loop

deinterleave6_avx_done:
    VZEROUPPER
    RET

// ============================================================================
// ADDSCALED - dst[i] += alpha * s[i] (AXPY operation)
// ============================================================================

// func addScaledAVX(dst []float64, alpha float64, s []float64)
TEXT ·addScaledAVX(SB), NOSPLIT, $0-56
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    VBROADCASTSD alpha+24(FP), Y2
    MOVQ s_base+32(FP), SI

    MOVQ CX, AX
    SHRQ $2, AX
    JZ   addscaled_avx_remainder

addscaled_avx_loop4:
    VMOVUPD (DX), Y0
    VMOVUPD (SI), Y1
    VFMADD231PD Y1, Y2, Y0    // Y0 = Y0 + Y1 * Y2
    VMOVUPD Y0, (DX)
    ADDQ $32, DX
    ADDQ $32, SI
    DECQ AX
    JNZ  addscaled_avx_loop4

addscaled_avx_remainder:
    ANDQ $3, CX
    JZ   addscaled_avx_done

addscaled_avx_scalar:
    VMOVSD (DX), X0
    VMOVSD (SI), X1
    VFMADD231SD X1, X2, X0    // X0 = X0 + X1 * X2
    VMOVSD X0, (DX)
    ADDQ $8, DX
    ADDQ $8, SI
    DECQ CX
    JNZ  addscaled_avx_scalar

addscaled_avx_done:
    VZEROUPPER
    RET

// func addScaledAVX512(dst []float64, alpha float64, s []float64)
TEXT ·addScaledAVX512(SB), NOSPLIT, $0-56
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    VBROADCASTSD alpha+24(FP), Z2
    MOVQ s_base+32(FP), SI

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   addscaled_avx512_remainder

addscaled_avx512_loop8:
    VMOVUPD (DX), Z0
    VMOVUPD (SI), Z1
    VFMADD231PD Z1, Z2, Z0    // Z0 = Z0 + Z1 * Z2
    VMOVUPD Z0, (DX)
    ADDQ $64, DX
    ADDQ $64, SI
    DECQ AX
    JNZ  addscaled_avx512_loop8

addscaled_avx512_remainder:
    ANDQ $7, CX
    JZ   addscaled_avx512_done

addscaled_avx512_scalar:
    VMOVSD (DX), X0
    VMOVSD (SI), X1
    VMOVSD alpha+24(FP), X2
    VFMADD231SD X1, X2, X0
    VMOVSD X0, (DX)
    ADDQ $8, DX
    ADDQ $8, SI
    DECQ CX
    JNZ  addscaled_avx512_scalar

addscaled_avx512_done:
    VZEROUPPER
    RET

// func addScaledSSE2(dst []float64, alpha float64, s []float64)
TEXT ·addScaledSSE2(SB), NOSPLIT, $0-56
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVSD alpha+24(FP), X2
    UNPCKLPD X2, X2           // Broadcast alpha to both lanes
    MOVQ s_base+32(FP), SI

    MOVQ CX, AX
    SHRQ $1, AX
    JZ   addscaled_sse2_remainder

addscaled_sse2_loop2:
    MOVUPD (DX), X0
    MOVUPD (SI), X1
    MULPD X2, X1              // X1 = s * alpha
    ADDPD X1, X0              // X0 = dst + (s * alpha)
    MOVUPD X0, (DX)
    ADDQ $16, DX
    ADDQ $16, SI
    DECQ AX
    JNZ  addscaled_sse2_loop2

addscaled_sse2_remainder:
    ANDQ $1, CX
    JZ   addscaled_sse2_done

    MOVSD (DX), X0
    MOVSD (SI), X1
    MULSD X2, X1
    ADDSD X1, X0
    MOVSD X0, (DX)

addscaled_sse2_done:
    RET

// ============================================================================
// CUBIC INTERPOLATION DOT PRODUCT
// ============================================================================

// func cubicInterpDotAVX(hist, a, b, c, d []float64, x float64) float64
// Computes: Σ hist[i] * (a[i] + x*(b[i] + x*(c[i] + x*d[i])))
// Uses Horner's method for polynomial evaluation with FMA.
//
// Frame layout (5 slices + 1 float64 + 1 return):
//   hist: base+0, len+8, cap+16
//   a:    base+24, len+32, cap+40
//   b:    base+48, len+56, cap+64
//   c:    base+72, len+80, cap+88
//   d:    base+96, len+104, cap+112
//   x:    +120
//   ret:  +128
TEXT ·cubicInterpDotAVX(SB), NOSPLIT, $0-136
    MOVQ hist_base+0(FP), SI   // SI = hist pointer
    MOVQ hist_len+8(FP), CX    // CX = length
    MOVQ a_base+24(FP), DI     // DI = a pointer
    MOVQ b_base+48(FP), R8     // R8 = b pointer
    MOVQ c_base+72(FP), R9     // R9 = c pointer
    MOVQ d_base+96(FP), R10    // R10 = d pointer

    // Broadcast x to all lanes of Y7
    VBROADCASTSD x+120(FP), Y7

    // Independent accumulators for ILP.
    VXORPD Y0, Y0, Y0
    VXORPD Y11, Y11, Y11
    VXORPD Y12, Y12, Y12
    VXORPD Y13, Y13, Y13

    // Process 16 elements per iteration (4 YMM × 4 doubles)
    MOVQ CX, AX
    SHRQ $4, AX                // AX = len / 16
    JZ   cubic_avx_loop4_check

    // DX is a shared byte-offset index for all 5 streams (hist, a, b, c, d),
    // so a single increment per iteration replaces five pointer advances.
    XORQ DX, DX

cubic_avx_loop16:
    // Multi-stage Horner with four independent chains.
    // VFMADD213PD dst, mul, add: dst = dst*mul + add (Y7 = broadcast x).
    // All loads use base+DX indexing; DX is the shared byte offset.

    // Stage 1: p = c + x*d (4 parallel chains)
    VMOVUPD 0(R9)(DX*1), Y1
    VMOVUPD 0(R10)(DX*1), Y5
    VFMADD231PD Y5, Y7, Y1

    VMOVUPD 32(R9)(DX*1), Y2
    VMOVUPD 32(R10)(DX*1), Y5
    VFMADD231PD Y5, Y7, Y2

    VMOVUPD 64(R9)(DX*1), Y3
    VMOVUPD 64(R10)(DX*1), Y5
    VFMADD231PD Y5, Y7, Y3

    VMOVUPD 96(R9)(DX*1), Y4
    VMOVUPD 96(R10)(DX*1), Y5
    VFMADD231PD Y5, Y7, Y4

    // Stage 2: p = b + x*p
    VMOVUPD 0(R8)(DX*1), Y5
    VFMADD213PD Y5, Y7, Y1
    VMOVUPD 32(R8)(DX*1), Y5
    VFMADD213PD Y5, Y7, Y2
    VMOVUPD 64(R8)(DX*1), Y5
    VFMADD213PD Y5, Y7, Y3
    VMOVUPD 96(R8)(DX*1), Y5
    VFMADD213PD Y5, Y7, Y4

    // Stage 3: coef = a + x*p
    VMOVUPD 0(DI)(DX*1), Y5
    VFMADD213PD Y5, Y7, Y1
    VMOVUPD 32(DI)(DX*1), Y5
    VFMADD213PD Y5, Y7, Y2
    VMOVUPD 64(DI)(DX*1), Y5
    VFMADD213PD Y5, Y7, Y3
    VMOVUPD 96(DI)(DX*1), Y5
    VFMADD213PD Y5, Y7, Y4

    // Accumulate: Σ hist * coef with independent accumulators.
    VMOVUPD 0(SI)(DX*1), Y5
    VFMADD231PD Y5, Y1, Y0
    VMOVUPD 32(SI)(DX*1), Y5
    VFMADD231PD Y5, Y2, Y11
    VMOVUPD 64(SI)(DX*1), Y5
    VFMADD231PD Y5, Y3, Y12
    VMOVUPD 96(SI)(DX*1), Y5
    VFMADD231PD Y5, Y4, Y13

    ADDQ $128, DX             // single index advance (was 5 pointer adds)
    DECQ AX
    JNZ  cubic_avx_loop16

    // Combine accumulators.
    VADDPD Y11, Y0, Y0
    VADDPD Y12, Y0, Y0
    VADDPD Y13, Y0, Y0

    // Advance base pointers once past the bytes consumed by loop16 so the
    // loop4 and scalar tails resume at the correct offset.
    ADDQ DX, SI
    ADDQ DX, DI
    ADDQ DX, R8
    ADDQ DX, R9
    ADDQ DX, R10

cubic_avx_loop4_check:
    // Handle remaining 4-element vectors.
    ANDQ $15, CX
    MOVQ CX, AX
    SHRQ $2, AX
    JZ   cubic_avx_remainder

cubic_avx_loop4:
    VMOVUPD (R10), Y1          // d
    VMOVUPD (R9), Y2           // c
    VMOVUPD (R8), Y3           // b
    VMOVUPD (DI), Y4           // a
    VMOVUPD (SI), Y5           // hist

    // Horner's method: coef = a + x*(b + x*(c + x*d))
    VFMADD231PD Y1, Y7, Y2
    VFMADD231PD Y2, Y7, Y3
    VFMADD231PD Y3, Y7, Y4
    VFMADD231PD Y5, Y4, Y0

    ADDQ $32, SI
    ADDQ $32, DI
    ADDQ $32, R8
    ADDQ $32, R9
    ADDQ $32, R10
    DECQ AX
    JNZ  cubic_avx_loop4

cubic_avx_remainder:
    // Reduce Y0 to scalar first (before scalar ops that zero upper bits)
    VEXTRACTF128 $1, Y0, X1
    VADDPD X1, X0, X0
    VHADDPD X0, X0, X0         // X0[0] = sum of all 4 elements

    // Handle remaining 1-3 elements
    ANDQ $3, CX
    JZ   cubic_avx_done

cubic_avx_scalar:
    // Load single elements
    VMOVSD (R10), X1           // X1 = d[i]
    VMOVSD (R9), X2            // X2 = c[i]
    VMOVSD (R8), X3            // X3 = b[i]
    VMOVSD (DI), X4            // X4 = a[i]
    VMOVSD (SI), X5            // X5 = hist[i]
    VMOVSD x+120(FP), X6       // X6 = x

    // Horner's method for scalar
    VFMADD231SD X1, X6, X2     // X2 = d*x + c
    VFMADD231SD X2, X6, X3     // X3 = (d*x+c)*x + b
    VFMADD231SD X3, X6, X4     // X4 = coef

    // Accumulate
    VFMADD231SD X5, X4, X0     // X0 = hist * coef + X0

    // Advance pointers
    ADDQ $8, SI
    ADDQ $8, DI
    ADDQ $8, R8
    ADDQ $8, R9
    ADDQ $8, R10
    DECQ CX
    JNZ  cubic_avx_scalar

cubic_avx_done:
    VMOVSD X0, ret+128(FP)
    VZEROUPPER
    RET

// Constants for sigmoid (float64)
DATA sigmoid_half64<>+0x00(SB)/8, $0x3FE0000000000000  // 0.5
DATA sigmoid_half64<>+0x08(SB)/8, $0x3FE0000000000000
DATA sigmoid_half64<>+0x10(SB)/8, $0x3FE0000000000000
DATA sigmoid_half64<>+0x18(SB)/8, $0x3FE0000000000000
GLOBL sigmoid_half64<>(SB), RODATA|NOPTR, $32

DATA sigmoid_one64<>+0x00(SB)/8, $0x3FF0000000000000  // 1.0
DATA sigmoid_one64<>+0x08(SB)/8, $0x3FF0000000000000
DATA sigmoid_one64<>+0x10(SB)/8, $0x3FF0000000000000
DATA sigmoid_one64<>+0x18(SB)/8, $0x3FF0000000000000
GLOBL sigmoid_one64<>(SB), RODATA|NOPTR, $32

// Constants for exp-based tanh (float64)
DATA tanh64_two<>+0x00(SB)/8, $0x4000000000000000  // 2.0
DATA tanh64_two<>+0x08(SB)/8, $0x4000000000000000
DATA tanh64_two<>+0x10(SB)/8, $0x4000000000000000
DATA tanh64_two<>+0x18(SB)/8, $0x4000000000000000
GLOBL tanh64_two<>(SB), RODATA|NOPTR, $32

DATA tanh64_log2e<>+0x00(SB)/8, $0x3FF71547652B82FE  // log2(e) = 1.4426950408889634
DATA tanh64_log2e<>+0x08(SB)/8, $0x3FF71547652B82FE
DATA tanh64_log2e<>+0x10(SB)/8, $0x3FF71547652B82FE
DATA tanh64_log2e<>+0x18(SB)/8, $0x3FF71547652B82FE
GLOBL tanh64_log2e<>(SB), RODATA|NOPTR, $32

DATA tanh64_ln2<>+0x00(SB)/8, $0x3FE62E42FEFA39EF  // ln(2) = 0.6931471805599453
DATA tanh64_ln2<>+0x08(SB)/8, $0x3FE62E42FEFA39EF
DATA tanh64_ln2<>+0x10(SB)/8, $0x3FE62E42FEFA39EF
DATA tanh64_ln2<>+0x18(SB)/8, $0x3FE62E42FEFA39EF
GLOBL tanh64_ln2<>(SB), RODATA|NOPTR, $32

DATA tanh64_c3<>+0x00(SB)/8, $0x3FC5555555555555  // c3 = 1/6
DATA tanh64_c3<>+0x08(SB)/8, $0x3FC5555555555555
DATA tanh64_c3<>+0x10(SB)/8, $0x3FC5555555555555
DATA tanh64_c3<>+0x18(SB)/8, $0x3FC5555555555555
GLOBL tanh64_c3<>(SB), RODATA|NOPTR, $32

DATA tanh64_c4<>+0x00(SB)/8, $0x3FA5555555555555  // c4 = 1/24
DATA tanh64_c4<>+0x08(SB)/8, $0x3FA5555555555555
DATA tanh64_c4<>+0x10(SB)/8, $0x3FA5555555555555
DATA tanh64_c4<>+0x18(SB)/8, $0x3FA5555555555555
GLOBL tanh64_c4<>(SB), RODATA|NOPTR, $32

DATA tanh64_c5<>+0x00(SB)/8, $0x3F81111111111111  // c5 = 1/120
DATA tanh64_c5<>+0x08(SB)/8, $0x3F81111111111111
DATA tanh64_c5<>+0x10(SB)/8, $0x3F81111111111111
DATA tanh64_c5<>+0x18(SB)/8, $0x3F81111111111111
GLOBL tanh64_c5<>(SB), RODATA|NOPTR, $32

// Exp, Sigmoid and Pow use tanh64_c4 = 1/24. Tanh has this c4, because with it the largest relative
// error of Tanh is 1.1e-6 and not 9.2e-6.
DATA tanh64_minimax_c4<>+0x00(SB)/8, $0x3FA567A2A6889565  // 0.0418063
DATA tanh64_minimax_c4<>+0x08(SB)/8, $0x3FA567A2A6889565
DATA tanh64_minimax_c4<>+0x10(SB)/8, $0x3FA567A2A6889565
DATA tanh64_minimax_c4<>+0x18(SB)/8, $0x3FA567A2A6889565
GLOBL tanh64_minimax_c4<>(SB), RODATA|NOPTR, $32

DATA tanh64_clamp_hi<>+0x00(SB)/8, $0x4034000000000000  // 20.0
DATA tanh64_clamp_hi<>+0x08(SB)/8, $0x4034000000000000
DATA tanh64_clamp_hi<>+0x10(SB)/8, $0x4034000000000000
DATA tanh64_clamp_hi<>+0x18(SB)/8, $0x4034000000000000
GLOBL tanh64_clamp_hi<>(SB), RODATA|NOPTR, $32

DATA tanh64_clamp_lo<>+0x00(SB)/8, $0xC034000000000000  // -20.0
DATA tanh64_clamp_lo<>+0x08(SB)/8, $0xC034000000000000
DATA tanh64_clamp_lo<>+0x10(SB)/8, $0xC034000000000000
DATA tanh64_clamp_lo<>+0x18(SB)/8, $0xC034000000000000
GLOBL tanh64_clamp_lo<>(SB), RODATA|NOPTR, $32

// Exp clamp thresholds: ±709.0 keeps the 2^k reconstruction inside the
// representable float64 range (exp(709) ~= 8.2e307 < MaxFloat64). Matches the
// pure-Go fallback's overflow/underflow clamp.
// Widened to 4 lanes (32 bytes) so the 4/iter YMM activation kernels can load
// the clamp directly with VMOVUPD. The scalar remainder path reads only the
// first lane via VMOVSD.
DATA exp_clamp_hi64<>+0x00(SB)/8, $0x4086280000000000  // 709.0
DATA exp_clamp_hi64<>+0x08(SB)/8, $0x4086280000000000
DATA exp_clamp_hi64<>+0x10(SB)/8, $0x4086280000000000
DATA exp_clamp_hi64<>+0x18(SB)/8, $0x4086280000000000
GLOBL exp_clamp_hi64<>(SB), RODATA|NOPTR, $32

DATA exp_clamp_lo64<>+0x00(SB)/8, $0xC086280000000000  // -709.0
DATA exp_clamp_lo64<>+0x08(SB)/8, $0xC086280000000000
DATA exp_clamp_lo64<>+0x10(SB)/8, $0xC086280000000000
DATA exp_clamp_lo64<>+0x18(SB)/8, $0xC086280000000000
GLOBL exp_clamp_lo64<>(SB), RODATA|NOPTR, $32

// Note: absf64mask is already defined at top of file

// func sigmoidAVX(dst, src []float64)
// Computes accurate sigmoid: sigmoid(x) = 1 / (1 + e^(-x)).
// Uses the same exp range reduction + degree-5 polynomial core as expAVX,
// replacing the previous fast rational approximation (0.5 + 0.5*x/(1+|x|)),
// which was far less accurate than the f32 kernel. Inputs are clamped via
// z = -x in [-709, 709] so the 2^k reconstruction stays in range.
// Processes 4 elements per iteration on YMM. The 2^k reconstruction is
// vectorized with AVX2 integer ops (VCVTTPD2DQ/VPMOVSXDQ/VPSLLQ/VPADDQ), so
// this kernel must be dispatched only when cpu.X86.AVX2 is set; no FMA is used.
// The 0-3 element tail uses the scalar 1/iter path below.
TEXT ·sigmoidAVX(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DI
    MOVQ dst_len+8(FP), CX
    MOVQ src_base+24(FP), SI

    // Load constants into YMM registers (all are 32-byte / 4-lane RODATA).
    // The low 128 bits (X9-X15) are reused by the scalar remainder path.
    VMOVUPD tanh64_log2e<>(SB), Y9     // Y9 = log2(e)
    VMOVUPD tanh64_ln2<>(SB), Y10      // Y10 = ln(2)
    VMOVUPD sigmoid_one64<>(SB), Y11   // Y11 = 1.0
    VMOVUPD sigmoid_half64<>(SB), Y12  // Y12 = 0.5 (c2)
    VMOVUPD tanh64_c3<>(SB), Y13       // Y13 = 1/6 (c3)
    VMOVUPD tanh64_c4<>(SB), Y14       // Y14 = 1/24 (c4)
    VMOVUPD tanh64_c5<>(SB), Y15       // Y15 = 1/120 (c5)

    // Clamp bounds are loop-invariant; hoist into Y7/Y8 (both free in this
    // kernel) so they are not reloaded from memory on every iteration.
    VMOVUPD exp_clamp_hi64<>(SB), Y7   // Y7 = 709.0
    VMOVUPD exp_clamp_lo64<>(SB), Y8   // Y8 = -709.0

    // Process 4 elements per iteration (YMM = 256 bits = 4 x float64)
    MOVQ CX, R8
    SHRQ $2, R8                        // len / 4
    JZ   sigmoid64_remainder

sigmoid64_loop4:
    VMOVUPD (SI), Y0                   // Y0 = 4 x float64 = x

    // z = -x
    VXORPD Y1, Y1, Y1                  // Y1 = 0
    VSUBPD Y0, Y1, Y0                  // Y0 = -x = z

    // Clamp z to [-709, 709] so 2^k stays representable (Y7=709, Y8=-709). z is the
    // second source, which Go writes first, because VMINPD and VMAXPD return that one
    // for a NaN.
    VMINPD Y0, Y7, Y0                  // Y0 = min(z, 709)
    VMAXPD Y0, Y8, Y0                  // Y0 = max(min(z, 709), -709)

    // Range reduction: k = round(z * log2e), r = z - k * ln2
    VMULPD Y9, Y0, Y1                  // Y1 = z * log2e
    VROUNDPD $0, Y1, Y2                // Y2 = k = round(Y1) (nearest)
    VMULPD Y10, Y2, Y3                 // Y3 = k * ln2
    VSUBPD Y3, Y0, Y3                  // Y3 = r = z - k * ln2

    // Polynomial: exp(r) ≈ 1 + r*(1 + r*(c2 + r*(c3 + r*(c4 + r*c5))))
    // Horner's method
    VMULPD Y3, Y15, Y4                 // Y4 = r * c5
    VADDPD Y14, Y4, Y4                 // Y4 = c4 + r*c5
    VMULPD Y3, Y4, Y4                  // Y4 = r*(c4 + r*c5)
    VADDPD Y13, Y4, Y4                 // Y4 = c3 + r*(...)
    VMULPD Y3, Y4, Y4                  // Y4 = r*(c3 + ...)
    VADDPD Y12, Y4, Y4                 // Y4 = c2 + r*(...)
    VMULPD Y3, Y4, Y4                  // Y4 = r*(c2 + ...)
    VADDPD Y11, Y4, Y4                 // Y4 = 1 + r*(...)
    VMULPD Y3, Y4, Y4                  // Y4 = r*(1 + ...)
    VADDPD Y11, Y4, Y4                 // Y4 = exp(r)

    // Reconstruct exp(z) = exp(r) * 2^k for all 4 lanes with AVX2 integer ops.
    // k is integer-valued (from VROUNDPD), so float64->int32 truncation is exact.
    VCVTTPD2DQY Y2, X5                 // X5 = 4 x int32(k)
    VPMOVSXDQ X5, Y5                   // Y5 = 4 x int64(k) (sign-extended; k may be < 0)
    VPSLLQ $52, Y5, Y5                 // Y5 = k << 52 (into the exponent field)
    VPADDQ sigmoid_one64<>(SB), Y5, Y5 // Y5 = (k<<52) + bits(1.0) = bits(2^k)
    VMULPD Y5, Y4, Y4                  // Y4 = exp(z) = exp(-x)

    // sigmoid(x) = 1 / (1 + exp(-x))
    VADDPD Y4, Y11, Y6                 // Y6 = 1 + exp(-x)
    VDIVPD Y6, Y11, Y0                 // Y0 = 1 / (1 + exp(-x))

    VMOVUPD Y0, (DI)                   // store 4 results
    ADDQ $32, SI
    ADDQ $32, DI
    DECQ R8
    JNZ  sigmoid64_loop4

sigmoid64_remainder:
    ANDQ $3, CX                        // remainder = len % 4
    JZ   sigmoid64_done

sigmoid64_scalar:
    VMOVSD (SI), X0                    // X0 = x

    // z = -x
    VXORPD X1, X1, X1
    VSUBSD X0, X1, X0                  // X0 = -x

    // Clamp to [-709, 709] using the hoisted bounds (X7=709, X8=-709)
    VMINSD X0, X7, X0
    VMAXSD X0, X8, X0

    // Range reduction
    VMULSD X9, X0, X1                  // X1 = z * log2e
    VROUNDSD $0, X1, X1, X2            // X2 = k = round(X1)
    VMULSD X10, X2, X3                 // X3 = k * ln2
    VSUBSD X3, X0, X3                  // X3 = r = z - k * ln2

    // Horner's polynomial
    VMULSD X3, X15, X4                 // X4 = r * c5
    VADDSD X14, X4, X4
    VMULSD X3, X4, X4
    VADDSD X13, X4, X4
    VMULSD X3, X4, X4
    VADDSD X12, X4, X4
    VMULSD X3, X4, X4
    VADDSD X11, X4, X4
    VMULSD X3, X4, X4
    VADDSD X11, X4, X4                 // X4 = exp(r)

    // Reconstruct 2^k
    VCVTTSD2SI X2, AX                  // AX = int64(k)
    SHLQ $52, AX                       // AX = k << 52
    MOVQ $0x3FF0000000000000, BX       // 1.0's bits
    ADDQ BX, AX                        // AX = 2^k bits
    VMOVQ AX, X5
    VMULSD X5, X4, X4                  // X4 = exp(-x)

    // sigmoid = 1 / (1 + exp(-x))
    VADDSD X4, X11, X6                 // X6 = 1 + exp(-x)
    VDIVSD X6, X11, X0                 // X0 = 1 / (1 + exp(-x))

    VMOVSD X0, (DI)
    ADDQ $8, SI
    ADDQ $8, DI
    DECQ CX
    JNZ  sigmoid64_scalar

sigmoid64_done:
    VZEROUPPER
    RET

// func clampScaleAVX(dst, src []float64, minVal, maxVal, scale float64)
// Performs fused clamp and scale: dst[i] = (clamp(src[i], minVal, maxVal) - minVal) * scale
TEXT ·clampScaleAVX(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ src_base+24(FP), SI
    VBROADCASTSD minVal+48(FP), Y1     // Y1 = minVal (broadcast to all lanes)
    VBROADCASTSD maxVal+56(FP), Y2     // Y2 = maxVal
    VBROADCASTSD scale+64(FP), Y3      // Y3 = scale

    // Process 4 elements per iteration
    MOVQ CX, AX
    SHRQ $2, AX                        // len / 4
    JZ   clampscale64_remainder

clampscale64_loop4:
    VMOVUPD (SI), Y0                   // Y0 = src[i]
    VMAXPD Y0, Y1, Y0                  // Y0 = max(src[i], minVal)
    VMINPD Y0, Y2, Y0                  // Y0 = min(max(src[i], minVal), maxVal)
    VSUBPD Y1, Y0, Y0                  // Y0 = clamped - minVal
    VMULPD Y3, Y0, Y0                  // Y0 = (clamped - minVal) * scale
    VMOVUPD Y0, (DX)                   // store result
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ AX
    JNZ  clampscale64_loop4

clampscale64_remainder:
    ANDQ $3, CX                        // remainder = len % 4
    JZ   clampscale64_done
    VMOVSD minVal+48(FP), X1           // X1 = minVal (scalar)
    VMOVSD maxVal+56(FP), X2           // X2 = maxVal
    VMOVSD scale+64(FP), X3            // X3 = scale

clampscale64_scalar:
    VMOVSD (SI), X0                    // X0 = src[i]
    VMAXSD X0, X1, X0                  // X0 = max(src[i], minVal)
    VMINSD X0, X2, X0                  // X0 = min(max(src[i], minVal), maxVal)
    VSUBSD X1, X0, X0                  // X0 = clamped - minVal
    VMULSD X3, X0, X0                  // X0 = (clamped - minVal) * scale
    VMOVSD X0, (DX)                    // store result
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  clampscale64_scalar

clampscale64_done:
    VZEROUPPER
    RET

// func reluAVX(dst, src []float64)
// Computes ReLU: dst[i] = max(0, src[i])
TEXT ·reluAVX(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ src_base+24(FP), SI

    // Create zero vector
    VXORPD Y1, Y1, Y1                  // Y1 = 0

    // Process 4 elements per iteration
    MOVQ CX, AX
    SHRQ $2, AX                        // len / 4
    JZ   relu64_remainder

relu64_loop4:
    VMOVUPD (SI), Y0                   // Y0 = src[i]
    VMAXPD Y0, Y1, Y0                  // Y0 = max(src[i], 0)
    VMOVUPD Y0, (DX)                   // store result
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ AX
    JNZ  relu64_loop4

relu64_remainder:
    ANDQ $3, CX                        // remainder = len % 4
    JZ   relu64_done
    VXORPD X1, X1, X1                  // X1 = 0 (scalar)

relu64_scalar:
    VMOVSD (SI), X0                    // X0 = src[i]
    VMAXSD X0, X1, X0                  // X0 = max(src[i], 0)
    VMOVSD X0, (DX)                    // store result
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  relu64_scalar

relu64_done:
    VZEROUPPER
    RET

// func tanhAVX(dst, src []float64)
// Computes tanh(x) = E / (E + 2) with E = e^(2x) - 1. Range reduction gives 2x = k*ln2 + r, and
// E = 2^k*q - (1 - 2^k), where the polynomial q = e^r - 1 has no constant term. So nothing
// cancels for a small x, where k = 0 and E = q.
// Two steps keep the sign of a zero: k goes through an integer, which has no -0, so that
// r = -0 - (+0) = -0, and 1 - 2^k is subtracted, because adding 2^k - 1 = +0 would give +0.
// Processes 4 elements per iteration on YMM. The 2^k reconstruction is
// vectorized with AVX2 integer ops (VPMOVSXDQ/VPSLLQ/VPADDQ), so
// this kernel must be dispatched only when cpu.X86.AVX2 is set; no FMA is used.
// The 0-3 element tail uses the scalar 1/iter path below.
TEXT ·tanhAVX(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ src_base+24(FP), SI

    // Load constants into YMM registers (all are 32-byte / 4-lane RODATA).
    // The low 128 bits (X8-X15) are reused by the scalar remainder path.
    VMOVUPD tanh64_two<>(SB), Y8       // Y8 = 2.0
    VMOVUPD tanh64_log2e<>(SB), Y9     // Y9 = log2(e)
    VMOVUPD tanh64_ln2<>(SB), Y10      // Y10 = ln(2)
    VMOVUPD sigmoid_one64<>(SB), Y11   // Y11 = 1.0
    VMOVUPD sigmoid_half64<>(SB), Y12  // Y12 = 0.5 (c2)
    VMOVUPD tanh64_c3<>(SB), Y13       // Y13 = 1/6 (c3)
    VMOVUPD tanh64_minimax_c4<>(SB), Y14 // Y14 = c4
    VMOVUPD tanh64_c5<>(SB), Y15       // Y15 = 1/120 (c5)

    // Process 4 elements per iteration (YMM = 256 bits = 4 x float64)
    MOVQ CX, R8
    SHRQ $2, R8                        // len / 4
    JZ   tanh64_remainder

tanh64_loop4:
    VMOVUPD (SI), Y0                   // Y0 = 4 x float64

    VADDPD Y0, Y0, Y0                  // Y0 = 2x = z

    // Clamp z to [-20, 20]. z is the second source, which Go writes first, because
    // VMINPD and VMAXPD return that one for a NaN.
    VMOVUPD tanh64_clamp_hi<>(SB), Y1  // Y1 = 20.0
    VMOVUPD tanh64_clamp_lo<>(SB), Y2  // Y2 = -20.0
    VMINPD Y0, Y1, Y0                  // Y0 = min(z, 20)
    VMAXPD Y0, Y2, Y0                  // Y0 = max(min(z, 20), -20)

    // Range reduction: k = round(z * log2e), r = z - k * ln2
    VMULPD Y9, Y0, Y1                  // Y1 = z * log2e
    VCVTPD2DQY Y1, X5                  // X5 = 4 x int32(k) (nearest)
    VCVTDQ2PD X5, Y2                   // Y2 = k
    VMULPD Y10, Y2, Y3                 // Y3 = k * ln2
    VSUBPD Y3, Y0, Y3                  // Y3 = r = z - k * ln2

    // Polynomial: q = exp(r) - 1 ≈ r*(1 + r*(c2 + r*(c3 + r*(c4 + r*c5))))
    // Horner's method
    VMULPD Y3, Y15, Y4                 // Y4 = r * c5
    VADDPD Y14, Y4, Y4                 // Y4 = c4 + r*c5
    VMULPD Y3, Y4, Y4                  // Y4 = r*(c4 + r*c5)
    VADDPD Y13, Y4, Y4                 // Y4 = c3 + r*(...)
    VMULPD Y3, Y4, Y4                  // Y4 = r*(c3 + ...)
    VADDPD Y12, Y4, Y4                 // Y4 = c2 + r*(...)
    VMULPD Y3, Y4, Y4                  // Y4 = r*(c2 + ...)
    VADDPD Y11, Y4, Y4                 // Y4 = 1 + r*(...)
    VMULPD Y3, Y4, Y4                  // Y4 = q = r*(1 + ...)

    // E = 2^k*q - (1 - 2^k), with 2^k for all 4 lanes from AVX2 integer ops
    VPMOVSXDQ X5, Y5                   // Y5 = 4 x int64(k) (sign-extended; k may be < 0)
    VPSLLQ $52, Y5, Y5                 // Y5 = k << 52 (into the exponent field)
    VPADDQ Y11, Y5, Y5                 // Y5 = (k<<52) + bits(1.0) = bits(2^k)
    VMULPD Y5, Y4, Y4                  // Y4 = 2^k*q
    VSUBPD Y5, Y11, Y5                 // Y5 = 1 - 2^k
    VSUBPD Y5, Y4, Y4                  // Y4 = E

    // tanh(x) = E / (E + 2)
    VADDPD Y8, Y4, Y6                  // Y6 = E + 2
    VDIVPD Y6, Y4, Y0                  // Y0 = tanh(x)

    VMOVUPD Y0, (DX)                   // store 4 results
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ R8
    JNZ  tanh64_loop4

tanh64_remainder:
    ANDQ $3, CX                        // remainder = len % 4
    JZ   tanh64_done

tanh64_scalar:
    // Scalar path for remaining element
    VMOVSD (SI), X0                    // X0 = x

    VADDSD X0, X0, X0                  // X0 = 2x = z

    // Clamp to [-20, 20]
    MOVQ $0x4034000000000000, AX       // 20.0
    VMOVQ AX, X1
    MOVQ $0xC034000000000000, AX       // -20.0
    VMOVQ AX, X2
    VMINSD X0, X1, X0
    VMAXSD X0, X2, X0

    // Range reduction
    VMULSD X9, X0, X1                  // X1 = z * log2e
    VCVTPD2DQX X1, X5                  // X5 = int32(k) (nearest)
    VCVTDQ2PD X5, X2                   // X2 = k
    VMULSD X10, X2, X3                 // X3 = k * ln2
    VSUBSD X3, X0, X3                  // X3 = r = z - k * ln2

    // Horner's polynomial
    VMULSD X3, X15, X4                 // X4 = r * c5
    VADDSD X14, X4, X4
    VMULSD X3, X4, X4
    VADDSD X13, X4, X4
    VMULSD X3, X4, X4
    VADDSD X12, X4, X4
    VMULSD X3, X4, X4
    VADDSD X11, X4, X4
    VMULSD X3, X4, X4                  // X4 = q = exp(r) - 1

    // E = 2^k*q - (1 - 2^k)
    VPMOVSXDQ X5, X5                   // X5 = int64(k)
    VPSLLQ $52, X5, X5                 // X5 = k << 52
    VPADDQ X11, X5, X5                 // X5 = 2^k
    VMULSD X5, X4, X4                  // X4 = 2^k*q
    VSUBSD X5, X11, X5                 // X5 = 1 - 2^k
    VSUBSD X5, X4, X4                  // X4 = E

    // tanh = E / (E + 2)
    VADDSD X8, X4, X6                  // X6 = E + 2
    VDIVSD X6, X4, X0                  // X0 = tanh

    VMOVSD X0, (DX)
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  tanh64_scalar

tanh64_done:
    VZEROUPPER
    RET

// func expAVX(dst, src []float64)
// Computes e^x using range reduction and a degree-5 polynomial. Inputs are
// clamped to [-709, 709] to match the pure-Go fallback: results stay finite
// and large-negative inputs underflow to 0. Processes 4 elements per iteration
// on YMM. The 2^k reconstruction is vectorized with AVX2 integer ops
// (VCVTTPD2DQ/VPMOVSXDQ/VPSLLQ/VPADDQ), so this kernel must be dispatched only
// when cpu.X86.AVX2 is set; no FMA is used. The 0-3 element tail uses the
// scalar 1/iter path below.
TEXT ·expAVX(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ src_base+24(FP), SI

    // Load constants into YMM registers (all are 32-byte / 4-lane RODATA).
    // The low 128 bits (X9-X15) are reused by the scalar remainder path.
    VMOVUPD tanh64_log2e<>(SB), Y9     // Y9 = log2(e)
    VMOVUPD tanh64_ln2<>(SB), Y10      // Y10 = ln(2)
    VMOVUPD sigmoid_one64<>(SB), Y11   // Y11 = 1.0
    VMOVUPD sigmoid_half64<>(SB), Y12  // Y12 = 0.5 (c2)
    VMOVUPD tanh64_c3<>(SB), Y13       // Y13 = 1/6 (c3)
    VMOVUPD tanh64_c4<>(SB), Y14       // Y14 = 1/24 (c4)
    VMOVUPD tanh64_c5<>(SB), Y15       // Y15 = 1/120 (c5)

    // Clamp bounds are loop-invariant; hoist into Y7/Y8 (both free in this
    // kernel) so they are not reloaded from memory on every iteration.
    VMOVUPD exp_clamp_hi64<>(SB), Y7   // Y7 = 709.0
    VMOVUPD exp_clamp_lo64<>(SB), Y8   // Y8 = -709.0

    // Process 4 elements per iteration (YMM = 256 bits = 4 x float64)
    MOVQ CX, R8
    SHRQ $2, R8                        // len / 4
    JZ   exp64_remainder

exp64_loop4:
    VMOVUPD (SI), Y0                   // Y0 = 4 x float64

    // Clamp x to [-709, 709] (Y7=709, Y8=-709). x is the second source, which Go
    // writes first, because VMINPD and VMAXPD return that one for a NaN.
    VMINPD Y0, Y7, Y0
    VMAXPD Y0, Y8, Y0

    // Range reduction: k = round(x * log2e), r = x - k * ln2
    VMULPD Y9, Y0, Y1                  // Y1 = x * log2e
    VROUNDPD $0, Y1, Y2                // Y2 = k = round(Y1)
    VMULPD Y10, Y2, Y3                 // Y3 = k * ln2
    VSUBPD Y3, Y0, Y3                  // Y3 = r = x - k * ln2

    // Polynomial: exp(r) ~= 1 + r*(1 + r*(c2 + r*(c3 + r*(c4 + r*c5))))
    VMULPD Y3, Y15, Y4                 // Y4 = r * c5
    VADDPD Y14, Y4, Y4                 // Y4 = c4 + r*c5
    VMULPD Y3, Y4, Y4                  // Y4 = r*(c4 + r*c5)
    VADDPD Y13, Y4, Y4                 // Y4 = c3 + r*(...)
    VMULPD Y3, Y4, Y4                  // Y4 = r*(c3 + ...)
    VADDPD Y12, Y4, Y4                 // Y4 = c2 + r*(...)
    VMULPD Y3, Y4, Y4                  // Y4 = r*(c2 + ...)
    VADDPD Y11, Y4, Y4                 // Y4 = 1 + r*(...)
    VMULPD Y3, Y4, Y4                  // Y4 = r*(1 + ...)
    VADDPD Y11, Y4, Y4                 // Y4 = exp(r)

    // Reconstruct exp(x) = exp(r) * 2^k for all 4 lanes with AVX2 integer ops.
    // k is integer-valued (from VROUNDPD), so float64->int32 truncation is exact.
    VCVTTPD2DQY Y2, X5                 // X5 = 4 x int32(k)
    VPMOVSXDQ X5, Y5                   // Y5 = 4 x int64(k) (sign-extended; k may be < 0)
    VPSLLQ $52, Y5, Y5                 // Y5 = k << 52 (into the exponent field)
    VPADDQ sigmoid_one64<>(SB), Y5, Y5 // Y5 = (k<<52) + bits(1.0) = bits(2^k)
    VMULPD Y5, Y4, Y4                  // Y4 = exp(x)

    VMOVUPD Y4, (DX)                   // store 4 results
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ R8
    JNZ  exp64_loop4

exp64_remainder:
    ANDQ $3, CX
    JZ   exp64_done

exp64_scalar:
    VMOVSD (SI), X0                    // X0 = x

    // Clamp to [-709, 709] using the hoisted bounds (X7=709, X8=-709)
    VMINSD X0, X7, X0
    VMAXSD X0, X8, X0

    // Range reduction
    VMULSD X9, X0, X1
    VROUNDSD $0, X1, X1, X2            // X2 = k
    VMULSD X10, X2, X3
    VSUBSD X3, X0, X3                  // X3 = r

    // Polynomial
    VMULSD X3, X15, X4
    VADDSD X14, X4, X4
    VMULSD X3, X4, X4
    VADDSD X13, X4, X4
    VMULSD X3, X4, X4
    VADDSD X12, X4, X4
    VMULSD X3, X4, X4
    VADDSD X11, X4, X4
    VMULSD X3, X4, X4
    VADDSD X11, X4, X4                 // X4 = exp(r)

    // Reconstruct 2^k
    VCVTTSD2SI X2, AX                  // AX = int64(k)
    SHLQ $52, AX
    MOVQ $0x3FF0000000000000, BX
    ADDQ BX, AX
    VMOVQ AX, X5
    VMULSD X5, X4, X4                  // X4 = exp(x)

    VMOVSD X4, (DX)
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  exp64_scalar

exp64_done:
    VZEROUPPER
    RET

// ============================================================================
// roundAVX: round-half-away-from-zero
// ============================================================================

// func roundAVX(dst, src []float64)
TEXT ·roundAVX(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ src_base+24(FP), SI

    // Algorithm: round-half-away-from-zero matching math.Round.
    //   t   = trunc(x)
    //   f   = x - t                     // signed fractional part in (-1, 1)
    //   inc = (|f| >= 0.5) ? sign(x)*1.0 : 0
    //   result = t + inc
    // This avoids the trunc(|x|+0.5) overcounting at |x|=nextafter(0.5,0),
    // where the FP add rounds up to exactly 1.0.
    VMOVUPD roundf64_absmask<>(SB), Y3
    VMOVUPD roundf64_signmask<>(SB), Y4
    VMOVUPD roundf64_half<>(SB), Y5
    VMOVUPD roundf64_one<>(SB), Y11

    MOVQ CX, AX
    SHRQ $2, AX
    JZ   round_avx_remainder

round_avx_loop4:
    VMOVUPD (SI), Y0                  // Y0 = x
    VROUNDPD $3, Y0, Y1                // Y1 = trunc(x)
    VSUBPD Y1, Y0, Y2                  // Y2 = x - trunc(x) = signed frac
    VANDPD Y3, Y2, Y6                  // Y6 = |frac|
    VCMPPD $5, Y5, Y6, Y7              // Y7 = mask: |frac| NLT 0.5  (|frac| >= 0.5)
    VANDPD Y11, Y7, Y8                 // Y8 = 1.0 where mask, else 0
    VANDPD Y4, Y0, Y9                  // Y9 = signbit(x)
    VORPD Y9, Y8, Y8                   // Y8 = ±1.0 (or ±0.0 when no increment)
    VADDPD Y8, Y1, Y1                  // Y1 = trunc(x) + ±1 or +0
    VMOVUPD Y1, (DX)
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ AX
    JNZ  round_avx_loop4

round_avx_remainder:
    ANDQ $3, CX
    JZ   round_avx_done

    VMOVSD roundf64_absmask<>(SB), X3
    VMOVSD roundf64_signmask<>(SB), X4
    VMOVSD roundf64_half<>(SB), X5
    VMOVSD roundf64_one<>(SB), X11

round_avx_scalar:
    VMOVSD (SI), X0                   // X0 = x
    VROUNDSD $3, X0, X0, X1            // X1 = trunc(x)
    VSUBSD X1, X0, X2                  // X2 = signed frac
    VANDPD X3, X2, X6                  // X6 = |frac|
    VCMPSD $5, X5, X6, X7              // X7 = mask: |frac| NLT 0.5
    VANDPD X11, X7, X8                 // X8 = 1.0 where mask else 0
    VANDPD X4, X0, X9                  // X9 = signbit(x)
    VORPD X9, X8, X8                   // X8 = ±1 or ±0
    VADDSD X8, X1, X1                  // X1 = trunc(x) + inc
    VMOVSD X1, (DX)
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  round_avx_scalar

round_avx_done:
    VZEROUPPER
    RET

// func convolveDecimateAVX(dst, signal, kernel []float64, factor, phase int)
//
// Fused decimating valid convolution. For each output k it computes the dot
// product of signal[pos:pos+kLen] with kernel, then advances pos by factor.
// The inner dot replicates dotProductAVX exactly (4 accumulators, 16/4/scalar
// reduction) so results are bit-identical to a per-window DotProductUnsafe.
// Outer state lives in R8-R13 plus BX (pos); the inner dot uses SI/DI/CX/AX and
// Y0-Y5. BX (not R14) holds pos: R14 is the goroutine g pointer in Go's amd64
// ABI and must not be clobbered.
TEXT ·convolveDecimateAVX(SB), NOSPLIT, $0-88
    MOVQ dst_base+0(FP), R8        // output pointer
    MOVQ dst_len+8(FP), R9         // n outputs
    MOVQ signal_base+24(FP), R10   // signal base
    MOVQ kernel_base+48(FP), R11   // kernel base
    MOVQ kernel_len+56(FP), R12    // kLen
    MOVQ factor+72(FP), R13        // factor (elements)
    MOVQ phase+80(FP), BX         // pos (elements)

    TESTQ R9, R9
    JZ    cd_avx_ret

cd_avx_outer:
    LEAQ (R10)(BX*8), SI          // SI = &signal[pos]
    MOVQ R11, DI                   // DI = &kernel[0]

    VXORPD Y0, Y0, Y0
    VXORPD Y3, Y3, Y3
    VXORPD Y4, Y4, Y4
    VXORPD Y5, Y5, Y5

    MOVQ R12, CX                   // CX = kLen
    MOVQ CX, AX
    SHRQ $4, AX                    // kLen / 16
    JZ   cd_avx_loop4_check

cd_avx_loop16:
    VMOVUPD (SI), Y1
    VMOVUPD (DI), Y2
    VFMADD231PD Y1, Y2, Y0
    VMOVUPD 32(SI), Y1
    VMOVUPD 32(DI), Y2
    VFMADD231PD Y1, Y2, Y3
    VMOVUPD 64(SI), Y1
    VMOVUPD 64(DI), Y2
    VFMADD231PD Y1, Y2, Y4
    VMOVUPD 96(SI), Y1
    VMOVUPD 96(DI), Y2
    VFMADD231PD Y1, Y2, Y5
    ADDQ $128, SI
    ADDQ $128, DI
    DECQ AX
    JNZ  cd_avx_loop16

    VADDPD Y3, Y0, Y0
    VADDPD Y4, Y0, Y0
    VADDPD Y5, Y0, Y0

cd_avx_loop4_check:
    MOVQ R12, CX
    ANDQ $15, CX
    MOVQ CX, AX
    SHRQ $2, AX
    JZ   cd_avx_reduce

cd_avx_loop4:
    VMOVUPD (SI), Y1
    VMOVUPD (DI), Y2
    VFMADD231PD Y1, Y2, Y0
    ADDQ $32, SI
    ADDQ $32, DI
    DECQ AX
    JNZ  cd_avx_loop4

cd_avx_reduce:
    VEXTRACTF128 $1, Y0, X1
    VADDPD X1, X0, X0
    VHADDPD X0, X0, X0

    MOVQ R12, CX
    ANDQ $3, CX
    JZ   cd_avx_store

cd_avx_scalar:
    VMOVSD (SI), X1
    VMOVSD (DI), X2
    VFMADD231SD X1, X2, X0
    ADDQ $8, SI
    ADDQ $8, DI
    DECQ CX
    JNZ  cd_avx_scalar

cd_avx_store:
    VMOVSD X0, (R8)
    ADDQ $8, R8
    ADDQ R13, BX                  // pos += factor
    DECQ R9
    JNZ  cd_avx_outer

cd_avx_ret:
    VZEROUPPER
    RET

// func convolveValidMaxAbsAVX(signal, kernel []float64) float64
//
// Fused valid convolution + abs-max: returns max_i |dot(signal[i:i+kLen], kernel)|
// over the n = len(signal)-kLen+1 valid windows without materializing the output.
// The inner dot replicates convolveDecimateAVX / dotProductAVX (4 Y accumulators,
// 16/4/scalar reduction), so each window's value is bit-identical to ConvolveValid;
// the per-window store is replaced by an abs (VANDPD) into a running max (X7).
// Caller guarantees kLen >= 1 and len(signal) >= kLen, so n >= 1.
TEXT ·convolveValidMaxAbsAVX(SB), NOSPLIT, $0-56
    MOVQ signal_base+0(FP), R10    // R10 = &signal[pos], advances by 1 elem/output
    MOVQ signal_len+8(FP), R9
    MOVQ kernel_base+24(FP), R11
    MOVQ kernel_len+32(FP), R12    // R12 = kLen

    SUBQ R12, R9
    INCQ R9                        // R9 = n = signal_len - kLen + 1

    VMOVUPD absf64mask<>(SB), X6   // X6 = abs mask
    VXORPD X7, X7, X7              // X7 = running max = 0

cvma_avx_outer:
    MOVQ R10, SI                   // SI = &signal[pos]
    MOVQ R11, DI                   // DI = &kernel[0]

    VXORPD Y0, Y0, Y0
    VXORPD Y3, Y3, Y3
    VXORPD Y4, Y4, Y4
    VXORPD Y5, Y5, Y5

    MOVQ R12, CX
    MOVQ CX, AX
    SHRQ $4, AX                    // kLen / 16
    JZ   cvma_avx_loop4_check

cvma_avx_loop16:
    VMOVUPD (SI), Y1
    VMOVUPD (DI), Y2
    VFMADD231PD Y1, Y2, Y0
    VMOVUPD 32(SI), Y1
    VMOVUPD 32(DI), Y2
    VFMADD231PD Y1, Y2, Y3
    VMOVUPD 64(SI), Y1
    VMOVUPD 64(DI), Y2
    VFMADD231PD Y1, Y2, Y4
    VMOVUPD 96(SI), Y1
    VMOVUPD 96(DI), Y2
    VFMADD231PD Y1, Y2, Y5
    ADDQ $128, SI
    ADDQ $128, DI
    DECQ AX
    JNZ  cvma_avx_loop16

    VADDPD Y3, Y0, Y0
    VADDPD Y4, Y0, Y0
    VADDPD Y5, Y0, Y0

cvma_avx_loop4_check:
    MOVQ R12, CX
    ANDQ $15, CX
    MOVQ CX, AX
    SHRQ $2, AX
    JZ   cvma_avx_reduce

cvma_avx_loop4:
    VMOVUPD (SI), Y1
    VMOVUPD (DI), Y2
    VFMADD231PD Y1, Y2, Y0
    ADDQ $32, SI
    ADDQ $32, DI
    DECQ AX
    JNZ  cvma_avx_loop4

cvma_avx_reduce:
    VEXTRACTF128 $1, Y0, X1
    VADDPD X1, X0, X0
    VHADDPD X0, X0, X0

    MOVQ R12, CX
    ANDQ $3, CX
    JZ   cvma_avx_absmax

cvma_avx_scalar:
    VMOVSD (SI), X1
    VMOVSD (DI), X2
    VFMADD231SD X1, X2, X0
    ADDQ $8, SI
    ADDQ $8, DI
    DECQ CX
    JNZ  cvma_avx_scalar

cvma_avx_absmax:
    VANDPD X0, X6, X0             // |dot|
    VMAXSD X0, X7, X7            // running max = max(running, |dot|)

    ADDQ $8, R10                  // pos += 1
    DECQ R9
    JNZ  cvma_avx_outer

    VMOVSD X7, ret+48(FP)
    VZEROUPPER
    RET

// func convolveDecimateAVX512(dst, signal, kernel []float64, factor, phase int)
//
// AVX-512 fused decimating valid convolution. Inner dot replicates
// dotProductAVX512 (4 Z accumulators, 32/8/scalar reduction) for bit-identical
// results vs a per-window DotProductUnsafe on the AVX-512 path.
TEXT ·convolveDecimateAVX512(SB), NOSPLIT, $0-88
    MOVQ dst_base+0(FP), R8
    MOVQ dst_len+8(FP), R9
    MOVQ signal_base+24(FP), R10
    MOVQ kernel_base+48(FP), R11
    MOVQ kernel_len+56(FP), R12
    MOVQ factor+72(FP), R13
    MOVQ phase+80(FP), BX

    TESTQ R9, R9
    JZ    cd_avx512_ret

cd_avx512_outer:
    LEAQ (R10)(BX*8), SI
    MOVQ R11, DI

    VPXORQ Z0, Z0, Z0
    VPXORQ Z3, Z3, Z3
    VPXORQ Z4, Z4, Z4
    VPXORQ Z5, Z5, Z5

    MOVQ R12, CX
    MOVQ CX, AX
    SHRQ $5, AX                    // kLen / 32
    JZ   cd_avx512_loop8_check

cd_avx512_loop32:
    VMOVUPD (SI), Z1
    VMOVUPD (DI), Z2
    VFMADD231PD Z1, Z2, Z0
    VMOVUPD 64(SI), Z1
    VMOVUPD 64(DI), Z2
    VFMADD231PD Z1, Z2, Z3
    VMOVUPD 128(SI), Z1
    VMOVUPD 128(DI), Z2
    VFMADD231PD Z1, Z2, Z4
    VMOVUPD 192(SI), Z1
    VMOVUPD 192(DI), Z2
    VFMADD231PD Z1, Z2, Z5
    ADDQ $256, SI
    ADDQ $256, DI
    DECQ AX
    JNZ  cd_avx512_loop32

    VADDPD Z3, Z0, Z0
    VADDPD Z4, Z0, Z0
    VADDPD Z5, Z0, Z0

cd_avx512_loop8_check:
    MOVQ R12, CX
    ANDQ $31, CX
    MOVQ CX, AX
    SHRQ $3, AX
    JZ   cd_avx512_reduce

cd_avx512_loop8:
    VMOVUPD (SI), Z1
    VMOVUPD (DI), Z2
    VFMADD231PD Z1, Z2, Z0
    ADDQ $64, SI
    ADDQ $64, DI
    DECQ AX
    JNZ  cd_avx512_loop8

cd_avx512_reduce:
    VEXTRACTF64X4 $1, Z0, Y1
    VADDPD Y1, Y0, Y0
    VEXTRACTF128 $1, Y0, X1
    VADDPD X1, X0, X0
    VHADDPD X0, X0, X0

    MOVQ R12, CX
    ANDQ $7, CX
    JZ   cd_avx512_store

cd_avx512_scalar:
    VMOVSD (SI), X1
    VMOVSD (DI), X2
    VFMADD231SD X1, X2, X0
    ADDQ $8, SI
    ADDQ $8, DI
    DECQ CX
    JNZ  cd_avx512_scalar

cd_avx512_store:
    VMOVSD X0, (R8)
    ADDQ $8, R8
    ADDQ R13, BX
    DECQ R9
    JNZ  cd_avx512_outer

cd_avx512_ret:
    VZEROUPPER
    RET

// func convolveDecimateSSE2(dst, signal, kernel []float64, factor, phase int)
//
// SSE2 fused decimating valid convolution (also used on the AVX-without-FMA
// path, which selects the SSE2 dot). Inner dot replicates dotProductSSE2
// (single accumulator, 2-wide loop, SHUFPD horizontal sum) for bit-identical
// results vs a per-window DotProductUnsafe on those paths.
TEXT ·convolveDecimateSSE2(SB), NOSPLIT, $0-88
    MOVQ dst_base+0(FP), R8
    MOVQ dst_len+8(FP), R9
    MOVQ signal_base+24(FP), R10
    MOVQ kernel_base+48(FP), R11
    MOVQ kernel_len+56(FP), R12
    MOVQ factor+72(FP), R13
    MOVQ phase+80(FP), BX

    TESTQ R9, R9
    JZ    cd_sse2_ret

cd_sse2_outer:
    LEAQ (R10)(BX*8), SI
    MOVQ R11, DI
    XORPD X0, X0

    MOVQ R12, CX
    MOVQ CX, AX
    SHRQ $1, AX                    // kLen / 2
    JZ   cd_sse2_reduce

cd_sse2_loop2:
    MOVUPD (SI), X1
    MOVUPD (DI), X2
    MULPD X2, X1
    ADDPD X1, X0
    ADDQ $16, SI
    ADDQ $16, DI
    DECQ AX
    JNZ  cd_sse2_loop2

cd_sse2_reduce:
    MOVAPD X0, X1
    SHUFPD $1, X1, X1
    ADDSD X1, X0

    MOVQ R12, CX
    ANDQ $1, CX
    JZ   cd_sse2_store

    MOVSD (SI), X1
    MOVSD (DI), X2
    MULSD X2, X1
    ADDSD X1, X0

cd_sse2_store:
    MOVSD X0, (R8)
    ADDQ $8, R8
    ADDQ R13, BX
    DECQ R9
    JNZ  cd_sse2_outer

cd_sse2_ret:
    RET

// func convolveValidMaxAbsSSE2(signal, kernel []float64) float64
//
// SSE2 fused valid convolution + abs-max. Inner dot replicates
// convolveDecimateSSE2 / dotProductSSE2 (single accumulator, MULPD+ADDPD, 2/scalar
// reduction); the per-window store is replaced by an abs (ANDPD) into a running
// max (X7). Caller guarantees kLen >= 1 and len(signal) >= kLen, so n >= 1.
TEXT ·convolveValidMaxAbsSSE2(SB), NOSPLIT, $0-56
    MOVQ signal_base+0(FP), R10
    MOVQ signal_len+8(FP), R9
    MOVQ kernel_base+24(FP), R11
    MOVQ kernel_len+32(FP), R12

    SUBQ R12, R9
    INCQ R9                        // n

    MOVUPD absf64mask<>(SB), X6
    XORPD X7, X7                   // running max = 0

cvma_sse2_outer:
    MOVQ R10, SI
    MOVQ R11, DI
    XORPD X0, X0

    MOVQ R12, CX
    MOVQ CX, AX
    SHRQ $1, AX                    // kLen / 2
    JZ   cvma_sse2_reduce

cvma_sse2_loop2:
    MOVUPD (SI), X1
    MOVUPD (DI), X2
    MULPD X2, X1
    ADDPD X1, X0
    ADDQ $16, SI
    ADDQ $16, DI
    DECQ AX
    JNZ  cvma_sse2_loop2

cvma_sse2_reduce:
    MOVAPD X0, X1
    SHUFPD $1, X1, X1
    ADDSD X1, X0

    MOVQ R12, CX
    ANDQ $1, CX
    JZ   cvma_sse2_absmax

    MOVSD (SI), X1
    MOVSD (DI), X2
    MULSD X2, X1
    ADDSD X1, X0

cvma_sse2_absmax:
    ANDPD X6, X0                  // |dot|
    MAXSD X0, X7                 // running max = max(X7, X0)
    ADDQ $8, R10
    DECQ R9
    JNZ  cvma_sse2_outer

    MOVSD X7, ret+48(FP)
    RET

// ============================================================================
// logAVX / powAVX / powElemAVX: vectorized natural log core (issue #109)
// ============================================================================

// Shared log-core constants. The mantissa reduction is the musl /
// ARM-optimized-routines integer trick: tmp = bits(x) - OFF puts the biased
// exponent of m = x / 2^e in tmp's exponent field such that
// m in [sqrt(2)/2, sqrt(2)), with e = tmp >> 52 (arithmetic) and
// bits(m) = bits(x) - (tmp & 0xfff0000000000000). No compares or branches.
DATA log64_off<>+0x00(SB)/8, $0x3fe6a09e00000000
DATA log64_off<>+0x08(SB)/8, $0x3fe6a09e00000000
DATA log64_off<>+0x10(SB)/8, $0x3fe6a09e00000000
DATA log64_off<>+0x18(SB)/8, $0x3fe6a09e00000000
GLOBL log64_off<>(SB), RODATA|NOPTR, $32

DATA log64_expmask<>+0x00(SB)/8, $0xfff0000000000000
DATA log64_expmask<>+0x08(SB)/8, $0xfff0000000000000
DATA log64_expmask<>+0x10(SB)/8, $0xfff0000000000000
DATA log64_expmask<>+0x18(SB)/8, $0xfff0000000000000
GLOBL log64_expmask<>(SB), RODATA|NOPTR, $32

// DBL_MIN = 2.2250738585072014e-308: positive inputs below this are
// subnormal and pre-scaled by 2^64 (exponent bias -64) before the reduction.
DATA log64_dblmin<>+0x00(SB)/8, $0x0010000000000000
DATA log64_dblmin<>+0x08(SB)/8, $0x0010000000000000
DATA log64_dblmin<>+0x10(SB)/8, $0x0010000000000000
DATA log64_dblmin<>+0x18(SB)/8, $0x0010000000000000
GLOBL log64_dblmin<>(SB), RODATA|NOPTR, $32

DATA log64_two64<>+0x00(SB)/8, $0x43f0000000000000  // 2^64
DATA log64_two64<>+0x08(SB)/8, $0x43f0000000000000
DATA log64_two64<>+0x10(SB)/8, $0x43f0000000000000
DATA log64_two64<>+0x18(SB)/8, $0x43f0000000000000
GLOBL log64_two64<>(SB), RODATA|NOPTR, $32

DATA log64_negsc<>+0x00(SB)/8, $0xc050000000000000  // -64.0 (exponent bias)
DATA log64_negsc<>+0x08(SB)/8, $0xc050000000000000
DATA log64_negsc<>+0x10(SB)/8, $0xc050000000000000
DATA log64_negsc<>+0x18(SB)/8, $0xc050000000000000
GLOBL log64_negsc<>(SB), RODATA|NOPTR, $32

// VPERMD indices gathering the high (odd) dwords of the four int64 lanes
// into the low 128 bits, for the int32 -> float64 exponent conversion.
DATA log64_permidx<>+0x00(SB)/4, $1
DATA log64_permidx<>+0x04(SB)/4, $3
DATA log64_permidx<>+0x08(SB)/4, $5
DATA log64_permidx<>+0x0c(SB)/4, $7
DATA log64_permidx<>+0x10(SB)/4, $0
DATA log64_permidx<>+0x14(SB)/4, $0
DATA log64_permidx<>+0x18(SB)/4, $0
DATA log64_permidx<>+0x1c(SB)/4, $0
GLOBL log64_permidx<>(SB), RODATA|NOPTR, $32

// Minimax polynomial for ln(m), m in [sqrt(2)/2, sqrt(2)) (SLEEF xlog_u1
// coefficients): with s = (m-1)/(m+1) and t = s^2,
// ln(m) = 2s + s*t*P(t), P(t) = ((((((c0*t + c1)*t + c2)*t + c3)*t + c4)*t
// + c5)*t + c6). Worst-case relative error of the full ln(x) is ~2 ulps.
DATA log64_c0<>+0x00(SB)/8, $0x3fc39c4f5407567e  // 0.15320769885027014
DATA log64_c0<>+0x08(SB)/8, $0x3fc39c4f5407567e
DATA log64_c0<>+0x10(SB)/8, $0x3fc39c4f5407567e
DATA log64_c0<>+0x18(SB)/8, $0x3fc39c4f5407567e
GLOBL log64_c0<>(SB), RODATA|NOPTR, $32

DATA log64_c1<>+0x00(SB)/8, $0x3fc3872e67fe8e84  // 0.15256290510034287
DATA log64_c1<>+0x08(SB)/8, $0x3fc3872e67fe8e84
DATA log64_c1<>+0x10(SB)/8, $0x3fc3872e67fe8e84
DATA log64_c1<>+0x18(SB)/8, $0x3fc3872e67fe8e84
GLOBL log64_c1<>(SB), RODATA|NOPTR, $32

DATA log64_c2<>+0x00(SB)/8, $0x3fc747353a506035  // 0.1818605932937786
DATA log64_c2<>+0x08(SB)/8, $0x3fc747353a506035
DATA log64_c2<>+0x10(SB)/8, $0x3fc747353a506035
DATA log64_c2<>+0x18(SB)/8, $0x3fc747353a506035
GLOBL log64_c2<>(SB), RODATA|NOPTR, $32

DATA log64_c3<>+0x00(SB)/8, $0x3fcc71c0a65ecd8e  // 0.222221451983938
DATA log64_c3<>+0x08(SB)/8, $0x3fcc71c0a65ecd8e
DATA log64_c3<>+0x10(SB)/8, $0x3fcc71c0a65ecd8e
DATA log64_c3<>+0x18(SB)/8, $0x3fcc71c0a65ecd8e
GLOBL log64_c3<>(SB), RODATA|NOPTR, $32

DATA log64_c4<>+0x00(SB)/8, $0x3fd249249a68a245  // 0.28571429327942993
DATA log64_c4<>+0x08(SB)/8, $0x3fd249249a68a245
DATA log64_c4<>+0x10(SB)/8, $0x3fd249249a68a245
DATA log64_c4<>+0x18(SB)/8, $0x3fd249249a68a245
GLOBL log64_c4<>(SB), RODATA|NOPTR, $32

DATA log64_c5<>+0x00(SB)/8, $0x3fd99999998f92ea  // 0.3999999999635252
DATA log64_c5<>+0x08(SB)/8, $0x3fd99999998f92ea
DATA log64_c5<>+0x10(SB)/8, $0x3fd99999998f92ea
DATA log64_c5<>+0x18(SB)/8, $0x3fd99999998f92ea
GLOBL log64_c5<>(SB), RODATA|NOPTR, $32

DATA log64_c6<>+0x00(SB)/8, $0x3fe55555555557ae  // 0.66666666666673335
DATA log64_c6<>+0x08(SB)/8, $0x3fe55555555557ae
DATA log64_c6<>+0x10(SB)/8, $0x3fe55555555557ae
DATA log64_c6<>+0x18(SB)/8, $0x3fe55555555557ae
GLOBL log64_c6<>(SB), RODATA|NOPTR, $32

// fdlibm ln(2) hi/lo split for the pow kernels' fixed natural-log
// reconstruction (logAVX takes its split via arguments instead).
DATA log64_ln2hi<>+0x00(SB)/8, $0x3fe62e42fee00000
DATA log64_ln2hi<>+0x08(SB)/8, $0x3fe62e42fee00000
DATA log64_ln2hi<>+0x10(SB)/8, $0x3fe62e42fee00000
DATA log64_ln2hi<>+0x18(SB)/8, $0x3fe62e42fee00000
GLOBL log64_ln2hi<>(SB), RODATA|NOPTR, $32

DATA log64_ln2lo<>+0x00(SB)/8, $0x3dea39ef35793c76
DATA log64_ln2lo<>+0x08(SB)/8, $0x3dea39ef35793c76
DATA log64_ln2lo<>+0x10(SB)/8, $0x3dea39ef35793c76
DATA log64_ln2lo<>+0x18(SB)/8, $0x3dea39ef35793c76
GLOBL log64_ln2lo<>(SB), RODATA|NOPTR, $32

DATA log64_posinf<>+0x00(SB)/8, $0x7ff0000000000000
DATA log64_posinf<>+0x08(SB)/8, $0x7ff0000000000000
DATA log64_posinf<>+0x10(SB)/8, $0x7ff0000000000000
DATA log64_posinf<>+0x18(SB)/8, $0x7ff0000000000000
GLOBL log64_posinf<>(SB), RODATA|NOPTR, $32

DATA log64_neginf<>+0x00(SB)/8, $0xfff0000000000000
DATA log64_neginf<>+0x08(SB)/8, $0xfff0000000000000
DATA log64_neginf<>+0x10(SB)/8, $0xfff0000000000000
DATA log64_neginf<>+0x18(SB)/8, $0xfff0000000000000
GLOBL log64_neginf<>(SB), RODATA|NOPTR, $32

DATA log64_nan<>+0x00(SB)/8, $0x7ff8000000000000
DATA log64_nan<>+0x08(SB)/8, $0x7ff8000000000000
DATA log64_nan<>+0x10(SB)/8, $0x7ff8000000000000
DATA log64_nan<>+0x18(SB)/8, $0x7ff8000000000000
GLOBL log64_nan<>(SB), RODATA|NOPTR, $32

// hi(DBL_MIN), and hi(MaxFloat64) - hi(DBL_MIN): the high words of the positive normal
// values are this far apart.
DATA log64_himin<>+0x00(SB)/8, $0x0010000000100000
DATA log64_himin<>+0x08(SB)/8, $0x0010000000100000
DATA log64_himin<>+0x10(SB)/8, $0x0010000000100000
DATA log64_himin<>+0x18(SB)/8, $0x0010000000100000
GLOBL log64_himin<>(SB), RODATA|NOPTR, $32

DATA log64_hispan<>+0x00(SB)/8, $0x7fdfffff7fdfffff
DATA log64_hispan<>+0x08(SB)/8, $0x7fdfffff7fdfffff
DATA log64_hispan<>+0x10(SB)/8, $0x7fdfffff7fdfffff
DATA log64_hispan<>+0x18(SB)/8, $0x7fdfffff7fdfffff
GLOBL log64_hispan<>(SB), RODATA|NOPTR, $32

// func logAVX(dst, src []float64, k1hi, k1lo, k2 float64)
// Shared kernel for Log, Log2, and Log10: per lane it computes
// result = e*k1hi + (lnm*k2 + e*k1lo), with x = m*2^e, m in
// [sqrt(2)/2, sqrt(2)) and lnm = ln(m) = 2s + s*t*P(t) for s = (m-1)/(m+1),
// t = s^2 (atanh form, SLEEF xlog_u1 minimax polynomial). Positive subnormal
// inputs are pre-scaled by 2^64 (exponent bias -64). Special lanes are fixed
// up with blends from the original input: +Inf -> +Inf, +-0 -> -Inf,
// x < 0 or NaN -> NaN, matching math.Log. Requires AVX2 (YMM integer ops in
// the exponent extraction) and FMA. 8 lanes per pass, then 4, then one at a
// time.
TEXT ·logAVX(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ src_base+24(FP), SI

    // Loop-invariant constants. The low 128 bits (X10, X13-X15) are reused
    // by the scalar remainder path.
    VMOVUPD log64_permidx<>(SB), Y9    // Y9 = VPERMD odd-dword gather indices
    VMOVUPD sigmoid_one64<>(SB), Y10   // Y10 = 1.0
    VMOVUPD log64_expmask<>(SB), Y11   // Y11 = 0xfff0000000000000
    VMOVUPD log64_off<>(SB), Y12       // Y12 = reduction offset
    VBROADCASTSD k2+64(FP), Y13        // Y13 = k2
    VBROADCASTSD k1lo+56(FP), Y14      // Y14 = k1lo
    VBROADCASTSD k1hi+48(FP), Y15      // Y15 = k1hi

log64_next:
    CMPQ CX, $8
    JLT  log64_rest

    // Wide loop: 8 lanes per pass, as two groups of 4 lanes whose instructions take turns.
    // It takes positive normal values only, which need no pre-scale and no blend. For
    // those, each group does the operations of the 4 lane loop below in the same order, so
    // both give the same bits. A block with any other value goes through the 4 lane loop.
log64_loop8:
    VMOVUPD (SI), Y0                   // x
    VMOVUPD 32(SI), Y4
    VSHUFPS $0xdd, Y4, Y0, Y2          // the high words
    VPSUBD log64_himin<>(SB), Y2, Y2
    VPMINUD log64_hispan<>(SB), Y2, Y6
    VPCMPEQD Y2, Y6, Y6
    VMOVMSKPS Y6, AX                   // a bit for each lane in range
    CMPL AX, $0xff
    JNE  log64_special8
    VPSUBQ Y12, Y0, Y1                 // tmp
    VPSUBQ Y12, Y4, Y5
    VPSRAD $20, Y1, Y3
    VPSRAD $20, Y5, Y7
    VPERMD Y3, Y9, Y3                  // e (int32)
    VPERMD Y7, Y9, Y7
    VCVTDQ2PD X3, Y3                   // e as float64
    VCVTDQ2PD X7, Y7
    VPAND Y11, Y1, Y1
    VPAND Y11, Y5, Y5
    VPSUBQ Y1, Y0, Y0                  // m
    VPSUBQ Y5, Y4, Y4
    VSUBPD Y10, Y0, Y1                 // m - 1
    VSUBPD Y10, Y4, Y5
    VADDPD Y10, Y0, Y0                 // m + 1
    VADDPD Y10, Y4, Y4
    VDIVPD Y0, Y1, Y0                  // s
    VDIVPD Y4, Y5, Y4
    VMULPD Y0, Y0, Y1                  // t
    VMULPD Y4, Y4, Y5
    VMOVUPD log64_c0<>(SB), Y2
    VMOVUPD log64_c0<>(SB), Y6
    VFMADD213PD log64_c1<>(SB), Y1, Y2 // acc*t + c1
    VFMADD213PD log64_c1<>(SB), Y5, Y6
    VFMADD213PD log64_c2<>(SB), Y1, Y2
    VFMADD213PD log64_c2<>(SB), Y5, Y6
    VFMADD213PD log64_c3<>(SB), Y1, Y2
    VFMADD213PD log64_c3<>(SB), Y5, Y6
    VFMADD213PD log64_c4<>(SB), Y1, Y2
    VFMADD213PD log64_c4<>(SB), Y5, Y6
    VFMADD213PD log64_c5<>(SB), Y1, Y2
    VFMADD213PD log64_c5<>(SB), Y5, Y6
    VFMADD213PD log64_c6<>(SB), Y1, Y2 // P(t)
    VFMADD213PD log64_c6<>(SB), Y5, Y6
    VMULPD Y0, Y1, Y1                  // s*t
    VMULPD Y4, Y5, Y5
    VADDPD Y0, Y0, Y0                  // 2s
    VADDPD Y4, Y4, Y4
    VFMADD231PD Y2, Y1, Y0             // lnm = s*t*P(t) + 2s
    VFMADD231PD Y6, Y5, Y4
    VMULPD Y14, Y3, Y1                 // e * k1lo
    VMULPD Y14, Y7, Y5
    VFMADD231PD Y13, Y0, Y1            // += lnm * k2
    VFMADD231PD Y13, Y4, Y5
    VFMADD231PD Y15, Y3, Y1            // += e * k1hi
    VFMADD231PD Y15, Y7, Y5
    VMOVUPD Y1, (DX)
    VMOVUPD Y5, 32(DX)
    ADDQ $64, SI
    ADDQ $64, DX
    SUBQ $8, CX
    CMPQ CX, $8
    JGE  log64_loop8
    TESTQ CX, CX
    JZ   log64_done

log64_rest:
    MOVQ CX, R8
    SHRQ $2, R8                        // len / 4
    JZ   log64_remainder
    ANDQ $3, CX

log64_blocks:                          // R8 blocks of 4 lanes, CX elements behind them
    VMOVUPD log64_negsc<>(SB), Y6      // Y6 = -64.0 (subnormal exponent bias)
    VMOVUPD log64_two64<>(SB), Y7      // Y7 = 2^64 (subnormal pre-scale)
    VMOVUPD log64_dblmin<>(SB), Y8     // Y8 = DBL_MIN

log64_loop4:
    VMOVUPD (SI), Y0                   // Y0 = x (kept for the special-lane blends)

    // Subnormal pre-scale: lanes with 0 < x < DBL_MIN are scaled by 2^64 and
    // carry an exponent bias of -64. (Negative/NaN lanes fail the compare or
    // produce garbage that the final blends overwrite.)
    VCMPPD $17, Y8, Y0, Y1             // Y1 = mask: x < DBL_MIN (LT_OQ, NaN -> false)
    VMULPD Y7, Y0, Y2                  // Y2 = x * 2^64
    VBLENDVPD Y1, Y2, Y0, Y2           // Y2 = xs = subnormal ? x*2^64 : x
    VANDPD Y6, Y1, Y1                  // Y1 = ebias = subnormal ? -64.0 : 0.0

    // Exponent/mantissa split (musl/ARM-optimized-routines integer trick):
    // tmp = bits(xs) - OFF; e = tmp >> 52 (arithmetic); bits(m) = bits(xs) -
    // (tmp & 0xfff0000000000000), leaving m in [sqrt(2)/2, sqrt(2)).
    VPSUBQ Y12, Y2, Y3                 // Y3 = tmp
    VPAND Y11, Y3, Y4                  // Y4 = tmp & expmask
    VPSUBQ Y4, Y2, Y4                  // Y4 = m
    // AVX2 has no VPSRAQ: arithmetic-shift the high dwords by 20 (giving
    // bits 52..63 of each lane sign-extended), gather them with VPERMD, and
    // convert int32 -> float64.
    VPSRAD $20, Y3, Y3                 // odd dwords = e (int32)
    VPERMD Y3, Y9, Y3                  // X3 = 4 x int32 e
    VCVTDQ2PD X3, Y3                   // Y3 = e as float64
    VADDPD Y1, Y3, Y3                  // Y3 = e + ebias

    // s = (m-1)/(m+1), t = s^2
    VSUBPD Y10, Y4, Y5                 // Y5 = m - 1
    VADDPD Y10, Y4, Y4                 // Y4 = m + 1
    VDIVPD Y4, Y5, Y5                  // Y5 = s
    VMULPD Y5, Y5, Y4                  // Y4 = t

    // P(t), Horner with memory-operand FMAs
    VMOVUPD log64_c0<>(SB), Y2
    VFMADD213PD log64_c1<>(SB), Y4, Y2 // Y2 = Y2*t + c1
    VFMADD213PD log64_c2<>(SB), Y4, Y2
    VFMADD213PD log64_c3<>(SB), Y4, Y2
    VFMADD213PD log64_c4<>(SB), Y4, Y2
    VFMADD213PD log64_c5<>(SB), Y4, Y2
    VFMADD213PD log64_c6<>(SB), Y4, Y2 // Y2 = P(t)

    VMULPD Y5, Y4, Y4                  // Y4 = s*t
    VADDPD Y5, Y5, Y5                  // Y5 = 2s
    VFMADD231PD Y2, Y4, Y5             // Y5 = lnm = s*t*P(t) + 2s

    // result = e*k1hi + (lnm*k2 + e*k1lo)
    VMULPD Y14, Y3, Y4                 // Y4 = e * k1lo
    VFMADD231PD Y13, Y5, Y4            // Y4 += lnm * k2
    VFMADD231PD Y15, Y3, Y4            // Y4 += e * k1hi

    // Special lanes from the original x: +Inf -> +Inf, +-0 -> -Inf,
    // x < 0 or NaN -> NaN (canonical quiet NaN, like math.Log).
    VMOVUPD log64_posinf<>(SB), Y2
    VCMPPD $0, Y2, Y0, Y1              // Y1 = mask: x == +Inf (EQ_OQ)
    VBLENDVPD Y1, Y2, Y4, Y4
    VXORPD Y2, Y2, Y2
    VCMPPD $0, Y2, Y0, Y1              // Y1 = mask: x == +-0
    VMOVUPD log64_neginf<>(SB), Y3
    VBLENDVPD Y1, Y3, Y4, Y4
    VCMPPD $17, Y2, Y0, Y1             // Y1 = mask: x < 0
    VCMPPD $3, Y0, Y0, Y2              // Y2 = mask: x unordered (NaN)
    VORPD Y2, Y1, Y1
    VMOVUPD log64_nan<>(SB), Y3
    VBLENDVPD Y1, Y3, Y4, Y4

    VMOVUPD Y4, (DX)
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ R8
    JNZ  log64_loop4

    CMPQ CX, $4                        // true only behind a block of the wide loop
    JGE  log64_next

log64_remainder:
    TESTQ CX, CX
    JZ   log64_done

log64_scalar:
    MOVQ (SI), AX                      // AX = bits(x)
    VMOVSD (SI), X0                    // X0 = x

    // Specials first: NaN or x < 0 -> NaN, +-0 -> -Inf, +Inf -> +Inf.
    // VUCOMISD sets ZF=PF=CF=1 for unordered, so test JP before JB/JE.
    VXORPD X1, X1, X1
    VUCOMISD X1, X0
    JP   log64_scalar_nan
    JB   log64_scalar_nan              // x < 0
    JE   log64_scalar_neginf           // x == +-0
    MOVQ $0x7FF0000000000000, BX
    CMPQ AX, BX
    JEQ  log64_scalar_posinf

    // Subnormal pre-scale (x is positive finite here; bits compare as ints)
    XORQ R9, R9                        // R9 = exponent bias
    MOVQ $0x0010000000000000, BX       // DBL_MIN bits
    CMPQ AX, BX
    JGE  log64_scalar_normal
    VMOVSD log64_two64<>(SB), X2       // 2^64
    VMULSD X2, X0, X0                  // x *= 2^64
    VMOVQ X0, AX
    MOVQ $-64, R9

log64_scalar_normal:
    MOVQ $0x3FE6A09E00000000, BX
    MOVQ AX, R10
    SUBQ BX, R10                       // R10 = tmp = bits - OFF
    MOVQ R10, R11
    SARQ $52, R11                      // R11 = e
    ADDQ R9, R11                       // e += bias
    MOVQ $0xFFF0000000000000, BX
    ANDQ BX, R10
    SUBQ R10, AX                       // AX = bits(m)
    VMOVQ AX, X2                       // X2 = m
    VCVTSI2SDQ R11, X3, X3             // X3 = e as float64

    // s = (m-1)/(m+1), t = s^2 (X10 = 1.0 from the vector constants)
    VSUBSD X10, X2, X4                 // m - 1
    VADDSD X10, X2, X5                 // m + 1
    VDIVSD X5, X4, X4                  // X4 = s
    VMULSD X4, X4, X5                  // X5 = t

    VMOVSD log64_c0<>(SB), X1
    VFMADD213SD log64_c1<>(SB), X5, X1
    VFMADD213SD log64_c2<>(SB), X5, X1
    VFMADD213SD log64_c3<>(SB), X5, X1
    VFMADD213SD log64_c4<>(SB), X5, X1
    VFMADD213SD log64_c5<>(SB), X5, X1
    VFMADD213SD log64_c6<>(SB), X5, X1 // X1 = P(t)

    VMULSD X4, X5, X5                  // X5 = s*t
    VADDSD X4, X4, X4                  // X4 = 2s
    VFMADD231SD X1, X5, X4             // X4 = lnm

    VMULSD X14, X3, X5                 // e * k1lo
    VFMADD231SD X13, X4, X5            // += lnm * k2
    VFMADD231SD X15, X3, X5            // += e * k1hi
    VMOVSD X5, (DX)
    JMP  log64_scalar_next

log64_scalar_nan:
    MOVQ $0x7FF8000000000000, AX
    MOVQ AX, (DX)
    JMP  log64_scalar_next

log64_scalar_neginf:
    MOVQ $0xFFF0000000000000, AX
    MOVQ AX, (DX)
    JMP  log64_scalar_next

log64_scalar_posinf:
    MOVQ $0x7FF0000000000000, AX
    MOVQ AX, (DX)

log64_scalar_next:
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  log64_scalar

log64_done:
    VZEROUPPER
    RET

log64_special8:
    MOVQ $2, R8
    SUBQ $8, CX
    JMP  log64_blocks

// func posFiniteAVX2(a []float64) bool
// Reports whether every element is positive and finite, for len(a) >= 4. The last block
// overlaps the one before it.
TEXT ·posFiniteAVX2(SB), NOSPLIT, $0-25
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX
    VXORPD Y2, Y2, Y2                  // Y2 = 0
    MOVQ $0x7fefffffffffffff, AX
    VMOVQ AX, X3
    VPBROADCASTQ X3, Y3                // Y3 = MaxFloat64
    VMOVUPD -32(SI)(CX*8), Y1          // last block
    VCMPPD $30, Y2, Y1, Y0             // x > 0 (GT_OQ); Y0 = and of all masks
    VCMPPD $18, Y3, Y1, Y1             // x <= MaxFloat64 (LE_OQ)
    VANDPD Y1, Y0, Y0
    SUBQ $4, CX
    JLE  posfinite64_done

posfinite64_loop4:
    VMOVUPD (SI), Y1
    VCMPPD $30, Y2, Y1, Y4
    VCMPPD $18, Y3, Y1, Y1
    VANDPD Y4, Y0, Y0
    VANDPD Y1, Y0, Y0
    ADDQ $32, SI
    SUBQ $4, CX
    JGT  posfinite64_loop4

posfinite64_done:
    VMOVMSKPD Y0, AX
    CMPL AX, $0xf
    SETEQ ret+24(FP)
    VZEROUPPER
    RET

// func allFiniteAVX2(a []float64) bool
// Reports whether every element is finite, for len(a) >= 4. x - x is +0 for a finite x
// and NaN for any other one. The last block overlaps the one before it.
TEXT ·allFiniteAVX2(SB), NOSPLIT, $0-25
    MOVQ a_base+0(FP), SI
    MOVQ a_len+8(FP), CX
    VMOVUPD -32(SI)(CX*8), Y0          // last block
    VSUBPD Y0, Y0, Y0                  // Y0 = or of all differences
    SUBQ $4, CX
    JLE  allfinite64_done

allfinite64_loop4:
    VMOVUPD (SI), Y1
    VSUBPD Y1, Y1, Y1
    VORPD Y1, Y0, Y0
    ADDQ $32, SI
    SUBQ $4, CX
    JGT  allfinite64_loop4

allfinite64_done:
    VPTEST Y0, Y0
    SETEQ ret+24(FP)
    VZEROUPPER
    RET

// func powAVX(dst, src []float64, exp float64)
// Fused pow(x, p) = exp(p*ln(x)) for slices whose elements are all positive
// and finite (the dispatcher guarantees this, see posFinite64). The log core
// matches logAVX (constants from memory instead of registers); the exp core
// matches expAVX except y = p*ln(x) is clamped to [-746, 710] (past
// ln(MaxFloat64) ~ 709.78 and ln of the smallest subnormal ~ -744.44) and
// the 2^k reconstruction is split into 2^(k>>1) * 2^(k-(k>>1)), so overflow
// goes to +Inf and underflow degrades gradually through subnormals to 0,
// matching math.Pow's result classes. Accuracy is bounded by the exp core's
// degree-5 polynomial (~3e-6 relative). Requires AVX2 and FMA.
TEXT ·powAVX(SB), NOSPLIT, $0-56
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ src_base+24(FP), SI

    // Exp-core constants in registers (the log core uses memory operands).
    // The low 128 bits (X8-X15) are reused by the scalar remainder path.
    VMOVUPD log64_permidx<>(SB), Y7    // Y7 = VPERMD gather indices
    VBROADCASTSD exp+48(FP), Y8        // Y8 = p
    VMOVUPD tanh64_c5<>(SB), Y9        // Y9 = 1/120
    VMOVUPD tanh64_c4<>(SB), Y10       // Y10 = 1/24
    VMOVUPD tanh64_c3<>(SB), Y11       // Y11 = 1/6
    VMOVUPD sigmoid_half64<>(SB), Y12  // Y12 = 0.5
    VMOVUPD sigmoid_one64<>(SB), Y13   // Y13 = 1.0
    VMOVUPD tanh64_ln2<>(SB), Y14      // Y14 = ln(2)
    VMOVUPD tanh64_log2e<>(SB), Y15    // Y15 = log2(e)

    MOVQ CX, R8
    SHRQ $2, R8
    JZ   pow64_remainder

pow64_loop4:
    VMOVUPD (SI), Y0                   // Y0 = x (positive finite)

    // --- log core (see logAVX) ---
    VCMPPD $17, log64_dblmin<>(SB), Y0, Y1
    VMULPD log64_two64<>(SB), Y0, Y2
    VBLENDVPD Y1, Y2, Y0, Y0           // x, subnormals pre-scaled
    VANDPD log64_negsc<>(SB), Y1, Y1   // ebias
    VPSUBQ log64_off<>(SB), Y0, Y2     // tmp
    VPAND log64_expmask<>(SB), Y2, Y3
    VPSUBQ Y3, Y0, Y3                  // m
    VPSRAD $20, Y2, Y2
    VPERMD Y2, Y7, Y2
    VCVTDQ2PD X2, Y2
    VADDPD Y1, Y2, Y2                  // e
    VSUBPD Y13, Y3, Y4                 // m - 1
    VADDPD Y13, Y3, Y3                 // m + 1
    VDIVPD Y3, Y4, Y4                  // s
    VMULPD Y4, Y4, Y3                  // t
    VMOVUPD log64_c0<>(SB), Y5
    VFMADD213PD log64_c1<>(SB), Y3, Y5
    VFMADD213PD log64_c2<>(SB), Y3, Y5
    VFMADD213PD log64_c3<>(SB), Y3, Y5
    VFMADD213PD log64_c4<>(SB), Y3, Y5
    VFMADD213PD log64_c5<>(SB), Y3, Y5
    VFMADD213PD log64_c6<>(SB), Y3, Y5 // P(t)
    VMULPD Y4, Y3, Y3                  // s*t
    VADDPD Y4, Y4, Y4                  // 2s
    VFMADD231PD Y5, Y3, Y4             // lnm
    VMULPD log64_ln2lo<>(SB), Y2, Y3   // e*ln2lo
    VADDPD Y4, Y3, Y3                  // + lnm
    VFMADD231PD log64_ln2hi<>(SB), Y2, Y3 // Y3 = ln(x)

    // y = p*ln(x), clamped to [-746, 710]; the split 2^k reconstruction
    // below covers the whole result range
    VMULPD Y8, Y3, Y0
    VMINPD log64_powclamp_hi<>(SB), Y0, Y0
    VMAXPD log64_powclamp_lo<>(SB), Y0, Y0

    // --- exp core (see expAVX) ---
    VMULPD Y15, Y0, Y1                 // y * log2e
    VROUNDPD $0, Y1, Y2                // k
    VMULPD Y14, Y2, Y3                 // k * ln2
    VSUBPD Y3, Y0, Y3                  // r
    VMULPD Y3, Y9, Y4                  // r*c5
    VADDPD Y10, Y4, Y4
    VMULPD Y3, Y4, Y4
    VADDPD Y11, Y4, Y4
    VMULPD Y3, Y4, Y4
    VADDPD Y12, Y4, Y4
    VMULPD Y3, Y4, Y4
    VADDPD Y13, Y4, Y4
    VMULPD Y3, Y4, Y4
    VADDPD Y13, Y4, Y4                 // exp(r)
    // Split 2^k reconstruction: k reaches past the biased exponent range
    // (down to -1076), so build 2^(k>>1) and 2^(k-(k>>1)) separately. The
    // double multiply overflows to +Inf / underflows through subnormals to
    // 0 exactly where math.Pow does.
    VCVTTPD2DQY Y2, X5                 // X5 = 4 x int32(k)
    VPSRAD $1, X5, X3                  // k1 = k >> 1
    VPSUBD X3, X5, X5                  // k2 = k - k1
    VPMOVSXDQ X3, Y3
    VPSLLQ $52, Y3, Y3
    VPADDQ sigmoid_one64<>(SB), Y3, Y3 // 2^k1 bits
    VMULPD Y3, Y4, Y4                  // exp(r) * 2^k1
    VPMOVSXDQ X5, Y5
    VPSLLQ $52, Y5, Y5
    VPADDQ sigmoid_one64<>(SB), Y5, Y5 // 2^k2 bits
    VMULPD Y5, Y4, Y4                  // * 2^k2 = exp(y)

    VMOVUPD Y4, (DX)
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ R8
    JNZ  pow64_loop4

pow64_remainder:
    ANDQ $3, CX
    JZ   pow64_done

pow64_scalar:
    MOVQ (SI), AX
    VMOVSD (SI), X0

    // log core, scalar (x positive finite; subnormal pre-scale via GPR)
    XORQ R9, R9
    MOVQ $0x0010000000000000, BX
    CMPQ AX, BX
    JGE  pow64_scalar_normal
    VMOVSD log64_two64<>(SB), X2       // 2^64
    VMULSD X2, X0, X0
    VMOVQ X0, AX
    MOVQ $-64, R9

pow64_scalar_normal:
    MOVQ $0x3FE6A09E00000000, BX
    MOVQ AX, R10
    SUBQ BX, R10                       // tmp
    MOVQ R10, R11
    SARQ $52, R11                      // e
    ADDQ R9, R11
    MOVQ $0xFFF0000000000000, BX
    ANDQ BX, R10
    SUBQ R10, AX                       // bits(m)
    VMOVQ AX, X2                       // m
    VCVTSI2SDQ R11, X3, X3             // e

    VSUBSD X13, X2, X4                 // m - 1 (X13 = 1.0)
    VADDSD X13, X2, X5                 // m + 1
    VDIVSD X5, X4, X4                  // s
    VMULSD X4, X4, X5                  // t
    VMOVSD log64_c0<>(SB), X1
    VFMADD213SD log64_c1<>(SB), X5, X1
    VFMADD213SD log64_c2<>(SB), X5, X1
    VFMADD213SD log64_c3<>(SB), X5, X1
    VFMADD213SD log64_c4<>(SB), X5, X1
    VFMADD213SD log64_c5<>(SB), X5, X1
    VFMADD213SD log64_c6<>(SB), X5, X1 // P(t)
    VMULSD X4, X5, X5                  // s*t
    VADDSD X4, X4, X4                  // 2s
    VFMADD231SD X1, X5, X4             // lnm
    VMULSD log64_ln2lo<>(SB), X3, X5
    VADDSD X4, X5, X5
    VFMADD231SD log64_ln2hi<>(SB), X3, X5 // X5 = ln(x)

    // y = p*ln(x), clamped (X8 = p from the vector constants)
    VMULSD X8, X5, X0
    VMINSD log64_powclamp_hi<>(SB), X0, X0
    VMAXSD log64_powclamp_lo<>(SB), X0, X0

    // exp core, scalar (X9-X15 = exp constants)
    VMULSD X15, X0, X1
    VROUNDSD $0, X1, X1, X2            // k
    VMULSD X14, X2, X3
    VSUBSD X3, X0, X3                  // r
    VMULSD X3, X9, X4
    VADDSD X10, X4, X4
    VMULSD X3, X4, X4
    VADDSD X11, X4, X4
    VMULSD X3, X4, X4
    VADDSD X12, X4, X4
    VMULSD X3, X4, X4
    VADDSD X13, X4, X4
    VMULSD X3, X4, X4
    VADDSD X13, X4, X4                 // exp(r)
    // Split 2^k reconstruction (see the vector body)
    VCVTTSD2SI X2, AX                  // k
    MOVQ AX, R10
    SARQ $1, R10                       // k1 = k >> 1
    SUBQ R10, AX                       // k2 = k - k1
    MOVQ $0x3FF0000000000000, BX
    SHLQ $52, R10
    ADDQ BX, R10
    VMOVQ R10, X5
    VMULSD X5, X4, X4                  // exp(r) * 2^k1
    SHLQ $52, AX
    ADDQ BX, AX
    VMOVQ AX, X5
    VMULSD X5, X4, X4                  // * 2^k2 = exp(y)

    VMOVSD X4, (DX)
    ADDQ $8, SI
    ADDQ $8, DX
    DECQ CX
    JNZ  pow64_scalar

pow64_done:
    VZEROUPPER
    RET

// func powElemAVX(dst, base, exp []float64)
// Elementwise pow(base[i], exp[i]) = exp(exp[i]*ln(base[i])). Same cores and
// preconditions as powAVX (all bases positive finite, all exponents finite),
// with the exponent loaded per lane instead of broadcast.
TEXT ·powElemAVX(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ base_base+24(FP), SI
    MOVQ exp_base+48(FP), DI

    VMOVUPD log64_permidx<>(SB), Y7    // Y7 = VPERMD gather indices
    VMOVUPD tanh64_c5<>(SB), Y9        // Y9 = 1/120
    VMOVUPD tanh64_c4<>(SB), Y10       // Y10 = 1/24
    VMOVUPD tanh64_c3<>(SB), Y11       // Y11 = 1/6
    VMOVUPD sigmoid_half64<>(SB), Y12  // Y12 = 0.5
    VMOVUPD sigmoid_one64<>(SB), Y13   // Y13 = 1.0
    VMOVUPD tanh64_ln2<>(SB), Y14      // Y14 = ln(2)
    VMOVUPD tanh64_log2e<>(SB), Y15    // Y15 = log2(e)

    MOVQ CX, R8
    SHRQ $2, R8
    JZ   powelem64_remainder

powelem64_loop4:
    VMOVUPD (SI), Y0                   // Y0 = base (positive finite)

    // --- log core (see logAVX) ---
    VCMPPD $17, log64_dblmin<>(SB), Y0, Y1
    VMULPD log64_two64<>(SB), Y0, Y2
    VBLENDVPD Y1, Y2, Y0, Y0
    VANDPD log64_negsc<>(SB), Y1, Y1   // ebias
    VPSUBQ log64_off<>(SB), Y0, Y2     // tmp
    VPAND log64_expmask<>(SB), Y2, Y3
    VPSUBQ Y3, Y0, Y3                  // m
    VPSRAD $20, Y2, Y2
    VPERMD Y2, Y7, Y2
    VCVTDQ2PD X2, Y2
    VADDPD Y1, Y2, Y2                  // e
    VSUBPD Y13, Y3, Y4                 // m - 1
    VADDPD Y13, Y3, Y3                 // m + 1
    VDIVPD Y3, Y4, Y4                  // s
    VMULPD Y4, Y4, Y3                  // t
    VMOVUPD log64_c0<>(SB), Y5
    VFMADD213PD log64_c1<>(SB), Y3, Y5
    VFMADD213PD log64_c2<>(SB), Y3, Y5
    VFMADD213PD log64_c3<>(SB), Y3, Y5
    VFMADD213PD log64_c4<>(SB), Y3, Y5
    VFMADD213PD log64_c5<>(SB), Y3, Y5
    VFMADD213PD log64_c6<>(SB), Y3, Y5 // P(t)
    VMULPD Y4, Y3, Y3                  // s*t
    VADDPD Y4, Y4, Y4                  // 2s
    VFMADD231PD Y5, Y3, Y4             // lnm
    VMULPD log64_ln2lo<>(SB), Y2, Y3
    VADDPD Y4, Y3, Y3
    VFMADD231PD log64_ln2hi<>(SB), Y2, Y3 // Y3 = ln(base)

    // y = exp[i]*ln(base[i]), clamped to [-746, 710]; the split 2^k
    // reconstruction below covers the whole result range
    VMOVUPD (DI), Y8                   // Y8 = exponents (finite)
    VMULPD Y8, Y3, Y0
    VMINPD log64_powclamp_hi<>(SB), Y0, Y0
    VMAXPD log64_powclamp_lo<>(SB), Y0, Y0

    // --- exp core (see expAVX) ---
    VMULPD Y15, Y0, Y1
    VROUNDPD $0, Y1, Y2                // k
    VMULPD Y14, Y2, Y3
    VSUBPD Y3, Y0, Y3                  // r
    VMULPD Y3, Y9, Y4
    VADDPD Y10, Y4, Y4
    VMULPD Y3, Y4, Y4
    VADDPD Y11, Y4, Y4
    VMULPD Y3, Y4, Y4
    VADDPD Y12, Y4, Y4
    VMULPD Y3, Y4, Y4
    VADDPD Y13, Y4, Y4
    VMULPD Y3, Y4, Y4
    VADDPD Y13, Y4, Y4                 // exp(r)
    // Split 2^k reconstruction (see powAVX)
    VCVTTPD2DQY Y2, X5                 // X5 = 4 x int32(k)
    VPSRAD $1, X5, X3                  // k1 = k >> 1
    VPSUBD X3, X5, X5                  // k2 = k - k1
    VPMOVSXDQ X3, Y3
    VPSLLQ $52, Y3, Y3
    VPADDQ sigmoid_one64<>(SB), Y3, Y3 // 2^k1 bits
    VMULPD Y3, Y4, Y4                  // exp(r) * 2^k1
    VPMOVSXDQ X5, Y5
    VPSLLQ $52, Y5, Y5
    VPADDQ sigmoid_one64<>(SB), Y5, Y5 // 2^k2 bits
    VMULPD Y5, Y4, Y4                  // * 2^k2 = exp(y)

    VMOVUPD Y4, (DX)
    ADDQ $32, SI
    ADDQ $32, DI
    ADDQ $32, DX
    DECQ R8
    JNZ  powelem64_loop4

powelem64_remainder:
    ANDQ $3, CX
    JZ   powelem64_done

powelem64_scalar:
    MOVQ (SI), AX
    VMOVSD (SI), X0

    XORQ R9, R9
    MOVQ $0x0010000000000000, BX
    CMPQ AX, BX
    JGE  powelem64_scalar_normal
    VMOVSD log64_two64<>(SB), X2       // 2^64
    VMULSD X2, X0, X0
    VMOVQ X0, AX
    MOVQ $-64, R9

powelem64_scalar_normal:
    MOVQ $0x3FE6A09E00000000, BX
    MOVQ AX, R10
    SUBQ BX, R10                       // tmp
    MOVQ R10, R11
    SARQ $52, R11                      // e
    ADDQ R9, R11
    MOVQ $0xFFF0000000000000, BX
    ANDQ BX, R10
    SUBQ R10, AX                       // bits(m)
    VMOVQ AX, X2
    VCVTSI2SDQ R11, X3, X3             // e

    VSUBSD X13, X2, X4                 // m - 1
    VADDSD X13, X2, X5                 // m + 1
    VDIVSD X5, X4, X4                  // s
    VMULSD X4, X4, X5                  // t
    VMOVSD log64_c0<>(SB), X1
    VFMADD213SD log64_c1<>(SB), X5, X1
    VFMADD213SD log64_c2<>(SB), X5, X1
    VFMADD213SD log64_c3<>(SB), X5, X1
    VFMADD213SD log64_c4<>(SB), X5, X1
    VFMADD213SD log64_c5<>(SB), X5, X1
    VFMADD213SD log64_c6<>(SB), X5, X1
    VMULSD X4, X5, X5                  // s*t
    VADDSD X4, X4, X4                  // 2s
    VFMADD231SD X1, X5, X4             // lnm
    VMULSD log64_ln2lo<>(SB), X3, X5
    VADDSD X4, X5, X5
    VFMADD231SD log64_ln2hi<>(SB), X3, X5 // ln(base)

    VMOVSD (DI), X8                    // p
    VMULSD X8, X5, X0
    VMINSD log64_powclamp_hi<>(SB), X0, X0
    VMAXSD log64_powclamp_lo<>(SB), X0, X0

    VMULSD X15, X0, X1
    VROUNDSD $0, X1, X1, X2
    VMULSD X14, X2, X3
    VSUBSD X3, X0, X3
    VMULSD X3, X9, X4
    VADDSD X10, X4, X4
    VMULSD X3, X4, X4
    VADDSD X11, X4, X4
    VMULSD X3, X4, X4
    VADDSD X12, X4, X4
    VMULSD X3, X4, X4
    VADDSD X13, X4, X4
    VMULSD X3, X4, X4
    VADDSD X13, X4, X4
    // Split 2^k reconstruction (see powAVX)
    VCVTTSD2SI X2, AX                  // k
    MOVQ AX, R10
    SARQ $1, R10                       // k1 = k >> 1
    SUBQ R10, AX                       // k2 = k - k1
    MOVQ $0x3FF0000000000000, BX
    SHLQ $52, R10
    ADDQ BX, R10
    VMOVQ R10, X5
    VMULSD X5, X4, X4                  // exp(r) * 2^k1
    SHLQ $52, AX
    ADDQ BX, AX
    VMOVQ AX, X5
    VMULSD X5, X4, X4                  // * 2^k2 = exp(y)

    VMOVSD X4, (DX)
    ADDQ $8, SI
    ADDQ $8, DI
    ADDQ $8, DX
    DECQ CX
    JNZ  powelem64_scalar

powelem64_done:
    VZEROUPPER
    RET

// Pow clamp bounds: wider than the Exp kernel's +-709 because the pow
// kernels split the 2^k reconstruction (2^(k>>1) * 2^(k-(k>>1))), which
// covers the full float64 result range. ln(MaxFloat64) ~ 709.78,
// ln(smallest subnormal) ~ -744.44.
DATA log64_powclamp_hi<>+0x00(SB)/8, $0x4086300000000000  // 710.0
DATA log64_powclamp_hi<>+0x08(SB)/8, $0x4086300000000000
DATA log64_powclamp_hi<>+0x10(SB)/8, $0x4086300000000000
DATA log64_powclamp_hi<>+0x18(SB)/8, $0x4086300000000000
GLOBL log64_powclamp_hi<>(SB), RODATA|NOPTR, $32

DATA log64_powclamp_lo<>+0x00(SB)/8, $0xc087500000000000  // -746.0
DATA log64_powclamp_lo<>+0x08(SB)/8, $0xc087500000000000
DATA log64_powclamp_lo<>+0x10(SB)/8, $0xc087500000000000
DATA log64_powclamp_lo<>+0x18(SB)/8, $0xc087500000000000
GLOBL log64_powclamp_lo<>(SB), RODATA|NOPTR, $32

// func butterflyComplexAVX(upperRe, upperIm, lowerRe, lowerIm, twRe, twIm []float64)
// FFT butterfly with twiddle multiply, 4 float64 lanes per YMM (AVX+FMA). The
// float64 counterpart of f32's butterflyComplexAVX: 4 lanes/iter instead of 8,
// so the 256-bit byte stride ($32) is identical while the loop counter halves.
//   temp_re = lower_re*tw_re - lower_im*tw_im
//   temp_im = lower_re*tw_im + lower_im*tw_re
//   upper' = upper + temp ; lower' = upper - temp   (independently for re/im)
TEXT ·butterflyComplexAVX(SB), NOSPLIT, $0-144
    MOVQ upperRe_base+0(FP), DX      // DX = upperRe pointer
    MOVQ upperRe_len+8(FP), CX       // CX = length
    MOVQ upperIm_base+24(FP), R8     // R8 = upperIm pointer
    MOVQ lowerRe_base+48(FP), SI     // SI = lowerRe pointer
    MOVQ lowerIm_base+72(FP), DI     // DI = lowerIm pointer
    MOVQ twRe_base+96(FP), R9        // R9 = twRe pointer
    MOVQ twIm_base+120(FP), R10      // R10 = twIm pointer

    // Process 4 float64 per iteration
    MOVQ CX, AX
    SHRQ $2, AX
    JZ   butterfly_remainder

butterfly_loop4:
    // Load lower and twiddle
    VMOVUPD (SI), Y0                 // Y0 = lower_re[0:4]
    VMOVUPD (DI), Y1                 // Y1 = lower_im[0:4]
    VMOVUPD (R9), Y2                 // Y2 = tw_re[0:4]
    VMOVUPD (R10), Y3                // Y3 = tw_im[0:4]

    // Complex multiply: temp = lower * twiddle
    // temp_re = lower_re*tw_re - lower_im*tw_im
    // temp_im = lower_re*tw_im + lower_im*tw_re
    VMULPD Y0, Y2, Y4                // Y4 = lower_re * tw_re
    VMULPD Y1, Y3, Y5                // Y5 = lower_im * tw_im
    VSUBPD Y5, Y4, Y4                // Y4 = temp_re = lr*tr - li*ti

    VMULPD Y0, Y3, Y5                // Y5 = lower_re * tw_im
    VFMADD231PD Y1, Y2, Y5           // Y5 = temp_im = lr*ti + li*tr

    // Load upper
    VMOVUPD (DX), Y0                 // Y0 = upper_re[0:4]
    VMOVUPD (R8), Y1                 // Y1 = upper_im[0:4]

    // Butterfly: upper' = upper + temp, lower' = upper - temp
    VADDPD Y0, Y4, Y2                // Y2 = upper_re + temp_re
    VSUBPD Y4, Y0, Y3                // Y3 = upper_re - temp_re
    VMOVUPD Y2, (DX)                 // store upper_re'
    VMOVUPD Y3, (SI)                 // store lower_re'

    VADDPD Y1, Y5, Y2                // Y2 = upper_im + temp_im
    VSUBPD Y5, Y1, Y3                // Y3 = upper_im - temp_im
    VMOVUPD Y2, (R8)                 // store upper_im'
    VMOVUPD Y3, (DI)                 // store lower_im'

    // Advance pointers (4 float64 = 32 bytes)
    ADDQ $32, DX
    ADDQ $32, R8
    ADDQ $32, SI
    ADDQ $32, DI
    ADDQ $32, R9
    ADDQ $32, R10
    DECQ AX
    JNZ  butterfly_loop4

butterfly_remainder:
    ANDQ $3, CX
    JZ   butterfly_done

butterfly_scalar:
    // Load lower and twiddle (scalar)
    VMOVSD (SI), X0                  // X0 = lower_re
    VMOVSD (DI), X1                  // X1 = lower_im
    VMOVSD (R9), X2                  // X2 = tw_re
    VMOVSD (R10), X3                 // X3 = tw_im

    // Complex multiply: temp = lower * twiddle
    VMULSD X0, X2, X4                // X4 = lower_re * tw_re
    VMULSD X1, X3, X5                // X5 = lower_im * tw_im
    VSUBSD X5, X4, X4                // X4 = temp_re

    VMULSD X0, X3, X5                // X5 = lower_re * tw_im
    VFMADD231SD X1, X2, X5           // X5 = temp_im

    // Load upper
    VMOVSD (DX), X0                  // X0 = upper_re
    VMOVSD (R8), X1                  // X1 = upper_im

    // Butterfly
    VADDSD X0, X4, X2                // X2 = upper_re + temp_re
    VSUBSD X4, X0, X3                // X3 = upper_re - temp_re
    VMOVSD X2, (DX)
    VMOVSD X3, (SI)

    VADDSD X1, X5, X2                // X2 = upper_im + temp_im
    VSUBSD X5, X1, X3                // X3 = upper_im - temp_im
    VMOVSD X2, (R8)
    VMOVSD X3, (DI)

    // Advance pointers (1 float64 = 8 bytes)
    ADDQ $8, DX
    ADDQ $8, R8
    ADDQ $8, SI
    ADDQ $8, DI
    ADDQ $8, R9
    ADDQ $8, R10
    DECQ CX
    JNZ  butterfly_scalar

butterfly_done:
    VZEROUPPER
    RET

// func butterflyComplexStageAVX(re, im []float64, span, blocks int, twRe, twIm []float64)
// One complete radix-2 decimation-in-time stage, in place over split-complex
// float64. For every block k in steps of 2*span and every j in [0, span), the
// butterfly at (k+j, k+span+j) with twiddle tw[j]. The arithmetic is exactly
// butterflyComplexStage64Go's: four separately rounded products (VMULPD, never an
// FMA), temp_re = lr*tr - li*ti, temp_im = lr*ti + li*tr, then upper+temp and
// upper-temp. Every path (this kernel, butterflyComplexStageSSE2, the NEON kernel
// and the Go fallback) therefore produces the same bits, NaN bit patterns aside.
// This is NOT the arithmetic of butterflyComplexAVX above, which still fuses its
// imaginary part, so a stage and a per-block loop through that kernel can differ
// in the last bit.
//
// The stage form exists to pick its own vectorization axis. Long spans vectorize
// across j, where the twiddles and both halves of the block are contiguous. Spans
// of 1 and 2 cannot fill a 4-wide YMM along j at all, so they vectorize across
// blocks instead, gathering 4 (span 1) or 2 (span 2) blocks per iteration with
// in-register shuffles. That is what a per-block API cannot express, and it is
// where the per-call overhead used to dominate.
//
// span 3 is the one span with neither axis: it enters the j-axis path, whose
// 4-wide bound (span &^ 3) is 0 there, so every butterfly runs in that path's
// scalar tail. It is still dispatched here, because absorbing the block loop into
// one call beats the Go fallback's call per block.
//
// AVX only (no FMA, no AVX2): the block-axis shuffles are VUNPCKLPD/VUNPCKHPD and
// VPERM2F128, the twiddle splats are the memory-source forms of VBROADCASTSD and
// VBROADCASTF128 (the register-source VBROADCASTSD would be AVX2), and all vector
// arithmetic is floating point, in 256-bit, 128-bit and scalar widths. The
// unfused temp_im needs one scratch register beyond the FMA form: Y6/X6 in the
// j-axis body and tail, Y12/X12 in the span 1 and 2 bodies, X8 in the span 1
// tail. Frame: re(24)+im(24)+span(8)+blocks(8)+twRe(24)+twIm(24) = 112 bytes.
TEXT ·butterflyComplexStageAVX(SB), NOSPLIT, $0-112
    MOVQ re_base+0(FP), DX           // DX = re block base
    MOVQ im_base+24(FP), R8          // R8 = im block base
    MOVQ span+48(FP), CX             // CX = span
    MOVQ blocks+56(FP), AX           // AX = block count
    MOVQ twRe_base+64(FP), R9        // R9 = twRe base
    MOVQ twIm_base+88(FP), R10       // R10 = twIm base

    TESTQ AX, AX
    JZ    bfstage_done
    CMPQ  CX, $1
    JEQ   bfstage_span1
    CMPQ  CX, $2
    JEQ   bfstage_span2

// ---------------------------------------------------------------------------
// Long span: vectorize across j. Per block, span/4 full YMM iterations over the
// contiguous run, then a scalar tail for span%4. Twiddles restart at j=0 for
// every block, so they are addressed by the same j index as the data.
// ---------------------------------------------------------------------------
    MOVQ CX, R11
    SHLQ $3, R11                     // R11 = span*8 = upper->lower byte offset
    MOVQ CX, R12
    SHLQ $4, R12                     // R12 = span*16 = block stride in bytes
    MOVQ CX, R13
    ANDQ $-4, R13                    // R13 = span &^ 3 = 4-wide loop bound

bfstage_block:
    LEAQ (DX)(R11*1), SI             // SI = lower re for this block
    LEAQ (R8)(R11*1), DI             // DI = lower im for this block
    XORQ BX, BX                      // BX = j
    CMPQ BX, R13
    JGE  bfstage_tail_pre

bfstage_vec:
    VMOVUPD (SI)(BX*8), Y0           // Y0 = lower_re[j:j+4]
    VMOVUPD (DI)(BX*8), Y1           // Y1 = lower_im[j:j+4]
    VMOVUPD (R9)(BX*8), Y2           // Y2 = tw_re[j:j+4]
    VMOVUPD (R10)(BX*8), Y3          // Y3 = tw_im[j:j+4]

    VMULPD Y0, Y2, Y4                // Y4 = lr*tr
    VMULPD Y1, Y3, Y5                // Y5 = li*ti
    VSUBPD Y5, Y4, Y4                // Y4 = temp_re = lr*tr - li*ti
    VMULPD Y0, Y3, Y5                // Y5 = lr*ti
    VMULPD Y1, Y2, Y6                // Y6 = li*tr
    VADDPD Y6, Y5, Y5                // Y5 = temp_im = lr*ti + li*tr

    VMOVUPD (DX)(BX*8), Y0           // Y0 = upper_re[j:j+4]
    VMOVUPD (R8)(BX*8), Y1           // Y1 = upper_im[j:j+4]

    VADDPD Y0, Y4, Y2                // upper_re + temp_re
    VSUBPD Y4, Y0, Y3                // upper_re - temp_re
    VMOVUPD Y2, (DX)(BX*8)
    VMOVUPD Y3, (SI)(BX*8)
    VADDPD Y1, Y5, Y2                // upper_im + temp_im
    VSUBPD Y5, Y1, Y3                // upper_im - temp_im
    VMOVUPD Y2, (R8)(BX*8)
    VMOVUPD Y3, (DI)(BX*8)

    ADDQ $4, BX
    CMPQ BX, R13
    JLT  bfstage_vec

bfstage_tail_pre:
    CMPQ BX, CX
    JGE  bfstage_next

bfstage_tail:
    VMOVSD (SI)(BX*8), X0            // X0 = lower_re[j]
    VMOVSD (DI)(BX*8), X1            // X1 = lower_im[j]
    VMOVSD (R9)(BX*8), X2            // X2 = tw_re[j]
    VMOVSD (R10)(BX*8), X3           // X3 = tw_im[j]

    VMULSD X0, X2, X4
    VMULSD X1, X3, X5
    VSUBSD X5, X4, X4                // X4 = temp_re
    VMULSD X0, X3, X5
    VMULSD X1, X2, X6                // li*tr
    VADDSD X6, X5, X5                // X5 = temp_im = lr*ti + li*tr

    VMOVSD (DX)(BX*8), X0            // X0 = upper_re[j]
    VMOVSD (R8)(BX*8), X1            // X1 = upper_im[j]

    VADDSD X0, X4, X2
    VSUBSD X4, X0, X3
    VMOVSD X2, (DX)(BX*8)
    VMOVSD X3, (SI)(BX*8)
    VADDSD X1, X5, X2
    VSUBSD X5, X1, X3
    VMOVSD X2, (R8)(BX*8)
    VMOVSD X3, (DI)(BX*8)

    INCQ BX
    CMPQ BX, CX
    JLT  bfstage_tail

bfstage_next:
    ADDQ R12, DX
    ADDQ R12, R8
    DECQ AX
    JNZ  bfstage_block
    JMP  bfstage_done

// ---------------------------------------------------------------------------
// span == 1: each block is one pair [u, l], so the array is fully interleaved.
// Take 4 blocks (8 float64) at a time and split them with VUNPCKLPD/VUNPCKHPD.
// Those unpacks work inside each 128-bit half, so the four uppers land in lane
// order (b0, b2, b1, b3) rather than (b0, b1, b2, b3). That permutation is
// harmless: the lowers land in the SAME order, the twiddle is one broadcast
// scalar, and the inverse unpack on the way out puts every lane back where it
// came from. Keeping the permuted order is what avoids needing VPERMPD (AVX2).
// ---------------------------------------------------------------------------
bfstage_span1:
    VBROADCASTSD (R9), Y6            // Y6 = tw_re[0] in all lanes
    VBROADCASTSD (R10), Y7           // Y7 = tw_im[0] in all lanes

    MOVQ AX, BX
    SHRQ $2, BX                      // BX = blocks/4 = 4-block iterations
    JZ   bfstage_span1_tail_pre

bfstage_span1_vec:
    VMOVUPD (DX), Y0                 // [u0,l0,u1,l1] re
    VMOVUPD 32(DX), Y1               // [u2,l2,u3,l3] re
    VUNPCKLPD Y1, Y0, Y4             // Y4 = upper_re = [u0,u2,u1,u3]
    VUNPCKHPD Y1, Y0, Y5             // Y5 = lower_re = [l0,l2,l1,l3]
    VMOVUPD (R8), Y2                 // [u0,l0,u1,l1] im
    VMOVUPD 32(R8), Y3               // [u2,l2,u3,l3] im
    VUNPCKLPD Y3, Y2, Y8             // Y8 = upper_im, same lane order
    VUNPCKHPD Y3, Y2, Y9             // Y9 = lower_im, same lane order

    VMULPD Y5, Y6, Y10               // lr*tr
    VMULPD Y9, Y7, Y11               // li*ti
    VSUBPD Y11, Y10, Y10             // Y10 = temp_re
    VMULPD Y5, Y7, Y11               // lr*ti
    VMULPD Y9, Y6, Y12               // li*tr
    VADDPD Y12, Y11, Y11             // Y11 = temp_im = lr*ti + li*tr

    VADDPD Y4, Y10, Y0               // new upper_re
    VSUBPD Y10, Y4, Y1               // new lower_re
    VADDPD Y8, Y11, Y2               // new upper_im
    VSUBPD Y11, Y8, Y3               // new lower_im

    VUNPCKLPD Y1, Y0, Y12            // [U0,L0,U1,L1] re
    VUNPCKHPD Y1, Y0, Y13            // [U2,L2,U3,L3] re
    VMOVUPD Y12, (DX)
    VMOVUPD Y13, 32(DX)
    VUNPCKLPD Y3, Y2, Y12            // [U0,L0,U1,L1] im
    VUNPCKHPD Y3, Y2, Y13            // [U2,L2,U3,L3] im
    VMOVUPD Y12, (R8)
    VMOVUPD Y13, 32(R8)

    ADDQ $64, DX
    ADDQ $64, R8
    DECQ BX
    JNZ  bfstage_span1_vec

bfstage_span1_tail_pre:
    ANDQ $3, AX                      // AX = leftover blocks (0..3)
    JZ   bfstage_done

bfstage_span1_tail:
    VMOVSD 8(DX), X0                 // lower_re
    VMOVSD 8(R8), X1                 // lower_im
    VMULSD X0, X6, X4
    VMULSD X1, X7, X5
    VSUBSD X5, X4, X4                // temp_re
    VMULSD X0, X7, X5
    VMULSD X1, X6, X8                // li*tr
    VADDSD X8, X5, X5                // temp_im = lr*ti + li*tr

    VMOVSD (DX), X0                  // upper_re
    VMOVSD (R8), X1                  // upper_im
    VADDSD X0, X4, X2
    VSUBSD X4, X0, X3
    VMOVSD X2, (DX)
    VMOVSD X3, 8(DX)
    VADDSD X1, X5, X2
    VSUBSD X5, X1, X3
    VMOVSD X2, (R8)
    VMOVSD X3, 8(R8)

    ADDQ $16, DX
    ADDQ $16, R8
    DECQ AX
    JNZ  bfstage_span1_tail
    JMP  bfstage_done

// ---------------------------------------------------------------------------
// span == 2: each block is [u0,u1,l0,l1], exactly one 128-bit half per side.
// Take 2 blocks (8 float64) at a time; VPERM2F128 collects the two upper halves
// into one YMM and the two lower halves into another, so the 4 lanes carry 2
// blocks x 2 j values. The twiddle pair repeats per block, which is one
// memory-source VBROADCASTF128.
// ---------------------------------------------------------------------------
bfstage_span2:
    VBROADCASTF128 (R9), Y6          // Y6 = [tr0,tr1,tr0,tr1]
    VBROADCASTF128 (R10), Y7         // Y7 = [ti0,ti1,ti0,ti1]

    MOVQ AX, BX
    SHRQ $1, BX                      // BX = blocks/2 = 2-block iterations
    JZ   bfstage_span2_tail_pre

bfstage_span2_vec:
    VMOVUPD (DX), Y0                 // block0 re = [u0,u1,l0,l1]
    VMOVUPD 32(DX), Y1               // block1 re
    VPERM2F128 $0x20, Y1, Y0, Y4     // Y4 = upper_re = [u0,u1,u0',u1']
    VPERM2F128 $0x31, Y1, Y0, Y5     // Y5 = lower_re = [l0,l1,l0',l1']
    VMOVUPD (R8), Y2                 // block0 im
    VMOVUPD 32(R8), Y3               // block1 im
    VPERM2F128 $0x20, Y3, Y2, Y8     // Y8 = upper_im
    VPERM2F128 $0x31, Y3, Y2, Y9     // Y9 = lower_im

    VMULPD Y5, Y6, Y10
    VMULPD Y9, Y7, Y11
    VSUBPD Y11, Y10, Y10             // Y10 = temp_re
    VMULPD Y5, Y7, Y11
    VMULPD Y9, Y6, Y12               // li*tr
    VADDPD Y12, Y11, Y11             // Y11 = temp_im = lr*ti + li*tr

    VADDPD Y4, Y10, Y0               // new upper_re
    VSUBPD Y10, Y4, Y1               // new lower_re
    VADDPD Y8, Y11, Y2               // new upper_im
    VSUBPD Y11, Y8, Y3               // new lower_im

    VPERM2F128 $0x20, Y1, Y0, Y12    // block0 re = [U0,U1,L0,L1]
    VPERM2F128 $0x31, Y1, Y0, Y13    // block1 re
    VMOVUPD Y12, (DX)
    VMOVUPD Y13, 32(DX)
    VPERM2F128 $0x20, Y3, Y2, Y12    // block0 im
    VPERM2F128 $0x31, Y3, Y2, Y13    // block1 im
    VMOVUPD Y12, (R8)
    VMOVUPD Y13, 32(R8)

    ADDQ $64, DX
    ADDQ $64, R8
    DECQ BX
    JNZ  bfstage_span2_vec

bfstage_span2_tail_pre:
    ANDQ $1, AX                      // one leftover block at most
    JZ   bfstage_done

    // Single block, 2 lanes wide: XMM halves of the same broadcast twiddles.
    VMOVUPD (DX), X4                 // [u0,u1] re
    VMOVUPD 16(DX), X5               // [l0,l1] re
    VMOVUPD (R8), X8                 // [u0,u1] im
    VMOVUPD 16(R8), X9               // [l0,l1] im

    VMULPD X5, X6, X10
    VMULPD X9, X7, X11
    VSUBPD X11, X10, X10             // temp_re
    VMULPD X5, X7, X11
    VMULPD X9, X6, X12               // li*tr
    VADDPD X12, X11, X11             // X11 = temp_im = lr*ti + li*tr

    VADDPD X4, X10, X0
    VSUBPD X10, X4, X1
    VMOVUPD X0, (DX)
    VMOVUPD X1, 16(DX)
    VADDPD X8, X11, X2
    VSUBPD X11, X8, X3
    VMOVUPD X2, (R8)
    VMOVUPD X3, 16(R8)

bfstage_done:
    VZEROUPPER
    RET

// func butterflyComplexStageSSE2(re, im []float64, span, blocks int, twRe, twIm []float64)
// The radix-2 stage of butterflyComplexStageAVX for CPUs without AVX: same
// contract, same arithmetic (four separately rounded products, temp_re = lr*tr -
// li*ti, temp_im = lr*ti + li*tr, then upper+temp and upper-temp), so the result
// is bit-identical to the AVX kernel and the Go fallback, NaN bit patterns aside.
//
// Two vectorization axes, picked by span, in 2-wide XMM. span >= 2 vectorizes
// across j, 2 butterflies per iteration with a one-butterfly scalar tail for odd
// span. span == 1 vectorizes across blocks: two blocks per iteration, split into
// their even and odd elements with UNPCKLPD/UNPCKHPD, the splatted twiddle applied,
// and the halves rejoined the same way, then a one-block scalar tail.
//
// Legacy SSE2 only (MOVUPD/MOVAPD/MOVSD, MULPD/ADDPD/SUBPD, MULSD/ADDSD/SUBSD,
// UNPCKLPD/UNPCKHPD). Registers: DX/R8 re+im block cursors, SI/DI the lower-half
// re+im cursors of the current block, R9/R10 twiddle bases, CX span, AX block
// counter, BX element index (span >= 2) or pair counter (span 1), R11 span*8, R12
// span*16, R13 span&^1, X0-X13 scratch. No R14/R15/BP. Frame:
// re(24)+im(24)+span(8)+blocks(8)+twRe(24)+twIm(24) = 112 bytes.
TEXT ·butterflyComplexStageSSE2(SB), NOSPLIT, $0-112
    MOVQ re_base+0(FP), DX
    MOVQ im_base+24(FP), R8
    MOVQ span+48(FP), CX
    MOVQ blocks+56(FP), AX
    MOVQ twRe_base+64(FP), R9
    MOVQ twIm_base+88(FP), R10
    TESTQ AX, AX
    JZ   bfstage_sse2_done
    CMPQ CX, $1
    JEQ  bfstage_sse2_span1
    MOVQ CX, R11
    SHLQ $3, R11
    MOVQ CX, R12
    SHLQ $4, R12
    MOVQ CX, R13
    ANDQ $-2, R13
bfstage_sse2_block:                      // span >= 2: one block per pass
    LEAQ (DX)(R11*1), SI
    LEAQ (R8)(R11*1), DI
    XORQ BX, BX
    CMPQ BX, R13
    JGE  bfstage_sse2_tail
bfstage_sse2_vec:                        // 2 butterflies across j
    MOVUPD (SI)(BX*8), X0
    MOVUPD (DI)(BX*8), X1
    MOVUPD (R9)(BX*8), X2
    MOVUPD (R10)(BX*8), X3
    MOVAPD X0, X4
    MULPD  X2, X4
    MOVAPD X1, X5
    MULPD  X3, X5
    SUBPD  X5, X4
    MOVAPD X0, X5
    MULPD  X3, X5
    MOVAPD X1, X6
    MULPD  X2, X6
    ADDPD  X6, X5
    MOVUPD (DX)(BX*8), X0
    MOVUPD (R8)(BX*8), X1
    MOVAPD X0, X2
    ADDPD  X4, X2
    SUBPD  X4, X0
    MOVUPD X2, (DX)(BX*8)
    MOVUPD X0, (SI)(BX*8)
    MOVAPD X1, X3
    ADDPD  X5, X3
    SUBPD  X5, X1
    MOVUPD X3, (R8)(BX*8)
    MOVUPD X1, (DI)(BX*8)
    ADDQ $2, BX
    CMPQ BX, R13
    JLT  bfstage_sse2_vec
bfstage_sse2_tail:                       // odd span: last butterfly
    CMPQ BX, CX
    JGE  bfstage_sse2_next
    MOVSD (SI)(BX*8), X0
    MOVSD (DI)(BX*8), X1
    MOVSD (R9)(BX*8), X2
    MOVSD (R10)(BX*8), X3
    MOVAPD X0, X4
    MULSD  X2, X4
    MOVAPD X1, X5
    MULSD  X3, X5
    SUBSD  X5, X4
    MOVAPD X0, X5
    MULSD  X3, X5
    MOVAPD X1, X6
    MULSD  X2, X6
    ADDSD  X6, X5
    MOVSD (DX)(BX*8), X0
    MOVSD (R8)(BX*8), X1
    MOVAPD X0, X2
    ADDSD  X4, X2
    SUBSD  X4, X0
    MOVSD X2, (DX)(BX*8)
    MOVSD X0, (SI)(BX*8)
    MOVAPD X1, X3
    ADDSD  X5, X3
    SUBSD  X5, X1
    MOVSD X3, (R8)(BX*8)
    MOVSD X1, (DI)(BX*8)
bfstage_sse2_next:
    ADDQ R12, DX
    ADDQ R12, R8
    DECQ AX
    JNZ  bfstage_sse2_block
    RET
bfstage_sse2_span1:                     // span 1: vectorize across blocks
    MOVSD (R9), X6
    UNPCKLPD X6, X6
    MOVSD (R10), X7
    UNPCKLPD X7, X7
    MOVQ AX, BX
    SHRQ $1, BX
    JZ   bfstage_sse2_span1_tail
bfstage_sse2_span1_vec:
    MOVUPD (DX), X0
    MOVUPD 16(DX), X1
    MOVAPD X0, X2
    UNPCKLPD X1, X2
    UNPCKHPD X1, X0
    MOVUPD (R8), X3
    MOVUPD 16(R8), X4
    MOVAPD X3, X5
    UNPCKLPD X4, X5
    UNPCKHPD X4, X3
    MOVAPD X0, X8
    MULPD  X6, X8
    MOVAPD X3, X9
    MULPD  X7, X9
    SUBPD  X9, X8
    MULPD  X7, X0
    MULPD  X6, X3
    ADDPD  X3, X0
    MOVAPD X2, X10
    ADDPD  X8, X10
    SUBPD  X8, X2
    MOVAPD X5, X11
    ADDPD  X0, X11
    SUBPD  X0, X5
    MOVAPD X10, X12
    UNPCKLPD X2, X12
    UNPCKHPD X2, X10
    MOVUPD X12, (DX)
    MOVUPD X10, 16(DX)
    MOVAPD X11, X13
    UNPCKLPD X5, X13
    UNPCKHPD X5, X11
    MOVUPD X13, (R8)
    MOVUPD X11, 16(R8)
    ADDQ $32, DX
    ADDQ $32, R8
    DECQ BX
    JNZ  bfstage_sse2_span1_vec
bfstage_sse2_span1_tail:                // odd block count: last block
    ANDQ $1, AX
    JZ   bfstage_sse2_done
    MOVSD 8(DX), X0
    MOVSD 8(R8), X1
    MOVAPD X0, X4
    MULSD  X6, X4
    MOVAPD X1, X5
    MULSD  X7, X5
    SUBSD  X5, X4
    MULSD  X7, X0
    MULSD  X6, X1
    ADDSD  X1, X0
    MOVSD (DX), X2
    MOVSD (R8), X3
    MOVAPD X2, X8
    ADDSD  X4, X8
    SUBSD  X4, X2
    MOVAPD X3, X9
    ADDSD  X0, X9
    SUBSD  X0, X3
    MOVSD X8, (DX)
    MOVSD X2, 8(DX)
    MOVSD X9, (R8)
    MOVSD X3, 8(R8)
bfstage_sse2_done:
    RET

// func butterflyComplexStage4AVX(re, im []float64, span, blocks int, tw1Re, tw1Im, tw2Re, tw2Im, tw3Re, tw3Im []float64)
// One complete radix-4 decimation-in-time stage, in place over split-complex
// float64. For every block k in steps of 4*span and every j in [0, span), the
// four sub-vectors x0..x3 at (k+j, k+span+j, k+2*span+j, k+3*span+j) are combined
// with twiddles tw1[j], tw2[j], tw3[j]:
//   t1 = x1*tw1; t2 = x2*tw2; t3 = x3*tw3
//   a = x0+t1; b = x0-t1; c = t2+t3; d = t2-t3
//   y0 = a+c; y1 = b - i*d; y2 = a-c; y3 = b + i*d
// where -i*(dr,di) = (di,-dr) and +i*(dr,di) = (-di,dr). Each complex multiply is
// VMULPD/VMULPD/VSUBPD for the real part and VMULPD/VFMADD231PD for the imaginary
// part. Unlike butterflyComplexStageAVX, which no longer fuses, this kernel does,
// so the two are tolerance-equal rather than bit-identical.
//
// Two vectorization axes, picked by span. span >= 2 vectorizes across j, where the
// three twiddles and all four sub-vectors are contiguous runs addressed by the
// same j index; span/4 full YMM iterations over each block, then a scalar tail for
// span%4 (spans 2 and 3 run entirely in that tail). span == 1 has one butterfly
// per block, so it vectorizes across blocks: a 4x4 float64 transpose (VUNPCKLPD/
// VUNPCKHPD + VPERM2F128, self-inverse) gathers x0..x3 of four consecutive blocks
// into four YMM, the butterfly runs with the three twiddles splatted by
// memory-source VBROADCASTSD, and the same transpose scatters the results back.
// A radix-4 Cooley-Tukey schedule never lands on span 2, so there is no dedicated
// span-2 block path; a span-2 stage is correct through the j-axis scalar tail.
//
// AVX+FMA only, no AVX2: the shuffles are VUNPCKLPD/VUNPCKHPD and VPERM2F128, the
// splats are the memory-source form of VBROADCASTSD, and every arithmetic op is
// floating point in 256-bit or scalar width. The VFMADD231PD/SD in the complex
// multiplies is the FMA dependency the dispatch guard carries.
//
// Registers, span >= 2 path: DX/R8 re+im block cursors (they walk x0 and so
// advance by span*8 per block, then +3*span*8 to the next block), R9 span*8
// stride (x1/x2/x3 reached by R9*1/R9*2/R9*2+R9*1), AX address scratch, CX inner j
// counter, BX block count, R10-R13/SI/DI the six twiddle cursors (reset from the
// frame each block). The span == 1 path reuses DX/R8 as the running re+im cursors,
// R9 as the 4-block group counter, BX as the leftover-block counter, and R10-R13/
// SI/DI as the twiddle broadcast sources. Neither path touches R14/R15/BP.
// Frame: re(24)+im(24)+span(8)+blocks(8)+tw1Re(24)+tw1Im(24)+tw2Re(24)+tw2Im(24)
// +tw3Re(24)+tw3Im(24) = 208 bytes.
TEXT ·butterflyComplexStage4AVX(SB), NOSPLIT, $0-208
    MOVQ re_base+0(FP), DX           // DX = re block base
    MOVQ im_base+24(FP), R8          // R8 = im block base
    MOVQ span+48(FP), CX             // CX = span
    MOVQ blocks+56(FP), BX           // BX = block count
    MOVQ tw1Re_base+64(FP), R10
    MOVQ tw1Im_base+88(FP), R11
    MOVQ tw2Re_base+112(FP), R12
    MOVQ tw2Im_base+136(FP), R13
    MOVQ tw3Re_base+160(FP), SI
    MOVQ tw3Im_base+184(FP), DI

    TESTQ BX, BX
    JZ    bfstage4_done
    CMPQ  CX, $1
    JEQ   bfstage4_span1

// ---------------------------------------------------------------------------
// span >= 2: vectorize across j. DX/R8 walk x0 of the current block; x1/x2/x3 are
// reached at +span*8, +2*span*8, +3*span*8. Twiddles restart at j=0 every block.
// ---------------------------------------------------------------------------
    MOVQ CX, R9
    SHLQ $3, R9                      // R9 = span*8

bfstage4_block:
    MOVQ R9, CX
    SHRQ $3, CX                      // CX = span = inner counter
    MOVQ tw1Re_base+64(FP), R10      // reset twiddle cursors for this block
    MOVQ tw1Im_base+88(FP), R11
    MOVQ tw2Re_base+112(FP), R12
    MOVQ tw2Im_base+136(FP), R13
    MOVQ tw3Re_base+160(FP), SI
    MOVQ tw3Im_base+184(FP), DI
    CMPQ CX, $4
    JLT  bfstage4_tail_pre

bfstage4_vec:
    VMOVUPD (DX), Y0                 // x0re[j:j+4]
    VMOVUPD (DX)(R9*1), Y1           // x1re
    VMOVUPD (DX)(R9*2), Y2           // x2re
    LEAQ (DX)(R9*2), AX
    VMOVUPD (AX)(R9*1), Y3           // x3re = DX + 3*span*8
    VMOVUPD (R8), Y4                 // x0im
    VMOVUPD (R8)(R9*1), Y5           // x1im
    VMOVUPD (R8)(R9*2), Y6           // x2im
    LEAQ (R8)(R9*2), AX
    VMOVUPD (AX)(R9*1), Y7           // x3im

    VMOVUPD (R10), Y8                // tw1re
    VMOVUPD (R11), Y9                // tw1im
    VMULPD Y1, Y8, Y10
    VMULPD Y5, Y9, Y11
    VSUBPD Y11, Y10, Y10             // t1re = x1re*tw1re - x1im*tw1im
    VMULPD Y1, Y9, Y11
    VFMADD231PD Y5, Y8, Y11          // t1im = x1re*tw1im + x1im*tw1re

    VMOVUPD (R12), Y8                // tw2re
    VMOVUPD (R13), Y9                // tw2im
    VMULPD Y2, Y8, Y1
    VMULPD Y6, Y9, Y5
    VSUBPD Y5, Y1, Y1                // t2re
    VMULPD Y2, Y9, Y5
    VFMADD231PD Y6, Y8, Y5           // t2im

    VMOVUPD (SI), Y8                 // tw3re
    VMOVUPD (DI), Y9                 // tw3im
    VMULPD Y3, Y8, Y2
    VMULPD Y7, Y9, Y6
    VSUBPD Y6, Y2, Y2                // t3re
    VMULPD Y3, Y9, Y6
    VFMADD231PD Y7, Y8, Y6           // t3im

    VADDPD Y1, Y2, Y3                // cre = t2re+t3re
    VADDPD Y5, Y6, Y7                // cim = t2im+t3im
    VSUBPD Y2, Y1, Y8                // dre = t2re-t3re
    VSUBPD Y6, Y5, Y9                // dim = t2im-t3im

    VADDPD Y0, Y10, Y1               // are = x0re+t1re
    VSUBPD Y10, Y0, Y2               // bre = x0re-t1re
    VADDPD Y4, Y11, Y5               // aim = x0im+t1im
    VSUBPD Y11, Y4, Y6               // bim = x0im-t1im

    VADDPD Y1, Y3, Y0                // y0re = are+cre
    VADDPD Y5, Y7, Y4                // y0im = aim+cim
    VMOVUPD Y0, (DX)
    VMOVUPD Y4, (R8)
    VSUBPD Y3, Y1, Y0                // y2re = are-cre
    VSUBPD Y7, Y5, Y4                // y2im = aim-cim
    VMOVUPD Y0, (DX)(R9*2)
    VMOVUPD Y4, (R8)(R9*2)
    VADDPD Y2, Y9, Y0                // y1re = bre+dim
    VSUBPD Y8, Y6, Y4                // y1im = bim-dre
    VMOVUPD Y0, (DX)(R9*1)
    VMOVUPD Y4, (R8)(R9*1)
    VSUBPD Y9, Y2, Y0                // y3re = bre-dim
    VADDPD Y8, Y6, Y4                // y3im = bim+dre
    LEAQ (DX)(R9*2), AX
    VMOVUPD Y0, (AX)(R9*1)
    LEAQ (R8)(R9*2), AX
    VMOVUPD Y4, (AX)(R9*1)

    ADDQ $32, DX
    ADDQ $32, R8
    ADDQ $32, R10
    ADDQ $32, R11
    ADDQ $32, R12
    ADDQ $32, R13
    ADDQ $32, SI
    ADDQ $32, DI
    SUBQ $4, CX
    CMPQ CX, $4
    JGE  bfstage4_vec

bfstage4_tail_pre:
    TESTQ CX, CX
    JZ   bfstage4_next

bfstage4_tail:
    LEAQ (DX)(R9*2), AX
    VMOVSD (DX), X0                  // x0re
    VMOVSD (DX)(R9*1), X1            // x1re
    VMOVSD (DX)(R9*2), X2            // x2re
    VMOVSD (AX)(R9*1), X3            // x3re
    LEAQ (R8)(R9*2), AX
    VMOVSD (R8), X4                  // x0im
    VMOVSD (R8)(R9*1), X5            // x1im
    VMOVSD (R8)(R9*2), X6            // x2im
    VMOVSD (AX)(R9*1), X7            // x3im

    VMOVSD (R10), X8
    VMOVSD (R11), X9
    VMULSD X1, X8, X10
    VMULSD X5, X9, X11
    VSUBSD X11, X10, X10             // t1re
    VMULSD X1, X9, X11
    VFMADD231SD X5, X8, X11          // t1im
    VMOVSD (R12), X8
    VMOVSD (R13), X9
    VMULSD X2, X8, X1
    VMULSD X6, X9, X5
    VSUBSD X5, X1, X1                // t2re
    VMULSD X2, X9, X5
    VFMADD231SD X6, X8, X5           // t2im
    VMOVSD (SI), X8
    VMOVSD (DI), X9
    VMULSD X3, X8, X2
    VMULSD X7, X9, X6
    VSUBSD X6, X2, X2                // t3re
    VMULSD X3, X9, X6
    VFMADD231SD X7, X8, X6           // t3im

    VADDSD X1, X2, X3                // cre
    VADDSD X5, X6, X7                // cim
    VSUBSD X2, X1, X8                // dre
    VSUBSD X6, X5, X9                // dim
    VADDSD X0, X10, X1               // are
    VSUBSD X10, X0, X2               // bre
    VADDSD X4, X11, X5               // aim
    VSUBSD X11, X4, X6               // bim

    VADDSD X1, X3, X0                // y0re
    VMOVSD X0, (DX)
    VADDSD X5, X7, X0                // y0im
    VMOVSD X0, (R8)
    VSUBSD X3, X1, X0                // y2re
    VMOVSD X0, (DX)(R9*2)
    VSUBSD X7, X5, X0                // y2im
    VMOVSD X0, (R8)(R9*2)
    VADDSD X2, X9, X0                // y1re = bre+dim
    VMOVSD X0, (DX)(R9*1)
    VSUBSD X8, X6, X0                // y1im = bim-dre
    VMOVSD X0, (R8)(R9*1)
    LEAQ (DX)(R9*2), AX
    VSUBSD X9, X2, X0                // y3re = bre-dim
    VMOVSD X0, (AX)(R9*1)
    LEAQ (R8)(R9*2), AX
    VADDSD X8, X6, X0                // y3im = bim+dre
    VMOVSD X0, (AX)(R9*1)

    ADDQ $8, DX
    ADDQ $8, R8
    ADDQ $8, R10
    ADDQ $8, R11
    ADDQ $8, R12
    ADDQ $8, R13
    ADDQ $8, SI
    ADDQ $8, DI
    DECQ CX
    JNZ  bfstage4_tail

bfstage4_next:
    LEAQ (R9)(R9*2), AX              // AX = 3*span*8 = step to next block
    ADDQ AX, DX
    ADDQ AX, R8
    DECQ BX
    JNZ  bfstage4_block
    JMP  bfstage4_done

// ---------------------------------------------------------------------------
// span == 1: one butterfly per block, so re/im are fully interleaved as
// [x0,x1,x2,x3] per block. Take four blocks (16 float64) per iteration, transpose
// so x0..x3 of the four blocks land one-per-lane, run the butterfly with the three
// twiddles splatted, then transpose the results back. The transpose is its own
// inverse, so the store side reuses the load-side sequence.
// ---------------------------------------------------------------------------
bfstage4_span1:
    MOVQ BX, R9
    SHRQ $2, R9                      // R9 = blocks/4 = 4-block iterations
    JZ   bfstage4_span1_tail_pre

bfstage4_span1_vec:
    VMOVUPD (DX), Y0                 // re rows: block0..block3, each [x0,x1,x2,x3]
    VMOVUPD 32(DX), Y1
    VMOVUPD 64(DX), Y2
    VMOVUPD 96(DX), Y3
    VUNPCKLPD Y1, Y0, Y4
    VUNPCKHPD Y1, Y0, Y5
    VUNPCKLPD Y3, Y2, Y6
    VUNPCKHPD Y3, Y2, Y7
    VPERM2F128 $0x20, Y6, Y4, Y0     // X0re = x0 of the four blocks
    VPERM2F128 $0x20, Y7, Y5, Y1     // X1re
    VPERM2F128 $0x31, Y6, Y4, Y2     // X2re
    VPERM2F128 $0x31, Y7, Y5, Y3     // X3re

    VMOVUPD (R8), Y4                 // im rows
    VMOVUPD 32(R8), Y5
    VMOVUPD 64(R8), Y6
    VMOVUPD 96(R8), Y7
    VUNPCKLPD Y5, Y4, Y8
    VUNPCKHPD Y5, Y4, Y9
    VUNPCKLPD Y7, Y6, Y10
    VUNPCKHPD Y7, Y6, Y11
    VPERM2F128 $0x20, Y10, Y8, Y4    // X0im
    VPERM2F128 $0x20, Y11, Y9, Y5    // X1im
    VPERM2F128 $0x31, Y10, Y8, Y6    // X2im
    VPERM2F128 $0x31, Y11, Y9, Y7    // X3im

    VBROADCASTSD (R10), Y8           // tw1re[0]
    VBROADCASTSD (R11), Y9           // tw1im[0]
    VMULPD Y1, Y8, Y10
    VMULPD Y5, Y9, Y11
    VSUBPD Y11, Y10, Y10             // t1re
    VMULPD Y1, Y9, Y11
    VFMADD231PD Y5, Y8, Y11          // t1im
    VBROADCASTSD (R12), Y8           // tw2re[0]
    VBROADCASTSD (R13), Y9           // tw2im[0]
    VMULPD Y2, Y8, Y1
    VMULPD Y6, Y9, Y5
    VSUBPD Y5, Y1, Y1                // t2re
    VMULPD Y2, Y9, Y5
    VFMADD231PD Y6, Y8, Y5           // t2im
    VBROADCASTSD (SI), Y8            // tw3re[0]
    VBROADCASTSD (DI), Y9            // tw3im[0]
    VMULPD Y3, Y8, Y2
    VMULPD Y7, Y9, Y6
    VSUBPD Y6, Y2, Y2                // t3re
    VMULPD Y3, Y9, Y6
    VFMADD231PD Y7, Y8, Y6           // t3im

    VADDPD Y1, Y2, Y3                // cre
    VADDPD Y5, Y6, Y7                // cim
    VSUBPD Y2, Y1, Y8                // dre
    VSUBPD Y6, Y5, Y9                // dim
    VADDPD Y0, Y10, Y1               // are
    VSUBPD Y10, Y0, Y2               // bre
    VADDPD Y4, Y11, Y5               // aim
    VSUBPD Y11, Y4, Y6               // bim

    VADDPD Y1, Y3, Y0                // col0re = y0re
    VSUBPD Y3, Y1, Y10               // col2re = y2re
    VADDPD Y2, Y9, Y12               // col1re = y1re = bre+dim
    VSUBPD Y9, Y2, Y13               // col3re = y3re = bre-dim
    VADDPD Y5, Y7, Y4                // col0im = y0im
    VSUBPD Y7, Y5, Y11               // col2im = y2im
    VSUBPD Y8, Y6, Y14               // col1im = y1im = bim-dre
    VADDPD Y8, Y6, Y15               // col3im = y3im = bim+dre

    VUNPCKLPD Y12, Y0, Y1            // transpose results back (re)
    VUNPCKHPD Y12, Y0, Y2
    VUNPCKLPD Y13, Y10, Y3
    VUNPCKHPD Y13, Y10, Y5
    VPERM2F128 $0x20, Y3, Y1, Y0
    VPERM2F128 $0x20, Y5, Y2, Y12
    VPERM2F128 $0x31, Y3, Y1, Y10
    VPERM2F128 $0x31, Y5, Y2, Y13
    VMOVUPD Y0, (DX)
    VMOVUPD Y12, 32(DX)
    VMOVUPD Y10, 64(DX)
    VMOVUPD Y13, 96(DX)

    VUNPCKLPD Y14, Y4, Y1            // transpose results back (im)
    VUNPCKHPD Y14, Y4, Y2
    VUNPCKLPD Y15, Y11, Y3
    VUNPCKHPD Y15, Y11, Y5
    VPERM2F128 $0x20, Y3, Y1, Y4
    VPERM2F128 $0x20, Y5, Y2, Y14
    VPERM2F128 $0x31, Y3, Y1, Y11
    VPERM2F128 $0x31, Y5, Y2, Y15
    VMOVUPD Y4, (R8)
    VMOVUPD Y14, 32(R8)
    VMOVUPD Y11, 64(R8)
    VMOVUPD Y15, 96(R8)

    ADDQ $128, DX
    ADDQ $128, R8
    DECQ R9
    JNZ  bfstage4_span1_vec

bfstage4_span1_tail_pre:
    ANDQ $3, BX                      // leftover blocks (0..3)
    JZ   bfstage4_done

bfstage4_span1_tail:
    VMOVSD (DX), X0                  // x0re
    VMOVSD 8(DX), X1                 // x1re
    VMOVSD 16(DX), X2                // x2re
    VMOVSD 24(DX), X3                // x3re
    VMOVSD (R8), X4                  // x0im
    VMOVSD 8(R8), X5                 // x1im
    VMOVSD 16(R8), X6               // x2im
    VMOVSD 24(R8), X7                // x3im

    VMOVSD (R10), X8
    VMOVSD (R11), X9
    VMULSD X1, X8, X10
    VMULSD X5, X9, X11
    VSUBSD X11, X10, X10             // t1re
    VMULSD X1, X9, X11
    VFMADD231SD X5, X8, X11          // t1im
    VMOVSD (R12), X8
    VMOVSD (R13), X9
    VMULSD X2, X8, X1
    VMULSD X6, X9, X5
    VSUBSD X5, X1, X1                // t2re
    VMULSD X2, X9, X5
    VFMADD231SD X6, X8, X5           // t2im
    VMOVSD (SI), X8
    VMOVSD (DI), X9
    VMULSD X3, X8, X2
    VMULSD X7, X9, X6
    VSUBSD X6, X2, X2                // t3re
    VMULSD X3, X9, X6
    VFMADD231SD X7, X8, X6           // t3im

    VADDSD X1, X2, X3                // cre
    VADDSD X5, X6, X7                // cim
    VSUBSD X2, X1, X8                // dre
    VSUBSD X6, X5, X9                // dim
    VADDSD X0, X10, X1               // are
    VSUBSD X10, X0, X2               // bre
    VADDSD X4, X11, X5               // aim
    VSUBSD X11, X4, X6               // bim

    VADDSD X1, X3, X0                // y0re
    VMOVSD X0, (DX)
    VADDSD X5, X7, X0                // y0im
    VMOVSD X0, (R8)
    VSUBSD X3, X1, X0                // y2re
    VMOVSD X0, 16(DX)
    VSUBSD X7, X5, X0                // y2im
    VMOVSD X0, 16(R8)
    VADDSD X2, X9, X0                // y1re = bre+dim
    VMOVSD X0, 8(DX)
    VSUBSD X8, X6, X0                // y1im = bim-dre
    VMOVSD X0, 8(R8)
    VSUBSD X9, X2, X0                // y3re = bre-dim
    VMOVSD X0, 24(DX)
    VADDSD X8, X6, X0                // y3im = bim+dre
    VMOVSD X0, 24(R8)

    ADDQ $32, DX
    ADDQ $32, R8
    DECQ BX
    JNZ  bfstage4_span1_tail

bfstage4_done:
    VZEROUPPER
    RET

// func realFFTUnpackAVX(outRe, outIm, zRe, zIm, twRe, twIm []float64, n int)
// Real-FFT unpack step, 4 float64 lanes per YMM (AVX+FMA). The float64
// counterpart of f32's realFFTUnpackAVX: 4 lanes/iter instead of 8, so the
// 256-bit byte stride ($32) is identical while the loop counter halves. For
// k in [1, len(outRe)-1], at most n-1, with nk = n-k:
//   znk    = conj(Z[nk]) = (zRe[nk], -zIm[nk])
//   even   = 0.5*(Z[k] + znk) ; diff = Z[k] - znk
//   oddRe  = 0.5*(wr*diffIm + wi*diffRe) ; oddIm = 0.5*(wi*diffIm - wr*diffRe)
//   X[k]   = even + odd
// The mirror slice is read in reverse (highest index first) and permuted so a
// forward vector Z[k:k+4] pairs with Z[nk:nk-3]. Frame:
// outRe(24)+outIm(24)+zRe(24)+zIm(24)+twRe(24)+twIm(24)+n(8) = 152 bytes.
TEXT ·realFFTUnpackAVX(SB), NOSPLIT, $0-152
    // Load parameters
    MOVQ outRe_base+0(FP), DX        // DX = outRe pointer
    MOVQ outIm_base+24(FP), SI       // SI = outIm pointer
    MOVQ zRe_base+48(FP), DI         // DI = zRe pointer (forward)
    MOVQ zIm_base+72(FP), R8         // R8 = zIm pointer (forward)
    MOVQ twRe_base+96(FP), R11       // R11 = twRe pointer
    MOVQ twIm_base+120(FP), R12      // R12 = twIm pointer
    MOVQ n+144(FP), CX               // CX = n

    // Bins to write: k = 1 to end-1, with end = len(outRe)
    MOVQ outRe_len+8(FP), AX
    DECQ AX                          // AX = end - 1
    MOVQ AX, R13                     // R13 = end - 1 (save for remainder)
    SHRQ $2, AX                      // AX = (end-1) / 4 = number of SIMD iterations
    // Zero full blocks means an end of 1 to 4. realFFTUnpack64 requires at least
    // 5, which the overlapping remainder block below needs to anchor at
    // k = end-4; for 1 to 4 the memory-safe answer is to write nothing.
    JZ   realfft64_done

    // Set up reverse pointers: R9 = &zRe[n-4], R10 = &zIm[n-4].
    // BX (not R14) holds byte offsets: R14 is the goroutine g pointer on Go amd64.
    MOVQ CX, BX                      // BX = n
    SUBQ $4, BX                      // BX = n - 4
    SHLQ $3, BX                      // BX = (n-4) * 8 = byte offset
    MOVQ DI, R9
    ADDQ BX, R9                      // R9 = &zRe[n-4]
    MOVQ R8, R10
    ADDQ BX, R10                     // R10 = &zIm[n-4]

    // Offset forward pointers to start at index 1
    ADDQ $8, DI                      // DI = &zRe[1]
    ADDQ $8, R8                      // R8 = &zIm[1]
    ADDQ $8, DX                      // DX = &outRe[1]
    ADDQ $8, SI                      // SI = &outIm[1]

    // Broadcast 0.5 (0x3FE0000000000000 = 0.5)
    MOVQ $0x3FE0000000000000, BX
    MOVQ BX, X13
    VBROADCASTSD X13, Y13            // Y13 = 0.5 broadcast

    // Sign mask for negation (0x8000000000000000 = the float64 sign bit).
    // VPSLLQ $63 gives 0x8000000000000000; VPSLLD $31 would give
    // 0x8000000080000000 and corrupt the double.
    VPCMPEQD Y14, Y14, Y14           // Y14 = all 1s
    VPSLLQ $63, Y14, Y14             // Y14 = 0x8000000000000000

realfft64_loop4:
    // Load forward Z[k:k+4]
    VMOVUPD (DI), Y0                 // Y0 = zRe[k:k+4] (forward)
    VMOVUPD (R8), Y1                 // Y1 = zIm[k:k+4] (forward)

    // Load reverse Z[n-k-3:n-k+1] and reverse the order
    // Memory has: z[n-k-3], z[n-k-2], z[n-k-1], z[n-k]
    // We need:    z[n-k], z[n-k-1], z[n-k-2], z[n-k-3]
    VMOVUPD (R9), Y2                 // Y2 = zRe[n-k-3:n-k+1] (to be reversed)
    VMOVUPD (R10), Y3                // Y3 = zIm[n-k-3:n-k+1] (to be reversed)

    // Reverse Y2 and Y3 with a single VPERMPD: [a b c d] -> [d c b a].
    // 0x1B = 0b00011011 = [3,2,1,0] over 4 qwords. The f32 kernel needs a two-step
    // reverse because VPERMILPS permutes 32-bit lanes within each 128-bit half, so
    // it cannot reverse 4 doubles; VPERMPD does the full cross-lane qword reverse.
    VPERMPD $0x1B, Y2, Y2
    VPERMPD $0x1B, Y3, Y3

    // Now Y2 = znkRe (reversed), Y3 = zIm[n-k] (reversed, not yet negated)
    // For conjugate: znkIm = -zIm[n-k]
    VXORPD Y14, Y3, Y3               // Y3 = znkIm = -zIm[n-k] (conjugate)

    // Compute even = 0.5 * (Z[k] + conj(Z[n-k]))
    VADDPD Y0, Y2, Y4                // Y4 = zkRe + znkRe
    VMULPD Y4, Y13, Y4               // Y4 = evenRe = 0.5 * (zkRe + znkRe)
    VADDPD Y1, Y3, Y5                // Y5 = zkIm + znkIm (znkIm already negated)
    VMULPD Y5, Y13, Y5               // Y5 = evenIm = 0.5 * (zkIm + znkIm)

    // Compute diff = Z[k] - conj(Z[n-k])
    VSUBPD Y2, Y0, Y6                // Y6 = diffRe = zkRe - znkRe
    VSUBPD Y3, Y1, Y7                // Y7 = diffIm = zkIm - znkIm

    // Load twiddles W[k]
    VMOVUPD (R11), Y8                // Y8 = twRe (wr)
    VMOVUPD (R12), Y9                // Y9 = twIm (wi)

    // Compute odd = W[k] * (-0.5i) * diff
    // oddRe = 0.5 * (wr*diffIm + wi*diffRe)
    VMULPD Y8, Y7, Y10               // Y10 = wr * diffIm
    VFMADD231PD Y9, Y6, Y10          // Y10 = wr*diffIm + wi*diffRe
    VMULPD Y10, Y13, Y10             // Y10 = oddRe = 0.5 * (wr*diffIm + wi*diffRe)

    // oddIm = 0.5 * (wi*diffIm - wr*diffRe)
    VMULPD Y9, Y7, Y11               // Y11 = wi * diffIm
    VFNMADD231PD Y8, Y6, Y11         // Y11 = wi*diffIm - wr*diffRe
    VMULPD Y11, Y13, Y11             // Y11 = oddIm = 0.5 * (wi*diffIm - wr*diffRe)

    // Compute output X[k] = even + odd
    VADDPD Y4, Y10, Y0               // Y0 = outRe = evenRe + oddRe
    VADDPD Y5, Y11, Y1               // Y1 = outIm = evenIm + oddIm

    // Store results
    VMOVUPD Y0, (DX)                 // store outRe[k:k+4]
    VMOVUPD Y1, (SI)                 // store outIm[k:k+4]

    // Advance pointers
    ADDQ $32, DI                     // forward zRe += 4
    ADDQ $32, R8                     // forward zIm += 4
    SUBQ $32, R9                     // reverse zRe -= 4
    SUBQ $32, R10                    // reverse zIm -= 4
    ADDQ $32, R11                    // twRe += 4
    ADDQ $32, R12                    // twIm += 4
    ADDQ $32, DX                     // outRe += 4
    ADDQ $32, SI                     // outIm += 4

    DECQ AX
    JNZ  realfft64_loop4

realfft64_remainder:
    // Handle the remaining (end-1) % 4 elements with one more FULL 4-wide block
    // anchored at k = end-4, overlapping the block just written, rather than
    // walking the leftovers one at a time. Bin k reads zRe/zIm at k and at the
    // mirror n-k plus the twiddles at k-1, and nothing a previous bin produced,
    // so recomputing the last 4 stores the identical values. The idiom is the
    // same one the i8 reductions (#149) and MinIdxOfSumRows (#170) use.
    //
    // Idempotence needs the inputs to still be the inputs, which is why
    // RealFFTUnpack documents that the output must not overlap zRe/zIm. See #215.
    ANDQ $3, R13                     // R13 = remainder count
    JZ   realfft64_done

    // Zero the remainder before re-entering the loop: the block below ends on the
    // loop's own DECQ/JNZ, falls through to this label a second time, and must
    // find nothing left to do.
    XORL R13, R13

    // Reload the six slice bases, every one of which the loop advanced. CX still
    // holds n (the loop never writes it) and is reloaded only to keep this block
    // independent of that invariant.
    MOVQ outRe_base+0(FP), DX
    MOVQ outIm_base+24(FP), SI
    MOVQ zRe_base+48(FP), DI
    MOVQ zIm_base+72(FP), R8
    MOVQ twRe_base+96(FP), R11
    MOVQ twIm_base+120(FP), R12
    MOVQ n+144(FP), CX

    // Mirror pointers first, while DI and R8 still hold the bases. At k = end-4 the
    // block reads z[n-k-3 .. n-k] = z[n-end+1 .. n-end+4].
    MOVQ outRe_len+8(FP), BX         // BX = end
    MOVQ CX, AX
    SUBQ BX, AX                      // AX = n - end
    LEAQ 8(DI)(AX*8), R9             // R9 = &zRe[n-end+1]
    LEAQ 8(R8)(AX*8), R10            // R10 = &zIm[n-end+1]

    // Forward and output pointers to k = end-4.
    SUBQ $4, BX                      // BX = end - 4 = k
    SHLQ $3, BX                      // BX = k * 8 = byte offset
    ADDQ BX, DI                      // DI = &zRe[k]
    ADDQ BX, R8                      // R8 = &zIm[k]
    ADDQ BX, DX                      // DX = &outRe[k]
    ADDQ BX, SI                      // SI = &outIm[k]

    // Twiddles are indexed k-1.
    SUBQ $8, BX                      // BX = (k-1) * 8
    ADDQ BX, R11                     // R11 = &twRe[k-1]
    ADDQ BX, R12                     // R12 = &twIm[k-1]

    // Y13/Y14 still hold 0.5 and the sign bit, so the re-entered loop needs no
    // fresh constant materialisation: the loop body reads both but writes neither,
    // and the only path into this label that skips the preamble is the
    // zero-full-blocks test at the top of the function, which now branches to
    // realfft64_done.
    MOVQ $1, AX                      // exactly one more iteration
    JMP  realfft64_loop4

realfft64_done:
    VZEROUPPER
    RET

// func realFFTPowerAVX(dst, zRe, zIm, twRe, twIm []float64, n int)
// Real-FFT power step, 4 float64 lanes per YMM (AVX+FMA). It unpacks bin X[k]
// exactly as realFFTUnpackAVX does, then writes dst[k] = X[k].re^2 + X[k].im^2
// with a fused multiply-add, so the complex bins are never stored. For k in
// [1, len(dst)-1], at most n-1, with nk = n-k:
//   znk    = conj(Z[nk]) = (zRe[nk], -zIm[nk])
//   even   = 0.5*(Z[k] + znk) ; diff = Z[k] - znk
//   oddRe  = 0.5*(wr*diffIm + wi*diffRe) ; oddIm = 0.5*(wi*diffIm - wr*diffRe)
//   X[k]   = even + odd ; dst[k] = X[k].re^2 + X[k].im^2
// The mirror slice is read in reverse and permuted, identically to the unpack.
// Frame: dst(24)+zRe(24)+zIm(24)+twRe(24)+twIm(24)+n(8) = 128 bytes.
TEXT ·realFFTPowerAVX(SB), NOSPLIT, $0-128
    // Load parameters
    MOVQ dst_base+0(FP), DX          // DX = dst pointer
    MOVQ zRe_base+24(FP), DI         // DI = zRe pointer (forward)
    MOVQ zIm_base+48(FP), R8         // R8 = zIm pointer (forward)
    MOVQ twRe_base+72(FP), R11       // R11 = twRe pointer
    MOVQ twIm_base+96(FP), R12       // R12 = twIm pointer
    MOVQ n+120(FP), CX               // CX = n

    // Bins to write: k = 1 to end-1, with end = len(dst)
    MOVQ dst_len+8(FP), AX
    DECQ AX                          // AX = end - 1
    MOVQ AX, R13                     // R13 = end - 1 (save for remainder)
    SHRQ $2, AX                      // AX = (end-1) / 4 = number of SIMD iterations
    // Zero full blocks means an end of 1 to 4. realFFTPower64 requires at least
    // 5, which the overlapping remainder block below needs to anchor at
    // k = end-4; for 1 to 4 the memory-safe answer is to write nothing.
    JZ   realfftpow64_done

    // Set up reverse pointers: R9 = &zRe[n-4], R10 = &zIm[n-4].
    // BX (not R14) holds byte offsets: R14 is the goroutine g pointer on Go amd64.
    MOVQ CX, BX                      // BX = n
    SUBQ $4, BX                      // BX = n - 4
    SHLQ $3, BX                      // BX = (n-4) * 8 = byte offset
    MOVQ DI, R9
    ADDQ BX, R9                      // R9 = &zRe[n-4]
    MOVQ R8, R10
    ADDQ BX, R10                     // R10 = &zIm[n-4]

    // Offset forward and output pointers to start at index 1
    ADDQ $8, DI                      // DI = &zRe[1]
    ADDQ $8, R8                      // R8 = &zIm[1]
    ADDQ $8, DX                      // DX = &dst[1]

    // Broadcast 0.5 (0x3FE0000000000000 = 0.5)
    MOVQ $0x3FE0000000000000, BX
    MOVQ BX, X13
    VBROADCASTSD X13, Y13            // Y13 = 0.5 broadcast

    // Sign mask for negation (0x8000000000000000 = the float64 sign bit).
    VPCMPEQD Y14, Y14, Y14           // Y14 = all 1s
    VPSLLQ $63, Y14, Y14             // Y14 = 0x8000000000000000

realfftpow64_loop4:
    // Load forward Z[k:k+4]
    VMOVUPD (DI), Y0                 // Y0 = zRe[k:k+4] (forward)
    VMOVUPD (R8), Y1                 // Y1 = zIm[k:k+4] (forward)

    // Load reverse Z[n-k-3:n-k+1] and reverse the order so a forward vector
    // Z[k:k+4] pairs with Z[nk:nk-3]. 0x1B = [3,2,1,0] over 4 qwords.
    VMOVUPD (R9), Y2                 // Y2 = zRe[n-k-3:n-k+1] (to be reversed)
    VMOVUPD (R10), Y3                // Y3 = zIm[n-k-3:n-k+1] (to be reversed)
    VPERMPD $0x1B, Y2, Y2
    VPERMPD $0x1B, Y3, Y3

    // For conjugate: znkIm = -zIm[n-k]
    VXORPD Y14, Y3, Y3               // Y3 = znkIm

    // even = 0.5 * (Z[k] + conj(Z[n-k]))
    VADDPD Y0, Y2, Y4                // Y4 = zkRe + znkRe
    VMULPD Y4, Y13, Y4               // Y4 = evenRe
    VADDPD Y1, Y3, Y5                // Y5 = zkIm + znkIm
    VMULPD Y5, Y13, Y5               // Y5 = evenIm

    // diff = Z[k] - conj(Z[n-k])
    VSUBPD Y2, Y0, Y6                // Y6 = diffRe
    VSUBPD Y3, Y1, Y7                // Y7 = diffIm

    // Load twiddles W[k]
    VMOVUPD (R11), Y8                // Y8 = wr
    VMOVUPD (R12), Y9                // Y9 = wi

    // oddRe = 0.5 * (wr*diffIm + wi*diffRe)
    VMULPD Y8, Y7, Y10               // Y10 = wr * diffIm
    VFMADD231PD Y9, Y6, Y10          // Y10 = wr*diffIm + wi*diffRe
    VMULPD Y10, Y13, Y10             // Y10 = oddRe

    // oddIm = 0.5 * (wi*diffIm - wr*diffRe)
    VMULPD Y9, Y7, Y11               // Y11 = wi * diffIm
    VFNMADD231PD Y8, Y6, Y11         // Y11 = wi*diffIm - wr*diffRe
    VMULPD Y11, Y13, Y11             // Y11 = oddIm

    // X[k] = even + odd
    VADDPD Y4, Y10, Y0               // Y0 = outRe = evenRe + oddRe
    VADDPD Y5, Y11, Y1               // Y1 = outIm = evenIm + oddIm

    // dst[k] = outRe^2 + outIm^2 (fused magnitude-squared)
    VMULPD Y0, Y0, Y2                // Y2 = outRe^2
    VFMADD231PD Y1, Y1, Y2           // Y2 = outRe^2 + outIm^2
    VMOVUPD Y2, (DX)                 // store power[k:k+4]

    // Advance pointers
    ADDQ $32, DI                     // forward zRe += 4
    ADDQ $32, R8                     // forward zIm += 4
    SUBQ $32, R9                     // reverse zRe -= 4
    SUBQ $32, R10                    // reverse zIm -= 4
    ADDQ $32, R11                    // twRe += 4
    ADDQ $32, R12                    // twIm += 4
    ADDQ $32, DX                     // dst += 4

    DECQ AX
    JNZ  realfftpow64_loop4

realfftpow64_remainder:
    // Handle the remaining (end-1) % 4 elements with one more FULL 4-wide block
    // anchored at k = end-4, overlapping the block just written. Bin k reads inputs
    // only (z at k and the mirror n-k, twiddles at k-1) and nothing a previous bin
    // produced, so recomputing the last 4 stores the identical values. Same idiom
    // as realFFTUnpackAVX; it relies on dst not overlapping the inputs.
    ANDQ $3, R13                     // R13 = remainder count
    JZ   realfftpow64_done

    // Zero the remainder before re-entering: the block below ends on the loop's own
    // DECQ/JNZ, falls through to this label a second time, and must find nothing
    // left to do.
    XORL R13, R13

    // Reload the five slice bases the loop advanced. CX still holds n.
    MOVQ dst_base+0(FP), DX
    MOVQ zRe_base+24(FP), DI
    MOVQ zIm_base+48(FP), R8
    MOVQ twRe_base+72(FP), R11
    MOVQ twIm_base+96(FP), R12
    MOVQ n+120(FP), CX

    // Mirror pointers first, while DI and R8 still hold the bases. At k = end-4 the
    // block reads z[n-k-3 .. n-k] = z[n-end+1 .. n-end+4].
    MOVQ dst_len+8(FP), BX           // BX = end
    MOVQ CX, AX
    SUBQ BX, AX                      // AX = n - end
    LEAQ 8(DI)(AX*8), R9             // R9 = &zRe[n-end+1]
    LEAQ 8(R8)(AX*8), R10            // R10 = &zIm[n-end+1]

    // Forward and output pointers to k = end-4.
    SUBQ $4, BX                      // BX = end - 4 = k
    SHLQ $3, BX                      // BX = k * 8 = byte offset
    ADDQ BX, DI                      // DI = &zRe[k]
    ADDQ BX, R8                      // R8 = &zIm[k]
    ADDQ BX, DX                      // DX = &dst[k]

    // Twiddles are indexed k-1.
    SUBQ $8, BX                      // BX = (k-1) * 8
    ADDQ BX, R11                     // R11 = &twRe[k-1]
    ADDQ BX, R12                     // R12 = &twIm[k-1]

    // Y13/Y14 still hold 0.5 and the sign bit, so the re-entered loop needs no
    // fresh constant materialisation.
    MOVQ $1, AX                      // exactly one more iteration
    JMP  realfftpow64_loop4

realfftpow64_done:
    VZEROUPPER
    RET

// func int32ToFloat64MulAVX(dst []float64, src []int32, b []float64)
// dst[i] = float64(src[i]) * b[i] for i in 0..len(dst)-1. The conversion is exact, the
// product rounds once. Each block is loaded before it is stored and no block overlaps
// another, so dst may be b.
//
// The loop leaves 4 to 11 elements to the tail. For VCVTDQ2PD from memory a CPU reads 16
// bytes, but qemu reads 32, and this keeps its reads inside src too. Loading through a
// register everywhere would do the same, at up to 15% of the speed.
TEXT ·int32ToFloat64MulAVX(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DI
    MOVQ dst_len+8(FP), CX
    MOVQ src_base+24(FP), SI
    MOVQ b_base+48(FP), DX
    XORL AX, AX                // AX = i
    LEAQ -4(CX), BX
    ANDQ $-8, BX               // BX = end of the loop, negative if len < 4
    JLE  i32mul_avx_tail4

i32mul_avx_loop8:
    VCVTDQ2PD (SI)(AX*4), Y0
    VCVTDQ2PD 16(SI)(AX*4), Y1
    VMULPD (DX)(AX*8), Y0, Y0
    VMULPD 32(DX)(AX*8), Y1, Y1
    VMOVUPD Y0, (DI)(AX*8)
    VMOVUPD Y1, 32(DI)(AX*8)
    ADDQ $8, AX
    CMPQ AX, BX
    JLT  i32mul_avx_loop8

i32mul_avx_tail4:
    LEAQ 4(AX), BX
    CMPQ BX, CX
    JGT  i32mul_avx_tail2
    VMOVDQU (SI)(AX*4), X0
    VCVTDQ2PD X0, Y0
    VMULPD (DX)(AX*8), Y0, Y0
    VMOVUPD Y0, (DI)(AX*8)
    MOVQ BX, AX
    JMP  i32mul_avx_tail4

i32mul_avx_tail2:
    TESTQ $2, CX
    JZ   i32mul_avx_tail1
    VMOVQ (SI)(AX*4), X0
    VCVTDQ2PD X0, X0
    VMULPD (DX)(AX*8), X0, X0
    VMOVUPD X0, (DI)(AX*8)
    ADDQ $2, AX

i32mul_avx_tail1:
    TESTQ $1, CX
    JZ   i32mul_avx_done
    VMOVD (SI)(AX*4), X0
    VCVTDQ2PD X0, X0
    VMULSD (DX)(AX*8), X0, X0
    VMOVSD X0, (DI)(AX*8)

i32mul_avx_done:
    VZEROUPPER
    RET

// func int32ToFloat64MulSSE2(dst []float64, src []int32, b []float64)
// int32ToFloat64MulAVX with two lanes per step. CVTPL2PD is CVTDQ2PD.
TEXT ·int32ToFloat64MulSSE2(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DI
    MOVQ dst_len+8(FP), CX
    MOVQ src_base+24(FP), SI
    MOVQ b_base+48(FP), DX
    XORL AX, AX                // AX = i
    MOVQ CX, BX
    ANDQ $-2, BX               // BX = len rounded down to 2
    JZ   i32mul_sse2_tail1

i32mul_sse2_loop2:
    MOVQ (SI)(AX*4), X0
    CVTPL2PD X0, X0
    MOVUPD (DX)(AX*8), X1
    MULPD X1, X0
    MOVUPD X0, (DI)(AX*8)
    ADDQ $2, AX
    CMPQ AX, BX
    JLT  i32mul_sse2_loop2

i32mul_sse2_tail1:
    TESTQ $1, CX
    JZ   i32mul_sse2_done
    MOVL (SI)(AX*4), X0
    CVTPL2PD X0, X0
    MULSD (DX)(AX*8), X0
    MOVSD X0, (DI)(AX*8)

i32mul_sse2_done:
    RET

// func vecMatBlock32AVX(dst, x, m []float64, stride int)
// dst[0:32] = sum over r in [0, len(x)) of x[r]*m[r*stride+0:32]. Requires len(x) >= 1,
// len(dst) >= 32 and m covering 32 columns of every row. Lane per output column:
// each accumulator is zeroed (+0.0), then every row adds broadcast(x[r]) times the
// row's contiguous columns, in ascending r. Separate VMULPD and VADDPD, never a
// VFMADD, so it runs on AVX CPUs without FMA3 and keeps the double rounding of the
// scalar sum. The broadcast is memory-source (AVX1; the register form is AVX2).
// MXCSR is not touched.
TEXT ·vecMatBlock32AVX(SB), NOSPLIT, $0-80
    MOVQ dst_base+0(FP), DI
    MOVQ x_base+24(FP), SI
    MOVQ x_len+32(FP), CX
    MOVQ m_base+48(FP), DX
    MOVQ stride+72(FP), BX
    SHLQ $3, BX
    VXORPD Y0, Y0, Y0
    VXORPD Y1, Y1, Y1
    VXORPD Y2, Y2, Y2
    VXORPD Y3, Y3, Y3
    VXORPD Y4, Y4, Y4
    VXORPD Y5, Y5, Y5
    VXORPD Y6, Y6, Y6
    VXORPD Y7, Y7, Y7

vecMatBlock32AVX_row:
    VBROADCASTSD (SI), Y8
    VMULPD 0(DX), Y8, Y9
    VADDPD Y9, Y0, Y0
    VMULPD 32(DX), Y8, Y10
    VADDPD Y10, Y1, Y1
    VMULPD 64(DX), Y8, Y11
    VADDPD Y11, Y2, Y2
    VMULPD 96(DX), Y8, Y12
    VADDPD Y12, Y3, Y3
    VMULPD 128(DX), Y8, Y9
    VADDPD Y9, Y4, Y4
    VMULPD 160(DX), Y8, Y10
    VADDPD Y10, Y5, Y5
    VMULPD 192(DX), Y8, Y11
    VADDPD Y11, Y6, Y6
    VMULPD 224(DX), Y8, Y12
    VADDPD Y12, Y7, Y7
    ADDQ $8, SI
    ADDQ BX, DX
    DECQ CX
    JNZ  vecMatBlock32AVX_row

    VMOVUPD Y0, 0(DI)
    VMOVUPD Y1, 32(DI)
    VMOVUPD Y2, 64(DI)
    VMOVUPD Y3, 96(DI)
    VMOVUPD Y4, 128(DI)
    VMOVUPD Y5, 160(DI)
    VMOVUPD Y6, 192(DI)
    VMOVUPD Y7, 224(DI)
    VZEROUPPER
    RET

// func vecMatBlock16AVX(dst, x, m []float64, stride int)
// dst[0:16] = sum over r in [0, len(x)) of x[r]*m[r*stride+0:16]. Requires len(x) >= 1,
// len(dst) >= 16 and m covering 16 columns of every row. Lane per output column:
// each accumulator is zeroed (+0.0), then every row adds broadcast(x[r]) times the
// row's contiguous columns, in ascending r. Separate VMULPD and VADDPD, never a
// VFMADD, so it runs on AVX CPUs without FMA3 and keeps the double rounding of the
// scalar sum. The broadcast is memory-source (AVX1; the register form is AVX2).
// MXCSR is not touched.
TEXT ·vecMatBlock16AVX(SB), NOSPLIT, $0-80
    MOVQ dst_base+0(FP), DI
    MOVQ x_base+24(FP), SI
    MOVQ x_len+32(FP), CX
    MOVQ m_base+48(FP), DX
    MOVQ stride+72(FP), BX
    SHLQ $3, BX
    VXORPD Y0, Y0, Y0
    VXORPD Y1, Y1, Y1
    VXORPD Y2, Y2, Y2
    VXORPD Y3, Y3, Y3

vecMatBlock16AVX_row:
    VBROADCASTSD (SI), Y8
    VMULPD 0(DX), Y8, Y9
    VADDPD Y9, Y0, Y0
    VMULPD 32(DX), Y8, Y10
    VADDPD Y10, Y1, Y1
    VMULPD 64(DX), Y8, Y11
    VADDPD Y11, Y2, Y2
    VMULPD 96(DX), Y8, Y12
    VADDPD Y12, Y3, Y3
    ADDQ $8, SI
    ADDQ BX, DX
    DECQ CX
    JNZ  vecMatBlock16AVX_row

    VMOVUPD Y0, 0(DI)
    VMOVUPD Y1, 32(DI)
    VMOVUPD Y2, 64(DI)
    VMOVUPD Y3, 96(DI)
    VZEROUPPER
    RET

// func vecMatBlock8AVX(dst, x, m []float64, stride int)
// dst[0:8] = sum over r in [0, len(x)) of x[r]*m[r*stride+0:8]. Requires len(x) >= 1,
// len(dst) >= 8 and m covering 8 columns of every row. Lane per output column:
// each accumulator is zeroed (+0.0), then every row adds broadcast(x[r]) times the
// row's contiguous columns, in ascending r. Separate VMULPD and VADDPD, never a
// VFMADD, so it runs on AVX CPUs without FMA3 and keeps the double rounding of the
// scalar sum. The broadcast is memory-source (AVX1; the register form is AVX2).
// MXCSR is not touched.
TEXT ·vecMatBlock8AVX(SB), NOSPLIT, $0-80
    MOVQ dst_base+0(FP), DI
    MOVQ x_base+24(FP), SI
    MOVQ x_len+32(FP), CX
    MOVQ m_base+48(FP), DX
    MOVQ stride+72(FP), BX
    SHLQ $3, BX
    VXORPD Y0, Y0, Y0
    VXORPD Y1, Y1, Y1

vecMatBlock8AVX_row:
    VBROADCASTSD (SI), Y8
    VMULPD 0(DX), Y8, Y9
    VADDPD Y9, Y0, Y0
    VMULPD 32(DX), Y8, Y10
    VADDPD Y10, Y1, Y1
    ADDQ $8, SI
    ADDQ BX, DX
    DECQ CX
    JNZ  vecMatBlock8AVX_row

    VMOVUPD Y0, 0(DI)
    VMOVUPD Y1, 32(DI)
    VZEROUPPER
    RET

// func vecMatBlock4AVX(dst, x, m []float64, stride int)
// dst[0:4] = sum over r in [0, len(x)) of x[r]*m[r*stride+0:4]. Requires len(x) >= 1,
// len(dst) >= 4 and m covering 4 columns of every row. Lane per output column:
// each accumulator is zeroed (+0.0), then every row adds broadcast(x[r]) times the
// row's contiguous columns, in ascending r. Separate VMULPD and VADDPD, never a
// VFMADD, so it runs on AVX CPUs without FMA3 and keeps the double rounding of the
// scalar sum. The broadcast is memory-source (AVX1; the register form is AVX2).
// MXCSR is not touched.
TEXT ·vecMatBlock4AVX(SB), NOSPLIT, $0-80
    MOVQ dst_base+0(FP), DI
    MOVQ x_base+24(FP), SI
    MOVQ x_len+32(FP), CX
    MOVQ m_base+48(FP), DX
    MOVQ stride+72(FP), BX
    SHLQ $3, BX
    VXORPD Y0, Y0, Y0

vecMatBlock4AVX_row:
    VBROADCASTSD (SI), Y8
    VMULPD 0(DX), Y8, Y9
    VADDPD Y9, Y0, Y0
    ADDQ $8, SI
    ADDQ BX, DX
    DECQ CX
    JNZ  vecMatBlock4AVX_row

    VMOVUPD Y0, 0(DI)
    VZEROUPPER
    RET

// ---------------------------------------------------------------------------
// QuantizePow34Bands: banded power-law quantizer to int32 (see f64.go).
//
// func quantizePow34BandsSSE2(dst []int32, src []float64, widths []int, scales []float64, rounding, limit, z float64)
//
// Per line: t = |x|*scale; n = sqrt(t*sqrt(t)) + rounding; m = int32(min(n, limit));
// negated when x < 0. Every operation is a separate rounding (no FMA). A pair
// whose lanes both have t < z (ordered compare, false for NaN) is stored as
// zeros without the square roots. MINPD returns its second source (limit) on
// NaN, and the sign comes from the ordered compare x < 0 applied in the float
// domain, so NaN of either sign gives +limit.
//
// 2-lane steps and a 1-lane tail finish each band, so nothing past the band
// total is read or written; the caller guarantees sum(widths) <= len(dst),
// len(src). Legacy SSE is destructive and its memory operands must be 16-byte
// aligned, so x and t are copied with MOVAPD before the destructive ops and
// every constant sits in a register. No SSE3 (MOVDDUP) or SSE4.1 (BLENDVPD)
// forms.
TEXT ·quantizePow34BandsSSE2(SB), NOSPLIT, $0-120
	MOVQ     dst_base+0(FP), DI
	MOVQ     src_base+24(FP), SI
	MOVQ     widths_base+48(FP), R9
	MOVQ     widths_len+56(FP), CX
	MOVQ     scales_base+72(FP), R8
	MOVSD    rounding+96(FP), X13
	UNPCKLPD X13, X13
	MOVSD    limit+104(FP), X12
	UNPCKLPD X12, X12
	MOVSD    z+112(FP), X9
	UNPCKLPD X9, X9
	MOVUPD   absf64mask<>(SB), X15
	MOVUPD   roundf64_signmask<>(SB), X10
	XORPD    X11, X11
	TESTQ    CX, CX
	JZ       q34sse_done

q34sse_band:
	MOVSD    (R8), X14
	UNPCKLPD X14, X14
	MOVQ     (R9), DX

q34sse_pair:
	CMPQ      DX, $2
	JLT       q34sse_single
	MOVUPD    (SI), X0
	MOVAPD    X0, X1
	ANDPD     X15, X1
	MULPD     X14, X1
	MOVAPD    X1, X3
	CMPPD     X9, X3, $1
	MOVMSKPD  X3, AX
	CMPL      AX, $3
	JEQ       q34sse_pairzero
	SQRTPD    X1, X2
	MULPD     X1, X2
	SQRTPD    X2, X2
	ADDPD     X13, X2
	MINPD     X12, X2
	MOVAPD    X0, X3
	CMPPD     X11, X3, $1
	ANDPD     X10, X3
	XORPD     X3, X2
	CVTTPD2PL X2, X4
	MOVQ      X4, (DI)
	JMP       q34sse_pairstep

q34sse_pairzero:
	MOVQ X11, (DI)

q34sse_pairstep:
	ADDQ $16, SI
	ADDQ $8, DI
	SUBQ $2, DX
	JMP  q34sse_pair

q34sse_single:
	TESTQ     DX, DX
	JZ        q34sse_next
	MOVSD     (SI), X0
	MOVAPD    X0, X1
	ANDPD     X15, X1
	MULPD     X14, X1
	MOVAPD    X1, X3
	CMPPD     X9, X3, $1
	MOVMSKPD  X3, AX
	TESTL     $1, AX
	JNZ       q34sse_singlezero
	SQRTPD    X1, X2
	MULPD     X1, X2
	SQRTPD    X2, X2
	ADDPD     X13, X2
	MINPD     X12, X2
	MOVAPD    X0, X3
	CMPPD     X11, X3, $1
	ANDPD     X10, X3
	XORPD     X3, X2
	CVTTPD2PL X2, X4
	MOVL      X4, (DI)
	JMP       q34sse_singlestep

q34sse_singlezero:
	MOVL X11, (DI)

q34sse_singlestep:
	ADDQ $8, SI
	ADDQ $4, DI

q34sse_next:
	ADDQ $8, R8
	ADDQ $8, R9
	DECQ CX
	JNZ  q34sse_band

q34sse_done:
	RET
