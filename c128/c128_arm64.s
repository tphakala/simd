//go:build arm64

#include "textflag.h"

// ============================================================================
// ARM64 NEON IMPLEMENTATIONS
// ============================================================================
//
// complex128 layout in memory: [real0, imag0, real1, imag1, ...]
//
// With two lanes per vector, the shuffles that split and join the parts take back what the vector
// arithmetic saves, so most kernels leave the parts interleaved. mulNEON, mulConjNEON and the dot
// products split them with LD2, absNEON with UZP1 and UZP2.
//
// Products are never fused with the sum that follows, so all kernels of an operation round alike.
//
// NEON opcode formulas for float64 (2D arrangement):
// FMUL  Vd.2D, Vn.2D, Vm.2D:   0x6E60DC00 | (Vm << 16) | (Vn << 5) | Vd
// FMUL  Vd.2D, Vn.2D, Vm.D[i]: 0x4FC09000 | (i << 11) | (Vm << 16) | (Vn << 5) | Vd
// FADD  Vd.2D, Vn.2D, Vm.2D:   0x4E60D400 | (Vm << 16) | (Vn << 5) | Vd
// FADDP Vd.2D, Vn.2D, Vm.2D:   0x6E60D400 | (Vm << 16) | (Vn << 5) | Vd
// FSUB  Vd.2D, Vn.2D, Vm.2D:   0x4EE0D400 | (Vm << 16) | (Vn << 5) | Vd
// UZP1  Vd.2D, Vn.2D, Vm.2D:   0x4EC01800 | (Vm << 16) | (Vn << 5) | Vd
// UZP2  Vd.2D, Vn.2D, Vm.2D:   0x4EC05800 | (Vm << 16) | (Vn << 5) | Vd
// ZIP1  Vd.2D, Vn.2D, Vm.2D:   0x4EC03800 | (Vm << 16) | (Vn << 5) | Vd
// ZIP2  Vd.2D, Vn.2D, Vm.2D:   0x4EC07800 | (Vm << 16) | (Vn << 5) | Vd

// func mulNEON(dst, a, b []complex128)
// Complex multiplication: (a + bi)(c + di) = (ac - bd) + (ad + bc)i
TEXT ·mulNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R1
    MOVD a_base+24(FP), R2
    MOVD b_base+48(FP), R3

    SUBS $2, R1
    BLT  mul_neon_tail1

mul_neon_loop2:
    VLD2.P 32(R2), [V4.D2, V5.D2]    // [ar0, ar1], [ai0, ai1]
    VLD2.P 32(R3), [V6.D2, V7.D2]    // [br0, br1], [bi0, bi1]
    WORD $0x6E66DC88             // FMUL V8.2D, V4.2D, V6.2D          (ar*br)
    WORD $0x6E67DCA9             // FMUL V9.2D, V5.2D, V7.2D          (ai*bi)
    WORD $0x6E67DC8A             // FMUL V10.2D, V4.2D, V7.2D         (ar*bi)
    WORD $0x6E66DCAB             // FMUL V11.2D, V5.2D, V6.2D         (ai*br)
    WORD $0x4EE9D50C             // FSUB V12.2D, V8.2D, V9.2D         (real)
    WORD $0x4E6BD54D             // FADD V13.2D, V10.2D, V11.2D       (imag)
    VST2.P [V12.D2, V13.D2], 32(R0)
    SUBS $2, R1
    BGE  mul_neon_loop2

mul_neon_tail1:
    // R1 is the number of elements left minus 2, so its low bit tells whether one is left.
    TBZ  $0, R1, mul_neon_done
    FLDPD (R2), (F0, F1)         // ar, ai
    FLDPD (R3), (F2, F3)         // br, bi
    FMULD F0, F2, F4             // ar * br
    FMULD F1, F3, F5             // ai * bi
    FMULD F0, F3, F6             // ar * bi
    FMULD F1, F2, F7             // ai * br
    FSUBD F5, F4, F4             // ar*br - ai*bi
    FADDD F6, F7, F5             // ar*bi + ai*br
    FSTPD (F4, F5), (R0)

mul_neon_done:
    RET

// func mulConjNEON(dst, a, b []complex128)
// a * conj(b) = (ar + ai*i)(br - bi*i) = (ar*br + ai*bi) + (ai*br - ar*bi)*i
TEXT ·mulConjNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R1
    MOVD a_base+24(FP), R2
    MOVD b_base+48(FP), R3

    SUBS $2, R1
    BLT  mulconj_neon_tail1

mulconj_neon_loop2:
    VLD2.P 32(R2), [V4.D2, V5.D2]    // [ar0, ar1], [ai0, ai1]
    VLD2.P 32(R3), [V6.D2, V7.D2]    // [br0, br1], [bi0, bi1]
    WORD $0x6E66DC88             // FMUL V8.2D, V4.2D, V6.2D          (ar*br)
    WORD $0x6E67DCA9             // FMUL V9.2D, V5.2D, V7.2D          (ai*bi)
    WORD $0x6E66DCAA             // FMUL V10.2D, V5.2D, V6.2D         (ai*br)
    WORD $0x6E67DC8B             // FMUL V11.2D, V4.2D, V7.2D         (ar*bi)
    WORD $0x4E69D50C             // FADD V12.2D, V8.2D, V9.2D         (real)
    WORD $0x4EEBD54D             // FSUB V13.2D, V10.2D, V11.2D       (imag)
    VST2.P [V12.D2, V13.D2], 32(R0)
    SUBS $2, R1
    BGE  mulconj_neon_loop2

mulconj_neon_tail1:
    // R1 is the number of elements left minus 2, so its low bit tells whether one is left.
    TBZ  $0, R1, mulconj_neon_done
    FLDPD (R2), (F0, F1)         // ar, ai
    FLDPD (R3), (F2, F3)         // br, bi
    FMULD F0, F2, F4             // ar * br
    FMULD F1, F3, F5             // ai * bi
    FMULD F1, F2, F6             // ai * br
    FMULD F0, F3, F7             // ar * bi
    FADDD F4, F5, F4             // ar*br + ai*bi
    FSUBD F7, F6, F5             // ai*br - ar*bi
    FSTPD (F4, F5), (R0)

mulconj_neon_done:
    RET

// func mulInterleavedNEON(dst, a, b []complex128)
// The product of mulNEON without splitting real and imaginary parts:
// [ar, ai]*br + [-ai, ar]*bi, one element per vector. The sign comes from a multiply by -1, because
// FNEG would flip the sign of a NaN.
TEXT ·mulInterleavedNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R1
    MOVD a_base+24(FP), R2
    MOVD b_base+48(FP), R3

    FMOVD $-1.0, F31
    FMOVD $1.0, F30
    VMOV V30.D[0], V31.D[1]      // V31 = [-1, 1]

    SUBS $2, R1
    BLT  mul_il_neon_tail1

mul_il_neon_loop2:
    FLDPQ.P 32(R2), (F0, F1)
    FLDPQ.P 32(R3), (F2, F3)
    VEXT $8, V0.B16, V0.B16, V4.B16        // [ai0, ar0]
    VEXT $8, V1.B16, V1.B16, V5.B16        // [ai1, ar1]
    WORD $0x4FC29010             // FMUL V16.2D, V0.2D, V2.D[0]       (ar0*br0, ai0*br0)
    WORD $0x4FC39031             // FMUL V17.2D, V1.2D, V3.D[0]       (ar1*br1, ai1*br1)
    WORD $0x6E7FDC84             // FMUL V4.2D, V4.2D, V31.2D         ([-ai, ar])
    WORD $0x6E7FDCA5             // FMUL V5.2D, V5.2D, V31.2D         ([-ai, ar])
    WORD $0x4FC29884             // FMUL V4.2D, V4.2D, V2.D[1]
    WORD $0x4FC398A5             // FMUL V5.2D, V5.2D, V3.D[1]
    WORD $0x4E64D610             // FADD V16.2D, V16.2D, V4.2D
    WORD $0x4E65D631             // FADD V17.2D, V17.2D, V5.2D
    FSTPQ.P (F16, F17), 32(R0)
    SUBS $2, R1
    BGE  mul_il_neon_loop2

mul_il_neon_tail1:
    // R1 is the number of elements left minus 2, so its low bit tells whether one is left.
    TBZ  $0, R1, mul_il_neon_done
    FMOVQ (R2), F0
    FMOVQ (R3), F2
    VEXT $8, V0.B16, V0.B16, V4.B16        // [ai, ar]
    WORD $0x4FC29010             // FMUL V16.2D, V0.2D, V2.D[0]       (ar*br, ai*br)
    WORD $0x6E7FDC84             // FMUL V4.2D, V4.2D, V31.2D         ([-ai, ar])
    WORD $0x4FC29884             // FMUL V4.2D, V4.2D, V2.D[1]
    WORD $0x4E64D610             // FADD V16.2D, V16.2D, V4.2D
    FMOVQ F16, (R0)

mul_il_neon_done:
    RET

// func mulConjInterleavedNEON(dst, a, b []complex128)
// The product of mulConjNEON in the form of mulInterleavedNEON: [ar, ai]*br + [ai, -ar]*bi.
TEXT ·mulConjInterleavedNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R1
    MOVD a_base+24(FP), R2
    MOVD b_base+48(FP), R3

    FMOVD $1.0, F31
    FMOVD $-1.0, F30
    VMOV V30.D[0], V31.D[1]      // V31 = [1, -1]

    SUBS $2, R1
    BLT  mulconj_il_neon_tail1

mulconj_il_neon_loop2:
    FLDPQ.P 32(R2), (F0, F1)
    FLDPQ.P 32(R3), (F2, F3)
    VEXT $8, V0.B16, V0.B16, V4.B16        // [ai0, ar0]
    VEXT $8, V1.B16, V1.B16, V5.B16        // [ai1, ar1]
    WORD $0x4FC29010             // FMUL V16.2D, V0.2D, V2.D[0]       (ar0*br0, ai0*br0)
    WORD $0x4FC39031             // FMUL V17.2D, V1.2D, V3.D[0]       (ar1*br1, ai1*br1)
    WORD $0x6E7FDC84             // FMUL V4.2D, V4.2D, V31.2D         ([ai, -ar])
    WORD $0x6E7FDCA5             // FMUL V5.2D, V5.2D, V31.2D         ([ai, -ar])
    WORD $0x4FC29884             // FMUL V4.2D, V4.2D, V2.D[1]
    WORD $0x4FC398A5             // FMUL V5.2D, V5.2D, V3.D[1]
    WORD $0x4E64D610             // FADD V16.2D, V16.2D, V4.2D
    WORD $0x4E65D631             // FADD V17.2D, V17.2D, V5.2D
    FSTPQ.P (F16, F17), 32(R0)
    SUBS $2, R1
    BGE  mulconj_il_neon_loop2

mulconj_il_neon_tail1:
    // R1 is the number of elements left minus 2, so its low bit tells whether one is left.
    TBZ  $0, R1, mulconj_il_neon_done
    FMOVQ (R2), F0
    FMOVQ (R3), F2
    VEXT $8, V0.B16, V0.B16, V4.B16        // [ai, ar]
    WORD $0x4FC29010             // FMUL V16.2D, V0.2D, V2.D[0]       (ar*br, ai*br)
    WORD $0x6E7FDC84             // FMUL V4.2D, V4.2D, V31.2D         ([ai, -ar])
    WORD $0x4FC29884             // FMUL V4.2D, V4.2D, V2.D[1]
    WORD $0x4E64D610             // FADD V16.2D, V16.2D, V4.2D
    FMOVQ F16, (R0)

mulconj_il_neon_done:
    RET

// func scaleNEON(dst, a []complex128, s complex128)
// a * s = (ar*sr - ai*si) + (ar*si + ai*sr)*i
//
// FADDP adds the two lanes of each operand, so a*[sr, -si] and a*[si, sr] give one interleaved
// result without a shuffle. -si is si * -1: FNEG would flip the sign of a NaN.
TEXT ·scaleNEON(SB), NOSPLIT, $0-64
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R1
    MOVD a_base+24(FP), R2

    FMOVD s_real+48(FP), F20
    FMOVD s_imag+56(FP), F21
    FMOVD $-1.0, F22
    FMULD F21, F22, F22
    WORD $0x4ED63A97             // ZIP1 V23.2D, V20.2D, V22.2D  ([sr, -si])
    WORD $0x4ED43AB8             // ZIP1 V24.2D, V21.2D, V20.2D  ([si, sr])

    SUBS $4, R1
    BLT  scale_neon_tail2

scale_neon_loop4:
    FLDPQ (R2), (F0, F1)
    FLDPQ 32(R2), (F2, F3)
    ADD  $64, R2
    WORD $0x6E77DC04             // FMUL V4.2D, V0.2D, V23.2D
    WORD $0x6E77DC25             // FMUL V5.2D, V1.2D, V23.2D
    WORD $0x6E77DC46             // FMUL V6.2D, V2.2D, V23.2D
    WORD $0x6E77DC67             // FMUL V7.2D, V3.2D, V23.2D
    WORD $0x6E78DC00             // FMUL V0.2D, V0.2D, V24.2D
    WORD $0x6E78DC21             // FMUL V1.2D, V1.2D, V24.2D
    WORD $0x6E78DC42             // FMUL V2.2D, V2.2D, V24.2D
    WORD $0x6E78DC63             // FMUL V3.2D, V3.2D, V24.2D
    WORD $0x6E60D484             // FADDP V4.2D, V4.2D, V0.2D
    WORD $0x6E61D4A5             // FADDP V5.2D, V5.2D, V1.2D
    WORD $0x6E62D4C6             // FADDP V6.2D, V6.2D, V2.2D
    WORD $0x6E63D4E7             // FADDP V7.2D, V7.2D, V3.2D
    FSTPQ (F4, F5), (R0)
    FSTPQ (F6, F7), 32(R0)
    ADD  $64, R0
    SUBS $4, R1
    BGE  scale_neon_loop4

scale_neon_tail2:
    // R1 is the number of elements left minus 4, so its low two bits count them.
    TBZ  $1, R1, scale_neon_tail1
    FLDPQ.P 32(R2), (F0, F1)
    WORD $0x6E77DC04             // FMUL V4.2D, V0.2D, V23.2D
    WORD $0x6E77DC25             // FMUL V5.2D, V1.2D, V23.2D
    WORD $0x6E78DC00             // FMUL V0.2D, V0.2D, V24.2D
    WORD $0x6E78DC21             // FMUL V1.2D, V1.2D, V24.2D
    WORD $0x6E60D484             // FADDP V4.2D, V4.2D, V0.2D
    WORD $0x6E61D4A5             // FADDP V5.2D, V5.2D, V1.2D
    FSTPQ.P (F4, F5), 32(R0)

scale_neon_tail1:
    TBZ  $0, R1, scale_neon_done
    // Reads sr and si only, so one element does not wait for V23 and V24.
    FLDPD (R2), (F0, F1)         // ar, ai
    FMULD F0, F20, F2            // ar * sr
    FMULD F1, F21, F3            // ai * si
    FMULD F0, F21, F4            // ar * si
    FMULD F1, F20, F5            // ai * sr
    FSUBD F3, F2, F2             // ar*sr - ai*si
    FADDD F4, F5, F3             // ar*si + ai*sr
    FSTPD (F2, F3), (R0)

scale_neon_done:
    RET

// func addNEON(dst, a, b []complex128)
TEXT ·addNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R1
    MOVD a_base+24(FP), R2
    MOVD b_base+48(FP), R3

    SUBS $4, R1
    BLT  add_neon_tail2

add_neon_loop4:
    FLDPQ (R2), (F0, F1)
    FLDPQ 32(R2), (F2, F3)
    FLDPQ (R3), (F4, F5)
    FLDPQ 32(R3), (F6, F7)
    ADD  $64, R2
    ADD  $64, R3
    WORD $0x4E64D400             // FADD V0.2D, V0.2D, V4.2D
    WORD $0x4E65D421             // FADD V1.2D, V1.2D, V5.2D
    WORD $0x4E66D442             // FADD V2.2D, V2.2D, V6.2D
    WORD $0x4E67D463             // FADD V3.2D, V3.2D, V7.2D
    FSTPQ (F0, F1), (R0)
    FSTPQ (F2, F3), 32(R0)
    ADD  $64, R0
    SUBS $4, R1
    BGE  add_neon_loop4

add_neon_tail2:
    // R1 is the number of elements left minus 4, so its low two bits count them.
    TBZ  $1, R1, add_neon_tail1
    FLDPQ.P 32(R2), (F0, F1)
    FLDPQ.P 32(R3), (F4, F5)
    WORD $0x4E64D400             // FADD V0.2D, V0.2D, V4.2D
    WORD $0x4E65D421             // FADD V1.2D, V1.2D, V5.2D
    FSTPQ.P (F0, F1), 32(R0)

add_neon_tail1:
    TBZ  $0, R1, add_neon_done
    FMOVQ (R2), F0
    FMOVQ (R3), F4
    WORD $0x4E64D400             // FADD V0.2D, V0.2D, V4.2D
    FMOVQ F0, (R0)

add_neon_done:
    RET

// func subNEON(dst, a, b []complex128)
TEXT ·subNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R1
    MOVD a_base+24(FP), R2
    MOVD b_base+48(FP), R3

    SUBS $4, R1
    BLT  sub_neon_tail2

sub_neon_loop4:
    FLDPQ (R2), (F0, F1)
    FLDPQ 32(R2), (F2, F3)
    FLDPQ (R3), (F4, F5)
    FLDPQ 32(R3), (F6, F7)
    ADD  $64, R2
    ADD  $64, R3
    WORD $0x4EE4D400             // FSUB V0.2D, V0.2D, V4.2D
    WORD $0x4EE5D421             // FSUB V1.2D, V1.2D, V5.2D
    WORD $0x4EE6D442             // FSUB V2.2D, V2.2D, V6.2D
    WORD $0x4EE7D463             // FSUB V3.2D, V3.2D, V7.2D
    FSTPQ (F0, F1), (R0)
    FSTPQ (F2, F3), 32(R0)
    ADD  $64, R0
    SUBS $4, R1
    BGE  sub_neon_loop4

sub_neon_tail2:
    // R1 is the number of elements left minus 4, so its low two bits count them.
    TBZ  $1, R1, sub_neon_tail1
    FLDPQ.P 32(R2), (F0, F1)
    FLDPQ.P 32(R3), (F4, F5)
    WORD $0x4EE4D400             // FSUB V0.2D, V0.2D, V4.2D
    WORD $0x4EE5D421             // FSUB V1.2D, V1.2D, V5.2D
    FSTPQ.P (F0, F1), 32(R0)

sub_neon_tail1:
    TBZ  $0, R1, sub_neon_done
    FMOVQ (R2), F0
    FMOVQ (R3), F4
    WORD $0x4EE4D400             // FSUB V0.2D, V0.2D, V4.2D
    FMOVQ F0, (R0)

sub_neon_done:
    RET

// ============================================================================
// ABS - COMPLEX MAGNITUDE: |a + bi| = sqrt(a² + b²)
// Process 2 elements per iteration
// ============================================================================

// func absNEON(dst []float64, a []complex128)
TEXT ·absNEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R1
    MOVD a_base+24(FP), R2

    CBZ  R1, abs_neon_done

    CMP  $2, R1
    BLT  abs_neon_tail

abs_neon_loop2:
    // Load 2 complex128: V0=[r0,i0], V1=[r1,i1]
    VLD1.P 16(R2), [V0.D2]
    VLD1.P 16(R2), [V1.D2]

    // Deinterleave: V4=[r0,r1], V5=[i0,i1]
    WORD $0x4EC11804             // UZP1 V4.2D, V0.2D, V1.2D
    WORD $0x4EC15805             // UZP2 V5.2D, V0.2D, V1.2D

    // V6 = r² (vector multiply)
    WORD $0x6E64DC86             // FMUL V6.2D, V4.2D, V4.2D
    // V7 = i² (vector multiply)
    WORD $0x6E65DCA7             // FMUL V7.2D, V5.2D, V5.2D
    // V8 = r² + i² (vector add)
    WORD $0x4E67D4C8             // FADD V8.2D, V6.2D, V7.2D

    // sqrt - need scalar since FSQRT.2D encoding is complex
    // Extract, sqrt, recombine
    VDUP V8.D[0], V9.D2
    VDUP V8.D[1], V10.D2
    FSQRTD F9, F9
    FSQRTD F10, F10

    // Store 2 float64 results
    FMOVD F9, (R0)
    FMOVD F10, 8(R0)
    ADD  $16, R0

    SUB  $2, R1
    CMP  $2, R1
    BGE  abs_neon_loop2

    CBZ  R1, abs_neon_done

abs_neon_tail:
    VLD1 (R2), [V0.D2]
    VDUP V0.D[1], V1.D2

    FMULD F0, F0, F2
    FMULD F1, F1, F3
    FADDD F2, F3, F4
    FSQRTD F4, F5

    FMOVD F5, (R0)

    ADD  $16, R2
    ADD  $8, R0
    SUB  $1, R1
    CBNZ R1, abs_neon_tail

abs_neon_done:
    RET

// ============================================================================
// ABSSQ - MAGNITUDE SQUARED: |a + bi|² = a² + b²
// ============================================================================

// func absSqNEON(dst []float64, a []complex128)
// FADDP adds the squares of the two lanes of each value.
TEXT ·absSqNEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R1
    MOVD a_base+24(FP), R2

    SUBS $4, R1
    BLT  abssq_neon_tail

abssq_neon_loop4:
    FLDPQ (R2), (F0, F1)
    FLDPQ 32(R2), (F2, F3)
    ADD  $64, R2
    WORD $0x6E60DC00             // FMUL V0.2D, V0.2D, V0.2D
    WORD $0x6E61DC21             // FMUL V1.2D, V1.2D, V1.2D
    WORD $0x6E62DC42             // FMUL V2.2D, V2.2D, V2.2D
    WORD $0x6E63DC63             // FMUL V3.2D, V3.2D, V3.2D
    WORD $0x6E61D404             // FADDP V4.2D, V0.2D, V1.2D
    WORD $0x6E63D445             // FADDP V5.2D, V2.2D, V3.2D
    FSTPQ.P (F4, F5), 32(R0)
    SUBS $4, R1
    BGE  abssq_neon_loop4

abssq_neon_tail:
    // R1 is the number of elements left minus 4, so its low two bits count them. The tail of two
    // is out of line, which saves a call with one element a taken branch.
    TBNZ $1, R1, abssq_neon_tail2

abssq_neon_tail1:
    TBZ  $0, R1, abssq_neon_done
    FLDPD (R2), (F0, F1)
    FMULD F0, F0, F2
    FMULD F1, F1, F3
    FADDD F2, F3, F4
    FMOVD F4, (R0)

abssq_neon_done:
    RET

abssq_neon_tail2:
    FLDPQ.P 32(R2), (F0, F1)
    WORD $0x6E60DC00             // FMUL V0.2D, V0.2D, V0.2D
    WORD $0x6E61DC21             // FMUL V1.2D, V1.2D, V1.2D
    WORD $0x6E61D404             // FADDP V4.2D, V0.2D, V1.2D
    FMOVQ.P F4, 16(R0)
    TBNZ $0, R1, abssq_neon_tail1
    RET

// ============================================================================
// CONJ - COMPLEX CONJUGATE: conj(a + bi) = a - bi
// ============================================================================

// func conjNEON(dst, a []complex128)
// Flips the sign bit of the imaginary lane, a NaN included.
TEXT ·conjNEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R1
    MOVD a_base+24(FP), R2

    VEOR V31.B16, V31.B16, V31.B16
    MOVD $0x8000000000000000, R3
    VMOV R3, V31.D[1]            // V31 = [0, sign bit]

    SUBS $4, R1
    BLT  conj_neon_tail2

conj_neon_loop4:
    FLDPQ (R2), (F0, F1)
    FLDPQ 32(R2), (F2, F3)
    ADD  $64, R2
    VEOR V31.B16, V0.B16, V0.B16
    VEOR V31.B16, V1.B16, V1.B16
    VEOR V31.B16, V2.B16, V2.B16
    VEOR V31.B16, V3.B16, V3.B16
    FSTPQ (F0, F1), (R0)
    FSTPQ (F2, F3), 32(R0)
    ADD  $64, R0
    SUBS $4, R1
    BGE  conj_neon_loop4

conj_neon_tail2:
    // R1 is the number of elements left minus 4, so its low two bits count them.
    TBZ  $1, R1, conj_neon_tail1
    FLDPQ.P 32(R2), (F0, F1)
    VEOR V31.B16, V0.B16, V0.B16
    VEOR V31.B16, V1.B16, V1.B16
    FSTPQ.P (F0, F1), 32(R0)

conj_neon_tail1:
    TBZ  $0, R1, conj_neon_done
    FMOVQ (R2), F0
    VEOR V31.B16, V0.B16, V0.B16
    FMOVQ F0, (R0)

conj_neon_done:
    RET

// ============================================================================
// FROMREAL - CONVERT REAL TO COMPLEX: complex(x, 0)
// ============================================================================

// func fromRealNEON(dst []complex128, src []float64)
TEXT ·fromRealNEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R1
    MOVD src_base+24(FP), R2

    CBZ  R1, fromreal_neon_done

    CMP  $2, R1
    BLT  fromreal_neon_tail

    // Zero register for interleaving
    VEOR V15.B16, V15.B16, V15.B16

fromreal_neon_loop2:
    // Load 2 float64: V0 = [r0, r1]
    VLD1.P 16(R2), [V0.D2]

    // Interleave with zeros: V1=[r0,0], V2=[r1,0]
    WORD $0x4ECF3801             // ZIP1 V1.2D, V0.2D, V15.2D
    WORD $0x4ECF7802             // ZIP2 V2.2D, V0.2D, V15.2D

    // Store 2 complex128 = 32 bytes
    VST1.P [V1.D2], 16(R0)
    VST1.P [V2.D2], 16(R0)

    SUB  $2, R1
    CMP  $2, R1
    BGE  fromreal_neon_loop2

    CBZ  R1, fromreal_neon_done

fromreal_neon_tail:
    FMOVD (R2), F0               // r
    FMOVD ZR, F1                 // 0

    FMOVD F0, (R0)
    FMOVD F1, 8(R0)

    ADD  $8, R2
    ADD  $16, R0
    SUB  $1, R1
    CBNZ R1, fromreal_neon_tail

fromreal_neon_done:
    RET

// ============================================================================
// DOT PRODUCT REDUCTIONS
// sum(a[i]*b[i]) and sum(a[i]*conj(b[i])). Each reuses the mul/mulConj product
// above but accumulates the real and imaginary result lanes into V14/V15 and
// horizontally reduces each .2D vector with a scalar FADDP. Accumulation is in
// float64 to match dotProductGo / dotProductConjGo.
// FADD  Vd.2D, Vn.2D, Vm.2D: 0x4E60D400 | (Vm << 16) | (Vn << 5) | Vd
// FADDP Dd, Vn.2D:           0x7E70D800 | (Vn << 5) | Vd
// ============================================================================

// func dotProductNEON(a, b []complex128) complex128
TEXT ·dotProductNEON(SB), NOSPLIT, $0-64
    MOVD a_base+0(FP), R0
    MOVD a_len+8(FP), R1
    MOVD b_base+24(FP), R2

    VEOR V14.B16, V14.B16, V14.B16   // accRe
    VEOR V15.B16, V15.B16, V15.B16   // accIm

    SUBS $2, R1
    BLT  dp128_neon_reduce

dp128_neon_loop2:
    VLD2.P 32(R0), [V4.D2, V5.D2]    // [ar0, ar1], [ai0, ai1]
    VLD2.P 32(R2), [V6.D2, V7.D2]    // [br0, br1], [bi0, bi1]
    WORD $0x6E66DC88             // FMUL V8.2D, V4.2D, V6.2D
    WORD $0x6E67DCA9             // FMUL V9.2D, V5.2D, V7.2D
    WORD $0x6E67DC8A             // FMUL V10.2D, V4.2D, V7.2D
    WORD $0x6E66DCAB             // FMUL V11.2D, V5.2D, V6.2D
    WORD $0x4EE9D50C             // FSUB V12.2D, V8.2D, V9.2D
    WORD $0x4E6BD54D             // FADD V13.2D, V10.2D, V11.2D
    WORD $0x4E6CD5CE             // FADD V14.2D, V14.2D, V12.2D
    WORD $0x4E6DD5EF             // FADD V15.2D, V15.2D, V13.2D
    SUBS $2, R1
    BGE  dp128_neon_loop2

dp128_neon_reduce:
    WORD $0x7E70D9CE             // FADDP D14, V14.2D
    WORD $0x7E70D9EF             // FADDP D15, V15.2D

    // R1 is the number of elements left minus 2, so its low bit tells whether one is left.
    TBZ  $0, R1, dp128_neon_done

    FLDPD (R0), (F0, F2)         // ar, ai
    FLDPD (R2), (F1, F3)         // br, bi
    FMULD F0, F1, F4             // ar*br
    FMULD F2, F3, F5             // ai*bi
    FMULD F0, F3, F6             // ar*bi
    FMULD F2, F1, F7             // ai*br
    FSUBD F5, F4, F4             // ar*br - ai*bi
    FADDD F6, F7, F5             // ar*bi + ai*br
    FADDD F4, F14, F14           // sumRe += real
    FADDD F5, F15, F15           // sumIm += imag

dp128_neon_done:
    FMOVD F14, ret_real+48(FP)
    FMOVD F15, ret_imag+56(FP)
    RET

// func dotProductConjNEON(a, b []complex128) complex128
// a*conj(b) = (ar*br + ai*bi) + (ai*br - ar*bi)i
TEXT ·dotProductConjNEON(SB), NOSPLIT, $0-64
    MOVD a_base+0(FP), R0
    MOVD a_len+8(FP), R1
    MOVD b_base+24(FP), R2

    VEOR V14.B16, V14.B16, V14.B16
    VEOR V15.B16, V15.B16, V15.B16

    SUBS $2, R1
    BLT  dpc128_neon_reduce

dpc128_neon_loop2:
    VLD2.P 32(R0), [V4.D2, V5.D2]    // [ar0, ar1], [ai0, ai1]
    VLD2.P 32(R2), [V6.D2, V7.D2]    // [br0, br1], [bi0, bi1]
    WORD $0x6E66DC88             // FMUL V8.2D, V4.2D, V6.2D
    WORD $0x6E67DCA9             // FMUL V9.2D, V5.2D, V7.2D
    WORD $0x6E66DCAA             // FMUL V10.2D, V5.2D, V6.2D
    WORD $0x6E67DC8B             // FMUL V11.2D, V4.2D, V7.2D
    WORD $0x4E69D50C             // FADD V12.2D, V8.2D, V9.2D
    WORD $0x4EEBD54D             // FSUB V13.2D, V10.2D, V11.2D
    WORD $0x4E6CD5CE             // FADD V14.2D, V14.2D, V12.2D
    WORD $0x4E6DD5EF             // FADD V15.2D, V15.2D, V13.2D
    SUBS $2, R1
    BGE  dpc128_neon_loop2

dpc128_neon_reduce:
    WORD $0x7E70D9CE             // FADDP D14, V14.2D
    WORD $0x7E70D9EF             // FADDP D15, V15.2D

    // R1 is the number of elements left minus 2, so its low bit tells whether one is left.
    TBZ  $0, R1, dpc128_neon_done

    FLDPD (R0), (F0, F2)         // ar, ai
    FLDPD (R2), (F1, F3)         // br, bi
    FMULD F0, F1, F4             // ar*br
    FMULD F2, F3, F5             // ai*bi
    FMULD F2, F1, F6             // ai*br
    FMULD F0, F3, F7             // ar*bi
    FADDD F4, F5, F4             // ar*br + ai*bi
    FSUBD F7, F6, F5             // ai*br - ar*bi
    FADDD F4, F14, F14           // sumRe += real
    FADDD F5, F15, F15           // sumIm += imag

dpc128_neon_done:
    FMOVD F14, ret_real+48(FP)
    FMOVD F15, ret_imag+56(FP)
    RET
