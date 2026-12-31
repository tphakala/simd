//go:build arm64

#include "textflag.h"

// ============================================================================
// ARM64 NEON IMPLEMENTATIONS FOR COMPLEX64
// ============================================================================
//
// complex64 layout: [real, imag] pairs in memory (8 bytes per complex64)
// NEON V register (128-bit) holds 4 float32 = 2 complex64
//
// mulNEON, mulConjNEON and the dot products split real and imaginary parts with LD2, and absNEON with
// UZP1 and UZP2. scaleNEON, addNEON, subNEON, absSqNEON and conjNEON leave the parts interleaved.
//
// mulNEON and mulConjNEON join the parts with ZIP1 and ZIP2. ST2 is faster on a Cortex-A53, but on a
// Cortex-A76 it makes a call with 8 elements 7 to 9% slower.
//
// Products are never fused with the sum that follows, so all kernels of an operation round alike.
//
// NEON opcodes for float32 (4S arrangement):
// FMUL Vd.4S, Vn.4S, Vm.4S: 0x6E20DC00 | (Vm << 16) | (Vn << 5) | Vd
// FADD Vd.4S, Vn.4S, Vm.4S: 0x4E20D400 | (Vm << 16) | (Vn << 5) | Vd
// FSUB Vd.4S, Vn.4S, Vm.4S: 0x4EA0D400 | (Vm << 16) | (Vn << 5) | Vd
// UZP1 Vd.4S, Vn.4S, Vm.4S: 0x4E801800 | (Vm << 16) | (Vn << 5) | Vd
// UZP2 Vd.4S, Vn.4S, Vm.4S: 0x4E805800 | (Vm << 16) | (Vn << 5) | Vd
// ZIP1 Vd.4S, Vn.4S, Vm.4S: 0x4E803800 | (Vm << 16) | (Vn << 5) | Vd
// ZIP2 Vd.4S, Vn.4S, Vm.4S: 0x4E807800 | (Vm << 16) | (Vn << 5) | Vd
// REV64 Vd.4S, Vn.4S:       0x4EA00800 | (Vn << 5) | Vd
// FADDP Vd.4S, Vn.4S, Vm.4S: 0x6E20D400 | (Vm << 16) | (Vn << 5) | Vd
// FSQRT Vd.4S, Vn.4S:       0x6EA1F800 | (Vn << 5) | Vd

// func mulNEON(dst, a, b []complex64)
// Complex multiplication: (a + bi)(c + di) = (ac - bd) + (ad + bc)i
TEXT ·mulNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R1
    MOVD a_base+24(FP), R2
    MOVD b_base+48(FP), R3

    SUBS $4, R1
    BLT  mul_neon_tail2

mul_neon_loop4:
    VLD2.P 32(R2), [V4.S4, V5.S4]    // [ar0, ar1, ar2, ar3], [ai0, ai1, ai2, ai3]
    VLD2.P 32(R3), [V6.S4, V7.S4]    // [br0, br1, br2, br3], [bi0, bi1, bi2, bi3]
    WORD $0x6E26DC88             // FMUL V8.4S, V4.4S, V6.4S      (ar*br)
    WORD $0x6E27DCA9             // FMUL V9.4S, V5.4S, V7.4S      (ai*bi)
    WORD $0x6E27DC8A             // FMUL V10.4S, V4.4S, V7.4S     (ar*bi)
    WORD $0x6E26DCAB             // FMUL V11.4S, V5.4S, V6.4S     (ai*br)
    WORD $0x4EA9D50C             // FSUB V12.4S, V8.4S, V9.4S     (real)
    WORD $0x4E2BD54D             // FADD V13.4S, V10.4S, V11.4S   (imag)
    WORD $0x4E8D398E             // ZIP1 V14.4S, V12.4S, V13.4S   ([re0, im0, re1, im1])
    WORD $0x4E8D798F             // ZIP2 V15.4S, V12.4S, V13.4S   ([re2, im2, re3, im3])
    FSTPQ.P (F14, F15), 32(R0)
    SUBS $4, R1
    BGE  mul_neon_loop4

mul_neon_tail2:
    // R1 is the number of elements left minus 4, so its low two bits count them.
    TBZ  $1, R1, mul_neon_tail1
    VLD2.P 16(R2), [V4.S2, V5.S2]    // [ar0, ar1], [ai0, ai1]
    VLD2.P 16(R3), [V6.S2, V7.S2]    // [br0, br1], [bi0, bi1]
    WORD $0x2E26DC88             // FMUL V8.2S, V4.2S, V6.2S      (ar*br)
    WORD $0x2E27DCA9             // FMUL V9.2S, V5.2S, V7.2S      (ai*bi)
    WORD $0x2E27DC8A             // FMUL V10.2S, V4.2S, V7.2S     (ar*bi)
    WORD $0x2E26DCAB             // FMUL V11.2S, V5.2S, V6.2S     (ai*br)
    WORD $0x0EA9D50C             // FSUB V12.2S, V8.2S, V9.2S     (real)
    WORD $0x0E2BD54D             // FADD V13.2S, V10.2S, V11.2S   (imag)
    WORD $0x4E8D398C             // ZIP1 V12.4S, V12.4S, V13.4S   ([re0, im0, re1, im1])
    FMOVQ.P F12, 16(R0)

mul_neon_tail1:
    TBZ  $0, R1, mul_neon_done
    FLDPS (R2), (F0, F1)         // ar, ai
    FLDPS (R3), (F2, F3)         // br, bi
    FMULS F0, F2, F4             // ar * br
    FMULS F1, F3, F5             // ai * bi
    FMULS F0, F3, F6             // ar * bi
    FMULS F1, F2, F7             // ai * br
    FSUBS F5, F4, F4             // ar*br - ai*bi
    FADDS F6, F7, F5             // ar*bi + ai*br
    FSTPS (F4, F5), (R0)

mul_neon_done:
    RET

// func mulConjNEON(dst, a, b []complex64)
// a * conj(b) = (ar + ai*i)(br - bi*i) = (ar*br + ai*bi) + (ai*br - ar*bi)*i
TEXT ·mulConjNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R1
    MOVD a_base+24(FP), R2
    MOVD b_base+48(FP), R3

    SUBS $4, R1
    BLT  mulconj_neon_tail2

mulconj_neon_loop4:
    VLD2.P 32(R2), [V4.S4, V5.S4]    // [ar0, ar1, ar2, ar3], [ai0, ai1, ai2, ai3]
    VLD2.P 32(R3), [V6.S4, V7.S4]    // [br0, br1, br2, br3], [bi0, bi1, bi2, bi3]
    WORD $0x6E26DC88             // FMUL V8.4S, V4.4S, V6.4S      (ar*br)
    WORD $0x6E27DCA9             // FMUL V9.4S, V5.4S, V7.4S      (ai*bi)
    WORD $0x6E26DCAA             // FMUL V10.4S, V5.4S, V6.4S     (ai*br)
    WORD $0x6E27DC8B             // FMUL V11.4S, V4.4S, V7.4S     (ar*bi)
    WORD $0x4E29D50C             // FADD V12.4S, V8.4S, V9.4S     (real)
    WORD $0x4EABD54D             // FSUB V13.4S, V10.4S, V11.4S   (imag)
    WORD $0x4E8D398E             // ZIP1 V14.4S, V12.4S, V13.4S   ([re0, im0, re1, im1])
    WORD $0x4E8D798F             // ZIP2 V15.4S, V12.4S, V13.4S   ([re2, im2, re3, im3])
    FSTPQ.P (F14, F15), 32(R0)
    SUBS $4, R1
    BGE  mulconj_neon_loop4

mulconj_neon_tail2:
    // R1 is the number of elements left minus 4, so its low two bits count them.
    TBZ  $1, R1, mulconj_neon_tail1
    VLD2.P 16(R2), [V4.S2, V5.S2]    // [ar0, ar1], [ai0, ai1]
    VLD2.P 16(R3), [V6.S2, V7.S2]    // [br0, br1], [bi0, bi1]
    WORD $0x2E26DC88             // FMUL V8.2S, V4.2S, V6.2S      (ar*br)
    WORD $0x2E27DCA9             // FMUL V9.2S, V5.2S, V7.2S      (ai*bi)
    WORD $0x2E26DCAA             // FMUL V10.2S, V5.2S, V6.2S     (ai*br)
    WORD $0x2E27DC8B             // FMUL V11.2S, V4.2S, V7.2S     (ar*bi)
    WORD $0x0E29D50C             // FADD V12.2S, V8.2S, V9.2S     (real)
    WORD $0x0EABD54D             // FSUB V13.2S, V10.2S, V11.2S   (imag)
    WORD $0x4E8D398C             // ZIP1 V12.4S, V12.4S, V13.4S   ([re0, im0, re1, im1])
    FMOVQ.P F12, 16(R0)

mulconj_neon_tail1:
    TBZ  $0, R1, mulconj_neon_done
    FLDPS (R2), (F0, F1)         // ar, ai
    FLDPS (R3), (F2, F3)         // br, bi
    FMULS F0, F2, F4             // ar * br
    FMULS F1, F3, F5             // ai * bi
    FMULS F1, F2, F6             // ai * br
    FMULS F0, F3, F7             // ar * bi
    FADDS F4, F5, F4             // ar*br + ai*bi
    FSUBS F7, F6, F5             // ai*br - ar*bi
    FSTPS (F4, F5), (R0)

mulconj_neon_done:
    RET

// func scaleNEON(dst, a []complex64, s complex64)
// a * s = (ar*sr - ai*si) + (ar*si + ai*sr)*i
//
// REV64 swaps the two parts of each element: [ar, ai]*sr + [ai, ar]*[-si, si]. -si is si * -1, because
// FNEG would flip the sign of a NaN.
TEXT ·scaleNEON(SB), NOSPLIT, $0-56
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R1
    MOVD a_base+24(FP), R2

    FMOVS s_real+48(FP), F20
    FMOVS s_imag+52(FP), F21

    // One element needs no vector. R1 is 0 or 1 at the tail then.
    CMP  $2, R1
    BLT  scale_neon_tail1

    FMOVS $-1.0, F22
    FMULS F21, F22, F22
    VDUP V20.S[0], V20.S4        // [sr, sr, sr, sr]
    WORD $0x4E953AD6             // ZIP1 V22.4S, V22.4S, V21.4S
    VDUP V22.D[0], V22.D2        // [-si, si, -si, si]

    SUBS $8, R1
    BLT  scale_neon_tail

scale_neon_loop8:
    FLDPQ (R2), (F0, F1)
    FLDPQ 32(R2), (F2, F3)
    ADD  $64, R2
    WORD $0x4EA00804             // REV64 V4.4S, V0.4S
    WORD $0x4EA00825             // REV64 V5.4S, V1.4S
    WORD $0x4EA00846             // REV64 V6.4S, V2.4S
    WORD $0x4EA00867             // REV64 V7.4S, V3.4S
    WORD $0x6E34DC00             // FMUL V0.4S, V0.4S, V20.4S
    WORD $0x6E34DC21             // FMUL V1.4S, V1.4S, V20.4S
    WORD $0x6E34DC42             // FMUL V2.4S, V2.4S, V20.4S
    WORD $0x6E34DC63             // FMUL V3.4S, V3.4S, V20.4S
    WORD $0x6E36DC84             // FMUL V4.4S, V4.4S, V22.4S
    WORD $0x6E36DCA5             // FMUL V5.4S, V5.4S, V22.4S
    WORD $0x6E36DCC6             // FMUL V6.4S, V6.4S, V22.4S
    WORD $0x6E36DCE7             // FMUL V7.4S, V7.4S, V22.4S
    WORD $0x4E24D400             // FADD V0.4S, V0.4S, V4.4S
    WORD $0x4E25D421             // FADD V1.4S, V1.4S, V5.4S
    WORD $0x4E26D442             // FADD V2.4S, V2.4S, V6.4S
    WORD $0x4E27D463             // FADD V3.4S, V3.4S, V7.4S
    FSTPQ (F0, F1), (R0)
    FSTPQ (F2, F3), 32(R0)
    ADD  $64, R0
    SUBS $8, R1
    BGE  scale_neon_loop8

scale_neon_tail:
    // R1 is the number of elements left minus 8, so its low three bits count them. The tails
    // of four and two are out of line, which saves short calls taken branches.
    TBNZ $2, R1, scale_neon_tail4
    TBNZ $1, R1, scale_neon_tail2

scale_neon_tail1:
    TBZ  $0, R1, scale_neon_done
    FLDPS (R2), (F0, F1)         // ar, ai
    FMULS F0, F20, F2            // ar * sr
    FMULS F1, F21, F3            // ai * si
    FMULS F0, F21, F4            // ar * si
    FMULS F1, F20, F5            // ai * sr
    FSUBS F3, F2, F2             // ar*sr - ai*si
    FADDS F4, F5, F3             // ar*si + ai*sr
    FSTPS (F2, F3), (R0)

scale_neon_done:
    RET

scale_neon_tail4:
    FLDPQ.P 32(R2), (F0, F1)
    WORD $0x4EA00804             // REV64 V4.4S, V0.4S
    WORD $0x4EA00825             // REV64 V5.4S, V1.4S
    WORD $0x6E34DC00             // FMUL V0.4S, V0.4S, V20.4S
    WORD $0x6E34DC21             // FMUL V1.4S, V1.4S, V20.4S
    WORD $0x6E36DC84             // FMUL V4.4S, V4.4S, V22.4S
    WORD $0x6E36DCA5             // FMUL V5.4S, V5.4S, V22.4S
    WORD $0x4E24D400             // FADD V0.4S, V0.4S, V4.4S
    WORD $0x4E25D421             // FADD V1.4S, V1.4S, V5.4S
    FSTPQ.P (F0, F1), 32(R0)
    TBNZ $1, R1, scale_neon_tail2
    TBNZ $0, R1, scale_neon_tail1
    RET

scale_neon_tail2:
    FMOVQ.P 16(R2), F0
    WORD $0x4EA00804             // REV64 V4.4S, V0.4S
    WORD $0x6E34DC00             // FMUL V0.4S, V0.4S, V20.4S
    WORD $0x6E36DC84             // FMUL V4.4S, V4.4S, V22.4S
    WORD $0x4E24D400             // FADD V0.4S, V0.4S, V4.4S
    FMOVQ.P F0, 16(R0)
    TBNZ $0, R1, scale_neon_tail1
    RET

// func addNEON(dst, a, b []complex64)
TEXT ·addNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R1
    MOVD a_base+24(FP), R2
    MOVD b_base+48(FP), R3

    SUBS $8, R1
    BLT  add_neon_tail

add_neon_loop8:
    FLDPQ (R2), (F0, F1)
    FLDPQ 32(R2), (F2, F3)
    FLDPQ (R3), (F4, F5)
    FLDPQ 32(R3), (F6, F7)
    ADD  $64, R2
    ADD  $64, R3
    WORD $0x4E24D400             // FADD V0.4S, V0.4S, V4.4S
    WORD $0x4E25D421             // FADD V1.4S, V1.4S, V5.4S
    WORD $0x4E26D442             // FADD V2.4S, V2.4S, V6.4S
    WORD $0x4E27D463             // FADD V3.4S, V3.4S, V7.4S
    FSTPQ (F0, F1), (R0)
    FSTPQ (F2, F3), 32(R0)
    ADD  $64, R0
    SUBS $8, R1
    BGE  add_neon_loop8

add_neon_tail:
    // R1 is the number of elements left minus 8, so its low three bits count them. The tails
    // of four and two are out of line, which saves short calls taken branches.
    TBNZ $2, R1, add_neon_tail4
    TBNZ $1, R1, add_neon_tail2

add_neon_tail1:
    TBZ  $0, R1, add_neon_done
    FMOVD (R2), F0
    FMOVD (R3), F4
    WORD $0x0E24D400             // FADD V0.2S, V0.2S, V4.2S
    FMOVD F0, (R0)

add_neon_done:
    RET

add_neon_tail4:
    FLDPQ.P 32(R2), (F0, F1)
    FLDPQ.P 32(R3), (F4, F5)
    WORD $0x4E24D400             // FADD V0.4S, V0.4S, V4.4S
    WORD $0x4E25D421             // FADD V1.4S, V1.4S, V5.4S
    FSTPQ.P (F0, F1), 32(R0)
    TBNZ $1, R1, add_neon_tail2
    TBNZ $0, R1, add_neon_tail1
    RET

add_neon_tail2:
    FMOVQ.P 16(R2), F0
    FMOVQ.P 16(R3), F4
    WORD $0x4E24D400             // FADD V0.4S, V0.4S, V4.4S
    FMOVQ.P F0, 16(R0)
    TBNZ $0, R1, add_neon_tail1
    RET

// func subNEON(dst, a, b []complex64)
TEXT ·subNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R1
    MOVD a_base+24(FP), R2
    MOVD b_base+48(FP), R3

    SUBS $8, R1
    BLT  sub_neon_tail

sub_neon_loop8:
    FLDPQ (R2), (F0, F1)
    FLDPQ 32(R2), (F2, F3)
    FLDPQ (R3), (F4, F5)
    FLDPQ 32(R3), (F6, F7)
    ADD  $64, R2
    ADD  $64, R3
    WORD $0x4EA4D400             // FSUB V0.4S, V0.4S, V4.4S
    WORD $0x4EA5D421             // FSUB V1.4S, V1.4S, V5.4S
    WORD $0x4EA6D442             // FSUB V2.4S, V2.4S, V6.4S
    WORD $0x4EA7D463             // FSUB V3.4S, V3.4S, V7.4S
    FSTPQ (F0, F1), (R0)
    FSTPQ (F2, F3), 32(R0)
    ADD  $64, R0
    SUBS $8, R1
    BGE  sub_neon_loop8

sub_neon_tail:
    // R1 is the number of elements left minus 8, so its low three bits count them. The tails
    // of four and two are out of line, which saves short calls taken branches.
    TBNZ $2, R1, sub_neon_tail4
    TBNZ $1, R1, sub_neon_tail2

sub_neon_tail1:
    TBZ  $0, R1, sub_neon_done
    FMOVD (R2), F0
    FMOVD (R3), F4
    WORD $0x0EA4D400             // FSUB V0.2S, V0.2S, V4.2S
    FMOVD F0, (R0)

sub_neon_done:
    RET

sub_neon_tail4:
    FLDPQ.P 32(R2), (F0, F1)
    FLDPQ.P 32(R3), (F4, F5)
    WORD $0x4EA4D400             // FSUB V0.4S, V0.4S, V4.4S
    WORD $0x4EA5D421             // FSUB V1.4S, V1.4S, V5.4S
    FSTPQ.P (F0, F1), 32(R0)
    TBNZ $1, R1, sub_neon_tail2
    TBNZ $0, R1, sub_neon_tail1
    RET

sub_neon_tail2:
    FMOVQ.P 16(R2), F0
    FMOVQ.P 16(R3), F4
    WORD $0x4EA4D400             // FSUB V0.4S, V0.4S, V4.4S
    FMOVQ.P F0, 16(R0)
    TBNZ $0, R1, sub_neon_tail1
    RET

// ============================================================================
// ABS - COMPLEX MAGNITUDE: |a + bi| = sqrt(a^2 + b^2)
// ============================================================================

// func absNEON(dst []float32, a []complex64)
TEXT ·absNEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R1
    MOVD a_base+24(FP), R2

    CBZ  R1, abs_neon_done

    CMP  $4, R1
    BLT  abs_neon_tail

abs_neon_loop4:
    // Load 4 complex64
    VLD1.P 16(R2), [V0.S4]
    VLD1.P 16(R2), [V1.S4]

    // Deinterleave: V4=[r0,r1,r2,r3], V5=[i0,i1,i2,i3]
    WORD $0x4E811804             // UZP1 V4.4S, V0.4S, V1.4S
    WORD $0x4E815805             // UZP2 V5.4S, V0.4S, V1.4S

    // V6 = r^2
    WORD $0x6E24DC86             // FMUL V6.4S, V4.4S, V4.4S
    // V7 = i^2
    WORD $0x6E25DCA7             // FMUL V7.4S, V5.4S, V5.4S
    // V8 = r^2 + i^2
    WORD $0x4E27D4C8             // FADD V8.4S, V6.4S, V7.4S

    // V8 = sqrt(V8) using FSQRT.4S
    WORD $0x6EA1F908             // FSQRT V8.4S, V8.4S

    // Store 4 float32 results
    VST1.P [V8.S4], 16(R0)

    SUB  $4, R1
    CMP  $4, R1
    BGE  abs_neon_loop4

    CBZ  R1, abs_neon_done

abs_neon_tail:
    FMOVS (R2), F0               // r
    FMOVS 4(R2), F1              // i

    FMULS F0, F0, F2             // r^2
    FMULS F1, F1, F3             // i^2
    FADDS F2, F3, F4             // r^2 + i^2
    FSQRTS F4, F5                // sqrt

    FMOVS F5, (R0)

    ADD  $8, R2
    ADD  $4, R0
    SUB  $1, R1
    CBNZ R1, abs_neon_tail

abs_neon_done:
    RET

// ============================================================================
// ABSSQ - MAGNITUDE SQUARED: |a + bi|^2 = a^2 + b^2
// ============================================================================

// func absSqNEON(dst []float32, a []complex64)
// FADDP adds the squares of the two parts of each element.
TEXT ·absSqNEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R1
    MOVD a_base+24(FP), R2

    SUBS $8, R1
    BLT  abssq_neon_tail

abssq_neon_loop8:
    FLDPQ (R2), (F0, F1)
    FLDPQ 32(R2), (F2, F3)
    ADD  $64, R2
    WORD $0x6E20DC00             // FMUL V0.4S, V0.4S, V0.4S
    WORD $0x6E21DC21             // FMUL V1.4S, V1.4S, V1.4S
    WORD $0x6E22DC42             // FMUL V2.4S, V2.4S, V2.4S
    WORD $0x6E23DC63             // FMUL V3.4S, V3.4S, V3.4S
    WORD $0x6E21D404             // FADDP V4.4S, V0.4S, V1.4S
    WORD $0x6E23D445             // FADDP V5.4S, V2.4S, V3.4S
    FSTPQ.P (F4, F5), 32(R0)
    SUBS $8, R1
    BGE  abssq_neon_loop8

abssq_neon_tail:
    // R1 is the number of elements left minus 8, so its low three bits count them. The tails
    // of four and two are out of line, which saves short calls taken branches.
    TBNZ $2, R1, abssq_neon_tail4
    TBNZ $1, R1, abssq_neon_tail2

abssq_neon_tail1:
    TBZ  $0, R1, abssq_neon_done
    FMOVD (R2), F0
    WORD $0x2E20DC00             // FMUL V0.2S, V0.2S, V0.2S
    WORD $0x7E30D800             // FADDP S0, V0.2S
    FMOVS F0, (R0)

abssq_neon_done:
    RET

abssq_neon_tail4:
    FLDPQ.P 32(R2), (F0, F1)
    WORD $0x6E20DC00             // FMUL V0.4S, V0.4S, V0.4S
    WORD $0x6E21DC21             // FMUL V1.4S, V1.4S, V1.4S
    WORD $0x6E21D404             // FADDP V4.4S, V0.4S, V1.4S
    FMOVQ.P F4, 16(R0)
    TBNZ $1, R1, abssq_neon_tail2
    TBNZ $0, R1, abssq_neon_tail1
    RET

abssq_neon_tail2:
    FMOVQ.P 16(R2), F0
    WORD $0x6E20DC00             // FMUL V0.4S, V0.4S, V0.4S
    WORD $0x6E20D404             // FADDP V4.4S, V0.4S, V0.4S
    FMOVD.P F4, 8(R0)
    TBNZ $0, R1, abssq_neon_tail1
    RET

// ============================================================================
// CONJ - COMPLEX CONJUGATE: conj(a + bi) = a - bi
// ============================================================================

// func conjNEON(dst, a []complex64)
// Flips the sign bit of the imaginary parts, a NaN included.
TEXT ·conjNEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R1
    MOVD a_base+24(FP), R2

    MOVD $0x8000000000000000, R3
    VDUP R3, V31.D2              // [0, sign bit, 0, sign bit]

    SUBS $8, R1
    BLT  conj_neon_tail

conj_neon_loop8:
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
    SUBS $8, R1
    BGE  conj_neon_loop8

conj_neon_tail:
    // R1 is the number of elements left minus 8, so its low three bits count them. The tails
    // of four and two are out of line, which saves short calls taken branches.
    TBNZ $2, R1, conj_neon_tail4
    TBNZ $1, R1, conj_neon_tail2

conj_neon_tail1:
    TBZ  $0, R1, conj_neon_done
    FMOVD (R2), F0
    VEOR V31.B16, V0.B16, V0.B16
    FMOVD F0, (R0)

conj_neon_done:
    RET

conj_neon_tail4:
    FLDPQ.P 32(R2), (F0, F1)
    VEOR V31.B16, V0.B16, V0.B16
    VEOR V31.B16, V1.B16, V1.B16
    FSTPQ.P (F0, F1), 32(R0)
    TBNZ $1, R1, conj_neon_tail2
    TBNZ $0, R1, conj_neon_tail1
    RET

conj_neon_tail2:
    FMOVQ.P 16(R2), F0
    VEOR V31.B16, V0.B16, V0.B16
    FMOVQ.P F0, 16(R0)
    TBNZ $0, R1, conj_neon_tail1
    RET

// ============================================================================
// FROMREAL - CONVERT REAL TO COMPLEX: complex(x, 0)
// ============================================================================

// func fromRealNEON(dst []complex64, src []float32)
TEXT ·fromRealNEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R1
    MOVD src_base+24(FP), R2

    CBZ  R1, fromreal_neon_done

    CMP  $4, R1
    BLT  fromreal_neon_tail

    // Zero register for interleaving
    VEOR V15.B16, V15.B16, V15.B16

fromreal_neon_loop4:
    // Load 4 float32: V0=[r0,r1,r2,r3]
    VLD1.P 16(R2), [V0.S4]

    // Interleave with zeros: V1=[r0,0,r1,0], V2=[r2,0,r3,0]
    // ZIP1 V1.4S, V0.4S, V15.4S
    WORD $0x4E8F3801             // ZIP1 V1.4S, V0.4S, V15.4S
    // ZIP2 V2.4S, V0.4S, V15.4S
    WORD $0x4E8F7802             // ZIP2 V2.4S, V0.4S, V15.4S

    // Store 4 complex64 = 32 bytes
    VST1.P [V1.S4], 16(R0)
    VST1.P [V2.S4], 16(R0)

    SUB  $4, R1
    CMP  $4, R1
    BGE  fromreal_neon_loop4

    CBZ  R1, fromreal_neon_done

fromreal_neon_tail:
    FMOVS (R2), F0               // r
    FMOVS ZR, F1                 // 0

    FMOVS F0, (R0)
    FMOVS F1, 4(R0)

    ADD  $4, R2
    ADD  $8, R0
    SUB  $1, R1
    CBNZ R1, fromreal_neon_tail

fromreal_neon_done:
    RET

// ============================================================================
// DOT PRODUCT REDUCTIONS
// sum(a[i]*b[i]) and sum(a[i]*conj(b[i])). Each reuses the mul/mulConj product
// above but accumulates the real and imaginary result lanes into V14/V15 and
// horizontally reduces with FADDP at the end. Accumulation is in float32 to
// match dotProductGo / dotProductConjGo.
// FADD  Vd.4S, Vn.4S, Vm.4S: 0x4E20D400 | (Vm << 16) | (Vn << 5) | Vd
// FADDP Vd.4S, Vn.4S, Vm.4S: 0x6E20D400 | (Vm << 16) | (Vn << 5) | Vd
// FADDP Sd, Vn.2S:           0x7E30D800 | (Vn << 5) | Vd
// ============================================================================

// func dotProductNEON(a, b []complex64) complex64
TEXT ·dotProductNEON(SB), NOSPLIT, $0-56
    MOVD a_base+0(FP), R0
    MOVD a_len+8(FP), R1
    MOVD b_base+24(FP), R2

    VEOR V14.B16, V14.B16, V14.B16   // accRe
    VEOR V15.B16, V15.B16, V15.B16   // accIm

    SUBS $4, R1
    BLT  dp_neon_tail                 // the sums are zero, nothing to reduce

dp_neon_loop4:
    VLD2.P 32(R0), [V4.S4, V5.S4]    // [ar0, ar1, ar2, ar3], [ai0, ai1, ai2, ai3]
    VLD2.P 32(R2), [V6.S4, V7.S4]    // [br0, br1, br2, br3], [bi0, bi1, bi2, bi3]
    WORD $0x6E26DC88             // FMUL V8.4S, V4.4S, V6.4S
    WORD $0x6E27DCA9             // FMUL V9.4S, V5.4S, V7.4S
    WORD $0x6E27DC8A             // FMUL V10.4S, V4.4S, V7.4S
    WORD $0x6E26DCAB             // FMUL V11.4S, V5.4S, V6.4S
    WORD $0x4EA9D50C             // FSUB V12.4S, V8.4S, V9.4S
    WORD $0x4E2BD54D             // FADD V13.4S, V10.4S, V11.4S
    WORD $0x4E2CD5CE             // FADD V14.4S, V14.4S, V12.4S
    WORD $0x4E2DD5EF             // FADD V15.4S, V15.4S, V13.4S
    SUBS $4, R1
    BGE  dp_neon_loop4

    WORD $0x6E2ED5CE             // FADDP V14.4S, V14.4S, V14.4S
    WORD $0x7E30D9CE             // FADDP S14, V14.2S
    WORD $0x6E2FD5EF             // FADDP V15.4S, V15.4S, V15.4S
    WORD $0x7E30D9EF             // FADDP S15, V15.2S

dp_neon_tail:
    ADDS $4, R1                  // 0 to 3 elements left
    BEQ  dp_neon_done

dp_neon_tail1:
    FLDPS.P 8(R0), (F0, F1)      // ar, ai
    FLDPS.P 8(R2), (F2, F3)      // br, bi
    FMULS F0, F2, F4             // ar * br
    FMULS F1, F3, F5             // ai * bi
    FMULS F0, F3, F6             // ar * bi
    FMULS F1, F2, F7             // ai * br
    FSUBS F5, F4, F4             // ar*br - ai*bi
    FADDS F6, F7, F5             // ar*bi + ai*br
    FADDS F4, F14, F14           // sumRe += real
    FADDS F5, F15, F15           // sumIm += imag
    SUBS $1, R1
    BNE  dp_neon_tail1

dp_neon_done:
    FMOVS F14, ret_real+48(FP)
    FMOVS F15, ret_imag+52(FP)
    RET

// func dotProductConjNEON(a, b []complex64) complex64
// a*conj(b) = (ar*br + ai*bi) + (ai*br - ar*bi)i
TEXT ·dotProductConjNEON(SB), NOSPLIT, $0-56
    MOVD a_base+0(FP), R0
    MOVD a_len+8(FP), R1
    MOVD b_base+24(FP), R2

    VEOR V14.B16, V14.B16, V14.B16   // accRe
    VEOR V15.B16, V15.B16, V15.B16   // accIm

    SUBS $4, R1
    BLT  dpc_neon_tail                 // the sums are zero, nothing to reduce

dpc_neon_loop4:
    VLD2.P 32(R0), [V4.S4, V5.S4]    // [ar0, ar1, ar2, ar3], [ai0, ai1, ai2, ai3]
    VLD2.P 32(R2), [V6.S4, V7.S4]    // [br0, br1, br2, br3], [bi0, bi1, bi2, bi3]
    WORD $0x6E26DC88             // FMUL V8.4S, V4.4S, V6.4S
    WORD $0x6E27DCA9             // FMUL V9.4S, V5.4S, V7.4S
    WORD $0x6E26DCAA             // FMUL V10.4S, V5.4S, V6.4S
    WORD $0x6E27DC8B             // FMUL V11.4S, V4.4S, V7.4S
    WORD $0x4E29D50C             // FADD V12.4S, V8.4S, V9.4S
    WORD $0x4EABD54D             // FSUB V13.4S, V10.4S, V11.4S
    WORD $0x4E2CD5CE             // FADD V14.4S, V14.4S, V12.4S
    WORD $0x4E2DD5EF             // FADD V15.4S, V15.4S, V13.4S
    SUBS $4, R1
    BGE  dpc_neon_loop4

    WORD $0x6E2ED5CE             // FADDP V14.4S, V14.4S, V14.4S
    WORD $0x7E30D9CE             // FADDP S14, V14.2S
    WORD $0x6E2FD5EF             // FADDP V15.4S, V15.4S, V15.4S
    WORD $0x7E30D9EF             // FADDP S15, V15.2S

dpc_neon_tail:
    ADDS $4, R1                  // 0 to 3 elements left
    BEQ  dpc_neon_done

dpc_neon_tail1:
    FLDPS.P 8(R0), (F0, F1)      // ar, ai
    FLDPS.P 8(R2), (F2, F3)      // br, bi
    FMULS F0, F2, F4             // ar * br
    FMULS F1, F3, F5             // ai * bi
    FMULS F1, F2, F6             // ai * br
    FMULS F0, F3, F7             // ar * bi
    FADDS F4, F5, F4             // ar*br + ai*bi
    FSUBS F7, F6, F5             // ai*br - ar*bi
    FADDS F4, F14, F14           // sumRe += real
    FADDS F5, F15, F15           // sumIm += imag
    SUBS $1, R1
    BNE  dpc_neon_tail1

dpc_neon_done:
    FMOVS F14, ret_real+48(FP)
    FMOVS F15, ret_imag+52(FP)
    RET
