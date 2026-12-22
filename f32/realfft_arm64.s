#include "textflag.h"

// Kernels of RealFFT. See realfft.go for the operation order, which is part of the API:
// no instruction may be fused, dropped or reordered in a way that changes a rounding.
//
// Between the passes the complex points lie in blocks of four real parts and four
// imaginary parts. The last pass writes real and imaginary parts to separate arrays,
// which the split step reads at any offset. The Go 1.26 assembler has no mnemonic for
// FADD, FSUB and FMUL on vectors, so those are WORDs and the arithmetic macros work on
// fixed registers.

// DFT4E: DFT4 of (V0,V1) (V4,V5) (V8,V9) (V12,V13) -> (V8,V9) (V12,V13) (V16,V17) (V0,V1); clobbers V4, V5, V18, V19.
#define DFT4E() \
    WORD $0x4E28D410 \ // FADD V16.4S, V0.4S, V8.4S
    WORD $0x4EA8D400 \ // FSUB V0.4S, V0.4S, V8.4S
    WORD $0x4E29D431 \ // FADD V17.4S, V1.4S, V9.4S
    WORD $0x4EA9D421 \ // FSUB V1.4S, V1.4S, V9.4S
    WORD $0x4E2CD492 \ // FADD V18.4S, V4.4S, V12.4S
    WORD $0x4EACD484 \ // FSUB V4.4S, V4.4S, V12.4S
    WORD $0x4E2DD4B3 \ // FADD V19.4S, V5.4S, V13.4S
    WORD $0x4EADD4A5 \ // FSUB V5.4S, V5.4S, V13.4S
    WORD $0x4E32D608 \ // FADD V8.4S, V16.4S, V18.4S
    WORD $0x4E33D629 \ // FADD V9.4S, V17.4S, V19.4S
    WORD $0x4EB2D610 \ // FSUB V16.4S, V16.4S, V18.4S
    WORD $0x4EB3D631 \ // FSUB V17.4S, V17.4S, V19.4S
    WORD $0x4E25D40C \ // FADD V12.4S, V0.4S, V5.4S
    WORD $0x4EA4D42D \ // FSUB V13.4S, V1.4S, V4.4S
    WORD $0x4EA5D400 \ // FSUB V0.4S, V0.4S, V5.4S
    WORD $0x4E24D421 // FADD V1.4S, V1.4S, V4.4S

// DFT8: x[j] = (V2j,V2j+1) -> y0=(V4,V5) y1=(V10,V11) y2=(V14,V15) y3=(V18,V19) y4=(V8,V9) y5=(V12,V13) y6=(V16,V17) y7=(V0,V1); V31 = sqrt(1/2).
#define DFT8() \
    DFT4E() \
    WORD $0x4E2AD454 \ // FADD V20.4S, V2.4S, V10.4S
    WORD $0x4EAAD442 \ // FSUB V2.4S, V2.4S, V10.4S
    WORD $0x4E2BD475 \ // FADD V21.4S, V3.4S, V11.4S
    WORD $0x4EABD463 \ // FSUB V3.4S, V3.4S, V11.4S
    WORD $0x4E2ED4D6 \ // FADD V22.4S, V6.4S, V14.4S
    WORD $0x4EAED4C6 \ // FSUB V6.4S, V6.4S, V14.4S
    WORD $0x4E2FD4F7 \ // FADD V23.4S, V7.4S, V15.4S
    WORD $0x4EAFD4E7 \ // FSUB V7.4S, V7.4S, V15.4S
    WORD $0x4E36D68A \ // FADD V10.4S, V20.4S, V22.4S
    WORD $0x4E37D6AB \ // FADD V11.4S, V21.4S, V23.4S
    WORD $0x4EB6D694 \ // FSUB V20.4S, V20.4S, V22.4S
    WORD $0x4EB7D6B5 \ // FSUB V21.4S, V21.4S, V23.4S
    WORD $0x4E27D44E \ // FADD V14.4S, V2.4S, V7.4S
    WORD $0x4EA6D46F \ // FSUB V15.4S, V3.4S, V6.4S
    WORD $0x4EA7D442 \ // FSUB V2.4S, V2.4S, V7.4S
    WORD $0x4E26D463 \ // FADD V3.4S, V3.4S, V6.4S
    WORD $0x4E2FD5D6 \ // FADD V22.4S, V14.4S, V15.4S
    WORD $0x4EAED5F7 \ // FSUB V23.4S, V15.4S, V14.4S
    WORD $0x4EA2D466 \ // FSUB V6.4S, V3.4S, V2.4S
    WORD $0x4E23D447 \ // FADD V7.4S, V2.4S, V3.4S
    WORD $0x6E3FDED6 \ // FMUL V22.4S, V22.4S, V31.4S
    WORD $0x6E3FDEF7 \ // FMUL V23.4S, V23.4S, V31.4S
    WORD $0x6E3FDCC6 \ // FMUL V6.4S, V6.4S, V31.4S
    WORD $0x6E3FDCE7 \ // FMUL V7.4S, V7.4S, V31.4S
    WORD $0x4E2AD504 \ // FADD V4.4S, V8.4S, V10.4S
    WORD $0x4E2BD525 \ // FADD V5.4S, V9.4S, V11.4S
    WORD $0x4EAAD508 \ // FSUB V8.4S, V8.4S, V10.4S
    WORD $0x4EABD529 \ // FSUB V9.4S, V9.4S, V11.4S
    WORD $0x4E36D58A \ // FADD V10.4S, V12.4S, V22.4S
    WORD $0x4E37D5AB \ // FADD V11.4S, V13.4S, V23.4S
    WORD $0x4EB6D58C \ // FSUB V12.4S, V12.4S, V22.4S
    WORD $0x4EB7D5AD \ // FSUB V13.4S, V13.4S, V23.4S
    WORD $0x4E35D60E \ // FADD V14.4S, V16.4S, V21.4S
    WORD $0x4EB4D62F \ // FSUB V15.4S, V17.4S, V20.4S
    WORD $0x4EB5D610 \ // FSUB V16.4S, V16.4S, V21.4S
    WORD $0x4E34D631 \ // FADD V17.4S, V17.4S, V20.4S
    WORD $0x4E26D412 \ // FADD V18.4S, V0.4S, V6.4S
    WORD $0x4EA7D433 \ // FSUB V19.4S, V1.4S, V7.4S
    WORD $0x4EA6D400 \ // FSUB V0.4S, V0.4S, V6.4S
    WORD $0x4E27D421 // FADD V1.4S, V1.4S, V7.4S

// TWIDDLE: y1..y7 *= the seven vector pairs at R5; clobbers V2, V3, V6, V7, V20-V30.
#define TWIDDLE() \
    VLD1.P 64(R5), [V20.S4, V21.S4, V22.S4, V23.S4] \
    VLD1.P 64(R5), [V24.S4, V25.S4, V26.S4, V27.S4] \
    WORD $0x6E35DD42 \ // FMUL V2.4S, V10.4S, V21.4S
    WORD $0x6E37DDC6 \ // FMUL V6.4S, V14.4S, V23.4S
    WORD $0x6E35DD63 \ // FMUL V3.4S, V11.4S, V21.4S
    WORD $0x6E37DDE7 \ // FMUL V7.4S, V15.4S, V23.4S
    WORD $0x6E34DD4A \ // FMUL V10.4S, V10.4S, V20.4S
    WORD $0x6E36DDCE \ // FMUL V14.4S, V14.4S, V22.4S
    WORD $0x6E34DD6B \ // FMUL V11.4S, V11.4S, V20.4S
    WORD $0x6E36DDEF \ // FMUL V15.4S, V15.4S, V22.4S
    WORD $0x4EA3D54A \ // FSUB V10.4S, V10.4S, V3.4S
    WORD $0x4EA7D5CE \ // FSUB V14.4S, V14.4S, V7.4S
    WORD $0x4E22D56B \ // FADD V11.4S, V11.4S, V2.4S
    WORD $0x4E26D5EF \ // FADD V15.4S, V15.4S, V6.4S
    WORD $0x6E39DE5C \ // FMUL V28.4S, V18.4S, V25.4S
    WORD $0x6E3BDD1E \ // FMUL V30.4S, V8.4S, V27.4S
    WORD $0x6E39DE7D \ // FMUL V29.4S, V19.4S, V25.4S
    WORD $0x6E3BDD22 \ // FMUL V2.4S, V9.4S, V27.4S
    WORD $0x6E38DE52 \ // FMUL V18.4S, V18.4S, V24.4S
    WORD $0x6E3ADD08 \ // FMUL V8.4S, V8.4S, V26.4S
    WORD $0x6E38DE73 \ // FMUL V19.4S, V19.4S, V24.4S
    WORD $0x6E3ADD29 \ // FMUL V9.4S, V9.4S, V26.4S
    WORD $0x4EBDD652 \ // FSUB V18.4S, V18.4S, V29.4S
    WORD $0x4EA2D508 \ // FSUB V8.4S, V8.4S, V2.4S
    WORD $0x4E3CD673 \ // FADD V19.4S, V19.4S, V28.4S
    WORD $0x4E3ED529 \ // FADD V9.4S, V9.4S, V30.4S
    VLD1.P 64(R5), [V20.S4, V21.S4, V22.S4, V23.S4] \
    VLD1.P 32(R5), [V24.S4, V25.S4] \
    WORD $0x6E35DD82 \ // FMUL V2.4S, V12.4S, V21.4S
    WORD $0x6E37DE06 \ // FMUL V6.4S, V16.4S, V23.4S
    WORD $0x6E35DDA3 \ // FMUL V3.4S, V13.4S, V21.4S
    WORD $0x6E37DE27 \ // FMUL V7.4S, V17.4S, V23.4S
    WORD $0x6E34DD8C \ // FMUL V12.4S, V12.4S, V20.4S
    WORD $0x6E36DE10 \ // FMUL V16.4S, V16.4S, V22.4S
    WORD $0x6E34DDAD \ // FMUL V13.4S, V13.4S, V20.4S
    WORD $0x6E36DE31 \ // FMUL V17.4S, V17.4S, V22.4S
    WORD $0x4EA3D58C \ // FSUB V12.4S, V12.4S, V3.4S
    WORD $0x4EA7D610 \ // FSUB V16.4S, V16.4S, V7.4S
    WORD $0x4E22D5AD \ // FADD V13.4S, V13.4S, V2.4S
    WORD $0x4E26D631 \ // FADD V17.4S, V17.4S, V6.4S
    WORD $0x6E39DC1C \ // FMUL V28.4S, V0.4S, V25.4S
    WORD $0x6E39DC3D \ // FMUL V29.4S, V1.4S, V25.4S
    WORD $0x6E38DC00 \ // FMUL V0.4S, V0.4S, V24.4S
    WORD $0x6E38DC21 \ // FMUL V1.4S, V1.4S, V24.4S
    WORD $0x4EBDD400 \ // FSUB V0.4S, V0.4S, V29.4S
    WORD $0x4E3CD421 // FADD V1.4S, V1.4S, V28.4S

// WINLOAD: four points from src (R1) times window (R2), separated into re and im. Both
// pointers step by R7. Clobbers V20-V23.
#define WINLOAD(re, im) \
    VLD1.P (R1)(R7), [V20.S4, V21.S4] \
    VLD1.P (R2)(R7), [V22.S4, V23.S4] \
    WORD $0x6E36DE94 \ // FMUL V20.4S, V20.4S, V22.4S
    WORD $0x6E37DEB5 \ // FMUL V21.4S, V21.4S, V23.4S
    VUZP1 V21.S4, V20.S4, re.S4 \
    VUZP2 V21.S4, V20.S4, im.S4

// TRANS4: transposes four vectors in place. Clobbers V2, V3, V6, V7.
#define TRANS4(r0, r1, r2, r3) \
    VZIP1 r1.S4, r0.S4, V2.S4 \
    VZIP2 r1.S4, r0.S4, V3.S4 \
    VZIP1 r3.S4, r2.S4, V6.S4 \
    VZIP2 r3.S4, r2.S4, V7.S4 \
    VZIP1 V6.D2, V2.D2, r0.D2 \
    VZIP2 V6.D2, V2.D2, r1.D2 \
    VZIP1 V7.D2, V3.D2, r2.D2 \
    VZIP2 V7.D2, V3.D2, r3.D2

// LOAD8: the eight points of a butterfly, R7 bytes apart, then R1 to the next block.
#define LOAD8() \
    VLD1.P (R1)(R7), [V0.S4, V1.S4] \
    VLD1.P (R1)(R7), [V2.S4, V3.S4] \
    VLD1.P (R1)(R7), [V4.S4, V5.S4] \
    VLD1.P (R1)(R7), [V6.S4, V7.S4] \
    VLD1.P (R1)(R7), [V8.S4, V9.S4] \
    VLD1.P (R1)(R7), [V10.S4, V11.S4] \
    VLD1.P (R1)(R7), [V12.S4, V13.S4] \
    VLD1.P (R1)(R7), [V14.S4, V15.S4] \
    SUB R8, R1

#define SQRTHALF() \
    MOVD $0x3F3504F3, R9 \
    VDUP R9, V31.S4

// func realFFTFirstNEON(out, src, window, tw *float32, l int)
TEXT ·realFFTFirstNEON(SB), NOSPLIT, $0-40
    MOVD out+0(FP), R0
    MOVD src+8(FP), R1
    MOVD window+16(FP), R2
    MOVD tw+24(FP), R5
    MOVD l+32(FP), R4
    LSL  $3, R4, R7          // stride of the eight inputs, bytes
    LSL  $6, R4, R8
    SUB  $32, R8             // rewind after eight loads, less one block
    SQRTHALF()
loop:
    WINLOAD(V0, V1)
    WINLOAD(V2, V3)
    WINLOAD(V4, V5)
    WINLOAD(V6, V7)
    WINLOAD(V8, V9)
    WINLOAD(V10, V11)
    WINLOAD(V12, V13)
    WINLOAD(V14, V15)
    SUB R8, R1
    SUB R8, R2
    DFT8()
    TWIDDLE()
    TRANS4(V4, V10, V14, V18)
    TRANS4(V5, V11, V15, V19)
    TRANS4(V8, V12, V16, V0)
    TRANS4(V9, V13, V17, V1)
    FSTPQ (F4, F5), 0(R0)
    FSTPQ (F8, F9), 32(R0)
    FSTPQ (F10, F11), 64(R0)
    FSTPQ (F12, F13), 96(R0)
    FSTPQ (F14, F15), 128(R0)
    FSTPQ (F16, F17), 160(R0)
    FSTPQ (F18, F19), 192(R0)
    FSTPQ (F0, F1), 224(R0)
    ADD $256, R0
    SUBS $4, R4
    BNE loop
    RET

// func realFFTPassNEON(out, in, tw *float32, s, l int)
TEXT ·realFFTPassNEON(SB), NOSPLIT, $0-40
    MOVD out+0(FP), R0
    MOVD in+8(FP), R1
    MOVD tw+16(FP), R2
    MOVD s+24(FP), R3
    MOVD l+32(FP), R4
    LSL  $3, R3, R6          // output stride, bytes
    MUL  R4, R6, R7          // input stride, bytes
    LSL  $3, R7, R8
    SUB  $32, R8
    LSL  $3, R6, R10
    SUB  $32, R10            // rewind after eight stores, less one block
    SUB  R6, R10, R11
    ADD  $32, R11            // 7 output strides
    SQRTHALF()
outer:
    MOVD R3, R12
inner:
    MOVD R2, R5
    LOAD8()
    DFT8()
    TWIDDLE()
    VST1.P [V4.S4, V5.S4], (R0)(R6)
    VST1.P [V10.S4, V11.S4], (R0)(R6)
    VST1.P [V14.S4, V15.S4], (R0)(R6)
    VST1.P [V18.S4, V19.S4], (R0)(R6)
    VST1.P [V8.S4, V9.S4], (R0)(R6)
    VST1.P [V12.S4, V13.S4], (R0)(R6)
    VST1.P [V16.S4, V17.S4], (R0)(R6)
    VST1.P [V0.S4, V1.S4], (R0)(R6)
    SUB  R10, R0
    SUBS $4, R12
    BNE  inner
    MOVD R5, R2
    ADD  R11, R0
    SUBS $1, R4
    BNE  outer
    RET

// func realFFTLast8NEON(outRe, outIm, in *float32, s int)
TEXT ·realFFTLast8NEON(SB), NOSPLIT, $0-32
    MOVD outRe+0(FP), R0
    MOVD outIm+8(FP), R2
    MOVD in+16(FP), R1
    MOVD s+24(FP), R3
    LSL  $3, R3, R7
    LSL  $6, R3, R8
    SUB  $32, R8
    LSL  $2, R3, R6
    LSL  $5, R3, R10
    SUB  $16, R10
    SQRTHALF()
loop:
    LOAD8()
    DFT8()
    VST1.P [V4.S4], (R0)(R6)
    VST1.P [V5.S4], (R2)(R6)
    VST1.P [V10.S4], (R0)(R6)
    VST1.P [V11.S4], (R2)(R6)
    VST1.P [V14.S4], (R0)(R6)
    VST1.P [V15.S4], (R2)(R6)
    VST1.P [V18.S4], (R0)(R6)
    VST1.P [V19.S4], (R2)(R6)
    VST1.P [V8.S4], (R0)(R6)
    VST1.P [V9.S4], (R2)(R6)
    VST1.P [V12.S4], (R0)(R6)
    VST1.P [V13.S4], (R2)(R6)
    VST1.P [V16.S4], (R0)(R6)
    VST1.P [V17.S4], (R2)(R6)
    VST1.P [V0.S4], (R0)(R6)
    VST1.P [V1.S4], (R2)(R6)
    SUB  R10, R0
    SUB  R10, R2
    SUBS $4, R3
    BNE  loop
    RET

// func realFFTLast4NEON(outRe, outIm, in *float32, s int)
TEXT ·realFFTLast4NEON(SB), NOSPLIT, $0-32
    MOVD outRe+0(FP), R0
    MOVD outIm+8(FP), R2
    MOVD in+16(FP), R1
    MOVD s+24(FP), R3
    LSL  $3, R3, R7
    LSL  $5, R3, R8
    SUB  $32, R8
    LSL  $2, R3, R6
    LSL  $4, R3, R10
    SUB  $16, R10
loop:
    VLD1.P (R1)(R7), [V0.S4, V1.S4]
    VLD1.P (R1)(R7), [V4.S4, V5.S4]
    VLD1.P (R1)(R7), [V8.S4, V9.S4]
    VLD1.P (R1)(R7), [V12.S4, V13.S4]
    SUB  R8, R1
    DFT4E()
    VST1.P [V8.S4], (R0)(R6)
    VST1.P [V9.S4], (R2)(R6)
    VST1.P [V12.S4], (R0)(R6)
    VST1.P [V13.S4], (R2)(R6)
    VST1.P [V16.S4], (R0)(R6)
    VST1.P [V17.S4], (R2)(R6)
    VST1.P [V0.S4], (R0)(R6)
    VST1.P [V1.S4], (R2)(R6)
    SUB  R10, R0
    SUB  R10, R2
    SUBS $4, R3
    BNE  loop
    RET

// func realFFTLast2NEON(outRe, outIm, in *float32, s int)
TEXT ·realFFTLast2NEON(SB), NOSPLIT, $0-32
    MOVD outRe+0(FP), R0
    MOVD outIm+8(FP), R2
    MOVD in+16(FP), R1
    MOVD s+24(FP), R3
    ADD  R3<<3, R1, R5
    ADD  R3<<2, R0, R6
    ADD  R3<<2, R2, R7
loop:
    VLD1.P 32(R1), [V0.S4, V1.S4]
    VLD1.P 32(R5), [V2.S4, V3.S4]
    WORD $0x4E22D404 // FADD V4.4S, V0.4S, V2.4S
    WORD $0x4E23D425 // FADD V5.4S, V1.4S, V3.4S
    WORD $0x4EA2D400 // FSUB V0.4S, V0.4S, V2.4S
    WORD $0x4EA3D421 // FSUB V1.4S, V1.4S, V3.4S
    VST1.P [V4.S4], 16(R0)
    VST1.P [V5.S4], 16(R2)
    VST1.P [V0.S4], 16(R6)
    VST1.P [V1.S4], 16(R7)
    SUBS $4, R3
    BNE  loop
    RET

DATA realFFTReverse<>+0(SB)/8, $0x0B0A09080F0E0D0C
DATA realFFTReverse<>+8(SB)/8, $0x0302010007060504
GLOBL realFFTReverse<>(SB), RODATA|NOPTR, $16

// func realFFTSplitNEON(re, im, zRe, zIm, tw *float32, c int)
TEXT ·realFFTSplitNEON(SB), NOSPLIT, $0-48
    MOVD re+0(FP), R0
    MOVD im+8(FP), R1
    MOVD zRe+16(FP), R2
    MOVD zIm+24(FP), R3
    MOVD tw+32(FP), R4
    MOVD c+40(FP), R5
    SUB  $3, R5, R6
    ADD  R6<<2, R0, R7       // re, im, zRe, zIm from bin c-3 down
    ADD  R6<<2, R1, R8
    ADD  R6<<2, R2, R9
    ADD  R6<<2, R3, R10
    MOVD $-16, R11
    MOVD $realFFTReverse<>(SB), R12
    VLD1 (R12), [V30.B16]
    FMOVS $0.5, F31
    VDUP V31.S[0], V31.S4
loop:
    VLD1.P 16(R2), [V0.S4]
    VLD1.P 16(R3), [V1.S4]
    VLD1.P (R9)(R11), [V2.S4]
    VLD1.P (R10)(R11), [V3.S4]
    VLD1.P 32(R4), [V16.S4, V17.S4]
    VTBL V30.B16, [V2.B16], V2.B16
    VTBL V30.B16, [V3.B16], V3.B16
    WORD $0x4E22D404 // FADD V4.4S, V0.4S, V2.4S
    WORD $0x4EA3D425 // FSUB V5.4S, V1.4S, V3.4S
    WORD $0x4E23D426 // FADD V6.4S, V1.4S, V3.4S
    WORD $0x4EA0D447 // FSUB V7.4S, V2.4S, V0.4S
    WORD $0x6E30DCD2 // FMUL V18.4S, V6.4S, V16.4S
    WORD $0x6E31DCF3 // FMUL V19.4S, V7.4S, V17.4S
    WORD $0x6E31DCD4 // FMUL V20.4S, V6.4S, V17.4S
    WORD $0x6E30DCF5 // FMUL V21.4S, V7.4S, V16.4S
    WORD $0x4EB3D652 // FSUB V18.4S, V18.4S, V19.4S
    WORD $0x4E35D694 // FADD V20.4S, V20.4S, V21.4S
    WORD $0x4E32D480 // FADD V0.4S, V4.4S, V18.4S
    WORD $0x4E34D4A1 // FADD V1.4S, V5.4S, V20.4S
    WORD $0x4EB2D482 // FSUB V2.4S, V4.4S, V18.4S
    WORD $0x4EA5D683 // FSUB V3.4S, V20.4S, V5.4S
    WORD $0x6E3FDC00 // FMUL V0.4S, V0.4S, V31.4S
    WORD $0x6E3FDC21 // FMUL V1.4S, V1.4S, V31.4S
    WORD $0x6E3FDC42 // FMUL V2.4S, V2.4S, V31.4S
    WORD $0x6E3FDC63 // FMUL V3.4S, V3.4S, V31.4S
    VTBL V30.B16, [V2.B16], V2.B16
    VTBL V30.B16, [V3.B16], V3.B16
    VST1.P [V0.S4], 16(R0)
    VST1.P [V1.S4], 16(R1)
    VST1.P [V2.S4], (R7)(R11)
    VST1.P [V3.S4], (R8)(R11)
    SUBS $8, R5
    BNE  loop
    RET
