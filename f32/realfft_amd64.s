#include "textflag.h"

// Kernels of RealFFT. See realfft.go for the operation order, which is part of the API:
// no instruction may be fused, dropped or reordered in a way that changes a rounding.
//
// Between the passes the complex points lie in blocks of one vector of real parts and
// one of imaginary parts (8 + 8 floats for AVX2, 4 + 4 for SSE2). The last pass writes
// real and imaginary parts to separate arrays, which the split step reads at any offset.
//
// All macros stand before the first TEXT: the source checks at the module root do not
// expand macros and would count a later #define as part of the TEXT above it. R12 is the
// 32- or 16-byte aligned spill area.

DATA realFFTSqrtHalf<>+0(SB)/8, $0x3f3504f33f3504f3
DATA realFFTSqrtHalf<>+8(SB)/8, $0x3f3504f33f3504f3
DATA realFFTSqrtHalf<>+16(SB)/8, $0x3f3504f33f3504f3
DATA realFFTSqrtHalf<>+24(SB)/8, $0x3f3504f33f3504f3
GLOBL realFFTSqrtHalf<>(SB), RODATA|NOPTR, $32
DATA realFFTHalf<>+0(SB)/8, $0x3f0000003f000000
DATA realFFTHalf<>+8(SB)/8, $0x3f0000003f000000
DATA realFFTHalf<>+16(SB)/8, $0x3f0000003f000000
DATA realFFTHalf<>+24(SB)/8, $0x3f0000003f000000
GLOBL realFFTHalf<>(SB), RODATA|NOPTR, $32
DATA realFFTReverse<>+0(SB)/8, $0x0000000600000007
DATA realFFTReverse<>+8(SB)/8, $0x0000000400000005
DATA realFFTReverse<>+16(SB)/8, $0x0000000200000003
DATA realFFTReverse<>+24(SB)/8, $0x0000000000000001
GLOBL realFFTReverse<>(SB), RODATA|NOPTR, $32

// DFT4: x0=(Y0,Y1) x1=(Y2,Y3) x2=(Y4,Y5) x3=(Y6,Y7) -> y0=(Y6,Y7) y1=(Y8,Y9) y2=(Y4,Y5) y3=(Y0,Y1); clobbers Y2, Y3.
#define DFT4() \
    VADDPS Y4, Y0, Y8 \
    VSUBPS Y4, Y0, Y0 \
    VADDPS Y5, Y1, Y9 \
    VSUBPS Y5, Y1, Y1 \
    VADDPS Y6, Y2, Y4 \
    VSUBPS Y6, Y2, Y2 \
    VADDPS Y7, Y3, Y5 \
    VSUBPS Y7, Y3, Y3 \
    VADDPS Y4, Y8, Y6 \
    VSUBPS Y4, Y8, Y4 \
    VADDPS Y5, Y9, Y7 \
    VSUBPS Y5, Y9, Y5 \
    VADDPS Y3, Y0, Y8 \
    VSUBPS Y3, Y0, Y0 \
    VSUBPS Y2, Y1, Y9 \
    VADDPS Y2, Y1, Y1

// ODD: DFT4 of the odd inputs. o0 to 0,32(R12), o2 to 64,96(R12), p = (Y10,Y11), r = (Y12,Y13).
#define ODD() \
    DFT4() \
    VMOVAPS Y6, 0(R12) \
    VMOVAPS Y7, 32(R12) \
    VMOVAPS Y4, 64(R12) \
    VMOVAPS Y5, 96(R12) \
    VADDPS Y9, Y8, Y10 \
    VSUBPS Y8, Y9, Y11 \
    VSUBPS Y0, Y1, Y12 \
    VADDPS Y1, Y0, Y13 \
    VMULPS realFFTSqrtHalf<>(SB), Y10, Y10 \
    VMULPS realFFTSqrtHalf<>(SB), Y11, Y11 \
    VMULPS realFFTSqrtHalf<>(SB), Y12, Y12 \
    VMULPS realFFTSqrtHalf<>(SB), Y13, Y13

// BUTTERFLY0..3 follow DFT4 of the even inputs, in this order. Each leaves y[q] and y[q+4].
// y0=(Y6,Y7) y4=(Y2,Y3)
#define BUTTERFLY0() \
    VSUBPS 0(R12), Y6, Y2 \
    VSUBPS 32(R12), Y7, Y3 \
    VADDPS 0(R12), Y6, Y6 \
    VADDPS 32(R12), Y7, Y7

// y1=(Y8,Y9) y5=(Y14,Y15), frees Y10, Y11
#define BUTTERFLY1() \
    VSUBPS Y10, Y8, Y14 \
    VSUBPS Y11, Y9, Y15 \
    VADDPS Y10, Y8, Y8 \
    VADDPS Y11, Y9, Y9

// y2=(Y4,Y5) y6=(Y10,Y11)
#define BUTTERFLY2() \
    VSUBPS 96(R12), Y4, Y10 \
    VADDPS 64(R12), Y5, Y11 \
    VADDPS 96(R12), Y4, Y4 \
    VSUBPS 64(R12), Y5, Y5

// y3=(Y0,Y1) y7=(Y6,Y7), frees Y12, Y13; y0 must be gone
#define BUTTERFLY3() \
    VSUBPS Y12, Y0, Y6 \
    VADDPS Y13, Y1, Y7 \
    VADDPS Y12, Y0, Y0 \
    VSUBPS Y13, Y1, Y1

// TW: (re, im) *= the twiddle vectors at off(CX) and off+32(CX).
#define TW(off, re, im, t0, t1) \
    VMULPS (off+32)(CX), re, t0 \
    VMULPS (off+32)(CX), im, t1 \
    VMULPS off(CX), re, re \
    VMULPS off(CX), im, im \
    VSUBPS t1, re, re \
    VADDPS t0, im, im

// WINLOAD: eight points from src (s0, s1) times window (w0, w1), separated into re and im in
// the lane order 0,1,4,5,2,3,6,7 (realFFTLaneOrder8). The product comes first, so the
// window needs no shuffle. Clobbers Y8.
#define WINLOAD(s0, s1, w0, w1, re, im) \
    VMOVUPS s0, re \
    VMOVUPS s1, Y8 \
    VMULPS w0, re, re \
    VMULPS w1, Y8, Y8 \
    VSHUFPS $0xDD, Y8, re, im \
    VSHUFPS $0x88, Y8, re, re

// TRANS4: stores the rows of four vectors (one component of y0..y3 or y4..y7) to the blocks
// of butterflies 0,1,4,5 (low halves) and 2,3,6,7 (high halves). x0, x1, x3, xt name the X
// halves of r0, r1, r3, t.
#define TRANS4(off, r0, r1, r2, r3, t, x0, x1, x3, xt) \
    VUNPCKLPS r1, r0, t \
    VUNPCKHPS r1, r0, r0 \
    VUNPCKLPS r3, r2, r1 \
    VUNPCKHPS r3, r2, r2 \
    VUNPCKLPD r1, t, r3 \
    VUNPCKHPD r1, t, t \
    VUNPCKLPD r2, r0, r1 \
    VUNPCKHPD r2, r0, r0 \
    VMOVUPS x3, off(DI) \
    VMOVUPS xt, (off+64)(DI) \
    VEXTRACTF128 $1, r3, (off+128)(DI) \
    VEXTRACTF128 $1, t, (off+192)(DI) \
    VMOVUPS x1, (off+256)(DI) \
    VMOVUPS x0, (off+320)(DI) \
    VEXTRACTF128 $1, r1, (off+384)(DI) \
    VEXTRACTF128 $1, r0, (off+448)(DI)

// The X macros are the same steps in two-operand SSE2. Memory operands of ADDPS, SUBPS and
// MULPS must be 16-byte aligned, so only R12 slots and the constants are used as such;
// everything reached through a slice is loaded with MOVUPS.
//
// DFT4X: x0=(X0,X1) x1=(X2,X3) x2=(X4,X5) x3=(X6,X7) -> y0=(X6,X7) y1=(X4,X5) y2=(X8,X9) y3=(X0,X1); clobbers X2, X3.
#define DFT4X() \
    MOVAPS X0, X8 \
    ADDPS X4, X8 \
    SUBPS X4, X0 \
    MOVAPS X1, X9 \
    ADDPS X5, X9 \
    SUBPS X5, X1 \
    MOVAPS X2, X4 \
    ADDPS X6, X4 \
    SUBPS X6, X2 \
    MOVAPS X3, X5 \
    ADDPS X7, X5 \
    SUBPS X7, X3 \
    MOVAPS X8, X6 \
    ADDPS X4, X6 \
    SUBPS X4, X8 \
    MOVAPS X9, X7 \
    ADDPS X5, X7 \
    SUBPS X5, X9 \
    MOVAPS X0, X4 \
    ADDPS X3, X4 \
    SUBPS X3, X0 \
    MOVAPS X1, X5 \
    SUBPS X2, X5 \
    ADDPS X2, X1

// ODDX: o0 to 0,16(R12), o2 to 32,48(R12), p = (X10,X11), r = (X12,X13).
#define ODDX() \
    DFT4X() \
    MOVAPS X6, 0(R12) \
    MOVAPS X7, 16(R12) \
    MOVAPS X8, 32(R12) \
    MOVAPS X9, 48(R12) \
    MOVAPS X4, X10 \
    ADDPS X5, X10 \
    MOVAPS X5, X11 \
    SUBPS X4, X11 \
    MOVAPS X1, X12 \
    SUBPS X0, X12 \
    MOVAPS X0, X13 \
    ADDPS X1, X13 \
    MULPS realFFTSqrtHalf<>(SB), X10 \
    MULPS realFFTSqrtHalf<>(SB), X11 \
    MULPS realFFTSqrtHalf<>(SB), X12 \
    MULPS realFFTSqrtHalf<>(SB), X13

// y0=(X6,X7) y4=(X2,X3)
#define BUTTERFLY0X() \
    MOVAPS X6, X2 \
    SUBPS 0(R12), X2 \
    MOVAPS X7, X3 \
    SUBPS 16(R12), X3 \
    ADDPS 0(R12), X6 \
    ADDPS 16(R12), X7

// y1=(X4,X5) y5=(X14,X15), frees X10, X11
#define BUTTERFLY1X() \
    MOVAPS X4, X14 \
    SUBPS X10, X14 \
    MOVAPS X5, X15 \
    SUBPS X11, X15 \
    ADDPS X10, X4 \
    ADDPS X11, X5

// y2=(X8,X9) y6=(X10,X11)
#define BUTTERFLY2X() \
    MOVAPS X8, X10 \
    SUBPS 48(R12), X10 \
    MOVAPS X9, X11 \
    ADDPS 32(R12), X11 \
    ADDPS 48(R12), X8 \
    SUBPS 32(R12), X9

// y3=(X0,X1) y7=(X6,X7), frees X12, X13; y0 must be gone
#define BUTTERFLY3X() \
    MOVAPS X0, X6 \
    SUBPS X12, X6 \
    MOVAPS X1, X7 \
    ADDPS X13, X7 \
    ADDPS X12, X0 \
    SUBPS X13, X1

// TWX: (re, im) *= the twiddle vectors at off(CX) and off+16(CX).
#define TWX(off, re, im, t0, t1, t2) \
    MOVUPS (off+16)(CX), t0 \
    MOVUPS off(CX), t2 \
    MOVAPS t0, t1 \
    MULPS re, t0 \
    MULPS im, t1 \
    MULPS t2, re \
    MULPS t2, im \
    SUBPS t1, re \
    ADDPS t0, im

// WINLOADX: four points from src times window, separated into re and im. Clobbers X8, X9.
#define WINLOADX(s0, s1, w0, w1, re, im) \
    MOVUPS s0, re \
    MOVUPS w0, X8 \
    MULPS X8, re \
    MOVUPS s1, X9 \
    MOVUPS w1, X8 \
    MULPS X8, X9 \
    MOVAPS re, im \
    SHUFPS $0x88, X9, re \
    SHUFPS $0xDD, X9, im

// TRANS4X: stores the rows of four vectors to the blocks of butterflies 0..3.
#define TRANS4X(off, r0, r1, r2, r3, t) \
    MOVAPS r0, t \
    UNPCKLPS r1, t \
    UNPCKHPS r1, r0 \
    MOVAPS r2, r1 \
    UNPCKLPS r3, r1 \
    UNPCKHPS r3, r2 \
    MOVAPS t, r3 \
    MOVLHPS r1, r3 \
    MOVHLPS t, r1 \
    MOVAPS r0, t \
    MOVLHPS r2, t \
    MOVHLPS r0, r2 \
    MOVUPS r3, off(DI) \
    MOVUPS r1, (off+64)(DI) \
    MOVUPS t, (off+128)(DI) \
    MOVUPS r2, (off+192)(DI)

// func realFFTFirstAVX2(out, src, window, tw *float32, l int)
TEXT ·realFFTFirstAVX2(SB), NOSPLIT, $224-40
    MOVQ out+0(FP), DI
    MOVQ src+8(FP), SI
    MOVQ window+16(FP), DX
    MOVQ tw+24(FP), CX
    MOVQ l+32(FP), R13
    LEAQ (R13*8), AX
    LEAQ (AX)(AX*2), BX
    LEAQ (SI)(AX*4), R8
    LEAQ (DX)(AX*4), R9
    LEAQ 31(SP), R12
    ANDQ $~31, R12
loop:
    WINLOAD((SI)(AX*1), 32(SI)(AX*1), (DX)(AX*1), 32(DX)(AX*1), Y0, Y1)
    WINLOAD((SI)(BX*1), 32(SI)(BX*1), (DX)(BX*1), 32(DX)(BX*1), Y2, Y3)
    WINLOAD((R8)(AX*1), 32(R8)(AX*1), (R9)(AX*1), 32(R9)(AX*1), Y4, Y5)
    WINLOAD((R8)(BX*1), 32(R8)(BX*1), (R9)(BX*1), 32(R9)(BX*1), Y6, Y7)
    ODD()
    WINLOAD((SI), 32(SI), (DX), 32(DX), Y0, Y1)
    WINLOAD((SI)(AX*2), 32(SI)(AX*2), (DX)(AX*2), 32(DX)(AX*2), Y2, Y3)
    WINLOAD((R8), 32(R8), (R9), 32(R9), Y4, Y5)
    WINLOAD((R8)(AX*2), 32(R8)(AX*2), (R9)(AX*2), 32(R9)(AX*2), Y6, Y7)
    DFT4()
    BUTTERFLY0()
    VMOVAPS Y6, 128(R12)
    VMOVAPS Y7, 160(R12)
    BUTTERFLY1()
    BUTTERFLY2()
    BUTTERFLY3()
    TW(0, Y8, Y9, Y12, Y13)
    TW(64, Y4, Y5, Y12, Y13)
    TW(128, Y0, Y1, Y12, Y13)
    VMOVAPS 128(R12), Y12
    TRANS4(0, Y12, Y8, Y4, Y0, Y13, X12, X8, X0, X13)
    VMOVAPS 160(R12), Y12
    TRANS4(32, Y12, Y9, Y5, Y1, Y13, X12, X9, X1, X13)
    TW(192, Y2, Y3, Y12, Y13)
    TW(256, Y14, Y15, Y12, Y13)
    TW(320, Y10, Y11, Y12, Y13)
    TW(384, Y6, Y7, Y12, Y13)
    TRANS4(16, Y2, Y14, Y10, Y6, Y12, X2, X14, X6, X12)
    TRANS4(48, Y3, Y15, Y11, Y7, Y12, X3, X15, X7, X12)
    ADDQ $64, SI
    ADDQ $64, R8
    ADDQ $64, DX
    ADDQ $64, R9
    ADDQ $448, CX
    ADDQ $512, DI
    SUBQ $8, R13
    JNZ  loop
    VZEROUPPER
    RET

// func realFFTPassAVX2(out, in, tw *float32, s, l int)
TEXT ·realFFTPassAVX2(SB), NOSPLIT, $160-40
    MOVQ out+0(FP), DI
    MOVQ in+8(FP), SI
    MOVQ tw+16(FP), CX
    MOVQ s+24(FP), R10
    MOVQ l+32(FP), R13
    SHLQ $3, R10             // output stride, bytes
    MOVQ R10, AX
    IMULQ R13, AX            // input stride, bytes
    LEAQ (AX)(AX*2), BX
    LEAQ (SI)(AX*4), R8
    LEAQ (R10)(R10*2), R11
    LEAQ 31(SP), R12
    ANDQ $~31, R12
outer:
    LEAQ (DI)(R10*4), R9
    MOVQ R10, DX
inner:
    VMOVUPS (SI)(AX*1), Y0
    VMOVUPS 32(SI)(AX*1), Y1
    VMOVUPS (SI)(BX*1), Y2
    VMOVUPS 32(SI)(BX*1), Y3
    VMOVUPS (R8)(AX*1), Y4
    VMOVUPS 32(R8)(AX*1), Y5
    VMOVUPS (R8)(BX*1), Y6
    VMOVUPS 32(R8)(BX*1), Y7
    ODD()
    VMOVUPS (SI), Y0
    VMOVUPS 32(SI), Y1
    VMOVUPS (SI)(AX*2), Y2
    VMOVUPS 32(SI)(AX*2), Y3
    VMOVUPS (R8), Y4
    VMOVUPS 32(R8), Y5
    VMOVUPS (R8)(AX*2), Y6
    VMOVUPS 32(R8)(AX*2), Y7
    DFT4()
    BUTTERFLY0()
    VMOVUPS Y6, (DI)
    VMOVUPS Y7, 32(DI)
    BUTTERFLY1()
    TW(0, Y8, Y9, Y6, Y7)
    VMOVUPS Y8, (DI)(R10*1)
    VMOVUPS Y9, 32(DI)(R10*1)
    TW(192, Y2, Y3, Y6, Y7)
    VMOVUPS Y2, (R9)
    VMOVUPS Y3, 32(R9)
    TW(256, Y14, Y15, Y6, Y7)
    VMOVUPS Y14, (R9)(R10*1)
    VMOVUPS Y15, 32(R9)(R10*1)
    BUTTERFLY2()
    TW(64, Y4, Y5, Y6, Y7)
    VMOVUPS Y4, (DI)(R10*2)
    VMOVUPS Y5, 32(DI)(R10*2)
    TW(320, Y10, Y11, Y6, Y7)
    VMOVUPS Y10, (R9)(R10*2)
    VMOVUPS Y11, 32(R9)(R10*2)
    BUTTERFLY3()
    TW(128, Y0, Y1, Y2, Y3)
    VMOVUPS Y0, (DI)(R11*1)
    VMOVUPS Y1, 32(DI)(R11*1)
    TW(384, Y6, Y7, Y2, Y3)
    VMOVUPS Y6, (R9)(R11*1)
    VMOVUPS Y7, 32(R9)(R11*1)
    ADDQ $64, SI
    ADDQ $64, R8
    ADDQ $64, DI
    ADDQ $64, R9
    SUBQ $64, DX
    JNZ  inner
    ADDQ $448, CX
    LEAQ (R9)(R11*1), DI     // DI+4t+3t = next group
    DECQ R13
    JNZ  outer
    VZEROUPPER
    RET

// func realFFTLast8AVX2(outRe, outIm, in *float32, s int)
TEXT ·realFFTLast8AVX2(SB), NOSPLIT, $160-32
    MOVQ outRe+0(FP), DI
    MOVQ outIm+8(FP), CX
    MOVQ in+16(FP), SI
    MOVQ s+24(FP), DX
    LEAQ (DX*8), AX          // input stride, bytes
    LEAQ (AX)(AX*2), BX
    LEAQ (SI)(AX*4), R8
    LEAQ (DX*4), R10         // output stride, bytes
    LEAQ (R10)(R10*2), R11
    LEAQ (DI)(R10*4), R9
    LEAQ (CX)(R10*4), R13
    LEAQ 31(SP), R12
    ANDQ $~31, R12
loop:
    VMOVUPS (SI)(AX*1), Y0
    VMOVUPS 32(SI)(AX*1), Y1
    VMOVUPS (SI)(BX*1), Y2
    VMOVUPS 32(SI)(BX*1), Y3
    VMOVUPS (R8)(AX*1), Y4
    VMOVUPS 32(R8)(AX*1), Y5
    VMOVUPS (R8)(BX*1), Y6
    VMOVUPS 32(R8)(BX*1), Y7
    ODD()
    VMOVUPS (SI), Y0
    VMOVUPS 32(SI), Y1
    VMOVUPS (SI)(AX*2), Y2
    VMOVUPS 32(SI)(AX*2), Y3
    VMOVUPS (R8), Y4
    VMOVUPS 32(R8), Y5
    VMOVUPS (R8)(AX*2), Y6
    VMOVUPS 32(R8)(AX*2), Y7
    DFT4()
    BUTTERFLY0()
    VMOVUPS Y6, (DI)
    VMOVUPS Y7, (CX)
    VMOVUPS Y2, (R9)
    VMOVUPS Y3, (R13)
    BUTTERFLY1()
    VMOVUPS Y8, (DI)(R10*1)
    VMOVUPS Y9, (CX)(R10*1)
    VMOVUPS Y14, (R9)(R10*1)
    VMOVUPS Y15, (R13)(R10*1)
    BUTTERFLY2()
    VMOVUPS Y4, (DI)(R10*2)
    VMOVUPS Y5, (CX)(R10*2)
    VMOVUPS Y10, (R9)(R10*2)
    VMOVUPS Y11, (R13)(R10*2)
    BUTTERFLY3()
    VMOVUPS Y0, (DI)(R11*1)
    VMOVUPS Y1, (CX)(R11*1)
    VMOVUPS Y6, (R9)(R11*1)
    VMOVUPS Y7, (R13)(R11*1)
    ADDQ $64, SI
    ADDQ $64, R8
    ADDQ $32, DI
    ADDQ $32, CX
    ADDQ $32, R9
    ADDQ $32, R13
    SUBQ $8, DX
    JNZ  loop
    VZEROUPPER
    RET

// func realFFTLast4AVX2(outRe, outIm, in *float32, s int)
TEXT ·realFFTLast4AVX2(SB), NOSPLIT, $0-32
    MOVQ outRe+0(FP), DI
    MOVQ outIm+8(FP), CX
    MOVQ in+16(FP), SI
    MOVQ s+24(FP), DX
    LEAQ (DX*8), AX
    LEAQ (AX)(AX*2), BX
    LEAQ (DX*4), R10
    LEAQ (R10)(R10*2), R11
loop:
    VMOVUPS (SI), Y0
    VMOVUPS 32(SI), Y1
    VMOVUPS (SI)(AX*1), Y2
    VMOVUPS 32(SI)(AX*1), Y3
    VMOVUPS (SI)(AX*2), Y4
    VMOVUPS 32(SI)(AX*2), Y5
    VMOVUPS (SI)(BX*1), Y6
    VMOVUPS 32(SI)(BX*1), Y7
    DFT4()
    VMOVUPS Y6, (DI)
    VMOVUPS Y7, (CX)
    VMOVUPS Y8, (DI)(R10*1)
    VMOVUPS Y9, (CX)(R10*1)
    VMOVUPS Y4, (DI)(R10*2)
    VMOVUPS Y5, (CX)(R10*2)
    VMOVUPS Y0, (DI)(R11*1)
    VMOVUPS Y1, (CX)(R11*1)
    ADDQ $64, SI
    ADDQ $32, DI
    ADDQ $32, CX
    SUBQ $8, DX
    JNZ  loop
    VZEROUPPER
    RET

// func realFFTLast2AVX2(outRe, outIm, in *float32, s int)
TEXT ·realFFTLast2AVX2(SB), NOSPLIT, $0-32
    MOVQ outRe+0(FP), DI
    MOVQ outIm+8(FP), CX
    MOVQ in+16(FP), SI
    MOVQ s+24(FP), DX
    LEAQ (DX*8), AX
    LEAQ (DX*4), R10
loop:
    VMOVUPS (SI), Y0
    VMOVUPS 32(SI), Y1
    VMOVUPS (SI)(AX*1), Y2
    VMOVUPS 32(SI)(AX*1), Y3
    VADDPS Y2, Y0, Y4
    VADDPS Y3, Y1, Y5
    VSUBPS Y2, Y0, Y0
    VSUBPS Y3, Y1, Y1
    VMOVUPS Y4, (DI)
    VMOVUPS Y5, (CX)
    VMOVUPS Y0, (DI)(R10*1)
    VMOVUPS Y1, (CX)(R10*1)
    ADDQ $64, SI
    ADDQ $32, DI
    ADDQ $32, CX
    SUBQ $8, DX
    JNZ  loop
    VZEROUPPER
    RET

// func realFFTSplitAVX2(re, im, zRe, zIm, tw *float32, c int)
TEXT ·realFFTSplitAVX2(SB), NOSPLIT, $0-48
    MOVQ re+0(FP), DI
    MOVQ im+8(FP), R9
    MOVQ zRe+16(FP), SI
    MOVQ zIm+24(FP), R8
    MOVQ tw+32(FP), CX
    MOVQ c+40(FP), DX
    LEAQ -28(DX*4), BX       // byte offset of bin c-7
    SHLQ $1, DX              // end of the forward half, bytes
    XORQ AX, AX
    VMOVUPS realFFTReverse<>(SB), Y15
    VMOVUPS realFFTHalf<>(SB), Y14
loop:
    VMOVUPS (SI)(AX*1), Y0   // a.re
    VMOVUPS (R8)(AX*1), Y1   // a.im
    VPERMPS (SI)(BX*1), Y15, Y2  // b.re
    VPERMPS (R8)(BX*1), Y15, Y3  // b.im
    VADDPS Y2, Y0, Y4        // E.re
    VSUBPS Y3, Y1, Y5        // E.im
    VADDPS Y3, Y1, Y6        // O.re
    VSUBPS Y0, Y2, Y7        // O.im
    VMOVUPS (CX)(AX*2), Y8
    VMOVUPS 32(CX)(AX*2), Y9
    VMULPS Y8, Y6, Y10
    VMULPS Y9, Y7, Y11
    VMULPS Y9, Y6, Y12
    VMULPS Y8, Y7, Y13
    VSUBPS Y11, Y10, Y10     // T.re
    VADDPS Y13, Y12, Y12     // T.im
    VADDPS Y10, Y4, Y0
    VADDPS Y12, Y5, Y1
    VSUBPS Y10, Y4, Y2
    VSUBPS Y5, Y12, Y3
    VMULPS Y14, Y0, Y0
    VMULPS Y14, Y1, Y1
    VMULPS Y14, Y2, Y2
    VMULPS Y14, Y3, Y3
    VPERMPS Y2, Y15, Y2
    VPERMPS Y3, Y15, Y3
    VMOVUPS Y0, (DI)(AX*1)
    VMOVUPS Y1, (R9)(AX*1)
    VMOVUPS Y2, (DI)(BX*1)
    VMOVUPS Y3, (R9)(BX*1)
    ADDQ $32, AX
    SUBQ $32, BX
    CMPQ AX, DX
    JNE  loop
    VZEROUPPER
    RET

// func realFFTFirstSSE2(out, src, window, tw *float32, l int)
TEXT ·realFFTFirstSSE2(SB), NOSPLIT, $112-40
    MOVQ out+0(FP), DI
    MOVQ src+8(FP), SI
    MOVQ window+16(FP), DX
    MOVQ tw+24(FP), CX
    MOVQ l+32(FP), R13
    LEAQ (R13*8), AX
    LEAQ (AX)(AX*2), BX
    LEAQ (SI)(AX*4), R8
    LEAQ (DX)(AX*4), R9
    LEAQ 15(SP), R12
    ANDQ $~15, R12
loop:
    WINLOADX((SI)(AX*1), 16(SI)(AX*1), (DX)(AX*1), 16(DX)(AX*1), X0, X1)
    WINLOADX((SI)(BX*1), 16(SI)(BX*1), (DX)(BX*1), 16(DX)(BX*1), X2, X3)
    WINLOADX((R8)(AX*1), 16(R8)(AX*1), (R9)(AX*1), 16(R9)(AX*1), X4, X5)
    WINLOADX((R8)(BX*1), 16(R8)(BX*1), (R9)(BX*1), 16(R9)(BX*1), X6, X7)
    ODDX()
    WINLOADX((SI), 16(SI), (DX), 16(DX), X0, X1)
    WINLOADX((SI)(AX*2), 16(SI)(AX*2), (DX)(AX*2), 16(DX)(AX*2), X2, X3)
    WINLOADX((R8), 16(R8), (R9), 16(R9), X4, X5)
    WINLOADX((R8)(AX*2), 16(R8)(AX*2), (R9)(AX*2), 16(R9)(AX*2), X6, X7)
    DFT4X()
    BUTTERFLY0X()
    MOVAPS X6, 0(R12)
    MOVAPS X7, 16(R12)
    BUTTERFLY1X()
    TWX(0, X4, X5, X6, X7, X10)
    TWX(96, X2, X3, X6, X7, X10)
    TWX(128, X14, X15, X6, X7, X10)
    MOVAPS X2, 64(R12)
    MOVAPS X3, 80(R12)
    BUTTERFLY2X()
    TWX(32, X8, X9, X2, X3, X6)
    TWX(160, X10, X11, X2, X3, X6)
    BUTTERFLY3X()
    TWX(64, X0, X1, X2, X3, X12)
    TWX(192, X6, X7, X2, X3, X12)
    MOVAPS 0(R12), X12
    TRANS4X(0, X12, X4, X8, X0, X13)
    MOVAPS 16(R12), X12
    TRANS4X(16, X12, X5, X9, X1, X13)
    MOVAPS 64(R12), X12
    TRANS4X(32, X12, X14, X10, X6, X13)
    MOVAPS 80(R12), X12
    TRANS4X(48, X12, X15, X11, X7, X13)
    ADDQ $32, SI
    ADDQ $32, R8
    ADDQ $32, DX
    ADDQ $32, R9
    ADDQ $224, CX
    ADDQ $256, DI
    SUBQ $4, R13
    JNZ  loop
    RET

// func realFFTPassSSE2(out, in, tw *float32, s, l int)
TEXT ·realFFTPassSSE2(SB), NOSPLIT, $80-40
    MOVQ out+0(FP), DI
    MOVQ in+8(FP), SI
    MOVQ tw+16(FP), CX
    MOVQ s+24(FP), R10
    MOVQ l+32(FP), R13
    SHLQ $3, R10
    MOVQ R10, AX
    IMULQ R13, AX
    LEAQ (AX)(AX*2), BX
    LEAQ (SI)(AX*4), R8
    LEAQ (R10)(R10*2), R11
    LEAQ 15(SP), R12
    ANDQ $~15, R12
outer:
    LEAQ (DI)(R10*4), R9
    MOVQ R10, DX
inner:
    MOVUPS (SI)(AX*1), X0
    MOVUPS 16(SI)(AX*1), X1
    MOVUPS (SI)(BX*1), X2
    MOVUPS 16(SI)(BX*1), X3
    MOVUPS (R8)(AX*1), X4
    MOVUPS 16(R8)(AX*1), X5
    MOVUPS (R8)(BX*1), X6
    MOVUPS 16(R8)(BX*1), X7
    ODDX()
    MOVUPS (SI), X0
    MOVUPS 16(SI), X1
    MOVUPS (SI)(AX*2), X2
    MOVUPS 16(SI)(AX*2), X3
    MOVUPS (R8), X4
    MOVUPS 16(R8), X5
    MOVUPS (R8)(AX*2), X6
    MOVUPS 16(R8)(AX*2), X7
    DFT4X()
    BUTTERFLY0X()
    MOVUPS X6, (DI)
    MOVUPS X7, 16(DI)
    BUTTERFLY1X()
    TWX(0, X4, X5, X6, X7, X10)
    MOVUPS X4, (DI)(R10*1)
    MOVUPS X5, 16(DI)(R10*1)
    TWX(96, X2, X3, X6, X7, X10)
    MOVUPS X2, (R9)
    MOVUPS X3, 16(R9)
    TWX(128, X14, X15, X6, X7, X10)
    MOVUPS X14, (R9)(R10*1)
    MOVUPS X15, 16(R9)(R10*1)
    BUTTERFLY2X()
    TWX(32, X8, X9, X2, X3, X6)
    MOVUPS X8, (DI)(R10*2)
    MOVUPS X9, 16(DI)(R10*2)
    TWX(160, X10, X11, X2, X3, X6)
    MOVUPS X10, (R9)(R10*2)
    MOVUPS X11, 16(R9)(R10*2)
    BUTTERFLY3X()
    TWX(64, X0, X1, X2, X3, X4)
    MOVUPS X0, (DI)(R11*1)
    MOVUPS X1, 16(DI)(R11*1)
    TWX(192, X6, X7, X2, X3, X4)
    MOVUPS X6, (R9)(R11*1)
    MOVUPS X7, 16(R9)(R11*1)
    ADDQ $32, SI
    ADDQ $32, R8
    ADDQ $32, DI
    ADDQ $32, R9
    SUBQ $32, DX
    JNZ  inner
    ADDQ $224, CX
    LEAQ (R9)(R11*1), DI
    DECQ R13
    JNZ  outer
    RET

// func realFFTLast8SSE2(outRe, outIm, in *float32, s int)
TEXT ·realFFTLast8SSE2(SB), NOSPLIT, $80-32
    MOVQ outRe+0(FP), DI
    MOVQ outIm+8(FP), CX
    MOVQ in+16(FP), SI
    MOVQ s+24(FP), DX
    LEAQ (DX*8), AX
    LEAQ (AX)(AX*2), BX
    LEAQ (SI)(AX*4), R8
    LEAQ (DX*4), R10
    LEAQ (R10)(R10*2), R11
    LEAQ (DI)(R10*4), R9
    LEAQ (CX)(R10*4), R13
    LEAQ 15(SP), R12
    ANDQ $~15, R12
loop:
    MOVUPS (SI)(AX*1), X0
    MOVUPS 16(SI)(AX*1), X1
    MOVUPS (SI)(BX*1), X2
    MOVUPS 16(SI)(BX*1), X3
    MOVUPS (R8)(AX*1), X4
    MOVUPS 16(R8)(AX*1), X5
    MOVUPS (R8)(BX*1), X6
    MOVUPS 16(R8)(BX*1), X7
    ODDX()
    MOVUPS (SI), X0
    MOVUPS 16(SI), X1
    MOVUPS (SI)(AX*2), X2
    MOVUPS 16(SI)(AX*2), X3
    MOVUPS (R8), X4
    MOVUPS 16(R8), X5
    MOVUPS (R8)(AX*2), X6
    MOVUPS 16(R8)(AX*2), X7
    DFT4X()
    BUTTERFLY0X()
    MOVUPS X6, (DI)
    MOVUPS X7, (CX)
    MOVUPS X2, (R9)
    MOVUPS X3, (R13)
    BUTTERFLY1X()
    MOVUPS X4, (DI)(R10*1)
    MOVUPS X5, (CX)(R10*1)
    MOVUPS X14, (R9)(R10*1)
    MOVUPS X15, (R13)(R10*1)
    BUTTERFLY2X()
    MOVUPS X8, (DI)(R10*2)
    MOVUPS X9, (CX)(R10*2)
    MOVUPS X10, (R9)(R10*2)
    MOVUPS X11, (R13)(R10*2)
    BUTTERFLY3X()
    MOVUPS X0, (DI)(R11*1)
    MOVUPS X1, (CX)(R11*1)
    MOVUPS X6, (R9)(R11*1)
    MOVUPS X7, (R13)(R11*1)
    ADDQ $32, SI
    ADDQ $32, R8
    ADDQ $16, DI
    ADDQ $16, CX
    ADDQ $16, R9
    ADDQ $16, R13
    SUBQ $4, DX
    JNZ  loop
    RET

// func realFFTLast4SSE2(outRe, outIm, in *float32, s int)
TEXT ·realFFTLast4SSE2(SB), NOSPLIT, $0-32
    MOVQ outRe+0(FP), DI
    MOVQ outIm+8(FP), CX
    MOVQ in+16(FP), SI
    MOVQ s+24(FP), DX
    LEAQ (DX*8), AX
    LEAQ (AX)(AX*2), BX
    LEAQ (DX*4), R10
    LEAQ (R10)(R10*2), R11
loop:
    MOVUPS (SI), X0
    MOVUPS 16(SI), X1
    MOVUPS (SI)(AX*1), X2
    MOVUPS 16(SI)(AX*1), X3
    MOVUPS (SI)(AX*2), X4
    MOVUPS 16(SI)(AX*2), X5
    MOVUPS (SI)(BX*1), X6
    MOVUPS 16(SI)(BX*1), X7
    DFT4X()
    MOVUPS X6, (DI)
    MOVUPS X7, (CX)
    MOVUPS X4, (DI)(R10*1)
    MOVUPS X5, (CX)(R10*1)
    MOVUPS X8, (DI)(R10*2)
    MOVUPS X9, (CX)(R10*2)
    MOVUPS X0, (DI)(R11*1)
    MOVUPS X1, (CX)(R11*1)
    ADDQ $32, SI
    ADDQ $16, DI
    ADDQ $16, CX
    SUBQ $4, DX
    JNZ  loop
    RET

// func realFFTLast2SSE2(outRe, outIm, in *float32, s int)
TEXT ·realFFTLast2SSE2(SB), NOSPLIT, $0-32
    MOVQ outRe+0(FP), DI
    MOVQ outIm+8(FP), CX
    MOVQ in+16(FP), SI
    MOVQ s+24(FP), DX
    LEAQ (DX*8), AX
    LEAQ (DX*4), R10
loop:
    MOVUPS (SI), X0
    MOVUPS 16(SI), X1
    MOVUPS (SI)(AX*1), X2
    MOVUPS 16(SI)(AX*1), X3
    MOVAPS X0, X4
    ADDPS X2, X4
    MOVAPS X1, X5
    ADDPS X3, X5
    SUBPS X2, X0
    SUBPS X3, X1
    MOVUPS X4, (DI)
    MOVUPS X5, (CX)
    MOVUPS X0, (DI)(R10*1)
    MOVUPS X1, (CX)(R10*1)
    ADDQ $32, SI
    ADDQ $16, DI
    ADDQ $16, CX
    SUBQ $4, DX
    JNZ  loop
    RET

// func realFFTSplitSSE2(re, im, zRe, zIm, tw *float32, c int)
TEXT ·realFFTSplitSSE2(SB), NOSPLIT, $0-48
    MOVQ re+0(FP), DI
    MOVQ im+8(FP), R9
    MOVQ zRe+16(FP), SI
    MOVQ zIm+24(FP), R8
    MOVQ tw+32(FP), CX
    MOVQ c+40(FP), DX
    LEAQ -12(DX*4), BX
    SHLQ $1, DX
    XORQ AX, AX
loop:
    MOVUPS (SI)(AX*1), X0    // a.re
    MOVUPS (R8)(AX*1), X1    // a.im
    MOVUPS (SI)(BX*1), X2    // b.re
    MOVUPS (R8)(BX*1), X3    // b.im
    SHUFPS $0x1B, X2, X2
    SHUFPS $0x1B, X3, X3
    MOVAPS X0, X4
    ADDPS X2, X4             // E.re
    MOVAPS X1, X5
    SUBPS X3, X5             // E.im
    ADDPS X3, X1             // O.re
    SUBPS X0, X2             // O.im
    MOVUPS (CX)(AX*2), X8
    MOVUPS 16(CX)(AX*2), X9
    MOVAPS X1, X6
    MULPS X8, X6
    MOVAPS X2, X7
    MULPS X9, X7
    SUBPS X7, X6             // T.re
    MULPS X9, X1
    MULPS X8, X2
    ADDPS X2, X1             // T.im
    MOVAPS X4, X0
    ADDPS X6, X0
    SUBPS X6, X4
    MOVAPS X5, X2
    ADDPS X1, X2
    SUBPS X5, X1
    MULPS realFFTHalf<>(SB), X0
    MULPS realFFTHalf<>(SB), X2
    MULPS realFFTHalf<>(SB), X4
    MULPS realFFTHalf<>(SB), X1
    SHUFPS $0x1B, X4, X4
    SHUFPS $0x1B, X1, X1
    MOVUPS X0, (DI)(AX*1)
    MOVUPS X2, (R9)(AX*1)
    MOVUPS X4, (DI)(BX*1)
    MOVUPS X1, (R9)(BX*1)
    ADDQ $16, AX
    SUBQ $16, BX
    CMPQ AX, DX
    JNE  loop
    RET
