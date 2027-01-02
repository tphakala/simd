package f16

import "math"

// IEEE 754 half-precision format constants.
const (
	// FP16 bit layout
	fp16SignShift   = 15
	fp16ExpShift    = 10
	fp16ExpMask     = 0x1F
	fp16MantMask    = 0x3FF
	fp16MantHighBit = 0x400
	fp16QuietBit    = 0x200 // MSB of the 10-bit FP16 mantissa; set to quiet a NaN
	fp16ExpMax      = 31
	fp16ExpBias     = 15
	fp16Infinity    = 0x7C00
	fp16SignMask    = 0x8000
	fp16AbsMask     = 0x7FFF
	fp16NormExpMax  = 30

	// FP32 bit layout
	fp32SignShift   = 31
	fp32ExpShift    = 23
	fp32ExpMask     = 0xFF
	fp32MantMask    = 0x7FFFFF
	fp32Infinity    = 0x7F800000
	fp32ExpBias     = 127
	fp32SignMask    = 0x8000
	fp32MantHighBit = 0x800000

	// Conversion constants
	fp32MantShift   = 13                        // FP32 mantissa bits to shift for FP16
	fp32SignExtract = 16                        // Shift to extract sign from FP32 to FP16 position
	fp32RoundBit    = 0x1000                    // Bit 12 for rounding
	fp32RoundMask   = 0xFFF                     // Bits below round bit
	fp32RoundCheck  = 0x2000                    // Bit 13 for round-to-even check
	expBiasDiff     = fp32ExpBias - fp16ExpBias // 112
	expOverflow     = fp32ExpBias + fp16ExpBias // 142 - overflow threshold
	// Flush to zero only below 2^-25 (half the smallest f16 denormal, 2^-24).
	// Inputs in [2^-25, 2^-24) round to the smallest denormal under
	// round-to-nearest-even, so the cutoff is fp32ExpBias-25, not -24.
	expUnderflow    = fp32ExpBias - 25              // 102 - underflow threshold
	expDenormThresh = fp32ExpBias - fp16ExpBias + 1 // 113 - denormalized threshold
)

// toFloat32Go converts Float16 to float32 using pure Go.
func toFloat32Go(h Float16) float32 {
	sign := uint32(h>>fp16SignShift) & 1
	exp := uint32(h>>fp16ExpShift) & fp16ExpMask
	mant := uint32(h) & fp16MantMask

	var f32bits uint32

	switch exp {
	case 0:
		if mant == 0 {
			// Zero (positive or negative)
			f32bits = sign << fp32SignShift
		} else {
			// Denormalized number - convert to normalized float32
			// Shift mantissa left until we get a leading 1
			exp = 1
			for mant&fp16MantHighBit == 0 {
				mant <<= 1
				exp--
			}
			mant &= fp16MantMask // Remove the leading 1
			f32bits = (sign << fp32SignShift) | ((fp32ExpBias - fp16ExpBias + exp) << fp32ExpShift) | (mant << fp32MantShift)
		}
	case fp16ExpMax:
		// Infinity or NaN
		if mant == 0 {
			// Infinity
			f32bits = (sign << fp32SignShift) | fp32Infinity
		} else {
			// NaN - preserve payload
			f32bits = (sign << fp32SignShift) | fp32Infinity | (mant << fp32MantShift)
		}
	default:
		// Normalized number
		// Convert exponent: subtract FP16 bias (15), add FP32 bias (127)
		f32bits = (sign << fp32SignShift) | ((exp + expBiasDiff) << fp32ExpShift) | (mant << fp32MantShift)
	}

	return math.Float32frombits(f32bits)
}

// fromFloat32Go converts float32 to Float16 using pure Go.
func fromFloat32Go(f float32) Float16 {
	f32bits := math.Float32bits(f)
	sign := uint16((f32bits >> fp32SignExtract) & fp16SignMask)
	exp := int((f32bits >> fp32ExpShift) & fp32ExpMask)
	mant := f32bits & fp32MantMask

	switch {
	case exp == int(fp32ExpMask):
		// Infinity or NaN
		if mant == 0 {
			// Infinity
			return sign | fp16Infinity
		}
		// NaN: keep the high payload bits and force the quiet bit so a NaN never
		// collapses to infinity. Truncating the f32 mantissa to its top 10 bits
		// zeroes every set bit when the payload lives in the low 13 bits (for
		// example src 0xff800030 has mant>>13 == 0), which previously returned an
		// infinity. The F16C VCVTPS2PH instruction quiets NaNs instead, so the
		// scalar reference must too or the SIMD and Go paths disagree (the
		// divergence FuzzF16FromFloat32 caught).
		return sign | fp16Infinity | uint16(mant>>fp32MantShift) | fp16QuietBit

	case exp > expOverflow:
		// Overflow to infinity (exp > 127 + 15)
		return sign | fp16Infinity

	case exp < expUnderflow:
		// Underflow to zero (exp < 127 - 24, too small even for denorms)
		return sign

	case exp < expDenormThresh:
		// Denormalized result.
		// Add the implicit leading 1 to the f32 mantissa.
		mant |= fp32MantHighBit
		// Shift right by the f32-to-f16 mantissa-width difference (fp32MantShift)
		// plus the extra exponent gap, so the value lands in the f16 denormal
		// mantissa range [1, 0x3FF]. Omitting fp32MantShift here was a bug: it
		// left the result ~13 bits too large, so positive subnormal inputs
		// truncated to wrong (even sign-flipped) Float16 bits.
		shift := uint(fp32MantShift + (expDenormThresh - exp))
		// Round to nearest even
		round := uint32(1) << (shift - 1)
		if mant&round != 0 && (mant&(round-1) != 0 || mant&(round<<1) != 0) {
			mant += round
		}
		mant >>= shift
		return sign | uint16(mant)

	default:
		// Normalized result
		// Round to nearest even
		round := uint32(fp32RoundBit)
		if mant&round != 0 && (mant&fp32RoundMask != 0 || mant&fp32RoundCheck != 0) {
			mant += round
			if mant >= fp32MantHighBit {
				// Mantissa overflow, increment exponent
				mant = 0
				exp++
			}
		}
		mant >>= fp32MantShift
		exp -= expBiasDiff
		if exp > fp16NormExpMax {
			// Overflow to infinity
			return sign | fp16Infinity
		}
		return sign | uint16(exp<<fp16ExpShift) | uint16(mant)
	}
}

// toFloat32SliceGo converts a slice of Float16 to float32.
func toFloat32SliceGo(dst []float32, src []Float16) {
	for i := range dst {
		dst[i] = toFloat32Go(src[i])
	}
}

// fromFloat32SliceGo converts a slice of float32 to Float16.
func fromFloat32SliceGo(dst []Float16, src []float32) {
	for i := range dst {
		dst[i] = fromFloat32Go(src[i])
	}
}

// dotProductGo computes dot product using pure Go (converts to float32).
func dotProductGo(a, b []Float16) float32 {
	n := min(len(a), len(b))
	if n == 0 {
		return 0
	}
	_ = a[n-1]
	_ = b[n-1]
	var sum float32
	for i := range n {
		sum += toFloat32Go(a[i]) * toFloat32Go(b[i])
	}
	return sum
}

// addGo computes element-wise addition.
func addGo(dst, a, b []Float16) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	_ = b[len(dst)-1]
	for i := range dst {
		dst[i] = fromFloat32Go(toFloat32Go(a[i]) + toFloat32Go(b[i]))
	}
}

// subGo computes element-wise subtraction.
func subGo(dst, a, b []Float16) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	_ = b[len(dst)-1]
	for i := range dst {
		dst[i] = fromFloat32Go(toFloat32Go(a[i]) - toFloat32Go(b[i]))
	}
}

// mulGo computes element-wise multiplication.
func mulGo(dst, a, b []Float16) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	_ = b[len(dst)-1]
	for i := range dst {
		dst[i] = fromFloat32Go(toFloat32Go(a[i]) * toFloat32Go(b[i]))
	}
}

// scaleGo multiplies each element by a scalar.
func scaleGo(dst, a []Float16, s Float16) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	sf := toFloat32Go(s)
	for i := range dst {
		dst[i] = fromFloat32Go(toFloat32Go(a[i]) * sf)
	}
}

// fmaGo computes fused multiply-add.
func fmaGo(dst, a, b, c []Float16) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	_ = b[len(dst)-1]
	_ = c[len(dst)-1]
	for i := range dst {
		dst[i] = fromFloat32Go(toFloat32Go(a[i])*toFloat32Go(b[i]) + toFloat32Go(c[i]))
	}
}

// sumGo returns the sum of all elements.
func sumGo(a []Float16) float32 {
	var sum float32
	for i := range a {
		sum += toFloat32Go(a[i])
	}
	return sum
}

// absGo computes element-wise absolute value.
func absGo(dst, a []Float16) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	for i := range dst {
		// Clear sign bit
		dst[i] = a[i] & fp16AbsMask
	}
}

// negGo computes element-wise negation.
func negGo(dst, a []Float16) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	for i := range dst {
		// Flip sign bit
		dst[i] = a[i] ^ fp16SignMask
	}
}

// reluGo computes ReLU activation.
func reluGo(dst, src []Float16) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		if src[i]-fp16SignMask <= fp16Infinity { // -0 to -Inf, since the difference wraps; a NaN stays
			dst[i] = 0
		} else {
			dst[i] = src[i]
		}
	}
}

// sigmoidGo computes sigmoid activation.
func sigmoidGo(dst, src []Float16) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		x := toFloat32Go(src[i])
		// sigmoid(x) = 1 / (1 + exp(-x))
		dst[i] = fromFloat32Go(1.0 / (1.0 + float32(math.Exp(float64(-x)))))
	}
}

// minGo returns the minimum value.
// Returns +Inf (FP16 0x7C00) for empty slices.
func minGo(a []Float16) Float16 {
	if len(a) == 0 {
		return fp16Infinity
	}
	minVal := a[0]
	minF := toFloat32Go(minVal)
	for i := 1; i < len(a); i++ {
		f := toFloat32Go(a[i])
		if f < minF {
			minF = f
			minVal = a[i]
		}
	}
	return minVal
}

// maxGo returns the maximum value.
// Returns -Inf (FP16 0xFC00) for empty slices.
func maxGo(a []Float16) Float16 {
	if len(a) == 0 {
		return fp16Infinity | fp16SignMask
	}
	maxVal := a[0]
	maxF := toFloat32Go(maxVal)
	for i := 1; i < len(a); i++ {
		f := toFloat32Go(a[i])
		if f > maxF {
			maxF = f
			maxVal = a[i]
		}
	}
	return maxVal
}

// divGo computes element-wise division.
func divGo(dst, a, b []Float16) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	_ = b[len(dst)-1]
	for i := range dst {
		dst[i] = fromFloat32Go(toFloat32Go(a[i]) / toFloat32Go(b[i]))
	}
}

// addScalarGo adds a scalar to each element.
func addScalarGo(dst, a []Float16, s Float16) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	sf := toFloat32Go(s)
	for i := range dst {
		dst[i] = fromFloat32Go(toFloat32Go(a[i]) + sf)
	}
}

// clampGo clamps each element to [minVal, maxVal].
func clampGo(dst, a []Float16, minVal, maxVal Float16) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	minF := toFloat32Go(minVal)
	maxF := toFloat32Go(maxVal)
	for i := range dst {
		f := toFloat32Go(a[i])
		if f < minF {
			f = minF
		}
		if f > maxF { // not else: maxF wins when the bounds are reversed, as in the kernels
			f = maxF
		}
		dst[i] = fromFloat32Go(f)
	}
}

// sqrtGo computes element-wise square root.
func sqrtGo(dst, a []Float16) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	for i := range dst {
		dst[i] = fromFloat32Go(float32(math.Sqrt(float64(toFloat32Go(a[i])))))
	}
}

// reciprocalGo computes element-wise reciprocal.
func reciprocalGo(dst, a []Float16) {
	if len(dst) == 0 {
		return
	}
	_ = a[len(dst)-1]
	for i := range dst {
		dst[i] = fromFloat32Go(1.0 / toFloat32Go(a[i]))
	}
}

// expGo computes element-wise exponential.
func expGo(dst, src []Float16) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		dst[i] = fromFloat32Go(float32(math.Exp(float64(toFloat32Go(src[i])))))
	}
}

// tanhGo computes element-wise hyperbolic tangent.
func tanhGo(dst, src []Float16) {
	if len(dst) == 0 {
		return
	}
	_ = src[len(dst)-1]
	for i := range dst {
		dst[i] = fromFloat32Go(float32(math.Tanh(float64(toFloat32Go(src[i])))))
	}
}

// minIdxGo returns the index of the minimum value.
// Returns -1 for empty slices.
func minIdxGo(a []Float16) int {
	if len(a) == 0 {
		return -1
	}
	minIdx := 0
	minF := toFloat32Go(a[0])
	for i := 1; i < len(a); i++ {
		f := toFloat32Go(a[i])
		if f < minF {
			minF = f
			minIdx = i
		}
	}
	return minIdx
}

// maxIdxGo returns the index of the maximum value.
// Returns -1 for empty slices.
func maxIdxGo(a []Float16) int {
	if len(a) == 0 {
		return -1
	}
	maxIdx := 0
	maxF := toFloat32Go(a[0])
	for i := 1; i < len(a); i++ {
		f := toFloat32Go(a[i])
		if f > maxF {
			maxF = f
			maxIdx = i
		}
	}
	return maxIdx
}

// addScaledGo computes dst[i] += alpha * s[i].
func addScaledGo(dst []Float16, alpha Float16, s []Float16) {
	alphaF := toFloat32Go(alpha)
	for i := range dst {
		dst[i] = fromFloat32Go(toFloat32Go(dst[i]) + alphaF*toFloat32Go(s[i]))
	}
}

// sumSqDiffGo returns sum((a[i]-b[i])^2) computed in float32. Callers slice a
// and b to equal length; it is shared by the Go fallback and the SIMD remainder.
func sumSqDiffGo(a, b []Float16) float32 {
	var sum float32
	for i := range a {
		d := toFloat32Go(a[i]) - toFloat32Go(b[i])
		sum += d * d
	}
	return sum
}

// sumSqDevGo returns sum((a[i]-mean)^2) computed in float32. Shared by the Go
// fallback and the SIMD remainder.
func sumSqDevGo(a []Float16, mean float32) float32 {
	var sum float32
	for i := range a {
		d := toFloat32Go(a[i]) - mean
		sum += d * d
	}
	return sum
}

// euclideanDistanceGo computes Euclidean distance.
func euclideanDistanceGo(a, b []Float16) float32 {
	n := min(len(a), len(b))
	return float32(math.Sqrt(float64(sumSqDiffGo(a[:n], b[:n]))))
}

// varianceGo computes variance given the mean.
func varianceGo(a []Float16, mean float32) float32 {
	return sumSqDevGo(a, mean) / float32(len(a))
}

// cumulativeSumGo computes cumulative sum.
func cumulativeSumGo(dst, a []Float16) {
	var sum float32
	for i := range dst {
		sum += toFloat32Go(a[i])
		dst[i] = fromFloat32Go(sum)
	}
}

// dotProductBatchGo computes batch dot products.
func dotProductBatchGo(results []float32, rows [][]Float16, vec []Float16) {
	for i, row := range rows {
		results[i] = dotProductGo(row, vec)
	}
}

// accumulateAddGo adds src to dst[offset:].
func accumulateAddGo(dst, src []Float16) {
	for i := range src {
		dst[i] = fromFloat32Go(toFloat32Go(dst[i]) + toFloat32Go(src[i]))
	}
}

// convolveValidGo computes valid convolution.
func convolveValidGo(dst, signal, kernel []Float16) {
	kernelLen := len(kernel)
	for i := range dst {
		var sum float32
		for j := range kernelLen {
			sum += toFloat32Go(signal[i+j]) * toFloat32Go(kernel[j])
		}
		dst[i] = fromFloat32Go(sum)
	}
}

// interleave2Go interleaves two slices.
func interleave2Go(dst, a, b []Float16) {
	for i := range a {
		dst[i*2] = a[i]
		dst[i*2+1] = b[i]
	}
}

// deinterleave2Go deinterleaves a slice.
func deinterleave2Go(a, b, src []Float16) {
	for i := range a {
		a[i] = src[i*2]
		b[i] = src[i*2+1]
	}
}

// clampScaleGo performs fused clamp and scale.
func clampScaleGo(dst, src []Float16, minVal, maxVal, scale Float16) {
	minF := toFloat32Go(minVal)
	maxF := toFloat32Go(maxVal)
	scaleF := toFloat32Go(scale)
	for i := range dst {
		f := toFloat32Go(src[i])
		if f < minF {
			f = minF
		}
		if f > maxF { // not else: maxF wins when the bounds are reversed, as in the kernels
			f = maxF
		}
		dst[i] = fromFloat32Go((f - minF) * scaleF)
	}
}
