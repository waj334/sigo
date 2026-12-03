//go:build !fpu

package main

import "math"

func sqrtF32(x float32) float32 {
	return float32(math.Sqrt(float64(x)))
}

func fmaF32(a, b, c float32) float32 {
	return float32(math.FMA(float64(a), float64(b), float64(c)))
}
