//go:build !armv7em

package main

import "math"

func ssat16(v int32) int16 {
	if v > math.MaxInt16 {
		return math.MaxInt16
	}
	if v < math.MinInt16 {
		return math.MinInt16
	}
	return int16(v)
}

func usat12(v int32) uint16 {
	if v < 0 {
		return 0
	}
	if v > 4095 {
		return 4095
	}
	return uint16(v)
}

func qadd32(a, b int32) int32 {
	sum := int64(a) + int64(b)
	if sum > math.MaxInt32 {
		return math.MaxInt32
	}
	if sum < math.MinInt32 {
		return math.MinInt32
	}
	return int32(sum)
}

func dotProductI16(a, b []int16) int32 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	var acc int32
	for i := 0; i < n; i++ {
		acc += int32(a[i]) * int32(b[i])
	}
	return acc
}
