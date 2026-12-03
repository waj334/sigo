package main

import (
	"asm"
	"asm/register"
	"fmt"
	"math"
)

// addSub computes both x+y and x-y in a single inline block, demonstrating
// multiple output constraints and early-clobber reservation (asm.Reserve).
func addSub(x, y int) (sum, diff int) {
	asm.Inline(`
	adds {{sum}}, {{x}}, {{y}}
	subs {{diff}}, {{x}}, {{y}}`,
		asm.Out(register.L, &sum, asm.Reserve),
		asm.Out(register.L, &diff),
		asm.In(register.L, x),
		asm.In(register.L, y),
		asm.Clobber(register.CC))
	return sum, diff
}

// bswap32 reverses the byte order of a 32-bit word in one cycle using REV
// (e.g. converting between little-endian and big-endian network/SPI payloads).
func bswap32(v uint32) uint32 {
	var out uint32
	asm.Inline("rev {{out}}, {{v}}",
		asm.Out(register.L, &out),
		asm.In(register.L, v))
	return out
}

// bswap16x2 swaps the byte order of two packed 16-bit halfwords simultaneously
// in one cycle using REV16 (e.g. byte-swapping two RGB565 pixels at once).
func bswap16x2(v uint32) uint32 {
	var out uint32
	asm.Inline("rev16 {{out}}, {{v}}",
		asm.Out(register.L, &out),
		asm.In(register.L, v))
	return out
}

// delayCycles executes a deterministic, tight busy-wait loop for sub-microsecond
// hardware timing that compiler optimizations will not eliminate.
func delayCycles(loops uint32) {
	if loops == 0 {
		return
	}
	asm.Inline(`
1:
	subs {{loops}}, #1
	bne 1b`,
		asm.InOut(register.L, &loops),
		asm.Clobber(register.CC))
}

func main() {
	fmt.Println("=== ARM Inline Assembly Examples ===")

	sum, diff := addSub(42, 15)
	fmt.Printf("addSub(42, 15)               = sum:%d, diff:%d\n", sum, diff)

	const word = uint32(0x12345678)
	fmt.Printf("bswap32(0x%08X)          = 0x%08X\n", word, bswap32(word))

	const pixels = uint32(0x1234ABCD)
	fmt.Printf("bswap16x2(0x%08X)        = 0x%08X\n", pixels, bswap16x2(pixels))

	const mask = uint32(0xB4000001)
	fmt.Printf("rbit32(0x%08X)           = 0x%08X\n", mask, rbit32(mask))

	const irqBitmap = uint32(0x00100800)
	fmt.Printf("clz32(0x%08X)            = %d\n", irqBitmap, clz32(irqBitmap))
	fmt.Printf("ctz32(0x%08X)            = %d\n", irqBitmap, ctz32(irqBitmap))

	fmt.Printf("ssat16(50000 / -50000)       = %d / %d\n", ssat16(50000), ssat16(-50000))
	fmt.Printf("usat12(-250 / 2048 / 9000)   = %d / %d / %d\n", usat12(-250), usat12(2048), usat12(9000))
	fmt.Printf("qadd32(MaxInt32-10, 100)     = %d\n", qadd32(math.MaxInt32-10, 100))

	samples := []int16{100, -200, 300, -400, 500, 600}
	coeffs := []int16{1, 2, 3, 4, 5, 6}
	fmt.Printf("dotProductI16(6 taps)        = %d\n", dotProductI16(samples, coeffs))

	fmt.Printf("sqrtF32(2.0)                 = %.6f\n", float64(sqrtF32(2.0)))
	fmt.Printf("fmaF32(1.5, 2.5, 0.25)       = %.6f\n", float64(fmaF32(1.5, 2.5, 0.25)))

	delayCycles(1000)
	fmt.Println("delayCycles(1000)            = done")
}
