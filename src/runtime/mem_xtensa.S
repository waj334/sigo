//go:build xtensa

// bool __sigo_memiszero(const void *ptr, size_t len)
// Windowed ABI: a2 = ptr, a3 = len, return in a2 (0 or 1).
.section .text.__sigo_memiszero, "ax", @progbits
.balign 4
.global __sigo_memiszero
.type __sigo_memiszero, @function
__sigo_memiszero:
    entry a1, 32
.Lzero_align:
    beqz  a3, .Lzero_true
    extui a4, a2, 0, 2
    beqz  a4, .Lzero_aligned
    l8ui  a5, a2, 0
    bnez  a5, .Lzero_false
    addi  a2, a2, 1
    addi  a3, a3, -1
    j     .Lzero_align

.Lzero_aligned:
    bltui a3, 16, .Lzero_word
    l32i  a4, a2, 0
    l32i  a5, a2, 4
    l32i  a6, a2, 8
    l32i  a7, a2, 12
    or    a4, a4, a5
    or    a6, a6, a7
    or    a4, a4, a6
    bnez  a4, .Lzero_false
    addi  a2, a2, 16
    addi  a3, a3, -16
    j     .Lzero_aligned

.Lzero_word:
    bltui a3, 4, .Lzero_tail
    l32i  a4, a2, 0
    bnez  a4, .Lzero_false
    addi  a2, a2, 4
    addi  a3, a3, -4
    j     .Lzero_word

.Lzero_tail:
    beqz  a3, .Lzero_true
    l8ui  a4, a2, 0
    bnez  a4, .Lzero_false
    addi  a2, a2, 1
    addi  a3, a3, -1
    j     .Lzero_tail

.Lzero_false:
    movi  a2, 0
    retw
.Lzero_true:
    movi  a2, 1
    retw
.size __sigo_memiszero, .-__sigo_memiszero

// bool __sigo_memequal(const void *lhs, const void *rhs, size_t len)
// Windowed ABI: a2 = lhs, a3 = rhs, a4 = len, return in a2 (0 or 1).
.section .text.__sigo_memequal, "ax", @progbits
.balign 4
.global __sigo_memequal
.type __sigo_memequal, @function
__sigo_memequal:
    entry a1, 32
    xor   a5, a2, a3
    extui a5, a5, 0, 2
    bnez  a5, .Leq_tail

.Leq_align:
    beqz  a4, .Leq_true
    extui a5, a2, 0, 2
    beqz  a5, .Leq_aligned
    l8ui  a6, a2, 0
    l8ui  a7, a3, 0
    bne   a6, a7, .Leq_false
    addi  a2, a2, 1
    addi  a3, a3, 1
    addi  a4, a4, -1
    j     .Leq_align

.Leq_aligned:
    bltui a4, 16, .Leq_word
    l32i  a5, a2, 0
    l32i  a6, a3, 0
    xor   a5, a5, a6
    l32i  a6, a2, 4
    l32i  a7, a3, 4
    xor   a6, a6, a7
    or    a5, a5, a6
    l32i  a6, a2, 8
    l32i  a7, a3, 8
    xor   a6, a6, a7
    or    a5, a5, a6
    l32i  a6, a2, 12
    l32i  a7, a3, 12
    xor   a6, a6, a7
    or    a5, a5, a6
    bnez  a5, .Leq_false
    addi  a2, a2, 16
    addi  a3, a3, 16
    addi  a4, a4, -16
    j     .Leq_aligned

.Leq_word:
    bltui a4, 4, .Leq_tail
    l32i  a5, a2, 0
    l32i  a6, a3, 0
    bne   a5, a6, .Leq_false
    addi  a2, a2, 4
    addi  a3, a3, 4
    addi  a4, a4, -4
    j     .Leq_word

.Leq_tail:
    beqz  a4, .Leq_true
    l8ui  a5, a2, 0
    l8ui  a6, a3, 0
    bne   a5, a6, .Leq_false
    addi  a2, a2, 1
    addi  a3, a3, 1
    addi  a4, a4, -1
    j     .Leq_tail

.Leq_false:
    movi  a2, 0
    retw
.Leq_true:
    movi  a2, 1
    retw
.size __sigo_memequal, .-__sigo_memequal
