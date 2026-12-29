//go:build riscv

// bool __sigo_memiszero(const void *ptr, size_t len)
// Returns 1 if all len bytes at ptr are zero, 0 otherwise.
.section .text.__sigo_memiszero, "ax", @progbits
.balign 4
.global __sigo_memiszero
.type __sigo_memiszero, @function
__sigo_memiszero:
.Lzero_align:
    beqz  a1, .Lzero_true
    andi  t0, a0, 3
    beqz  t0, .Lzero_aligned
    lbu   t1, 0(a0)
    bnez  t1, .Lzero_false
    addi  a0, a0, 1
    addi  a1, a1, -1
    j     .Lzero_align

.Lzero_aligned:
    li    t4, 16
.Lzero_loop16:
    bltu  a1, t4, .Lzero_word
    lw    t0, 0(a0)
    lw    t1, 4(a0)
    lw    t2, 8(a0)
    lw    t3, 12(a0)
    or    t0, t0, t1
    or    t2, t2, t3
    or    t0, t0, t2
    bnez  t0, .Lzero_false
    addi  a0, a0, 16
    addi  a1, a1, -16
    j     .Lzero_loop16

.Lzero_word:
    li    t4, 4
.Lzero_loop4:
    bltu  a1, t4, .Lzero_tail
    lw    t0, 0(a0)
    bnez  t0, .Lzero_false
    addi  a0, a0, 4
    addi  a1, a1, -4
    j     .Lzero_loop4

.Lzero_tail:
    beqz  a1, .Lzero_true
    lbu   t0, 0(a0)
    bnez  t0, .Lzero_false
    addi  a0, a0, 1
    addi  a1, a1, -1
    j     .Lzero_tail

.Lzero_false:
    li    a0, 0
    ret
.Lzero_true:
    li    a0, 1
    ret
.size __sigo_memiszero, .-__sigo_memiszero

// bool __sigo_memequal(const void *lhs, const void *rhs, size_t len)
// Returns 1 if the len bytes at lhs and rhs are identical, 0 otherwise.
.section .text.__sigo_memequal, "ax", @progbits
.balign 4
.global __sigo_memequal
.type __sigo_memequal, @function
__sigo_memequal:
    xor   t0, a0, a1
    andi  t0, t0, 3
    bnez  t0, .Leq_tail

.Leq_align:
    beqz  a2, .Leq_true
    andi  t0, a0, 3
    beqz  t0, .Leq_aligned
    lbu   t1, 0(a0)
    lbu   t2, 0(a1)
    bne   t1, t2, .Leq_false
    addi  a0, a0, 1
    addi  a1, a1, 1
    addi  a2, a2, -1
    j     .Leq_align

.Leq_aligned:
    li    t4, 16
.Leq_loop16:
    bltu  a2, t4, .Leq_word
    lw    t0, 0(a0)
    lw    t1, 0(a1)
    xor   t0, t0, t1
    lw    t2, 4(a0)
    lw    t3, 4(a1)
    xor   t2, t2, t3
    or    t0, t0, t2
    lw    t1, 8(a0)
    lw    t2, 8(a1)
    xor   t1, t1, t2
    or    t0, t0, t1
    lw    t2, 12(a0)
    lw    t3, 12(a1)
    xor   t2, t2, t3
    or    t0, t0, t2
    bnez  t0, .Leq_false
    addi  a0, a0, 16
    addi  a1, a1, 16
    addi  a2, a2, -16
    j     .Leq_loop16

.Leq_word:
    li    t4, 4
.Leq_loop4:
    bltu  a2, t4, .Leq_tail
    lw    t0, 0(a0)
    lw    t1, 0(a1)
    bne   t0, t1, .Leq_false
    addi  a0, a0, 4
    addi  a1, a1, 4
    addi  a2, a2, -4
    j     .Leq_loop4

.Leq_tail:
    beqz  a2, .Leq_true
    lbu   t0, 0(a0)
    lbu   t1, 0(a1)
    bne   t0, t1, .Leq_false
    addi  a0, a0, 1
    addi  a1, a1, 1
    addi  a2, a2, -1
    j     .Leq_tail

.Leq_false:
    li    a0, 0
    ret
.Leq_true:
    li    a0, 1
    ret
.size __sigo_memequal, .-__sigo_memequal
