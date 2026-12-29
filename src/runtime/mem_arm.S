//go:build arm

.syntax unified
.thumb

// bool __sigo_memiszero(const void *ptr, size_t len)
// Returns 1 if all len bytes at ptr are zero, 0 otherwise.
.section .text.__sigo_memiszero, "ax", %progbits
.balign 4
.global __sigo_memiszero
.type __sigo_memiszero, %function
.thumb_func
__sigo_memiszero:
#ifdef __thumb2__
.Lzero_align:
    cbz   r1, .Lzero_true
    tst   r0, #3
    beq   .Lzero_aligned
    ldrb  r2, [r0], #1
    cbnz  r2, .Lzero_false
    subs  r1, r1, #1
    b     .Lzero_align

.Lzero_aligned:
    cmp   r1, #16
    blo   .Lzero_word
    push  {r4, r5}
.Lzero_loop16:
    ldmia r0!, {r2, r3, r4, r5}
    orrs  r2, r2, r3
    orrs  r4, r4, r5
    orrs  r2, r2, r4
    bne   .Lzero_false_pop
    subs  r1, r1, #16
    cmp   r1, #16
    bhs   .Lzero_loop16
    pop   {r4, r5}

.Lzero_word:
    cmp   r1, #4
    blo   .Lzero_tail
    ldr   r2, [r0], #4
    cbnz  r2, .Lzero_false
    subs  r1, r1, #4
    b     .Lzero_word

.Lzero_tail:
    cbz   r1, .Lzero_true
    ldrb  r2, [r0], #1
    cbnz  r2, .Lzero_false
    subs  r1, r1, #1
    b     .Lzero_tail

.Lzero_false_pop:
    pop   {r4, r5}
.Lzero_false:
    movs  r0, #0
    bx    lr
.Lzero_true:
    movs  r0, #1
    bx    lr
#else
    movs  r3, #3
.Lzero_align_t1:
    cmp   r1, #0
    beq   .Lzero_true_t1
    tst   r0, r3
    beq   .Lzero_word_t1
    ldrb  r2, [r0]
    cmp   r2, #0
    bne   .Lzero_false_t1
    adds  r0, r0, #1
    subs  r1, r1, #1
    b     .Lzero_align_t1

.Lzero_word_t1:
    cmp   r1, #4
    blo   .Lzero_tail_t1
    ldr   r2, [r0]
    cmp   r2, #0
    bne   .Lzero_false_t1
    adds  r0, r0, #4
    subs  r1, r1, #4
    b     .Lzero_word_t1

.Lzero_tail_t1:
    cmp   r1, #0
    beq   .Lzero_true_t1
    ldrb  r2, [r0]
    cmp   r2, #0
    bne   .Lzero_false_t1
    adds  r0, r0, #1
    subs  r1, r1, #1
    b     .Lzero_tail_t1

.Lzero_false_t1:
    movs  r0, #0
    bx    lr
.Lzero_true_t1:
    movs  r0, #1
    bx    lr
#endif
.size __sigo_memiszero, .-__sigo_memiszero

// bool __sigo_memequal(const void *lhs, const void *rhs, size_t len)
// Returns 1 if the len bytes at lhs and rhs are identical, 0 otherwise.
.section .text.__sigo_memequal, "ax", %progbits
.balign 4
.global __sigo_memequal
.type __sigo_memequal, %function
.thumb_func
__sigo_memequal:
#ifdef __thumb2__
    eors  r3, r0, r1
    tst   r3, #3
    bne   .Leq_tail

.Leq_align:
    cbz   r2, .Leq_true
    tst   r0, #3
    beq   .Leq_aligned
    ldrb  r3, [r0], #1
    ldrb  r12, [r1], #1
    cmp   r3, r12
    bne   .Leq_false
    subs  r2, r2, #1
    b     .Leq_align

.Leq_aligned:
    cmp   r2, #16
    blo   .Leq_word
    push  {r4, r5, r6, r7}
.Leq_loop16:
    ldmia r0!, {r3, r4, r5, r6}
    ldr   r7, [r1, #0]
    eors  r3, r3, r7
    ldr   r7, [r1, #4]
    eors  r4, r4, r7
    ldr   r7, [r1, #8]
    eors  r5, r5, r7
    ldr   r7, [r1, #12]
    eors  r6, r6, r7
    orrs  r3, r3, r4
    orrs  r5, r5, r6
    orrs  r3, r3, r5
    bne   .Leq_false_pop
    adds  r1, r1, #16
    subs  r2, r2, #16
    cmp   r2, #16
    bhs   .Leq_loop16
    pop   {r4, r5, r6, r7}

.Leq_word:
    cmp   r2, #4
    blo   .Leq_tail
    ldr   r3, [r0], #4
    ldr   r12, [r1], #4
    cmp   r3, r12
    bne   .Leq_false
    subs  r2, r2, #4
    b     .Leq_word

.Leq_tail:
    cbz   r2, .Leq_true
    ldrb  r3, [r0], #1
    ldrb  r12, [r1], #1
    cmp   r3, r12
    bne   .Leq_false
    subs  r2, r2, #1
    b     .Leq_tail

.Leq_false_pop:
    pop   {r4, r5, r6, r7}
.Leq_false:
    movs  r0, #0
    bx    lr
.Leq_true:
    movs  r0, #1
    bx    lr
#else
    push  {r4}
    mov   r3, r0
    eors  r3, r3, r1
    movs  r4, #3
    tst   r3, r4
    bne   .Leq_tail_t1

.Leq_align_t1:
    cmp   r2, #0
    beq   .Leq_true_t1
    movs  r4, #3
    tst   r0, r4
    beq   .Leq_word_t1
    ldrb  r3, [r0]
    ldrb  r4, [r1]
    cmp   r3, r4
    bne   .Leq_false_t1
    adds  r0, r0, #1
    adds  r1, r1, #1
    subs  r2, r2, #1
    b     .Leq_align_t1

.Leq_word_t1:
    cmp   r2, #4
    blo   .Leq_tail_t1
    ldr   r3, [r0]
    ldr   r4, [r1]
    cmp   r3, r4
    bne   .Leq_false_t1
    adds  r0, r0, #4
    adds  r1, r1, #4
    subs  r2, r2, #4
    b     .Leq_word_t1

.Leq_tail_t1:
    cmp   r2, #0
    beq   .Leq_true_t1
    ldrb  r3, [r0]
    ldrb  r4, [r1]
    cmp   r3, r4
    bne   .Leq_false_t1
    adds  r0, r0, #1
    adds  r1, r1, #1
    subs  r2, r2, #1
    b     .Leq_tail_t1

.Leq_false_t1:
    movs  r0, #0
    pop   {r4}
    bx    lr
.Leq_true_t1:
    movs  r0, #1
    pop   {r4}
    bx    lr
#endif
.size __sigo_memequal, .-__sigo_memequal
