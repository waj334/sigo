/* CMSIS flash algorithm layout: position-independent code at 0 (PrgCode),
 * its data right after (PrgData: one placeholder word from the source, as
 * tools expect the section), and the FlashDevice
 * descriptor (DevDscr), which only the host reads. */
SECTIONS
{
  PrgCode 0 : { *(.text .text.*) *(.rodata .rodata.*) }
  PrgData : { KEEP(*(PrgData)) *(.data .data.*) *(.bss .bss.* COMMON) }
  DevDscr : { KEEP(*(DevDscr)) }
  /DISCARD/ : { *(.ARM.exidx*) *(.comment) }
}
