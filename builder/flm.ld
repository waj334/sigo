/* Generic CMSIS flash loader layout, used for every .flm output.
 *
 * Hosts look the sections up by name: PrgCode holds code and read-only data,
 * PrgData holds writable data, and DevDscr holds the FlashDevice descriptor.
 *
 * PrgData gets its own PT_LOAD segment: ld.lld resolves R_ARM_SBREL32
 * against the first section of the symbol's segment, and CMSIS hosts set r9
 * to the start of PrgData. One shared segment would make every r9-relative
 * access off by the size of PrgCode.
 */
PHDRS {
  code PT_LOAD;
  data PT_LOAD;
}
SECTIONS {
  PrgCode 0 : { *(.text .text.*) *(.rodata .rodata.*) } :code
  /* Hosts reject a loader without PrgData, so it holds at least one word
   * even when the loader has no writable data. The builder rewrites it as
   * PROGBITS after linking, since some hosts read only its file contents. */
  PrgData : ALIGN(4) { *(.data .data.*) *(.bss .bss.* COMMON) LONG(0) } :data
  DevDscr : { KEEP(*(DevDscr)) } :data
  /DISCARD/ : { *(.init_array*) *(.preinit_array*) *(.fini_array*) *(.ARM.exidx*) *(.ARM.extab*) *(.comment) }
}
