MEMORY
{
    FLASH (rx)  : ORIGIN = 0x10000000, LENGTH = 512K
    SRAM  (rwx) : ORIGIN = 0x20000000, LENGTH = 256K
    IPC   (rwx) : ORIGIN = 0x20080000, LENGTH = 8K
}

REGION_ALIAS("TEXT",  FLASH);
REGION_ALIAS("RAM",   SRAM);
REGION_ALIAS("HEAP",  SRAM);
REGION_ALIAS("STACK", SRAM);

SECTIONS
{
    .flash (NOLOAD) : ALIGN(32)
    {
        __flash_start = .;
        KEEP(*(.flash))
        KEEP(*(.flash.*))
        . = ALIGN(32);
        __flash_end = .;
    } > FLASH

    .sram (NOLOAD) : ALIGN(32)
    {
        __sram_start = .;
        KEEP(*(.sram))
        KEEP(*(.sram.*))
        . = ALIGN(32);
        __sram_end = .;
    } > SRAM
}

#define IPC_REGION IPC
__stack_size = 8K;
#define POST_VECTOR_SECTIONS . = ALIGN(4); KEEP(*(.picobin_block))
#include <program.ld>
