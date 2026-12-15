// CMSIS flash algorithm for a Winbond W25Q64 (8 MB) on the QUADSPI bank 1
// pins of WeAct-style STM32H750VB core boards (EC Buying and others):
//
//	CLK PB2 (AF9)   NCS PB6 (AF10)   IO0 PD11 (AF9)   IO1 PD12 (AF9)
//	IO2 PE2 (AF9)   IO3 PD13 (AF9)
//
// the wiring chip/arm/cortexm/platform/st/stm32h7x3/qspiboot.S assumes. It
// programs the QSPI half of stm32h750vb-qspi images, at 0x90000000.
//
// A debug probe loads the algorithm anywhere in RAM and calls its entry
// points, so it keeps no state in memory: every constant is an immediate or
// a PC-relative literal (built with -fropi, no data section). Erase and
// program use single-line commands, which need no QE bit; UnInit leaves the
// chip in memory-mapped Fast Read (0Bh) so probes can verify by reading the
// window.

#include <stdint.h>

#define REG(addr) (*(volatile uint32_t *)(addr))

#define RCC_AHB3ENR REG(0x580244D4)
#define RCC_AHB4ENR REG(0x580244E0)
#define AHB3ENR_QSPIEN (1u << 14)
#define AHB4ENR_GPIOBDE ((1u << 1) | (1u << 3) | (1u << 4))

#define GPIOB 0x58020400u
#define GPIOD 0x58020C00u
#define GPIOE 0x58021000u
#define MODER 0x00u
#define OSPEEDR 0x08u
#define PUPDR 0x0Cu
#define AFRL 0x20u
#define AFRH 0x24u

#define QSPI 0x52005000u
#define QSPI_CR REG(QSPI + 0x00)
#define QSPI_DCR REG(QSPI + 0x04)
#define QSPI_SR REG(QSPI + 0x08)
#define QSPI_FCR REG(QSPI + 0x0C)
#define QSPI_DLR REG(QSPI + 0x10)
#define QSPI_CCR REG(QSPI + 0x14)
#define QSPI_AR REG(QSPI + 0x18)
#define QSPI_DR8 (*(volatile uint8_t *)(QSPI + 0x20))

#define CR_EN (1u << 0)
#define CR_ABORT (1u << 1)
#define CR_SSHIFT (1u << 4)
#define CR_PRESCALER(n) ((uint32_t)(n) << 24)
#define SR_TEF (1u << 0)
#define SR_TCF (1u << 1)
#define SR_FTF (1u << 2)
#define SR_BUSY (1u << 5)

// CCR fields.
#define INSTR(i) ((uint32_t)(i))
#define IMODE1 (1u << 8)
#define ADMODE1 (1u << 10)
#define ADSIZE24 (2u << 12)
#define DCYC(n) ((uint32_t)(n) << 18)
#define DMODE1 (1u << 24)
#define FMODE_WRITE (0u << 26)
#define FMODE_READ (1u << 26)
#define FMODE_MMAP (3u << 26)

#define FLASH_BASE 0x90000000u
#define FLASH_SIZE 0x00800000u
#define SECTOR_SIZE 0x1000u
#define PAGE_SIZE 0x100u

// W25Q64 commands.
#define CMD_WREN 0x06
#define CMD_RDSR1 0x05
#define CMD_PP 0x02
#define CMD_SE 0x20
#define CMD_CE 0xC7
#define CMD_FAST_READ 0x0B
#define CMD_RSTEN 0x66
#define CMD_RST 0x99
#define SR1_BUSY 0x01

// Every wait is bounded: a missing or unwired flash fails the call
// instead of hanging the probe. Chip erase takes up to 100 s.
#define SPIN_SHORT 1000000u
#define SPIN_LONG 0xFFFFFFFFu

static void set_field(uint32_t port, uint32_t reg, uint32_t mask, uint32_t value) {
	volatile uint32_t *r = (volatile uint32_t *)(port + reg);
	*r = (*r & ~mask) | value;
}

static void pins_init(void) {
	// PB2 CLK (AF9), PB6 NCS (AF10, pull-up).
	set_field(GPIOB, MODER, (3u << 4) | (3u << 12), (2u << 4) | (2u << 12));
	set_field(GPIOB, OSPEEDR, (3u << 4) | (3u << 12), (3u << 4) | (3u << 12));
	set_field(GPIOB, PUPDR, (3u << 4) | (3u << 12), 1u << 12);
	set_field(GPIOB, AFRL, (0xFu << 8) | (0xFu << 24), (9u << 8) | (10u << 24));
	// PD11, PD12, PD13: IO0, IO1, IO3 (AF9).
	set_field(GPIOD, MODER, (3u << 22) | (3u << 24) | (3u << 26), (2u << 22) | (2u << 24) | (2u << 26));
	set_field(GPIOD, OSPEEDR, (3u << 22) | (3u << 24) | (3u << 26), (3u << 22) | (3u << 24) | (3u << 26));
	set_field(GPIOD, PUPDR, (3u << 22) | (3u << 24) | (3u << 26), 0);
	set_field(GPIOD, AFRH, (0xFu << 12) | (0xFu << 16) | (0xFu << 20), (9u << 12) | (9u << 16) | (9u << 20));
	// PE2: IO2 (AF9).
	set_field(GPIOE, MODER, 3u << 4, 2u << 4);
	set_field(GPIOE, OSPEEDR, 3u << 4, 3u << 4);
	set_field(GPIOE, PUPDR, 3u << 4, 0);
	set_field(GPIOE, AFRL, 0xFu << 8, 9u << 8);
}

static int wait_idle(void) {
	for (uint32_t n = SPIN_SHORT; n; n--) {
		if (!(QSPI_SR & SR_BUSY)) {
			return 0;
		}
	}
	return 1;
}

static int wait_tcf(void) {
	for (uint32_t n = SPIN_SHORT; n; n--) {
		uint32_t sr = QSPI_SR;
		if (sr & SR_TEF) {
			QSPI_FCR = SR_TEF;
			return 1;
		}
		if (sr & SR_TCF) {
			QSPI_FCR = SR_TCF;
			return 0;
		}
	}
	return 1;
}

// abort stops any command, including memory-mapped mode.
static int abort_command(void) {
	QSPI_CR |= CR_ABORT;
	for (uint32_t n = SPIN_SHORT; n; n--) {
		if (!(QSPI_CR & CR_ABORT)) {
			return wait_idle();
		}
	}
	return 1;
}

// command sends an instruction with no address or data.
static int command(uint32_t instr) {
	if (wait_idle()) {
		return 1;
	}
	QSPI_CCR = INSTR(instr) | IMODE1 | FMODE_WRITE;
	return wait_tcf();
}

static int read_sr1(uint8_t *sr) {
	if (wait_idle()) {
		return 1;
	}
	QSPI_DLR = 0;
	QSPI_CCR = INSTR(CMD_RDSR1) | IMODE1 | DMODE1 | FMODE_READ;
	if (wait_tcf()) {
		return 1;
	}
	*sr = QSPI_DR8;
	return 0;
}

// wait_ready polls the flash's BUSY bit for up to spins status reads.
static int wait_ready(uint32_t spins) {
	for (uint32_t n = spins; n; n--) {
		uint8_t sr;
		if (read_sr1(&sr)) {
			return 1;
		}
		if (!(sr & SR1_BUSY)) {
			return 0;
		}
	}
	return 1;
}

int Init(unsigned long adr, unsigned long clk, unsigned long fnc) {
	(void)adr;
	(void)clk;
	(void)fnc;

	RCC_AHB4ENR |= AHB4ENR_GPIOBDE;
	RCC_AHB3ENR |= AHB3ENR_QSPIEN;
	(void)RCC_AHB3ENR;
	pins_init();

	// The application may have left QUADSPI memory-mapped.
	if ((QSPI_CR & CR_EN) && abort_command()) {
		return 1;
	}
	QSPI_CR = 0;
	// 8 MB (FSIZE 22); NCS high for 6 cycles between commands.
	QSPI_DCR = (22u << 16) | (5u << 8);
	// Kernel clock (HCLK3: 64 MHz out of reset, up to 240 MHz) / 3.
	QSPI_CR = CR_PRESCALER(2) | CR_SSHIFT | CR_EN;
	QSPI_FCR = 0x1Bu;

	if (command(CMD_RSTEN) || command(CMD_RST)) {
		return 1;
	}
	for (volatile uint32_t n = 10000; n; n--) {
		// tRST: 30 µs
	}
	return wait_ready(SPIN_SHORT);
}

int UnInit(unsigned long fnc) {
	(void)fnc;
	if (wait_idle()) {
		return 1;
	}
	QSPI_CCR = INSTR(CMD_FAST_READ) | IMODE1 | ADMODE1 | ADSIZE24 | DCYC(8) | DMODE1 | FMODE_MMAP;
	return 0;
}

static int write_enable(void) { return command(CMD_WREN); }

int EraseSector(unsigned long adr) {
	if (write_enable() || wait_idle()) {
		return 1;
	}
	QSPI_CCR = INSTR(CMD_SE) | IMODE1 | ADMODE1 | ADSIZE24 | FMODE_WRITE;
	QSPI_AR = (uint32_t)(adr - FLASH_BASE) & (FLASH_SIZE - 1);
	if (wait_tcf()) {
		return 1;
	}
	return wait_ready(SPIN_LONG); // tSE: up to 400 ms
}

int EraseChip(void) {
	if (write_enable() || command(CMD_CE)) {
		return 1;
	}
	return wait_ready(SPIN_LONG);
}

// program writes n bytes (1..256) that stay within one flash page.
static int program(uint32_t off, uint32_t n, const uint8_t *buf) {
	if (write_enable() || wait_idle()) {
		return 1;
	}
	QSPI_DLR = n - 1;
	QSPI_CCR = INSTR(CMD_PP) | IMODE1 | ADMODE1 | ADSIZE24 | DMODE1 | FMODE_WRITE;
	QSPI_AR = off;
	for (uint32_t i = 0; i < n; i++) {
		uint32_t spins = SPIN_SHORT;
		while (!(QSPI_SR & SR_FTF)) {
			if (--spins == 0) {
				return 1;
			}
		}
		QSPI_DR8 = buf[i];
	}
	if (wait_tcf()) {
		return 1;
	}
	return wait_ready(SPIN_SHORT); // tPP: up to 3 ms
}

int ProgramPage(unsigned long adr, unsigned long sz, unsigned char *buf) {
	uint32_t off = (uint32_t)(adr - FLASH_BASE) & (FLASH_SIZE - 1);
	while (sz) {
		uint32_t n = PAGE_SIZE - (off & (PAGE_SIZE - 1));
		if (n > sz) {
			n = sz;
		}
		if (program(off, n, buf)) {
			return 1;
		}
		off += n;
		buf += n;
		sz -= n;
	}
	return 0;
}

// PrgData holds no state (see the top of the file); hosts expect the
// section, so it carries one unused word.
__attribute__((section("PrgData"), used)) const uint32_t prg_data_placeholder = 0;

// FlashDevice is the CMSIS descriptor the host reads; the algorithm never
// touches it.
struct FlashSector {
	uint32_t size;
	uint32_t offset;
};

struct FlashDeviceDesc {
	uint16_t vers;
	char name[128];
	uint16_t type;
	uint32_t addr;
	uint32_t size;
	uint32_t page;
	uint32_t reserved;
	uint8_t empty;
	uint32_t prog_timeout;
	uint32_t erase_timeout;
	struct FlashSector sectors[2];
};

__attribute__((section("DevDscr"), used)) const struct FlashDeviceDesc FlashDevice = {
	0x0101,
	"STM32H750 W25Q64 QSPI (WeAct pinout)",
	5, // EXTSPI
	FLASH_BASE,
	FLASH_SIZE,
	PAGE_SIZE,
	0,
	0xFF,
	100,  // page program, ms
	6000, // sector erase, ms
	{{SECTOR_SIZE, 0x000000}, {0xFFFFFFFFu, 0xFFFFFFFFu}},
};
