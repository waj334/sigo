#!/bin/sh
# Builds STM32H750_W25Q64.FLM with SiGo's bundled clang and ld.lld. The
# result is committed and embedded in the programmer, so this only reruns
# when the source changes.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
bin=${SIGO_BIN:-$here/../../../../../bin}
out=$here/../../STM32H750_W25Q64.FLM
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

"$bin/clang" --target=thumbv7em-none-eabi -mcpu=cortex-m7 -mthumb -mfloat-abi=soft \
	-Os -ffreestanding -fno-builtin -fno-jump-tables -fropi -fno-common \
	-ffunction-sections -Wall -Wextra -Werror \
	-c "$here/stm32h750_w25q64.c" -o "$tmp/algo.o"
"$bin/ld.lld" -T "$here/flm.ld" --no-dynamic-linker --gc-sections -N -e Init \
	--undefined=Init --undefined=UnInit --undefined=EraseSector \
	--undefined=EraseChip --undefined=ProgramPage --undefined=FlashDevice \
	"$tmp/algo.o" -o "$out"
echo "wrote $out"
