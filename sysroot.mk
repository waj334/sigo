# sysroot.mk -- Build picolibc, compiler-rt builtins, lwIP, and Mbed TLS per target
#               and per optimization level (multilib layout).
#
# Output layout:
#   sysroots/<abi>/
#     include/                  # shared headers (picolibc, lwip, mbedtls, sigo_tls)
#     lib/
#       clang-resource-dir/     # clang builtin headers symlink + default builtins
#       O0/                     # -O0 -g, __PREFER_SIZE_OVER_SPEED=OFF
#       O1/                     # -O1 -g, __PREFER_SIZE_OVER_SPEED=OFF
#       O2/                     # -O2 -g, __PREFER_SIZE_OVER_SPEED=OFF
#       O3/                     # -O3 -g, __PREFER_SIZE_OVER_SPEED=OFF
#       Os/                     # -Os -g, __PREFER_SIZE_OVER_SPEED=ON
#       Oz/                     # -Oz -g, __PREFER_SIZE_OVER_SPEED=ON
#
# Override SYSROOT_OPTS for fast local subset builds, e.g.:
#   make SYSROOT_OPTS="O2 Oz" sysroot-armv8m.main-fp
#
# All components are static-library cross-builds. The compiler must be clang
# (we use --target=, -mthumb, -march=, etc. clang-style flags):
#
#   SYSROOT_CC          path to clang        (defaults to $(CC) if clang,
#                                             else `which clang`)
#   SYSROOT_CXX         path to clang++      (defaults to $(CXX) if clang,
#                                             else `which clang++`)
#   SYSROOT_LD          linker name passed   (defaults to $(LD); ld/lld/
#                       to -fuse-ld=          gold/mold)
#   SYSROOT_AR / SYSROOT_NM / SYSROOT_RANLIB / SYSROOT_STRIP

# ---------------------------------------------------------------------
# Toolchain selection
# ---------------------------------------------------------------------

ROOT_DIR ?= $(CURDIR)

# Prefer SiGo's bundled Clang/LLVM fork so bitcode sysroots always match
# sigoc and bundled ld.lld bitcode format versions.
_BUNDLED_CLANG := $(firstword $(wildcard $(ROOT_DIR)/bin/clang $(ROOT_DIR)/build/llvm/install/bin/clang))

ifneq ($(_BUNDLED_CLANG),)
	SYSROOT_CC ?= $(_BUNDLED_CLANG)
else ifneq (,$(findstring clang,$(CC)))
	SYSROOT_CC ?= $(CC)
else
	SYSROOT_CC ?= $(shell which clang)
endif

ifneq ($(_BUNDLED_CLANG),)
	SYSROOT_CXX ?= $(dir $(_BUNDLED_CLANG))clang++
else ifneq (,$(findstring clang,$(CXX)))
	SYSROOT_CXX ?= $(CXX)
else
	SYSROOT_CXX ?= $(shell which clang++)
endif

SYSROOT_LD ?= $(LD)

ifeq ($(SYSROOT_CC),)
$(error No clang found. Set SYSROOT_CC explicitly or install clang.)
endif

_LLVM_TOOLS_AR := $(firstword $(wildcard $(dir $(realpath $(SYSROOT_CC)))llvm-ar $(ROOT_DIR)/build/llvm/install/bin/llvm-ar))
_SYSROOT_TOOLCHAIN_BIN := $(if $(_LLVM_TOOLS_AR),$(dir $(_LLVM_TOOLS_AR)),)

SYSROOT_AR     ?= $(if $(_SYSROOT_TOOLCHAIN_BIN),$(_SYSROOT_TOOLCHAIN_BIN)llvm-ar,$(shell which llvm-ar))
SYSROOT_NM     ?= $(if $(_SYSROOT_TOOLCHAIN_BIN),$(_SYSROOT_TOOLCHAIN_BIN)llvm-nm,$(shell which llvm-nm))
SYSROOT_RANLIB ?= $(if $(_SYSROOT_TOOLCHAIN_BIN),$(_SYSROOT_TOOLCHAIN_BIN)llvm-ranlib,$(shell which llvm-ranlib))
SYSROOT_STRIP  ?= $(if $(_SYSROOT_TOOLCHAIN_BIN),$(_SYSROOT_TOOLCHAIN_BIN)llvm-strip,$(shell which llvm-strip))

SYSROOT_CLANG_RESOURCE_DIR ?= $(shell $(SYSROOT_CC) -print-resource-dir)

XTENSA_SYSROOT_CC ?= $(ROOT_DIR)/build/toolchain/$(HOST_TARGET)/install/bin/clang
XTENSA_SYSROOT_CLANG_RESOURCE_DIR ?= $(shell test -x "$(XTENSA_SYSROOT_CC)" && "$(XTENSA_SYSROOT_CC)" -print-resource-dir)

CMAKE ?= cmake

# ---------------------------------------------------------------------
# Paths & Optimization Levels
# ---------------------------------------------------------------------
PICOLIBC_SRC            ?= $(CURDIR)/thirdparty/picolibc
COMPILERRT_BUILTINS_SRC ?= $(CURDIR)/thirdparty/llvm-project/compiler-rt/lib/builtins
LWIP_BUILD_SRC          ?= $(CURDIR)/thirdparty/lwip-build
MBEDTLS_BUILD_SRC       ?= $(CURDIR)/thirdparty/mbedtls-build
SYSROOT_OUT             ?= $(CURDIR)/sysroots
BUILD_DIR               ?= $(CURDIR)/build

SYSROOT_OPTS            ?= O0 O1 O2 O3 Os Oz
SYSROOT_PRIMARY_OPT     := $(if $(filter O2,$(SYSROOT_OPTS)),O2,$(firstword $(SYSROOT_OPTS)))
PRUNE_SYSROOT_BUILD     ?= 0

SYSROOT_OPT_CFLAGS_O0      := -O0
SYSROOT_OPT_CFLAGS_O1      := -O1
SYSROOT_OPT_CFLAGS_O2      := -O2
SYSROOT_OPT_CFLAGS_O3      := -O3
SYSROOT_OPT_CFLAGS_Os      := -Os
SYSROOT_OPT_CFLAGS_Oz      := -Oz

SYSROOT_OPT_PREFER_SIZE_O0 := OFF
SYSROOT_OPT_PREFER_SIZE_O1 := OFF
SYSROOT_OPT_PREFER_SIZE_O2 := OFF
SYSROOT_OPT_PREFER_SIZE_O3 := OFF
SYSROOT_OPT_PREFER_SIZE_Os := ON
SYSROOT_OPT_PREFER_SIZE_Oz := ON

# ---------------------------------------------------------------------
# Common bare-metal flags (optimization flag is prepended per opt level)
# ---------------------------------------------------------------------
COMMON_CFLAGS = \
	-g \
	-ffunction-sections \
	-fdata-sections \
	-fno-exceptions \
	-fno-unwind-tables \
	-fno-asynchronous-unwind-tables \
	-ffreestanding \
	-nostdlib

PICOLIBC_COMMON_CFLAGS = \
	-g \
	-ffunction-sections \
	-fdata-sections

CRT_COMMON_CFLAGS = \
	-g \
	-ffunction-sections \
	-fdata-sections \
	-DNDEBUG

# ---------------------------------------------------------------------
# Accumulator
# ---------------------------------------------------------------------
ALL_SYSROOT_TARGETS :=
ALL_SYSROOT_BC_TARGETS :=

# Bitcode ThinLTO sysroot compilation flags: run Clang's thinlto-pre-link
# pipeline at -O2 (lib/bc) or -Oz (lib/bc-size, attaching optsize+minsize
# attributes) so ld.lld performs a single post-import ThinLTO pass.
SYSROOT_BC_CFLAGS  := -O2 -flto=thin
SYSROOT_BCS_CFLAGS := -Oz -flto=thin

# ---------------------------------------------------------------------
# Linker flag derivation
# ---------------------------------------------------------------------
ifneq ($(SYSROOT_LD),)
ifneq ($(SYSROOT_LD),ld)
	_SYSROOT_FUSELD := -fuse-ld=$(SYSROOT_LD)
endif
endif

# ---------------------------------------------------------------------
# Toolchain file generator
#
# Args:
#   $(1) = output path
#   $(2) = clang triple
#   $(3) = cmake system processor
#   $(4) = arch CFLAGS (e.g. -mthumb -march=armv7em+fp)
#   $(5) = sysroot path
#   $(6) = C compiler (and assembler)
#   $(7) = C++ compiler
# ---------------------------------------------------------------------
define generate_toolchain
	@mkdir -p $(dir $(1))
	@printf "\
set(CMAKE_SYSTEM_NAME Generic)\n\
set(CMAKE_SYSTEM_PROCESSOR $(3))\n\
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)\n\
set(CMAKE_C_COMPILER_WORKS 1)\n\
set(CMAKE_CXX_COMPILER_WORKS 1)\n\
set(CMAKE_ASM_COMPILER_WORKS 1)\n\
set(CMAKE_C_COMPILER $(6))\n\
set(CMAKE_CXX_COMPILER $(7))\n\
set(CMAKE_ASM_COMPILER $(6))\n\
set(CMAKE_C_COMPILER_TARGET $(2))\n\
set(CMAKE_CXX_COMPILER_TARGET $(2))\n\
set(CMAKE_ASM_COMPILER_TARGET $(2))\n\
set(CMAKE_AR $(SYSROOT_AR) CACHE FILEPATH \"\")\n\
set(CMAKE_NM $(SYSROOT_NM) CACHE FILEPATH \"\")\n\
set(CMAKE_RANLIB $(SYSROOT_RANLIB) CACHE FILEPATH \"\")\n\
set(CMAKE_STRIP $(SYSROOT_STRIP) CACHE FILEPATH \"\")\n\
set(CMAKE_SYSROOT $(5))\n\
set(CMAKE_FIND_ROOT_PATH $(5))\n\
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)\n\
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)\n\
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)\n\
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)\n\
set(_sigo_arch_flags \"$(4) --rtlib=compiler-rt -resource-dir=$(5)/lib/clang-resource-dir\")\n\
set(_sigo_link_flags \"$(_SYSROOT_FUSELD)\")\n\
set(CMAKE_C_FLAGS_INIT \"\$${_sigo_arch_flags}\")\n\
set(CMAKE_CXX_FLAGS_INIT \"\$${_sigo_arch_flags}\")\n\
set(CMAKE_ASM_FLAGS_INIT \"$(4)\")\n\
set(CMAKE_EXE_LINKER_FLAGS_INIT \"\$${_sigo_link_flags}\")\n\
set(CMAKE_SHARED_LINKER_FLAGS_INIT \"\$${_sigo_link_flags}\")\n\
set(CMAKE_MODULE_LINKER_FLAGS_INIT \"\$${_sigo_link_flags}\")\n\
" > $(1)
endef

# ---------------------------------------------------------------------
# build_sysroot_opt macro -- compiles all 4 static libraries for one
# (target, opt) pair into isolated build/<target>/<opt>/ trees and
# installs archives into sysroots/<target>/lib/<opt>/.
#
# Args:
#   $(1) = target name  (e.g. armv8m.main-fp)
#   $(2) = opt name     (e.g. O2)
# ---------------------------------------------------------------------
define build_sysroot_opt

$(strip $(1))_$(strip $(2))_BD          := $$($(strip $(1))_BUILD)/$(strip $(2))
$(strip $(1))_$(strip $(2))_LIBDIR      := $$($(strip $(1))_SYSROOT)/lib/$(strip $(2))
$(strip $(1))_$(strip $(2))_PICOLIBC_BD := $$($(strip $(1))_$(strip $(2))_BD)/picolibc
$(strip $(1))_$(strip $(2))_CRT_BD      := $$($(strip $(1))_$(strip $(2))_BD)/compiler-rt
$(strip $(1))_$(strip $(2))_LWIP_BD     := $$($(strip $(1))_$(strip $(2))_BD)/lwip
$(strip $(1))_$(strip $(2))_MBEDTLS_BD  := $$($(strip $(1))_$(strip $(2))_BD)/mbedtls
$(strip $(1))_$(strip $(2))_OPTFLAG     := $$(SYSROOT_OPT_CFLAGS_$(strip $(2)))
$(strip $(1))_$(strip $(2))_PREFERSIZE  := $$(SYSROOT_OPT_PREFER_SIZE_$(strip $(2)))

# -- picolibc [target / opt] -----------------------------------------
$$($(strip $(1))_$(strip $(2))_LIBDIR)/libc.a: \
		$$($(strip $(1))_TC) \
		$$($(strip $(1))_RES_DIR)/include
	@echo "---- picolibc [$(strip $(1)) / $(strip $(2))] ----"
	$$(CMAKE) $$(PICOLIBC_SRC) \
		-G Ninja \
		-B $$($(strip $(1))_$(strip $(2))_PICOLIBC_BD) \
		-DCMAKE_TOOLCHAIN_FILE=$$($(strip $(1))_TC) \
		-DCMAKE_BUILD_TYPE=None \
		-DCMAKE_C_FLAGS="$$($(strip $(1))_$(strip $(2))_OPTFLAG) $$(PICOLIBC_COMMON_CFLAGS)" \
		-DCMAKE_INSTALL_PREFIX=$$($(strip $(1))_$(strip $(2))_PICOLIBC_BD)/stage \
		-DCMAKE_INSTALL_INCLUDEDIR=include \
		-DCMAKE_INSTALL_LIBDIR=lib \
		-D__THREAD_LOCAL_STORAGE=OFF \
		-D__THREAD_LOCAL_STORAGE_API=OFF \
		-D__THREAD_LOCAL_STORAGE_STACK_GUARD=OFF \
		-DPOSIX_IO=ON \
		-DPOSIX_CONSOLE=ON \
		-DTINY_STDIO=ON \
		-D__IO_FLOAT=ON \
		-D__PREFER_SIZE_OVER_SPEED=$$($(strip $(1))_$(strip $(2))_PREFERSIZE)
	$$(CMAKE) --build $$($(strip $(1))_$(strip $(2))_PICOLIBC_BD) --target install
	@mkdir -p $$($(strip $(1))_$(strip $(2))_LIBDIR)
	@found=$$$$(find $$($(strip $(1))_$(strip $(2))_PICOLIBC_BD)/stage -name 'libc.a' -print -quit); \
	if [ -z "$$$$found" ]; then \
		echo "ERROR: picolibc built no libc.a for $(strip $(1))/$(strip $(2))" >&2; exit 1; \
	fi; \
	cp -f "$$$$found" "$$@"

# -- compiler-rt builtins [target / opt] -----------------------------
$$($(strip $(1))_$(strip $(2))_LIBDIR)/libclang_rt.builtins.a: \
		$$($(strip $(1))_TC) \
		$$($(strip $(1))_SYSROOT)/include/.picolibc-headers \
		$$($(strip $(1))_RES_DIR)/include
	@echo "---- compiler-rt [$(strip $(1)) / $(strip $(2))] ----"
	$$(CMAKE) $$(COMPILERRT_BUILTINS_SRC) \
		-G Ninja \
		-B $$($(strip $(1))_$(strip $(2))_CRT_BD) \
		-DCMAKE_TOOLCHAIN_FILE=$$($(strip $(1))_TC) \
		-DCMAKE_BUILD_TYPE=None \
		-DCMAKE_C_FLAGS="$$($(strip $(1))_$(strip $(2))_OPTFLAG) $$(CRT_COMMON_CFLAGS)" \
		-DCMAKE_INSTALL_PREFIX=$$($(strip $(1))_$(strip $(2))_CRT_BD)/stage \
		-DBUILD_SHARED_LIBS=OFF \
		-DLLVM_RUNTIMES_BUILD=ON \
		-DCOMPILER_RT_OS_DIR="$$($(strip $(1))_TARGET)" \
		-DCOMPILER_RT_DEFAULT_TARGET_ONLY=ON \
		-DCOMPILER_RT_BAREMETAL_BUILD=ON \
		$$(if $$(filter xtensa%,$$($(strip $(1))_CMAKEARCH)),-DCOMPILER_RT_BUILTINS_ENABLE_PIC=OFF)
	$$(CMAKE) --build $$($(strip $(1))_$(strip $(2))_CRT_BD) --target install
	@mkdir -p $$($(strip $(1))_$(strip $(2))_LIBDIR)
	@installed=$$$$(find $$($(strip $(1))_$(strip $(2))_CRT_BD)/stage -name 'libclang_rt.builtins*.a' -print -quit); \
	if [ -z "$$$$installed" ]; then \
		echo "ERROR: compiler-rt built no library for $(strip $(1))/$(strip $(2))" >&2; exit 1; \
	fi; \
	cp -f "$$$$installed" "$$@"

# -- lwip [target / opt] ---------------------------------------------
$$($(strip $(1))_$(strip $(2))_LIBDIR)/liblwip.a: \
		$$(LWIP_BUILD_SRC)/lwipopts.h \
		$$($(strip $(1))_TC) \
		$$($(strip $(1))_SYSROOT)/include/.picolibc-headers \
		$$($(strip $(1))_RES_DIR)/.builtins-ready
	@echo "---- lwip [$(strip $(1)) / $(strip $(2))] ----"
	@mkdir -p $$(BUILD_DIR)
	@while ! mkdir "$$(BUILD_DIR)/.lwip-cfg.lock" 2>/dev/null; do sleep 0.1; done; \
	trap 'rmdir "$$(BUILD_DIR)/.lwip-cfg.lock" 2>/dev/null || true' EXIT; \
	$$(CMAKE) $$(LWIP_BUILD_SRC) \
		-G Ninja \
		-B $$($(strip $(1))_$(strip $(2))_LWIP_BD) \
		-DCMAKE_TOOLCHAIN_FILE=$$($(strip $(1))_TC) \
		-DCMAKE_BUILD_TYPE=None \
		-DCMAKE_INSTALL_PREFIX=$$($(strip $(1))_$(strip $(2))_LWIP_BD)/stage \
		-DCMAKE_C_FLAGS="$$($(strip $(1))_$(strip $(2))_OPTFLAG) $$(COMMON_CFLAGS)"
	$$(CMAKE) --build $$($(strip $(1))_$(strip $(2))_LWIP_BD) --target install
	@mkdir -p $$($(strip $(1))_$(strip $(2))_LIBDIR)
	cp -f $$($(strip $(1))_$(strip $(2))_LWIP_BD)/stage/lib/liblwip.a "$$@"

# -- mbedtls + sigo_tls [target / opt] -------------------------------
$$($(strip $(1))_$(strip $(2))_LIBDIR)/libsigo_tls.a: \
		$$($(strip $(1))_TC) \
		$$($(strip $(1))_SYSROOT)/include/.picolibc-headers \
		$$($(strip $(1))_RES_DIR)/.builtins-ready \
		$$(wildcard $$(MBEDTLS_BUILD_SRC)/*)
	@echo "---- mbedtls [$(strip $(1)) / $(strip $(2))] ----"
	$$(CMAKE) $$(MBEDTLS_BUILD_SRC) \
		-G Ninja \
		-B $$($(strip $(1))_$(strip $(2))_MBEDTLS_BD) \
		-DCMAKE_TOOLCHAIN_FILE=$$($(strip $(1))_TC) \
		-DCMAKE_BUILD_TYPE=None \
		-DCMAKE_INSTALL_PREFIX=$$($(strip $(1))_$(strip $(2))_MBEDTLS_BD)/stage \
		-DCMAKE_C_FLAGS="$$($(strip $(1))_$(strip $(2))_OPTFLAG) $$(COMMON_CFLAGS)"
	$$(CMAKE) --build $$($(strip $(1))_$(strip $(2))_MBEDTLS_BD) --target install
	@mkdir -p $$($(strip $(1))_$(strip $(2))_LIBDIR)
	@for a in $$($(strip $(1))_$(strip $(2))_MBEDTLS_BD)/stage/lib/*.a; do \
		[ -f "$$$$a" ] && cp -f "$$$$a" "$$($(strip $(1))_$(strip $(2))_LIBDIR)/"; \
	done

.PHONY: sysroot-$(strip $(1))-$(strip $(2))
sysroot-$(strip $(1))-$(strip $(2)): \
	$$($(strip $(1))_SYSROOT)/include/.picolibc-headers \
	$$($(strip $(1))_SYSROOT)/include/.lwip-headers \
	$$($(strip $(1))_SYSROOT)/include/.mbedtls-headers \
	$$($(strip $(1))_RES_DIR)/.builtins-ready \
	$$($(strip $(1))_$(strip $(2))_LIBDIR)/libc.a \
	$$($(strip $(1))_$(strip $(2))_LIBDIR)/libclang_rt.builtins.a \
	$$($(strip $(1))_$(strip $(2))_LIBDIR)/liblwip.a \
	$$($(strip $(1))_$(strip $(2))_LIBDIR)/libsigo_tls.a
ifeq ($$(PRUNE_SYSROOT_BUILD),1)
	rm -rf $$($(strip $(1))_$(strip $(2))_BD)
endif
	@echo "---- sysroot ready: $$($(strip $(1))_$(strip $(2))_LIBDIR) ----"

endef  # build_sysroot_opt

# ---------------------------------------------------------------------
# build_sysroot macro
#
# Arguments:
#   $(1) = target name           (e.g. armv7em-fp)
#   $(2) = clang --target triple (e.g. armv7em-none-eabi)
#   $(3) = arch-specific CFLAGS  (e.g. -mthumb -march=armv7em+fp)
#   $(4) = cmake system proc     (e.g. arm)
#   $(5) = clang to build with   (optional; default SYSROOT_CC)
#   $(6) = clang resource dir    (optional; default SYSROOT_CLANG_RESOURCE_DIR)
# ---------------------------------------------------------------------
define build_sysroot

$(strip $(1))_BUILD     := $$(BUILD_DIR)/$(strip $(1))
$(strip $(1))_SYSROOT   := $$(SYSROOT_OUT)/$(strip $(1))
$(strip $(1))_RES_DIR   := $$($(strip $(1))_SYSROOT)/lib/clang-resource-dir
$(strip $(1))_TC        := $$($(strip $(1))_BUILD)/tc-$(strip $(1)).cmake
$(strip $(1))_TARGET    := $(strip $(2))
$(strip $(1))_ARCHFLAGS := $(strip $(3))
$(strip $(1))_CC_ARCHFLAGS := $$($(strip $(1))_ARCHFLAGS) -resource-dir=$$($(strip $(1))_RES_DIR)
$(strip $(1))_CMAKEARCH := $(strip $(4))
$(strip $(1))_CC        := $(if $(strip $(5)),$(strip $(5)),$$(SYSROOT_CC))
$(strip $(1))_CXX       := $(if $(strip $(5)),$(strip $(5)),$$(SYSROOT_CXX))
$(strip $(1))_CLANG_RES  = $(if $(strip $(6)),$(strip $(6)),$$(SYSROOT_CLANG_RESOURCE_DIR))

# -- Resource dir bootstrap ------------------------------------------
$$($(strip $(1))_RES_DIR)/include:
	@test -x "$$($(strip $(1))_CC)" || command -v "$$($(strip $(1))_CC)" >/dev/null || \
		{ echo "sysroot $(strip $(1)) needs $$($(strip $(1))_CC) (run make toolchain)" >&2; exit 1; }
	@mkdir -p $$(dir $$@)
	ln -sfn $$($(strip $(1))_CLANG_RES)/include $$@

# -- Toolchain file --------------------------------------------------
$$($(strip $(1))_TC):
	$$(call generate_toolchain,$$@,$(strip $(2)),$(strip $(4)),$(strip $(3)),$$($(strip $(1))_SYSROOT),$$($(strip $(1))_CC),$$($(strip $(1))_CXX))

# -- Per-opt library builds ------------------------------------------
$$(foreach _opt,$$(SYSROOT_OPTS),$$(eval $$(call build_sysroot_opt,$(strip $(1)),$$(_opt))))

# -- Shared headers & clang-resource-dir builtins (installed once from primary opt) --
$$($(strip $(1))_SYSROOT)/include/.picolibc-headers: \
		$$($(strip $(1))_$$(SYSROOT_PRIMARY_OPT)_LIBDIR)/libc.a
	@mkdir -p $$($(strip $(1))_SYSROOT)/include
	@cp -a $$($(strip $(1))_$$(SYSROOT_PRIMARY_OPT)_PICOLIBC_BD)/stage/include/. $$($(strip $(1))_SYSROOT)/include/
	@if [ -d "$$($(strip $(1))_SYSROOT)/include/picolibc" ] && \
	    [ ! -f "$$($(strip $(1))_SYSROOT)/include/stdio.h" ]; then \
		for h in $$($(strip $(1))_SYSROOT)/include/picolibc/*; do \
			ln -sfn "$$$$h" "$$($(strip $(1))_SYSROOT)/include/$$$$(basename $$$$h)"; \
		done; \
	fi
	@touch $$@

$$($(strip $(1))_RES_DIR)/.builtins-ready: \
		$$($(strip $(1))_$$(SYSROOT_PRIMARY_OPT)_LIBDIR)/libclang_rt.builtins.a
	@resdir=$$($(strip $(1))_RES_DIR); \
	arch=$$$$(echo $(strip $(2)) | cut -d- -f1); \
	mkdir -p $$$$resdir/lib/$(strip $(2)) $$$$resdir/lib/baremetal; \
	cp -f $$< $$$$resdir/lib/$(strip $(2))/libclang_rt.builtins.a; \
	cp -f $$< $$$$resdir/lib/baremetal/libclang_rt.builtins-$$$$arch.a; \
	cp -f $$< $$$$resdir/lib/$(strip $(2))/libclang_rt.builtins-$$$$arch.a
	@touch $$@

$$($(strip $(1))_SYSROOT)/include/.lwip-headers: \
		$$($(strip $(1))_$$(SYSROOT_PRIMARY_OPT)_LIBDIR)/liblwip.a
	@mkdir -p $$($(strip $(1))_SYSROOT)/include
	@cp -a $$($(strip $(1))_$$(SYSROOT_PRIMARY_OPT)_LWIP_BD)/stage/include/. $$($(strip $(1))_SYSROOT)/include/
	@cp -f $$(LWIP_BUILD_SRC)/lwipopts.h $$($(strip $(1))_SYSROOT)/include/lwipopts.h
	@touch $$@

$$($(strip $(1))_SYSROOT)/include/.mbedtls-headers: \
		$$($(strip $(1))_$$(SYSROOT_PRIMARY_OPT)_LIBDIR)/libsigo_tls.a
	@mkdir -p $$($(strip $(1))_SYSROOT)/include
	@cp -a $$($(strip $(1))_$$(SYSROOT_PRIMARY_OPT)_MBEDTLS_BD)/stage/include/. $$($(strip $(1))_SYSROOT)/include/
	@touch $$@

# -- Per-target ThinLTO bitcode sysroot (lib/bc & lib/bc-size) -------
# Compiles picolibc, lwIP, and Mbed TLS as ThinLTO bitcode .a archives
# (-O2 -flto=thin for lib/bc, -Oz -flto=thin for lib/bc-size), keeping
# compiler-rt builtins and compiler-synthesized mem* libcalls native.
$(strip $(1))_BC_BD      := $$($(strip $(1))_BUILD)/bc
$(strip $(1))_BC_LIBDIR  := $$($(strip $(1))_SYSROOT)/lib/bc
$(strip $(1))_BCS_BD     := $$($(strip $(1))_BUILD)/bc-size
$(strip $(1))_BCS_LIBDIR := $$($(strip $(1))_SYSROOT)/lib/bc-size
$(strip $(1))_BC_TC      := $$($(strip $(1))_BC_BD)/tc-$(strip $(1))-bc.cmake

$$($(strip $(1))_BC_TC):
	$$(call generate_toolchain,$$@,$$($(strip $(1))_TARGET),$$($(strip $(1))_CMAKEARCH),$$($(strip $(1))_ARCHFLAGS),$$($(strip $(1))_SYSROOT),$$($(strip $(1))_CC),$$($(strip $(1))_CXX))

$$($(strip $(1))_BC_LIBDIR)/libc.a: \
		$$($(strip $(1))_BC_TC) \
		$$($(strip $(1))_RES_DIR)/include
	@echo "---- picolibc bitcode [$(strip $(1)) / bc] ----"
	$$(CMAKE) $$(PICOLIBC_SRC) \
		-G Ninja \
		-B $$($(strip $(1))_BC_BD)/picolibc \
		-DCMAKE_TOOLCHAIN_FILE=$$($(strip $(1))_BC_TC) \
		-DCMAKE_BUILD_TYPE=None \
		-DCMAKE_C_FLAGS="$$($(strip $(1))_CC_ARCHFLAGS) $$(SYSROOT_BC_CFLAGS) $$(PICOLIBC_COMMON_CFLAGS)" \
		-DCMAKE_INSTALL_PREFIX=$$($(strip $(1))_BC_BD)/picolibc/stage \
		-DCMAKE_INSTALL_INCLUDEDIR=include \
		-DCMAKE_INSTALL_LIBDIR=lib \
		-D__THREAD_LOCAL_STORAGE=OFF \
		-D__THREAD_LOCAL_STORAGE_API=OFF \
		-D__THREAD_LOCAL_STORAGE_STACK_GUARD=OFF \
		-DPOSIX_IO=ON \
		-DPOSIX_CONSOLE=ON \
		-DTINY_STDIO=ON \
		-D__IO_FLOAT=ON \
		-D__PREFER_SIZE_OVER_SPEED=OFF
	$$(CMAKE) --build $$($(strip $(1))_BC_BD)/picolibc --target install
	@mkdir -p $$($(strip $(1))_BC_LIBDIR)
	@found=$$$$(find $$($(strip $(1))_BC_BD)/picolibc/stage -name 'libc.a' -print -quit); \
	cp -f "$$$$found" "$$@"; \
	native_tmp=$$$$(mktemp -d); \
	trap 'rm -rf "$$$$native_tmp"' EXIT; \
	for m in $$$$($$(SYSROOT_AR) t "$$@" | grep -E '(^|/)(__?aeabi_.*|aeabi_.*|memcpy|memset|memmove|memcmp|memchr|bzero|strlen|strcmp|strcpy|stpcpy)\..*\.obj$$$$'); do \
		(cd "$$$$native_tmp" && $$(SYSROOT_AR) x "$$@" "$$$$m" && \
		 if [ "$$$$(head -c 2 "$$$$m" 2>/dev/null)" = "BC" ]; then \
		   "$$($(strip $(1))_CC)" --target=$$($(strip $(1))_TARGET) $$($(strip $(1))_ARCHFLAGS) -O2 -ffunction-sections -fdata-sections -x ir -c "$$$$m" -o "$$$$m.native" && \
		   mv -f "$$$$m.native" "$$$$m" && $$(SYSROOT_AR) r "$$@" "$$$$m"; \
		 fi); \
	done

$$($(strip $(1))_BCS_LIBDIR)/libc.a: \
		$$($(strip $(1))_BC_TC) \
		$$($(strip $(1))_RES_DIR)/include
	@echo "---- picolibc bitcode [$(strip $(1)) / bc-size] ----"
	$$(CMAKE) $$(PICOLIBC_SRC) \
		-G Ninja \
		-B $$($(strip $(1))_BCS_BD)/picolibc \
		-DCMAKE_TOOLCHAIN_FILE=$$($(strip $(1))_BC_TC) \
		-DCMAKE_BUILD_TYPE=None \
		-DCMAKE_C_FLAGS="$$($(strip $(1))_CC_ARCHFLAGS) $$(SYSROOT_BCS_CFLAGS) $$(PICOLIBC_COMMON_CFLAGS)" \
		-DCMAKE_INSTALL_PREFIX=$$($(strip $(1))_BCS_BD)/picolibc/stage \
		-DCMAKE_INSTALL_INCLUDEDIR=include \
		-DCMAKE_INSTALL_LIBDIR=lib \
		-D__THREAD_LOCAL_STORAGE=OFF \
		-D__THREAD_LOCAL_STORAGE_API=OFF \
		-D__THREAD_LOCAL_STORAGE_STACK_GUARD=OFF \
		-DPOSIX_IO=ON \
		-DPOSIX_CONSOLE=ON \
		-DTINY_STDIO=ON \
		-D__IO_FLOAT=ON \
		-D__PREFER_SIZE_OVER_SPEED=ON
	$$(CMAKE) --build $$($(strip $(1))_BCS_BD)/picolibc --target install
	@mkdir -p $$($(strip $(1))_BCS_LIBDIR)
	@found=$$$$(find $$($(strip $(1))_BCS_BD)/picolibc/stage -name 'libc.a' -print -quit); \
	cp -f "$$$$found" "$$@"; \
	native_tmp=$$$$(mktemp -d); \
	trap 'rm -rf "$$$$native_tmp"' EXIT; \
	for m in $$$$($$(SYSROOT_AR) t "$$@" | grep -E '(^|/)(__?aeabi_.*|aeabi_.*|memcpy|memset|memmove|memcmp|memchr|bzero|strlen|strcmp|strcpy|stpcpy)\..*\.obj$$$$'); do \
		(cd "$$$$native_tmp" && $$(SYSROOT_AR) x "$$@" "$$$$m" && \
		 if [ "$$$$(head -c 2 "$$$$m" 2>/dev/null)" = "BC" ]; then \
		   "$$($(strip $(1))_CC)" --target=$$($(strip $(1))_TARGET) $$($(strip $(1))_ARCHFLAGS) -Oz -ffunction-sections -fdata-sections -x ir -c "$$$$m" -o "$$$$m.native" && \
		   mv -f "$$$$m.native" "$$$$m" && $$(SYSROOT_AR) r "$$@" "$$$$m"; \
		 fi); \
	done

$$($(strip $(1))_BC_LIBDIR)/libclang_rt.builtins.a: \
		$$($(strip $(1))_$$(SYSROOT_PRIMARY_OPT)_LIBDIR)/libclang_rt.builtins.a
	@mkdir -p $$($(strip $(1))_BC_LIBDIR) $$($(strip $(1))_BCS_LIBDIR)
	cp -f "$$<" "$$@"
	cp -f "$$<" "$$($(strip $(1))_BCS_LIBDIR)/libclang_rt.builtins.a"

$$($(strip $(1))_BC_LIBDIR)/liblwip.a: \
		$$(LWIP_BUILD_SRC)/lwipopts.h \
		$$($(strip $(1))_BC_TC) \
		$$($(strip $(1))_SYSROOT)/include/.picolibc-headers \
		$$($(strip $(1))_RES_DIR)/.builtins-ready
	@echo "---- lwip bitcode [$(strip $(1)) / bc] ----"
	@mkdir -p $$(BUILD_DIR)
	@while ! mkdir "$$(BUILD_DIR)/.lwip-cfg.lock" 2>/dev/null; do sleep 0.1; done; \
	trap 'rmdir "$$(BUILD_DIR)/.lwip-cfg.lock" 2>/dev/null || true' EXIT; \
	$$(CMAKE) $$(LWIP_BUILD_SRC) \
		-G Ninja \
		-B $$($(strip $(1))_BC_BD)/lwip \
		-DCMAKE_TOOLCHAIN_FILE=$$($(strip $(1))_BC_TC) \
		-DCMAKE_BUILD_TYPE=None \
		-DCMAKE_INSTALL_PREFIX=$$($(strip $(1))_BC_BD)/lwip/stage \
		-DCMAKE_C_FLAGS="$$($(strip $(1))_CC_ARCHFLAGS) $$(SYSROOT_BC_CFLAGS) $$(COMMON_CFLAGS)"
	$$(CMAKE) --build $$($(strip $(1))_BC_BD)/lwip --target install
	@mkdir -p $$($(strip $(1))_BC_LIBDIR)
	cp -f $$($(strip $(1))_BC_BD)/lwip/stage/lib/liblwip.a "$$@"

$$($(strip $(1))_BCS_LIBDIR)/liblwip.a: \
		$$(LWIP_BUILD_SRC)/lwipopts.h \
		$$($(strip $(1))_BC_TC) \
		$$($(strip $(1))_SYSROOT)/include/.picolibc-headers \
		$$($(strip $(1))_RES_DIR)/.builtins-ready
	@echo "---- lwip bitcode [$(strip $(1)) / bc-size] ----"
	@mkdir -p $$(BUILD_DIR)
	@while ! mkdir "$$(BUILD_DIR)/.lwip-cfg.lock" 2>/dev/null; do sleep 0.1; done; \
	trap 'rmdir "$$(BUILD_DIR)/.lwip-cfg.lock" 2>/dev/null || true' EXIT; \
	$$(CMAKE) $$(LWIP_BUILD_SRC) \
		-G Ninja \
		-B $$($(strip $(1))_BCS_BD)/lwip \
		-DCMAKE_TOOLCHAIN_FILE=$$($(strip $(1))_BC_TC) \
		-DCMAKE_BUILD_TYPE=None \
		-DCMAKE_INSTALL_PREFIX=$$($(strip $(1))_BCS_BD)/lwip/stage \
		-DCMAKE_C_FLAGS="$$($(strip $(1))_CC_ARCHFLAGS) $$(SYSROOT_BCS_CFLAGS) $$(COMMON_CFLAGS)"
	$$(CMAKE) --build $$($(strip $(1))_BCS_BD)/lwip --target install
	@mkdir -p $$($(strip $(1))_BCS_LIBDIR)
	cp -f $$($(strip $(1))_BCS_BD)/lwip/stage/lib/liblwip.a "$$@"

$$($(strip $(1))_BC_LIBDIR)/libsigo_tls.a: \
		$$($(strip $(1))_BC_TC) \
		$$($(strip $(1))_SYSROOT)/include/.picolibc-headers \
		$$($(strip $(1))_RES_DIR)/.builtins-ready \
		$$(wildcard $$(MBEDTLS_BUILD_SRC)/*)
	@echo "---- mbedtls bitcode [$(strip $(1)) / bc] ----"
	$$(CMAKE) $$(MBEDTLS_BUILD_SRC) \
		-G Ninja \
		-B $$($(strip $(1))_BC_BD)/mbedtls \
		-DCMAKE_TOOLCHAIN_FILE=$$($(strip $(1))_BC_TC) \
		-DCMAKE_BUILD_TYPE=None \
		-DCMAKE_INSTALL_PREFIX=$$($(strip $(1))_BC_BD)/mbedtls/stage \
		-DCMAKE_C_FLAGS="$$($(strip $(1))_CC_ARCHFLAGS) $$(SYSROOT_BC_CFLAGS) $$(COMMON_CFLAGS)"
	$$(CMAKE) --build $$($(strip $(1))_BC_BD)/mbedtls --target install
	@mkdir -p $$($(strip $(1))_BC_LIBDIR)
	@for a in $$($(strip $(1))_BC_BD)/mbedtls/stage/lib/*.a; do \
		[ -f "$$$$a" ] && cp -f "$$$$a" "$$($(strip $(1))_BC_LIBDIR)/"; \
	done

$$($(strip $(1))_BCS_LIBDIR)/libsigo_tls.a: \
		$$($(strip $(1))_BC_TC) \
		$$($(strip $(1))_SYSROOT)/include/.picolibc-headers \
		$$($(strip $(1))_RES_DIR)/.builtins-ready \
		$$(wildcard $$(MBEDTLS_BUILD_SRC)/*)
	@echo "---- mbedtls bitcode [$(strip $(1)) / bc-size] ----"
	$$(CMAKE) $$(MBEDTLS_BUILD_SRC) \
		-G Ninja \
		-B $$($(strip $(1))_BCS_BD)/mbedtls \
		-DCMAKE_TOOLCHAIN_FILE=$$($(strip $(1))_BC_TC) \
		-DCMAKE_BUILD_TYPE=None \
		-DCMAKE_INSTALL_PREFIX=$$($(strip $(1))_BCS_BD)/mbedtls/stage \
		-DCMAKE_C_FLAGS="$$($(strip $(1))_CC_ARCHFLAGS) $$(SYSROOT_BCS_CFLAGS) $$(COMMON_CFLAGS)"
	$$(CMAKE) --build $$($(strip $(1))_BCS_BD)/mbedtls --target install
	@mkdir -p $$($(strip $(1))_BCS_LIBDIR)
	@for a in $$($(strip $(1))_BCS_BD)/mbedtls/stage/lib/*.a; do \
		[ -f "$$$$a" ] && cp -f "$$$$a" "$$($(strip $(1))_BCS_LIBDIR)/"; \
	done

.PHONY: sysroot-$(strip $(1))-bc
sysroot-$(strip $(1))-bc: \
	$$($(strip $(1))_SYSROOT)/include/.picolibc-headers \
	$$($(strip $(1))_SYSROOT)/include/.lwip-headers \
	$$($(strip $(1))_SYSROOT)/include/.mbedtls-headers \
	$$($(strip $(1))_RES_DIR)/.builtins-ready \
	$$($(strip $(1))_BC_LIBDIR)/libc.a \
	$$($(strip $(1))_BCS_LIBDIR)/libc.a \
	$$($(strip $(1))_BC_LIBDIR)/libclang_rt.builtins.a \
	$$($(strip $(1))_BC_LIBDIR)/liblwip.a \
	$$($(strip $(1))_BCS_LIBDIR)/liblwip.a \
	$$($(strip $(1))_BC_LIBDIR)/libsigo_tls.a \
	$$($(strip $(1))_BCS_LIBDIR)/libsigo_tls.a
	@echo "---- bitcode sysroot ready: $$($(strip $(1))_BC_LIBDIR) & $$($(strip $(1))_BCS_LIBDIR) ----"

ALL_SYSROOT_BC_TARGETS += sysroot-$(strip $(1))-bc

# -- Per-target phony ------------------------------------------------
.PHONY: sysroot-$(strip $(1)) clean-sysroot-$(strip $(1))

sysroot-$(strip $(1)): $$(addprefix sysroot-$(strip $(1))-,$$(SYSROOT_OPTS))
	@echo "---- sysroot ready: $$($(strip $(1))_SYSROOT) [$$(SYSROOT_OPTS)] ----"

clean-sysroot-$(strip $(1)):
	rm -rf $$($(strip $(1))_BUILD) $$($(strip $(1))_SYSROOT)

ALL_SYSROOT_TARGETS += sysroot-$(strip $(1))

endef  # build_sysroot


# ---------------------------------------------------------------------
# Register targets
# ---------------------------------------------------------------------
#                      name                   clang-target              cflags                                cmake-arch
$(eval $(call build_sysroot,armv6m-nofp,      armv6m-none-eabi,         -mthumb -march=armv6m+nofp,           arm))
$(eval $(call build_sysroot,armv7m-nofp,      armv7m-none-eabi,         -mthumb -march=armv7m+nofp,           arm))
$(eval $(call build_sysroot,armv7em-nofp,     armv7em-none-eabi,        -mthumb -march=armv7em+nofp,          arm))
$(eval $(call build_sysroot,armv7em-fp,       armv7em-none-eabi,        -mthumb -march=armv7em -mfpu=fpv4-sp-d16 -mfloat-abi=hard,     arm))
$(eval $(call build_sysroot,armv8m.base-nofp, armv8m.base-none-eabi,    -mthumb -march=armv8m.base+nofp,                               arm))
$(eval $(call build_sysroot,armv8m.main-fp,   armv8m.main-none-eabi,    -mthumb -march=armv8m.main -mfpu=fpv5-sp-d16 -mfloat-abi=hard, arm))
#$(eval $(call build_sysroot,armv81m.main-fp, armv81m.main-none-eabi,   -mthumb -march=armv8.1m.main+fp,      arm))
$(eval $(call build_sysroot,rv32imc-ilp32,    riscv32-unknown-elf,      -march=rv32imc_zicsr_zifencei -mabi=ilp32,  riscv))
$(eval $(call build_sysroot,rv32imac-ilp32,   riscv32-unknown-elf,      -march=rv32imac_zicsr_zifencei -mabi=ilp32, riscv))

XTENSA_SYSROOTS ?= $(if $(wildcard $(XTENSA_SYSROOT_CC)),1,0)

ifeq ($(XTENSA_SYSROOTS),1)
$(eval $(call build_sysroot,xtensa-esp32,     xtensa-unknown-elf,       -mcpu=esp32,                          xtensa-generic, $(XTENSA_SYSROOT_CC), $(XTENSA_SYSROOT_CLANG_RESOURCE_DIR)))
$(eval $(call build_sysroot,xtensa-esp32s2,   xtensa-unknown-elf,       -mcpu=esp32s2,                        xtensa-generic, $(XTENSA_SYSROOT_CC), $(XTENSA_SYSROOT_CLANG_RESOURCE_DIR)))
$(eval $(call build_sysroot,xtensa-esp32s3,   xtensa-unknown-elf,       -mcpu=esp32s3,                        xtensa-generic, $(XTENSA_SYSROOT_CC), $(XTENSA_SYSROOT_CLANG_RESOURCE_DIR)))
endif

# ---------------------------------------------------------------------
# Aggregate targets
# ---------------------------------------------------------------------
.PHONY: sysroots sysroots-bc clean-sysroots print-sysroot-toolchain

sysroots-bc: $(ALL_SYSROOT_BC_TARGETS)

ifeq ($(SYSROOTS_PREBUILT),1)
sysroots:
	@for t in $(patsubst sysroot-%,%,$(ALL_SYSROOT_TARGETS)); do \
		root="$(SYSROOT_OUT)/$$t"; \
		for opt in $(SYSROOT_OPTS); do \
			for f in libc.a libclang_rt.builtins.a liblwip.a libsigo_tls.a; do \
				test -e "$$root/lib/$$opt/$$f" || \
				{ echo "SYSROOTS_PREBUILT=1 but $$root/lib/$$opt/$$f is missing" >&2; exit 1; }; \
			done; \
		done; \
		res="$(SYSROOT_CLANG_RESOURCE_DIR)"; \
		case "$$t" in xtensa-*) [ -n "$(XTENSA_SYSROOT_CLANG_RESOURCE_DIR)" ] && res="$(XTENSA_SYSROOT_CLANG_RESOURCE_DIR)" ;; esac; \
		mkdir -p "$$root/lib/clang-resource-dir" && \
		ln -sfn "$$res/include" "$$root/lib/clang-resource-dir/include" || exit 1; \
	done
	@echo "---- sysroots ready (prebuilt): $(SYSROOT_OUT) [$(SYSROOT_OPTS)] ----"
else
sysroots: $(ALL_SYSROOT_TARGETS)
endif

clean-sysroots:
	rm -rf $(BUILD_DIR) $(SYSROOT_OUT)

print-sysroot-toolchain:
	@echo "SYSROOT_CC                 = $(SYSROOT_CC)"
	@echo "SYSROOT_CXX                = $(SYSROOT_CXX)"
	@echo "SYSROOT_LD                 = $(SYSROOT_LD)"
	@echo "SYSROOT_AR                 = $(SYSROOT_AR)"
	@echo "SYSROOT_NM                 = $(SYSROOT_NM)"
	@echo "SYSROOT_RANLIB             = $(SYSROOT_RANLIB)"
	@echo "SYSROOT_STRIP              = $(SYSROOT_STRIP)"
	@echo "SYSROOT_OPTS               = $(SYSROOT_OPTS)"
	@echo "SYSROOT_PRIMARY_OPT        = $(SYSROOT_PRIMARY_OPT)"
	@echo "SYSROOT_CLANG_RESOURCE_DIR = $(SYSROOT_CLANG_RESOURCE_DIR)"
	@echo "XTENSA_SYSROOT_CC          = $(XTENSA_SYSROOT_CC)"
	@echo "_SYSROOT_FUSELD            = $(_SYSROOT_FUSELD)"
