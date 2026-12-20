# ============================================================================
# goir-build.mk — CMake-driven build of the GoIR MLIR dialect for sigo
#
# GoIR is developed alongside sigo, so it follows sigo's build mode:
# a debug build of sigo (SIGO_BUILD_DEBUG=1) gets a Debug GoIR, and the
# default release build gets a Release GoIR. The install location varies
# accordingly.
#
# GoIR depends on a fully installed LLVM/MLIR (see llvm-build.mk).
# install-llvm must run before configure-goir.
#
# Required inputs (set by the including Makefile):
#   ROOT_DIR          — repo root
#   GOIR_INSTALL_DIR  — install prefix (typically build/$(CMAKE_BUILD_TYPE)/install)
#   CMAKE_BUILD_TYPE  — Debug / Release / etc. (sigo's mode)
#   LLVM_INSTALL_DIR  — where LLVM was installed (from llvm-build.mk)
#
# Optional inputs:
#   CC, CXX                       — compiler overrides
#   CLANG_TARGET                  — for cross-builds
#   CMAKE_CXX_FLAGS               — extra C++ flags
#   CMAKE_CXX_STANDARD_LIBRARIES  — extra link libs for the GoIR build
#   LD                            — linker selection (ld, lld, gold, mold)
#   NUM_JOBS                      — parallelism (passed to cmake --build via -j)
#
# Outputs:
#   GOIR_BUILD_DIR    — CMake build tree
#                       ($(ROOT_DIR)/build/$(CMAKE_BUILD_TYPE)/goir-build)
#   GOIR_LIB          — $(GOIR_INSTALL_DIR)/lib/libGoIR.a
#
# Targets exposed:
#   configure-goir     — run cmake to populate the build tree
#   build-goir         — compile GoIR
#   install-goir       — install to $(GOIR_INSTALL_DIR)
#   reconfigure-goir   — drop the CMake cache and re-run configure
#   clean-goir         — remove the GoIR build tree entirely
#   build-goir-tsan    — GoIR libraries built with ThreadSanitizer (sigo-tsan)
#   clean-goir-tsan    — remove the ThreadSanitizer build tree
# ============================================================================

ifndef GOIR_BUILD_MK_INCLUDED
GOIR_BUILD_MK_INCLUDED := 1

GOIR_ROOT             := $(ROOT_DIR)/goir
GOIR_BUILD_DIR        ?= $(ROOT_DIR)/build/$(CMAKE_BUILD_TYPE)/goir-build
GOIR_CMAKE_CACHE      := $(GOIR_BUILD_DIR)/CMakeCache.txt
GOIR_LIB              := $(GOIR_INSTALL_DIR)/lib/libGoIR.a
GOIR_EXTRA_CMAKE_ARGS ?=
GOIR_CONFIGURE_DEPS   ?=

GOIR_CC  ?= $(CC)
GOIR_CXX ?= $(CXX)
GOIR_LD  ?= $(LD)

# Compiler args
_GOIR_CMAKE_COMPILER_ARGS :=
ifneq ($(GOIR_CC),)
	_GOIR_CMAKE_COMPILER_ARGS += -DCMAKE_C_COMPILER=$(GOIR_CC)
endif
ifneq ($(GOIR_CXX),)
	_GOIR_CMAKE_COMPILER_ARGS += -DCMAKE_CXX_COMPILER=$(GOIR_CXX)
endif
ifneq ($(CLANG_TARGET),)
	_GOIR_CMAKE_COMPILER_ARGS += -DCMAKE_C_COMPILER_TARGET=$(CLANG_TARGET) \
	                             -DCMAKE_CXX_COMPILER_TARGET=$(CLANG_TARGET)
endif

# Linker selection — translate $(GOIR_LD) into CMake's -DCMAKE_LINKER_TYPE
_GOIR_CMAKE_LINKER_ARGS := -DCMAKE_LINKER_TYPE=DEFAULT
ifneq (,$(findstring gold,$(GOIR_LD)))
	_GOIR_CMAKE_LINKER_ARGS := -DCMAKE_LINKER_TYPE=GOLD
else ifneq (,$(findstring lld,$(GOIR_LD)))
	_GOIR_CMAKE_LINKER_ARGS := -DCMAKE_LINKER_TYPE=LLD
else ifneq (,$(findstring mold,$(GOIR_LD)))
	_GOIR_CMAKE_LINKER_ARGS := -DCMAKE_LINKER_TYPE=MOLD
endif

# Release/MinSizeRel builds strip per-function dead sections, omit C++ unwind
# tables, and skip building go-opt / GoIR test binaries unless requested.
_GOIR_C_FLAGS   := -ffunction-sections -fdata-sections
_GOIR_CXX_FLAGS := -ffunction-sections -fdata-sections $(CMAKE_CXX_FLAGS)
_GOIR_MODE_CMAKE_ARGS :=
ifneq ($(filter Release MinSizeRel,$(CMAKE_BUILD_TYPE)),)
	_GOIR_C_FLAGS   += -Os -fno-unwind-tables -fno-asynchronous-unwind-tables
	_GOIR_CXX_FLAGS += -Os -fno-unwind-tables -fno-asynchronous-unwind-tables
	_GOIR_MODE_CMAKE_ARGS += -DGOIR_BUILD_TOOLS=OFF -DGOIR_BUILD_TESTS=OFF
endif

$(GOIR_CMAKE_CACHE): $(GOIR_CONFIGURE_DEPS)
	@mkdir -p $(GOIR_BUILD_DIR)
	CC="$(GOIR_CC)" CXX="$(GOIR_CXX)" LD="$(GOIR_LD)" cmake -G "Ninja" -B $(GOIR_BUILD_DIR) $(GOIR_ROOT) \
		-DCMAKE_BUILD_TYPE=$(CMAKE_BUILD_TYPE) \
		$(_GOIR_CMAKE_COMPILER_ARGS) \
		$(_GOIR_CMAKE_LINKER_ARGS) \
		-DCMAKE_INSTALL_PREFIX=$(GOIR_INSTALL_DIR) \
		-DCMAKE_C_FLAGS="$(_GOIR_C_FLAGS)" \
		-DCMAKE_CXX_FLAGS="$(_GOIR_CXX_FLAGS)" \
		-DCMAKE_CXX_STANDARD_LIBRARIES="$(CMAKE_CXX_STANDARD_LIBRARIES)" \
		-DCMAKE_PREFIX_PATH="$(LLVM_INSTALL_DIR)/lib/cmake;$(GOIR_INSTALL_DIR)/lib/cmake" \
		$(_GOIR_MODE_CMAKE_ARGS) \
		$(GOIR_EXTRA_CMAKE_ARGS)

.PHONY: configure-goir build-goir install-goir reconfigure-goir clean-goir

configure-goir: install-llvm $(GOIR_CMAKE_CACHE)

$(GOIR_LIB): configure-goir
	PATH="$(if $(HOST_LLVM_NATIVE_TOOL_DIR),$(HOST_LLVM_NATIVE_TOOL_DIR):)$(PATH)" \
		cmake --build $(GOIR_BUILD_DIR) $(if $(NUM_JOBS),-j$(NUM_JOBS))

build-goir: $(GOIR_LIB)

install-goir: build-goir
	cmake --install $(GOIR_BUILD_DIR) --prefix $(GOIR_INSTALL_DIR)

reconfigure-goir:
	rm -f $(GOIR_CMAKE_CACHE)
	$(MAKE) configure-goir

clean-goir:
	rm -rf $(GOIR_BUILD_DIR)

# ----------------------------------------------------------------------------
# ThreadSanitizer build of the GoIR libraries, which `make sigo-tsan` links
# into a sigoc that reports data races in GoIR (see goir/tsan.sh), and a
# go-opt that runs a dumped pipeline (build/tsan/goir-build/bin/go-opt). It has
# its own build tree and installs nothing, so the regular sigoc is not affected.
# ----------------------------------------------------------------------------
GOIR_TSAN_BUILD_DIR ?= $(ROOT_DIR)/build/tsan/goir-build

.PHONY: build-goir-tsan clean-goir-tsan

$(GOIR_TSAN_BUILD_DIR)/CMakeCache.txt: $(GOIR_CONFIGURE_DEPS)
	@mkdir -p $(GOIR_TSAN_BUILD_DIR)
	CC="$(GOIR_CC)" CXX="$(GOIR_CXX)" LD="$(GOIR_LD)" cmake -G "Ninja" -B $(GOIR_TSAN_BUILD_DIR) $(GOIR_ROOT) \
		-DCMAKE_BUILD_TYPE=RelWithDebInfo \
		$(_GOIR_CMAKE_COMPILER_ARGS) \
		$(_GOIR_CMAKE_LINKER_ARGS) \
		-DLLVM_USE_SANITIZER=Thread \
		-DGOIR_BUILD_TOOLS=ON -DGOIR_BUILD_TESTS=OFF \
		-DCMAKE_PREFIX_PATH="$(LLVM_INSTALL_DIR)/lib/cmake" \
		$(GOIR_EXTRA_CMAKE_ARGS)

build-goir-tsan: install-llvm $(GOIR_TSAN_BUILD_DIR)/CMakeCache.txt
	PATH="$(if $(HOST_LLVM_NATIVE_TOOL_DIR),$(HOST_LLVM_NATIVE_TOOL_DIR):)$(PATH)" \
		cmake --build $(GOIR_TSAN_BUILD_DIR) --target GoIR CGoIR go-opt $(if $(NUM_JOBS),-j$(NUM_JOBS))

clean-goir-tsan:
	rm -rf $(GOIR_TSAN_BUILD_DIR)

endif # GOIR_BUILD_MK_INCLUDED