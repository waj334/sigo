# ============================================================================
# llvm-build.mk — CMake-driven LLVM source build for sigo
#
# LLVM is treated as a stable dependency: always built Release, installed to a
# fixed location independent of sigo's own build mode. Toggling sigo between
# Debug and Release does not rebuild LLVM.
#
# Required inputs (set by the including Makefile):
#   ROOT_DIR              — repo root
#   LLVM_SRC_DIR          — path to llvm-project checkout
#   CMAKE_LLVM_COMPONENTS — semicolon-separated list of LLVM_TARGETS_TO_BUILD
#   CMAKE_LLVM_EXPERIMENTAL_COMPONENTS
#                         — semicolon-separated list of
#                           LLVM_EXPERIMENTAL_TARGETS_TO_BUILD (may be empty)
#
# Optional inputs:
#   CC, CXX                       — compiler overrides
#   CLANG_TARGET                  — for cross-builds
#   LLVM_CMAKE_BUILD_TYPE         — defaults to Release; override to Debug
#                                   only if you're hacking on LLVM itself
#   LLVM_ENABLE_ASSERTIONS        — defaults to ON; cheap, catches real bugs
#   LLVM_ENABLE_EXPENSIVE_CHECKS  — defaults to OFF; expensive STL debug mode,
#                                   has triggered clang frontend crashes
#   CMAKE_CXX_FLAGS               — extra C++ flags
#   CMAKE_CXX_STANDARD_LIBRARIES  — extra link libs for the LLVM build
#   LD                            — linker selection (ld, lld, gold, mold)
#   NUM_JOBS                      — parallelism (passed to cmake --build via -j)
#   LLVM_PREBUILT                 — 1 to use an LLVM/MLIR already installed
#                                   at $(LLVM_INSTALL_DIR) (e.g. restored by
#                                   CI) without a build tree: configure-llvm,
#                                   build-llvm and install-llvm only check that
#                                   the install is there. Passed on the command
#                                   line it reaches sub-makes too, so for a
#                                   cross target both the host and the target
#                                   LLVM must already be installed.
#
# Outputs:
#   LLVM_INSTALL_DIR  — install prefix for the built LLVM
#                       ($(ROOT_DIR)/build/llvm/install)
#   LLVM_BUILD_DIR    — CMake build tree
#                       ($(ROOT_DIR)/build/llvm/llvm-build)
#
# Targets exposed:
#   configure-llvm     — run cmake to populate the build tree
#   build-llvm         — compile LLVM
#   install-llvm       — install to $(LLVM_INSTALL_DIR)
#   reconfigure-llvm   — drop the CMake cache and re-run configure
#   clean-llvm         — remove the LLVM build tree entirely
# ============================================================================

ifndef LLVM_BUILD_MK_INCLUDED
LLVM_BUILD_MK_INCLUDED := 1

# LLVM is its own world: built size-optimized by default, fixed location (unless overridden by cross.mk).
LLVM_CMAKE_BUILD_TYPE        ?= MinSizeRel
LLVM_ENABLE_ASSERTIONS       ?= OFF
LLVM_ENABLE_EXPENSIVE_CHECKS ?= OFF
LLVM_ENABLE_UNWIND_TABLES    ?= OFF
LLVM_INSTALL_UTILS           ?= ON
LLVM_EXTRA_CMAKE_ARGS        ?=
LLVM_CONFIGURE_DEPS          ?=

_LLVM_SIZE_CFLAGS := -ffunction-sections -fdata-sections -fno-unwind-tables -fno-asynchronous-unwind-tables

LLVM_INSTALL_DIR ?= $(ROOT_DIR)/build/llvm/install
LLVM_BUILD_DIR   ?= $(ROOT_DIR)/build/llvm/llvm-build
LLVM_CMAKE_CACHE := $(LLVM_BUILD_DIR)/CMakeCache.txt

LLVM_CC  ?= $(CC)
LLVM_CXX ?= $(CXX)
LLVM_LD  ?= $(LD)

# Compiler args
_LLVM_CMAKE_COMPILER_ARGS :=
ifneq ($(LLVM_CC),)
	_LLVM_CMAKE_COMPILER_ARGS += -DCMAKE_C_COMPILER=$(LLVM_CC)
endif
ifneq ($(LLVM_CXX),)
	_LLVM_CMAKE_COMPILER_ARGS += -DCMAKE_CXX_COMPILER=$(LLVM_CXX)
endif
ifneq ($(CLANG_TARGET),)
	_LLVM_CMAKE_COMPILER_ARGS += -DCMAKE_C_COMPILER_TARGET=$(CLANG_TARGET) \
	                             -DCMAKE_CXX_COMPILER_TARGET=$(CLANG_TARGET)
endif

# Linker selection — translate $(LLVM_LD) into CMake's -DCMAKE_LINKER_TYPE
_LLVM_CMAKE_LINKER_ARGS := -DCMAKE_LINKER_TYPE=DEFAULT
ifneq (,$(findstring gold,$(LLVM_LD)))
	_LLVM_CMAKE_LINKER_ARGS := -DCMAKE_LINKER_TYPE=GOLD
else ifneq (,$(findstring lld,$(LLVM_LD)))
	_LLVM_CMAKE_LINKER_ARGS := -DCMAKE_LINKER_TYPE=LLD
else ifneq (,$(findstring mold,$(LLVM_LD)))
	_LLVM_CMAKE_LINKER_ARGS := -DCMAKE_LINKER_TYPE=MOLD
endif

# The configure command, kept in one variable so print-llvm-config reports
# exactly what the recipe runs.
_LLVM_CONFIGURE_CMD = CC="$(LLVM_CC)" CXX="$(LLVM_CXX)" LD="$(LLVM_LD)" cmake -G "Ninja" -B $(LLVM_BUILD_DIR) $(LLVM_SRC_DIR)/llvm \
	-DCMAKE_BUILD_TYPE=$(LLVM_CMAKE_BUILD_TYPE) \
	$(_LLVM_CMAKE_COMPILER_ARGS) \
	$(_LLVM_CMAKE_LINKER_ARGS) \
	-DCMAKE_INSTALL_PREFIX=$(LLVM_INSTALL_DIR) \
	-DCMAKE_C_FLAGS="$(_LLVM_SIZE_CFLAGS)" \
	-DCMAKE_CXX_FLAGS="$(_LLVM_SIZE_CFLAGS) $(CMAKE_CXX_FLAGS)" \
	-DCMAKE_CXX_STANDARD_LIBRARIES="$(CMAKE_CXX_STANDARD_LIBRARIES)" \
	-DLLVM_ENABLE_PROJECTS="llvm;mlir" \
	-DLLVM_ENABLE_ASSERTIONS=$(LLVM_ENABLE_ASSERTIONS) \
	-DLLVM_ENABLE_EXPENSIVE_CHECKS=$(LLVM_ENABLE_EXPENSIVE_CHECKS) \
	-DLLVM_ENABLE_UNWIND_TABLES=$(LLVM_ENABLE_UNWIND_TABLES) \
	-DLLVM_TARGETS_TO_BUILD="$(CMAKE_LLVM_COMPONENTS)" \
	-DLLVM_EXPERIMENTAL_TARGETS_TO_BUILD="$(CMAKE_LLVM_EXPERIMENTAL_COMPONENTS)" \
	-DLLVM_INSTALL_UTILS=$(LLVM_INSTALL_UTILS) \
	-DLLVM_INCLUDE_TESTS=OFF \
	-DMLIR_INCLUDE_TESTS=OFF \
	-DLLVM_INCLUDE_EXAMPLES=OFF \
	-DLLVM_INCLUDE_BENCHMARKS=OFF \
	-DLLVM_INCLUDE_DOCS=OFF \
	-DLLVM_ENABLE_BINDINGS=OFF \
	-DLLVM_ENABLE_ZLIB=OFF \
	-DLLVM_ENABLE_ZSTD=OFF \
	-DLLVM_ENABLE_TERMINFO=OFF \
	-DLLVM_ENABLE_LIBXML2=OFF \
	-DLLVM_ENABLE_BACKTRACES=OFF \
	$(LLVM_EXTRA_CMAKE_ARGS)

$(LLVM_CMAKE_CACHE): $(LLVM_CONFIGURE_DEPS)
	@mkdir -p $(LLVM_BUILD_DIR)
	$(_LLVM_CONFIGURE_CMD)

# Cache keys (.github/actions/llvm-cache-key) hash this output: everything
# that decides what the build produces, with the checkout path replaced so the
# key does not depend on where the repository lives.
_sigo_cache_config = $(subst $(ROOT_DIR),<root>,$(strip $(1)))

.PHONY: print-llvm-config
print-llvm-config:
	$(info $(call _sigo_cache_config,$(_LLVM_CONFIGURE_CMD)))
	@:

.PHONY: configure-llvm build-llvm install-llvm reconfigure-llvm clean-llvm

ifeq ($(LLVM_PREBUILT),1)
configure-llvm build-llvm install-llvm:
	@test -f "$(LLVM_INSTALL_DIR)/lib/cmake/mlir/MLIRConfig.cmake" || \
		{ echo "LLVM_PREBUILT=1 but no LLVM/MLIR install at $(LLVM_INSTALL_DIR)" >&2; exit 1; }
else
configure-llvm: $(LLVM_CMAKE_CACHE)

build-llvm: configure-llvm
	cmake --build $(LLVM_BUILD_DIR) $(if $(NUM_JOBS),-j$(NUM_JOBS))

install-llvm: build-llvm
	cmake --install $(LLVM_BUILD_DIR) --prefix $(LLVM_INSTALL_DIR)
endif

reconfigure-llvm:
	rm -f $(LLVM_CMAKE_CACHE)
	$(MAKE) configure-llvm

clean-llvm:
	rm -rf $(LLVM_BUILD_DIR)

endif # LLVM_BUILD_MK_INCLUDED