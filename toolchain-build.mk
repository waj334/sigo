# ============================================================================
# toolchain-build.mk — the clang, ld.lld and llvm-objcopy SiGo ships
#
# sigoc drives clang (C sources, assembly, linker-script preprocessing),
# ld.lld and llvm-objcopy. Releases bundle these so users need nothing else
# installed. Development builds use the toolchain on PATH unless a developer
# runs `make install-toolchain`.
#
# The tools are built from the same llvm-project checkout, for TARGET, with
# the same backends as sigoc's LLVM (CMAKE_LLVM_COMPONENTS and
# CMAKE_LLVM_EXPERIMENTAL_COMPONENTS from the Makefile), in their own LLVM
# tree: clang and lld are never added to the LLVM/MLIR build sigoc links
# against. LLVM's distribution install puts the binaries in bin/ and clang's
# builtin headers in lib/clang/<ver>/include, the layout clang expects
# relative to its own binary.
#
# Required inputs (set by the including Makefile / cross.mk):
#   ROOT_DIR, LLVM_SRC_DIR, TARGET, EXECUTABLE_POSTFIX, ABS_BINDIR
#   LLVM_CC, LLVM_CXX, LLVM_LD, _LLVM_CMAKE_LINKER_ARGS (llvm-build.mk)
#   BUNDLED_TOOLCHAIN_CROSS_CMAKE_ARGS, BUNDLED_TOOLCHAIN_CONFIGURE_DEPS
#                                       (cross.mk, cross targets only)
#
# Optional inputs:
#   TOOLCHAIN_PREBUILT — 1 to use tools already installed at
#                        BUNDLED_TOOLCHAIN_INSTALL_DIR (e.g. restored by CI)
#                        without a build tree: `toolchain` only checks that
#                        they are there.
#
# Outputs:
#   BUNDLED_TOOLCHAIN_INSTALL_DIR — install prefix (bin/, lib/clang/)
#
# Targets exposed:
#   toolchain          — configure, build and install the tools
#   install-toolchain  — toolchain, then symlink the tools into bin/ next to
#                        sigoc, which then prefers them to PATH
#   clean-toolchain    — remove the bin/ symlinks and this target's tree
#                        (unrelated to clean-toolchains in cross.mk, which
#                        removes the downloaded cross-compilers)
#
# Macros:
#   stage-toolchain DIR — copy the tools into a release staging directory
# ============================================================================

ifndef TOOLCHAIN_BUILD_MK_INCLUDED
TOOLCHAIN_BUILD_MK_INCLUDED := 1

BUNDLED_TOOLCHAIN_ROOT        ?= $(ROOT_DIR)/build/toolchain/$(TARGET)
BUNDLED_TOOLCHAIN_BUILD_DIR   ?= $(BUNDLED_TOOLCHAIN_ROOT)/build
BUNDLED_TOOLCHAIN_INSTALL_DIR ?= $(BUNDLED_TOOLCHAIN_ROOT)/install
_BUNDLED_TOOLCHAIN_CACHE      := $(BUNDLED_TOOLCHAIN_BUILD_DIR)/CMakeCache.txt
_BUNDLED_TOOLCHAIN_STAMP      := $(BUNDLED_TOOLCHAIN_INSTALL_DIR)/bin/ld.lld$(EXECUTABLE_POSTFIX)

# The tools sigoc looks for next to itself (builder/toolchain.go).
BUNDLED_TOOLCHAIN_TOOLS := clang ld.lld llvm-objcopy

# clang-resource-headers installs lib/clang/<ver>/include (stddef.h, ...).
_BUNDLED_TOOLCHAIN_COMPONENTS := clang;clang-resource-headers;lld;llvm-objcopy

# The configure command and install target, kept in variables so
# print-toolchain-config reports exactly what the recipes run.
_BUNDLED_TOOLCHAIN_CONFIGURE_CMD = CC="$(LLVM_CC)" CXX="$(LLVM_CXX)" LD="$(LLVM_LD)" cmake -G "Ninja" \
	-B $(BUNDLED_TOOLCHAIN_BUILD_DIR) $(LLVM_SRC_DIR)/llvm \
	-DCMAKE_BUILD_TYPE=MinSizeRel \
	$(if $(LLVM_CC),-DCMAKE_C_COMPILER=$(LLVM_CC)) \
	$(if $(LLVM_CXX),-DCMAKE_CXX_COMPILER=$(LLVM_CXX)) \
	$(_LLVM_CMAKE_LINKER_ARGS) \
	-DCMAKE_INSTALL_PREFIX=$(BUNDLED_TOOLCHAIN_INSTALL_DIR) \
	-DLLVM_ENABLE_PROJECTS="clang;lld" \
	-DLLVM_TARGETS_TO_BUILD="$(CMAKE_LLVM_COMPONENTS)" \
	-DLLVM_EXPERIMENTAL_TARGETS_TO_BUILD="$(CMAKE_LLVM_EXPERIMENTAL_COMPONENTS)" \
	-DLLVM_DEFAULT_TARGET_TRIPLE=armv7em-none-eabi \
	-DLLVM_DISTRIBUTION_COMPONENTS="$(_BUNDLED_TOOLCHAIN_COMPONENTS)" \
	-DLLVM_ENABLE_ASSERTIONS=OFF \
	-DLLVM_INCLUDE_TESTS=OFF \
	-DLLVM_INCLUDE_EXAMPLES=OFF \
	-DLLVM_INCLUDE_BENCHMARKS=OFF \
	-DLLVM_INCLUDE_DOCS=OFF \
	-DLLVM_ENABLE_BINDINGS=OFF \
	-DLLVM_ENABLE_ZLIB=OFF \
	-DLLVM_ENABLE_ZSTD=OFF \
	-DLLVM_ENABLE_TERMINFO=OFF \
	-DLLVM_ENABLE_LIBXML2=OFF \
	-DLLVM_ENABLE_LIBEDIT=OFF \
	-DLLVM_ENABLE_BACKTRACES=OFF \
	-DCLANG_INCLUDE_TESTS=OFF \
	-DCLANG_INCLUDE_DOCS=OFF \
	-DCLANG_ENABLE_ARCMT=OFF \
	-DCLANG_ENABLE_STATIC_ANALYZER=OFF \
	-DCLANG_PLUGIN_SUPPORT=OFF \
	-DLLD_BUILD_TOOLS=ON \
	$(BUNDLED_TOOLCHAIN_CROSS_CMAKE_ARGS)
_BUNDLED_TOOLCHAIN_INSTALL_TARGET := install-distribution-stripped

$(_BUNDLED_TOOLCHAIN_CACHE): $(BUNDLED_TOOLCHAIN_CONFIGURE_DEPS)
	@echo "---- Configuring toolchain (clang, lld, llvm-objcopy) for $(TARGET) ----"
	@mkdir -p $(BUNDLED_TOOLCHAIN_BUILD_DIR)
	$(_BUNDLED_TOOLCHAIN_CONFIGURE_CMD)

$(_BUNDLED_TOOLCHAIN_STAMP): $(_BUNDLED_TOOLCHAIN_CACHE)
	cmake --build $(BUNDLED_TOOLCHAIN_BUILD_DIR) --target $(_BUNDLED_TOOLCHAIN_INSTALL_TARGET) $(if $(NUM_JOBS),-j$(NUM_JOBS))

# Hashed by the toolchain cache key; see print-llvm-config in llvm-build.mk.
.PHONY: print-toolchain-config
print-toolchain-config:
	$(info $(call _sigo_cache_config,$(_BUNDLED_TOOLCHAIN_CONFIGURE_CMD) --target $(_BUNDLED_TOOLCHAIN_INSTALL_TARGET)))
	@:

.PHONY: toolchain install-toolchain clean-toolchain

ifeq ($(TOOLCHAIN_PREBUILT),1)
toolchain:
	@for t in $(BUNDLED_TOOLCHAIN_TOOLS); do \
		test -e "$(BUNDLED_TOOLCHAIN_INSTALL_DIR)/bin/$$t$(EXECUTABLE_POSTFIX)" || \
		{ echo "TOOLCHAIN_PREBUILT=1 but $(BUNDLED_TOOLCHAIN_INSTALL_DIR)/bin/$$t$(EXECUTABLE_POSTFIX) is missing" >&2; exit 1; }; \
	done
else
toolchain: $(_BUNDLED_TOOLCHAIN_STAMP)
endif

# Symlinks keep the dev checkout pointing at the build tree: clang resolves
# its real path to find lib/clang, so builtin headers still work.
install-toolchain: toolchain
	@mkdir -p "$(ABS_BINDIR)"
	@for t in $(BUNDLED_TOOLCHAIN_TOOLS); do \
		ln -sfn "$(BUNDLED_TOOLCHAIN_INSTALL_DIR)/bin/$$t$(EXECUTABLE_POSTFIX)" "$(ABS_BINDIR)/$$t$(EXECUTABLE_POSTFIX)" || exit 1; \
		echo "  $(ABS_BINDIR)/$$t$(EXECUTABLE_POSTFIX) -> $(BUNDLED_TOOLCHAIN_INSTALL_DIR)/bin/$$t$(EXECUTABLE_POSTFIX)"; \
	done

clean-toolchain:
	@for t in $(BUNDLED_TOOLCHAIN_TOOLS); do \
		if [ -L "$(ABS_BINDIR)/$$t$(EXECUTABLE_POSTFIX)" ]; then rm -f "$(ABS_BINDIR)/$$t$(EXECUTABLE_POSTFIX)"; fi; \
	done
	rm -rf $(BUNDLED_TOOLCHAIN_ROOT)

# stage-toolchain DIR copies the tools into DIR/bin, clang's builtin headers
# into DIR/lib/clang, and LLVM's license (required when shipping its
# binaries) to DIR/LICENSE-LLVM.txt. Symlinks (ld.lld -> lld,
# clang -> clang-<ver>) are copied as files so archives work everywhere.
define stage-toolchain
	@mkdir -p "$(1)/bin" "$(1)/lib"
	@for t in $(BUNDLED_TOOLCHAIN_TOOLS); do \
		cp -L "$(BUNDLED_TOOLCHAIN_INSTALL_DIR)/bin/$$t$(EXECUTABLE_POSTFIX)" "$(1)/bin/$$t$(EXECUTABLE_POSTFIX)" && \
		chmod 0755 "$(1)/bin/$$t$(EXECUTABLE_POSTFIX)" || exit 1; \
	done
	@rm -rf "$(1)/lib/clang"
	@cp -RL "$(BUNDLED_TOOLCHAIN_INSTALL_DIR)/lib/clang" "$(1)/lib/clang"
	@install -m 0644 "$(LLVM_SRC_DIR)/llvm/LICENSE.TXT" "$(1)/LICENSE-LLVM.txt"
endef

endif # TOOLCHAIN_BUILD_MK_INCLUDED
