# ============================================================================
# cross.mk — Clang cross-compilation for Windows and macOS
#
# Supported TARGET values (<os>-<arch>):
#   windows-amd64   — Windows x86_64 (MinGW UCRT + libc++ via llvm-mingw)
#   windows-arm64   — Windows ARM64  (MinGW UCRT + libc++ via llvm-mingw)
#   darwin-arm64    — macOS Apple Silicon (Clang + ld64.lld + MacOSX.sdk)
#   darwin-amd64    — macOS Intel x86_64  (Clang + ld64.lld + MacOSX.sdk)
#   linux-amd64     — Linux x86_64
#   linux-arm64     — Linux ARM64
#
# Toolchains are provisioned on demand under $(TOOLCHAIN_DIR) (build/toolchains):
#   - Windows: downloads prebuilt llvm-mingw (UCRT + libc++) automatically
#              unless WINDOWS_TOOLCHAIN_DIR points to an existing install.
#   - macOS:   either point OSXCROSS_ROOT at an osxcross install (e.g.
#              /opt/osxcross built with BUILD_FLAVOR=llvm + osxcross-open-sdk),
#              which resolves OSXCROSS_TARGET and OSXCROSS_SDK dynamically via
#              osxcross-conf; OR supply a local MacOSX.sdk via MACOS_SDK,
#              MACOS_SDK_ARCHIVE, MACOS_SDK_URL, or $(TOOLCHAIN_DIR)/MacOSX*.sdk*.
# ============================================================================

ifndef CROSS_MK_INCLUDED
CROSS_MK_INCLUDED := 1

HOST_GOOS   := $(shell go env GOHOSTOS 2>/dev/null)
HOST_GOARCH := $(shell go env GOHOSTARCH 2>/dev/null)
# Without Go (CI computes cache keys before installing it), map uname's names
# to Go's.
ifeq ($(HOST_GOOS),)
    _HOST_UNAME_S := $(shell uname -s)
    ifeq ($(_HOST_UNAME_S),Darwin)
        HOST_GOOS := darwin
    else ifeq ($(_HOST_UNAME_S),Linux)
        HOST_GOOS := linux
    else ifneq ($(filter MINGW% MSYS% CYGWIN%,$(_HOST_UNAME_S)),)
        HOST_GOOS := windows
    endif
endif
ifeq ($(HOST_GOARCH),)
    _HOST_UNAME_M := $(shell uname -m)
    ifneq ($(filter x86_64 amd64,$(_HOST_UNAME_M)),)
        HOST_GOARCH := amd64
    else ifneq ($(filter aarch64 arm64,$(_HOST_UNAME_M)),)
        HOST_GOARCH := arm64
    endif
endif
HOST_TARGET := $(HOST_GOOS)-$(HOST_GOARCH)

TARGET ?= $(HOST_TARGET)

MACOS_MIN_VERSION  ?= 13.0
OSXCROSS_ROOT      ?= $(if $(wildcard /opt/osxcross/bin/osxcross-conf),/opt/osxcross)
ifneq ($(OSXCROSS_ROOT),)
    ifeq ($(OSXCROSS_TARGET),)
        OSXCROSS_TARGET := $(shell test -x "$(OSXCROSS_ROOT)/bin/osxcross-conf" && eval "$$("$(OSXCROSS_ROOT)/bin/osxcross-conf")" && printf '%s' "$$OSXCROSS_TARGET")
    endif
    ifeq ($(OSXCROSS_SDK),)
        OSXCROSS_SDK := $(shell test -x "$(OSXCROSS_ROOT)/bin/osxcross-conf" && eval "$$("$(OSXCROSS_ROOT)/bin/osxcross-conf")" && printf '%s' "$$OSXCROSS_SDK")
    endif
    _DARWIN_TRIPLE_OS := $(if $(OSXCROSS_TARGET),$(OSXCROSS_TARGET),darwin24.5)
else
    _DARWIN_TRIPLE_OS := darwin20.0
endif

ifeq ($(TARGET),windows-amd64)
    TARGET_OS               := windows
    TARGET_ARCH             := amd64
    CROSS_TRIPLE            := x86_64-w64-mingw32
    CROSS_CMAKE_SYSTEM_NAME := Windows
    CROSS_CMAKE_PROCESSOR   := AMD64
else ifeq ($(TARGET),windows-arm64)
    TARGET_OS               := windows
    TARGET_ARCH             := arm64
    CROSS_TRIPLE            := aarch64-w64-mingw32
    CROSS_CMAKE_SYSTEM_NAME := Windows
    CROSS_CMAKE_PROCESSOR   := ARM64
else ifeq ($(TARGET),darwin-arm64)
    TARGET_OS               := darwin
    TARGET_ARCH             := arm64
    CROSS_TRIPLE            := arm64-apple-$(_DARWIN_TRIPLE_OS)
    CROSS_CMAKE_SYSTEM_NAME := Darwin
    CROSS_CMAKE_PROCESSOR   := arm64
    CROSS_OSX_ARCH          := arm64
else ifeq ($(TARGET),darwin-amd64)
    TARGET_OS               := darwin
    TARGET_ARCH             := amd64
    CROSS_TRIPLE            := x86_64-apple-$(_DARWIN_TRIPLE_OS)
    CROSS_CMAKE_SYSTEM_NAME := Darwin
    CROSS_CMAKE_PROCESSOR   := x86_64
    CROSS_OSX_ARCH          := x86_64
else ifeq ($(TARGET),linux-amd64)
    TARGET_OS               := linux
    TARGET_ARCH             := amd64
    CROSS_TRIPLE            := x86_64-unknown-linux-gnu
    CROSS_CMAKE_SYSTEM_NAME := Linux
    CROSS_CMAKE_PROCESSOR   := x86_64
else ifeq ($(TARGET),linux-arm64)
    TARGET_OS               := linux
    TARGET_ARCH             := arm64
    CROSS_TRIPLE            := aarch64-unknown-linux-gnu
    CROSS_CMAKE_SYSTEM_NAME := Linux
    CROSS_CMAKE_PROCESSOR   := aarch64
else
$(error Unsupported TARGET '$(TARGET)'. Expected one of: windows-amd64, windows-arm64, darwin-arm64, darwin-amd64, linux-amd64, linux-arm64)
endif

ifeq ($(TARGET),$(HOST_TARGET))
    IS_CROSS := 0
else
    IS_CROSS := 1
endif

# ----------------------------------------------------------------------------
# Host LLVM native tools (llvm-tblgen, mlir-tblgen, mlir-pdll, mlir-linalg-ods-yaml-gen, llvm-config)
# ----------------------------------------------------------------------------
HOST_LLVM_INSTALL_DIR ?= $(ROOT_DIR)/build/llvm/install
HOST_LLVM_BUILD_DIR   ?= $(ROOT_DIR)/build/llvm/llvm-build
HOST_LLVM_CONFIG      ?= $(HOST_LLVM_INSTALL_DIR)/bin/llvm-config

ifneq ($(wildcard $(HOST_LLVM_BUILD_DIR)/bin/mlir-tblgen),)
    HOST_LLVM_NATIVE_TOOL_DIR ?= $(HOST_LLVM_BUILD_DIR)/bin
else
    HOST_LLVM_NATIVE_TOOL_DIR ?= $(HOST_LLVM_INSTALL_DIR)/bin
endif
HOST_LLVM_TBLGEN ?= $(HOST_LLVM_NATIVE_TOOL_DIR)/llvm-tblgen
HOST_MLIR_TBLGEN ?= $(HOST_LLVM_NATIVE_TOOL_DIR)/mlir-tblgen

# ----------------------------------------------------------------------------
# Toolchain provisioning paths
# ----------------------------------------------------------------------------
TOOLCHAIN_DIR      ?= $(ROOT_DIR)/build/toolchains
LLVM_MINGW_VERSION ?= 20261117
_HOST_UNAME_M      := $(shell uname -m)
LLVM_MINGW_DIST    := llvm-mingw-$(LLVM_MINGW_VERSION)-ucrt-ubuntu-22.04-$(_HOST_UNAME_M)
LLVM_MINGW_URL     ?= https://github.com/mstorsjo/llvm-mingw/releases/download/$(LLVM_MINGW_VERSION)/$(LLVM_MINGW_DIST).tar.xz
WINDOWS_TOOLCHAIN_DIR ?= $(TOOLCHAIN_DIR)/$(LLVM_MINGW_DIST)
_WINDOWS_TC_STAMP  := $(WINDOWS_TOOLCHAIN_DIR)/bin/x86_64-w64-mingw32-clang

MACOS_SDK          ?=
MACOS_SDK_ARCHIVE  ?=
MACOS_SDK_URL      ?=
MACOS_SDK_ROOT     ?= $(TOOLCHAIN_DIR)/macos-sdk
_MACOS_SDK_STAMP   := $(MACOS_SDK_ROOT)/.sdk-path
_DARWIN_WRAP_DIR   := $(TOOLCHAIN_DIR)/wrappers

# Prefer clang-20 or clang-22 over clang-21 on Linux (clang-21 has a frontend crash in MLIR).
DARWIN_CLANG   ?= $(shell for c in clang-20 clang-22 clang-19 clang-18 clang; do command -v $$c 2>/dev/null && break; done)
DARWIN_CLANGXX ?= $(subst /clang,/clang++,$(DARWIN_CLANG))
ifeq ($(OSXCROSS_ROOT),)
    DARWIN_AR      ?= $(shell for a in $(subst /clang,/llvm-ar,$(DARWIN_CLANG)) llvm-ar-20 llvm-ar-22 llvm-ar; do command -v $$a 2>/dev/null && break; done)
    DARWIN_RANLIB  ?= $(shell for r in $(subst /clang,/llvm-ranlib,$(DARWIN_CLANG)) llvm-ranlib-20 llvm-ranlib-22 llvm-ranlib; do command -v $$r 2>/dev/null && break; done)
    DARWIN_STRIP   ?= $(shell for s in $(subst /clang,/llvm-strip,$(DARWIN_CLANG)) llvm-strip-20 llvm-strip-22 llvm-strip; do command -v $$s 2>/dev/null && break; done)
    DARWIN_NATIVE_CC  ?= $(DARWIN_CLANG)
    DARWIN_NATIVE_CXX ?= $(DARWIN_CLANGXX)
else
    DARWIN_AR                ?= $(OSXCROSS_ROOT)/bin/$(CROSS_TRIPLE)-ar
    DARWIN_RANLIB            ?= $(OSXCROSS_ROOT)/bin/$(CROSS_TRIPLE)-ranlib
    DARWIN_STRIP             ?= $(OSXCROSS_ROOT)/bin/$(CROSS_TRIPLE)-strip
    DARWIN_NM                ?= $(OSXCROSS_ROOT)/bin/$(CROSS_TRIPLE)-nm
    DARWIN_OBJDUMP           ?= $(OSXCROSS_ROOT)/bin/$(CROSS_TRIPLE)-objdump
    DARWIN_INSTALL_NAME_TOOL ?= $(OSXCROSS_ROOT)/bin/$(CROSS_TRIPLE)-install_name_tool
    DARWIN_LIPO              ?= $(OSXCROSS_ROOT)/bin/$(CROSS_TRIPLE)-lipo
    DARWIN_NATIVE_CC         ?= /usr/lib/llvm-20/bin/clang
    DARWIN_NATIVE_CXX        ?= /usr/lib/llvm-20/bin/clang++
endif

# ----------------------------------------------------------------------------
# Cross-target build tree & compiler/linker settings
# ----------------------------------------------------------------------------
ifeq ($(IS_CROSS),1)
    CROSS_ROOT       := $(ROOT_DIR)/build/cross/$(TARGET)
    LLVM_BUILD_DIR   := $(CROSS_ROOT)/llvm-build
    LLVM_INSTALL_DIR := $(CROSS_ROOT)/llvm-install
    LLVM_PREFIX      := $(LLVM_INSTALL_DIR)
    GOIR_BUILD_DIR   := $(CROSS_ROOT)/$(CMAKE_BUILD_TYPE)/goir-build
    GOIR_INSTALL_DIR := $(CROSS_ROOT)/$(CMAKE_BUILD_TYPE)/install
    BINDIR           := ./bin/$(TARGET)
    ABS_BINDIR       := $(ROOT_DIR)/bin/$(TARGET)

    LLVM_INSTALL_UTILS := OFF
    _COMMON_CROSS_LLVM_CMAKE_ARGS := \
        -DCMAKE_SYSTEM_NAME=$(CROSS_CMAKE_SYSTEM_NAME) \
        -DCMAKE_SYSTEM_PROCESSOR=$(CROSS_CMAKE_PROCESSOR) \
        -DCMAKE_FIND_ROOT_PATH_MODE_PROGRAM=NEVER \
        -DCMAKE_FIND_ROOT_PATH_MODE_LIBRARY=ONLY \
        -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY \
        -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY \
        -DLLVM_NATIVE_TOOL_DIR=$(HOST_LLVM_NATIVE_TOOL_DIR) \
        -DLLVM_TABLEGEN=$(HOST_LLVM_TBLGEN) \
        -DMLIR_TABLEGEN=$(HOST_MLIR_TBLGEN) \
        -DLLVM_DEFAULT_TARGET_TRIPLE=armv7em-none-eabi \
        -DLLVM_HOST_TRIPLE=$(CROSS_TRIPLE) \
        -DLLVM_BUILD_TOOLS=OFF \
        -DLLVM_INCLUDE_UTILS=OFF \
        -DLLVM_BUILD_UTILS=OFF \
        -DLLVM_INSTALL_UTILS=OFF \
        -DLLVM_INCLUDE_EXAMPLES=OFF \
        -DLLVM_INCLUDE_BENCHMARKS=OFF \
        -DLLVM_INCLUDE_DOCS=OFF \
        -DLLVM_ENABLE_BINDINGS=OFF \
        -DLLVM_ENABLE_ZLIB=OFF \
        -DLLVM_ENABLE_ZSTD=OFF \
        -DLLVM_ENABLE_TERMINFO=OFF \
        -DLLVM_ENABLE_LIBXML2=OFF \
        -DLLVM_ENABLE_BACKTRACES=OFF

    # The bundled toolchain (toolchain-build.mk) cross-builds clang and
    # lld with these platform settings. It omits the host-tool flags above:
    # the host LLVM tree has no clang-tblgen, so LLVM builds its own native
    # tablegen tools for this tree.
    _COMMON_BUNDLED_TOOLCHAIN_CROSS_CMAKE_ARGS := \
        -DCMAKE_SYSTEM_NAME=$(CROSS_CMAKE_SYSTEM_NAME) \
        -DCMAKE_SYSTEM_PROCESSOR=$(CROSS_CMAKE_PROCESSOR) \
        -DCMAKE_FIND_ROOT_PATH_MODE_PROGRAM=NEVER \
        -DCMAKE_FIND_ROOT_PATH_MODE_LIBRARY=ONLY \
        -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY \
        -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY \
        -DLLVM_HOST_TRIPLE=$(CROSS_TRIPLE)

    ifeq ($(TARGET_OS),windows)
        TARGET_CC  := $(WINDOWS_TOOLCHAIN_DIR)/bin/$(CROSS_TRIPLE)-clang
        TARGET_CXX := $(WINDOWS_TOOLCHAIN_DIR)/bin/$(CROSS_TRIPLE)-clang++
        LLVM_CC    := $(TARGET_CC)
        LLVM_CXX   := $(TARGET_CXX)
        LLVM_LD    := lld
        GOIR_CC    := $(TARGET_CC)
        GOIR_CXX   := $(TARGET_CXX)
        GOIR_LD    := lld

        LLVM_CONFIGURE_DEPS := $(HOST_LLVM_CONFIG) $(_WINDOWS_TC_STAMP)
        GOIR_CONFIGURE_DEPS := $(_WINDOWS_TC_STAMP)

        LLVM_EXTRA_CMAKE_ARGS := \
            $(_COMMON_CROSS_LLVM_CMAKE_ARGS) \
            -DCMAKE_AR=$(WINDOWS_TOOLCHAIN_DIR)/bin/llvm-ar \
            -DCMAKE_RANLIB=$(WINDOWS_TOOLCHAIN_DIR)/bin/llvm-ranlib \
            -DCMAKE_RC_COMPILER=$(WINDOWS_TOOLCHAIN_DIR)/bin/$(CROSS_TRIPLE)-windres \
            -DCMAKE_FIND_ROOT_PATH="$(WINDOWS_TOOLCHAIN_DIR)/$(CROSS_TRIPLE)" \
            -DHAVE_WINDOWS_ICU=0

        # -static links libc++, libunwind and winpthreads into clang,
        # ld.lld and llvm-objcopy, so a release needs no llvm-mingw DLLs
        # next to them; they import only DLLs Windows ships.
        BUNDLED_TOOLCHAIN_CONFIGURE_DEPS := $(_WINDOWS_TC_STAMP)
        BUNDLED_TOOLCHAIN_CROSS_CMAKE_ARGS := \
            $(_COMMON_BUNDLED_TOOLCHAIN_CROSS_CMAKE_ARGS) \
            -DCMAKE_AR=$(WINDOWS_TOOLCHAIN_DIR)/bin/llvm-ar \
            -DCMAKE_RANLIB=$(WINDOWS_TOOLCHAIN_DIR)/bin/llvm-ranlib \
            -DCMAKE_RC_COMPILER=$(WINDOWS_TOOLCHAIN_DIR)/bin/$(CROSS_TRIPLE)-windres \
            -DCMAKE_FIND_ROOT_PATH="$(WINDOWS_TOOLCHAIN_DIR)/$(CROSS_TRIPLE)" \
            -DCMAKE_EXE_LINKER_FLAGS=-static \
            -DHAVE_WINDOWS_ICU=0

        GOIR_EXTRA_CMAKE_ARGS := \
            -DCMAKE_SYSTEM_NAME=Windows \
            -DCMAKE_SYSTEM_PROCESSOR=$(CROSS_CMAKE_PROCESSOR) \
            -DCMAKE_AR=$(WINDOWS_TOOLCHAIN_DIR)/bin/llvm-ar \
            -DCMAKE_RANLIB=$(WINDOWS_TOOLCHAIN_DIR)/bin/llvm-ranlib \
            -DCMAKE_RC_COMPILER=$(WINDOWS_TOOLCHAIN_DIR)/bin/$(CROSS_TRIPLE)-windres \
            -DCMAKE_FIND_ROOT_PATH="$(WINDOWS_TOOLCHAIN_DIR)/$(CROSS_TRIPLE);$(LLVM_INSTALL_DIR);$(GOIR_INSTALL_DIR)" \
            -DCMAKE_FIND_ROOT_PATH_MODE_PROGRAM=NEVER \
            -DCMAKE_FIND_ROOT_PATH_MODE_LIBRARY=ONLY \
            -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY \
            -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY \
            -DGOIR_BUILD_TOOLS=OFF \
            -DGOIR_BUILD_TESTS=OFF \
            -DGOIR_MLIR_TABLEGEN_EXE=$(HOST_MLIR_TBLGEN) \
            -DGOIR_LLVM_TABLEGEN_EXE=$(HOST_LLVM_TBLGEN)
    else ifeq ($(TARGET_OS),darwin)
        ifneq ($(OSXCROSS_ROOT),)
            TARGET_CC      := $(OSXCROSS_ROOT)/bin/$(CROSS_TRIPLE)-clang
            TARGET_CXX     := $(OSXCROSS_ROOT)/bin/$(CROSS_TRIPLE)-clang++
            DARWIN_SYSROOT := $(OSXCROSS_SDK)
            _DARWIN_TOOL_CMAKE_ARGS := \
                -DCMAKE_AR=$(DARWIN_AR) \
                -DCMAKE_RANLIB=$(DARWIN_RANLIB) \
                -DCMAKE_STRIP=$(DARWIN_STRIP) \
                -DCMAKE_NM=$(DARWIN_NM) \
                -DCMAKE_OBJDUMP=$(DARWIN_OBJDUMP) \
                -DCMAKE_INSTALL_NAME_TOOL=$(DARWIN_INSTALL_NAME_TOOL) \
                -DCMAKE_LIPO=$(DARWIN_LIPO)
            LLVM_CONFIGURE_DEPS              := $(HOST_LLVM_CONFIG)
            BUNDLED_TOOLCHAIN_CONFIGURE_DEPS :=
            GOIR_CONFIGURE_DEPS              :=
        else
            TARGET_CC      := $(_DARWIN_WRAP_DIR)/$(CROSS_TRIPLE)-clang
            TARGET_CXX     := $(_DARWIN_WRAP_DIR)/$(CROSS_TRIPLE)-clang++
            DARWIN_SYSROOT := $$(cat $(_MACOS_SDK_STAMP))
            _DARWIN_TOOL_CMAKE_ARGS := \
                -DCMAKE_AR=$(DARWIN_AR) \
                -DCMAKE_RANLIB=$(DARWIN_RANLIB) \
                -DCMAKE_STRIP=$(DARWIN_STRIP)
            LLVM_CONFIGURE_DEPS              := $(HOST_LLVM_CONFIG) $(TARGET_CC) $(TARGET_CXX)
            BUNDLED_TOOLCHAIN_CONFIGURE_DEPS := $(TARGET_CC) $(TARGET_CXX)
            GOIR_CONFIGURE_DEPS              := $(TARGET_CC) $(TARGET_CXX)
        endif
        LLVM_CC    := $(TARGET_CC)
        LLVM_CXX   := $(TARGET_CXX)
        LLVM_LD    := DEFAULT
        GOIR_CC    := $(TARGET_CC)
        GOIR_CXX   := $(TARGET_CXX)
        GOIR_LD    := DEFAULT

        LLVM_EXTRA_CMAKE_ARGS := \
            $(_COMMON_CROSS_LLVM_CMAKE_ARGS) \
            -DCMAKE_OSX_ARCHITECTURES=$(CROSS_OSX_ARCH) \
            -DCMAKE_OSX_DEPLOYMENT_TARGET=$(MACOS_MIN_VERSION) \
            -DCMAKE_OSX_SYSROOT="$(DARWIN_SYSROOT)" \
            $(_DARWIN_TOOL_CMAKE_ARGS) \
            -DDARWIN_LTO_LIBRARY= \
            -DLLVM_BUILD_LLVM_DYLIB=OFF \
            -DLLVM_LINK_LLVM_DYLIB=OFF \
            -DCMAKE_FIND_ROOT_PATH="$(DARWIN_SYSROOT)"

        BUNDLED_TOOLCHAIN_CROSS_CMAKE_ARGS := \
            $(_COMMON_BUNDLED_TOOLCHAIN_CROSS_CMAKE_ARGS) \
            -DCMAKE_OSX_ARCHITECTURES=$(CROSS_OSX_ARCH) \
            -DCMAKE_OSX_DEPLOYMENT_TARGET=$(MACOS_MIN_VERSION) \
            -DCMAKE_OSX_SYSROOT="$(DARWIN_SYSROOT)" \
            $(_DARWIN_TOOL_CMAKE_ARGS) \
            -DDARWIN_LTO_LIBRARY= \
            -DLLVM_BUILD_LLVM_DYLIB=OFF \
            -DLLVM_LINK_LLVM_DYLIB=OFF \
            -DCROSS_TOOLCHAIN_FLAGS_NATIVE="-DCMAKE_C_COMPILER=$(DARWIN_NATIVE_CC);-DCMAKE_CXX_COMPILER=$(DARWIN_NATIVE_CXX);-DCMAKE_LINKER_TYPE=LLD" \
            -DCMAKE_FIND_ROOT_PATH="$(DARWIN_SYSROOT)"

        GOIR_EXTRA_CMAKE_ARGS := \
            -DCMAKE_SYSTEM_NAME=Darwin \
            -DCMAKE_SYSTEM_PROCESSOR=$(CROSS_CMAKE_PROCESSOR) \
            -DCMAKE_OSX_ARCHITECTURES=$(CROSS_OSX_ARCH) \
            -DCMAKE_OSX_DEPLOYMENT_TARGET=$(MACOS_MIN_VERSION) \
            -DCMAKE_OSX_SYSROOT="$(DARWIN_SYSROOT)" \
            $(_DARWIN_TOOL_CMAKE_ARGS) \
            -DDARWIN_LTO_LIBRARY= \
            -DCMAKE_FIND_ROOT_PATH="$(DARWIN_SYSROOT);$(LLVM_INSTALL_DIR);$(GOIR_INSTALL_DIR)" \
            -DCMAKE_FIND_ROOT_PATH_MODE_PROGRAM=NEVER \
            -DCMAKE_FIND_ROOT_PATH_MODE_LIBRARY=ONLY \
            -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY \
            -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY \
            -DGOIR_BUILD_TOOLS=OFF \
            -DGOIR_BUILD_TESTS=OFF \
            -DHOST_MLIR_TABLEGEN=$(HOST_MLIR_TBLGEN) \
            -DHOST_LLVM_TABLEGEN=$(HOST_LLVM_TBLGEN) \
            -DGOIR_MLIR_TABLEGEN_EXE=$(HOST_MLIR_TBLGEN) \
            -DGOIR_LLVM_TABLEGEN_EXE=$(HOST_LLVM_TBLGEN)
    endif
endif

# ----------------------------------------------------------------------------
# Provisioning rules
# ----------------------------------------------------------------------------
.PHONY: toolchain-windows toolchain-macos clean-toolchains clean-cross

# Ensure host LLVM exists before cross-configuring LLVM/MLIR
ifeq ($(IS_CROSS),1)
$(HOST_LLVM_CONFIG):
	@echo "---- Building host LLVM native tools first ($(HOST_TARGET)) ----"
	+$(MAKE) TARGET=$(HOST_TARGET) install-llvm
endif

$(_WINDOWS_TC_STAMP):
	@echo "---- Fetching llvm-mingw ($(LLVM_MINGW_VERSION)) for Windows Clang cross-compilation ----"
	@mkdir -p "$(TOOLCHAIN_DIR)"
	@rm -rf "$(WINDOWS_TOOLCHAIN_DIR)" "$(TOOLCHAIN_DIR)/$(LLVM_MINGW_DIST).tar.xz.part"
	curl -fSL --retry 3 -o "$(TOOLCHAIN_DIR)/$(LLVM_MINGW_DIST).tar.xz.part" "$(LLVM_MINGW_URL)"
	mv "$(TOOLCHAIN_DIR)/$(LLVM_MINGW_DIST).tar.xz.part" "$(TOOLCHAIN_DIR)/$(LLVM_MINGW_DIST).tar.xz"
	tar -C "$(TOOLCHAIN_DIR)" -xJf "$(TOOLCHAIN_DIR)/$(LLVM_MINGW_DIST).tar.xz"
	rm -f "$(TOOLCHAIN_DIR)/$(LLVM_MINGW_DIST).tar.xz"
	@test -x "$@" || (echo "ERROR: expected $@ after extracting llvm-mingw" >&2; exit 1)

toolchain-windows: $(_WINDOWS_TC_STAMP)
	@echo "Windows Clang toolchain ready: $(WINDOWS_TOOLCHAIN_DIR)"

define _extract_sdk_archive
	case "$(1)" in \
		*.tar.xz|*.txz) tar -C "$(2)" -xJf "$(1)" ;; \
		*.tar.gz|*.tgz) tar -C "$(2)" -xzf "$(1)" ;; \
		*.tar.zst)      tar -C "$(2)" --zstd -xf "$(1)" ;; \
		*.tar.bz2)      tar -C "$(2)" -xjf "$(1)" ;; \
		*.tar)          tar -C "$(2)" -xf "$(1)" ;; \
		*.zip)          unzip -q "$(1)" -d "$(2)" ;; \
		*) echo "ERROR: unsupported macOS SDK archive format: $(1)" >&2; exit 1 ;; \
	esac
endef

$(_MACOS_SDK_STAMP):
	@if [ -z "$(DARWIN_CLANG)" ] || ! command -v ld64.lld >/dev/null 2>&1; then \
		echo "ERROR: macOS cross-compilation requires clang and ld64.lld (e.g. sudo apt install clang-20 lld-20)." >&2; \
		exit 1; \
	fi
	@mkdir -p "$(MACOS_SDK_ROOT)" "$(TOOLCHAIN_DIR)"
	@sdk_dir=""; \
	if [ -n "$(MACOS_SDK)" ]; then \
		if [ ! -d "$(MACOS_SDK)" ]; then \
			echo "ERROR: MACOS_SDK directory does not exist: $(MACOS_SDK)" >&2; \
			exit 1; \
		fi; \
		sdk_dir="$$(cd "$(MACOS_SDK)" && pwd)"; \
	elif [ -n "$(MACOS_SDK_ARCHIVE)" ]; then \
		if [ ! -f "$(MACOS_SDK_ARCHIVE)" ]; then \
			echo "ERROR: MACOS_SDK_ARCHIVE file not found: $(MACOS_SDK_ARCHIVE)" >&2; \
			exit 1; \
		fi; \
		echo "---- Extracting macOS SDK from $(MACOS_SDK_ARCHIVE) ----"; \
		rm -rf "$(MACOS_SDK_ROOT)"/MacOSX*.sdk; \
		$(call _extract_sdk_archive,$(MACOS_SDK_ARCHIVE),$(MACOS_SDK_ROOT)); \
	elif [ -n "$(MACOS_SDK_URL)" ]; then \
		fname="$$(basename "$(MACOS_SDK_URL)" | sed 's/[?#].*//')"; \
		test -n "$$fname" || fname="MacOSX.sdk.tar.xz"; \
		dl="$(TOOLCHAIN_DIR)/$$fname"; \
		if [ ! -f "$$dl" ]; then \
			echo "---- Downloading macOS SDK from $(MACOS_SDK_URL) ----"; \
			curl -fSL --retry 3 -o "$$dl.part" "$(MACOS_SDK_URL)"; \
			mv "$$dl.part" "$$dl"; \
		fi; \
		echo "---- Extracting macOS SDK from $$dl ----"; \
		rm -rf "$(MACOS_SDK_ROOT)"/MacOSX*.sdk; \
		$(call _extract_sdk_archive,$$dl,$(MACOS_SDK_ROOT)); \
	else \
		existing="$$(find "$(MACOS_SDK_ROOT)" "$(TOOLCHAIN_DIR)" -maxdepth 2 -type d -name 'MacOSX*.sdk' 2>/dev/null | sort -V | tail -n 1)"; \
		if [ -z "$$existing" ]; then \
			arch_cand="$$(find "$(TOOLCHAIN_DIR)" -maxdepth 1 -type f -name 'MacOSX*.sdk.*' 2>/dev/null | sort -V | tail -n 1)"; \
			if [ -n "$$arch_cand" ]; then \
				echo "---- Extracting discovered macOS SDK archive $$arch_cand ----"; \
				$(call _extract_sdk_archive,$$arch_cand,$(MACOS_SDK_ROOT)); \
			fi; \
		else \
			sdk_dir="$$existing"; \
		fi; \
	fi; \
	if [ -z "$$sdk_dir" ]; then \
		sdk_dir="$$(find "$(MACOS_SDK_ROOT)" -maxdepth 3 -type d -name 'MacOSX*.sdk' 2>/dev/null | sort -V | tail -n 1)"; \
	fi; \
	if [ -z "$$sdk_dir" ] || [ ! -d "$$sdk_dir/usr/include" ]; then \
		echo "ERROR: No Apple MacOSX.sdk found for Darwin Clang cross-compilation." >&2; \
		echo "SiGo does not download one: Apple's Xcode and SDKs Agreement limits the" >&2; \
		echo "SDK to Apple-branded computers and forbids redistributing it. Supply your" >&2; \
		echo "own (e.g. from Xcode: xcrun --sdk macosx --show-sdk-path) via one of:" >&2; \
		echo "  1. make MACOS_SDK=/path/to/MacOSX.sdk release-darwin" >&2; \
		echo "  2. make MACOS_SDK_ARCHIVE=/path/to/MacOSX15.sdk.tar.xz release-darwin" >&2; \
		echo "  3. make MACOS_SDK_URL=https://.../MacOSX15.sdk.tar.xz release-darwin" >&2; \
		echo "  4. Place MacOSX*.sdk or MacOSX*.sdk.tar.xz in $(TOOLCHAIN_DIR)/" >&2; \
		echo "On a Mac, building natively (make release) needs no SDK setup." >&2; \
		exit 1; \
	fi; \
	printf '%s\n' "$$sdk_dir" > "$@"; \
	echo "macOS SDK ready: $$sdk_dir"

$(_DARWIN_WRAP_DIR)/%-clang: $(_MACOS_SDK_STAMP)
	@mkdir -p "$(_DARWIN_WRAP_DIR)"
	@sdk="$$(cat "$(_MACOS_SDK_STAMP)")"; \
	{ \
		echo '#!/usr/bin/env sh'; \
		echo 'exec "$(DARWIN_CLANG)" \'; \
		echo '  --target="$*" \'; \
		echo '  -mmacosx-version-min="$(MACOS_MIN_VERSION)" \'; \
		echo '  -isysroot "'"$$sdk"'" \'; \
		echo '  -fuse-ld=lld \'; \
		echo '  -Wno-unused-command-line-argument \'; \
		echo '  "$$@"'; \
	} > "$@"; \
	chmod 0755 "$@"

$(_DARWIN_WRAP_DIR)/%-clang++: $(_MACOS_SDK_STAMP)
	@mkdir -p "$(_DARWIN_WRAP_DIR)"
	@sdk="$$(cat "$(_MACOS_SDK_STAMP)")"; \
	cxx_inc=""; \
	if [ -d "$$sdk/usr/include/c++/v1" ]; then \
		cxx_inc="-cxx-isystem \"$$sdk/usr/include/c++/v1\""; \
	elif [ -d "$(LLVM_SRC_DIR)/libcxx/include" ]; then \
		cxx_inc="-cxx-isystem \"$(LLVM_SRC_DIR)/libcxx/include\""; \
	fi; \
	{ \
		echo '#!/usr/bin/env sh'; \
		echo 'exec "$(DARWIN_CLANGXX)" \'; \
		echo '  --target="$*" \'; \
		echo '  -mmacosx-version-min="$(MACOS_MIN_VERSION)" \'; \
		echo '  -isysroot "'"$$sdk"'" \'; \
		echo '  -stdlib=libc++ \'; \
		if [ -n "$$cxx_inc" ]; then echo "  $$cxx_inc \\"; fi; \
		echo '  -fuse-ld=lld \'; \
		echo '  -Wno-unused-command-line-argument \'; \
		echo '  "$$@"'; \
	} > "$@"; \
	chmod 0755 "$@"

ifneq ($(OSXCROSS_ROOT),)
toolchain-macos:
	@test -x "$(OSXCROSS_ROOT)/bin/osxcross-conf" || \
		{ echo "ERROR: OSXCROSS_ROOT=$(OSXCROSS_ROOT) has no executable bin/osxcross-conf" >&2; exit 1; }
	@test -x "$(OSXCROSS_ROOT)/bin/arm64-apple-$(_DARWIN_TRIPLE_OS)-clang" || \
		{ echo "ERROR: osxcross compiler not found at $(OSXCROSS_ROOT)/bin/arm64-apple-$(_DARWIN_TRIPLE_OS)-clang" >&2; exit 1; }
	@echo "macOS osxcross toolchain ready: $(OSXCROSS_ROOT) (target=$(_DARWIN_TRIPLE_OS), sdk=$(OSXCROSS_SDK))"
else
toolchain-macos: $(_DARWIN_WRAP_DIR)/arm64-apple-darwin20.0-clang $(_DARWIN_WRAP_DIR)/arm64-apple-darwin20.0-clang++ \
                 $(_DARWIN_WRAP_DIR)/x86_64-apple-darwin20.0-clang $(_DARWIN_WRAP_DIR)/x86_64-apple-darwin20.0-clang++
	@echo "macOS Clang wrappers ready in $(_DARWIN_WRAP_DIR) (using $(DARWIN_CLANG))"
endif

clean-cross:
	rm -rf "$(ROOT_DIR)/build/cross" "$(ROOT_DIR)/bin/windows-amd64" "$(ROOT_DIR)/bin/windows-arm64" "$(ROOT_DIR)/bin/darwin-arm64" "$(ROOT_DIR)/bin/darwin-amd64"

clean-toolchains:
	rm -rf "$(TOOLCHAIN_DIR)"

endif # CROSS_MK_INCLUDED
