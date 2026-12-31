ROOT_DIR := $(patsubst %/,%,$(dir $(realpath $(lastword $(MAKEFILE_LIST)))))

# ----------------------------------------------------------------------------
# Build mode (applies to sigo and GoIR; LLVM's build type is set separately)
#
# Release is the default. SIGO_BUILD_DEBUG=1 builds GoIR and the cgo code at
# -O0 -g and sigo's Go code without optimizations or inlining, for debugging
# the compiler itself (see `make debug`).
# ----------------------------------------------------------------------------
ifneq ($(origin SIGO_BUILD_RELEASE),undefined)
    $(error SIGO_BUILD_RELEASE was removed: release is now the default; use SIGO_BUILD_DEBUG=1 for a debug build)
endif
SIGO_BUILD_DEBUG ?= 0
# SIGO_STRIP=0 keeps the symbol table of an optimized sigoc, so that the
# address of a crash in the compiler libraries can be symbolized (CI does).
SIGO_STRIP ?= 1
SIGO_STRIP_LDFLAGS := $(if $(filter 1,$(SIGO_STRIP)),-s -w)
ifeq ($(SIGO_BUILD_DEBUG),1)
    CMAKE_BUILD_TYPE := Debug
    SIGO_BUILD_MODE  := debug
    CGO_CFLAGS  += -O0 -g
    CGO_LDFLAGS += -g
else
    CMAKE_BUILD_TYPE := Release
    SIGO_BUILD_MODE  := release
    CGO_CFLAGS  += -Oz -DNDEBUG -fno-unwind-tables -fno-asynchronous-unwind-tables
endif

# ----------------------------------------------------------------------------
# Paths & Cross-Compilation Plumbing
#
# LLVM lives at a fixed, mode-independent location (always Release) for native
# builds, and under build/cross/<target>/ when TARGET != <host-os>-<host-arch>.
# ----------------------------------------------------------------------------
LLVM_SRC_DIR := $(ROOT_DIR)/thirdparty/llvm-project

include $(ROOT_DIR)/cross.mk

GOIR_INSTALL_DIR ?= $(ROOT_DIR)/build/$(CMAKE_BUILD_TYPE)/install
INSTALL_DIR      := $(GOIR_INSTALL_DIR)  # alias for sigo-side reference
BINDIR           ?= ./bin
ABS_BINDIR       ?= $(ROOT_DIR)/bin

# Tell llvm.mk and mlir.mk where to find LLVM/MLIR and which libraries to link.
# Pass MLIR_LIBS="" to fall back to globbing every libMLIR*.a on disk.
LLVM_PREFIX     ?= $(ROOT_DIR)/build/llvm/install
LLVM_CONFIG     ?= $(LLVM_PREFIX)/bin/llvm-config
LLVM_COMPONENTS ?= all-targets passes irreader bitwriter target mc object analysis transformutils core support tablegen

MLIR_LIBS ?= \
    -lMLIRAffineDialect \
    -lMLIRAnalysis \
    -lMLIRArithAttrToLLVMConversion \
    -lMLIRArithDialect \
    -lMLIRArithToLLVM \
    -lMLIRArithTransforms \
    -lMLIRArithUtils \
    -lMLIRAsmParser \
    -lMLIRBufferizationDialect \
    -lMLIRBufferizationTransforms \
    -lMLIRBuiltinToLLVMIRTranslation \
    -lMLIRBytecodeOpInterface \
    -lMLIRBytecodeReader \
    -lMLIRBytecodeWriter \
    -lMLIRCAPIIR \
    -lMLIRCAPILLVM \
    -lMLIRCAPITarget \
    -lMLIRCAPITransforms \
    -lMLIRCallInterfaces \
    -lMLIRCastInterfaces \
    -lMLIRComplexDialect \
    -lMLIRComplexDivisionConversion \
    -lMLIRComplexToLLVM \
    -lMLIRControlFlowDialect \
    -lMLIRControlFlowInterfaces \
    -lMLIRControlFlowToLLVM \
    -lMLIRDLTIDialect \
    -lMLIRDataLayoutInterfaces \
    -lMLIRDestinationStyleOpInterface \
    -lMLIRDialect \
    -lMLIRDialectUtils \
    -lMLIRFuncDialect \
    -lMLIRFuncToLLVM \
    -lMLIRFuncTransforms \
    -lMLIRFunctionInterfaces \
    -lMLIRIR \
    -lMLIRIndexingMapOpInterface \
    -lMLIRInferIntDivisibilityOpInterface \
    -lMLIRInferIntRangeCommon \
    -lMLIRInferIntRangeInterface \
    -lMLIRInferStridedMetadataInterface \
    -lMLIRInferTypeOpInterface \
    -lMLIRLLVMCommonConversion \
    -lMLIRLLVMDialect \
    -lMLIRLLVMIRToLLVMTranslation \
    -lMLIRLLVMIRTransforms \
    -lMLIRLLVMToLLVMIRTranslation \
    -lMLIRLoopLikeInterface \
    -lMLIRMaskableOpInterface \
    -lMLIRMaskingOpInterface \
    -lMLIRMathDialect \
    -lMLIRMemOpInterfaces \
    -lMLIRMemRefDialect \
    -lMLIRMemRefUtils \
    -lMLIRMemorySlotInterfaces \
    -lMLIRMemorySlotUtils \
    -lMLIROpenACCMPCommon \
    -lMLIROpenMPDialect \
    -lMLIRPDLDialect \
    -lMLIRPDLInterpDialect \
    -lMLIRPDLToPDLInterp \
    -lMLIRParallelCombiningOpInterface \
    -lMLIRParser \
    -lMLIRPass \
    -lMLIRPresburger \
    -lMLIRPtrMemorySpaceInterfaces \
    -lMLIRReconcileUnrealizedCasts \
    -lMLIRRewrite \
    -lMLIRRewritePDL \
    -lMLIRRuntimeVerifiableOpInterface \
    -lMLIRSCFDialect \
    -lMLIRShapedOpInterfaces \
    -lMLIRShardDialect \
    -lMLIRShardingInterface \
    -lMLIRSideEffectInterfaces \
    -lMLIRSparseTensorDialect \
    -lMLIRSparseTensorEnums \
    -lMLIRSubsetOpInterface \
    -lMLIRSupport \
    -lMLIRTargetLLVMIRExport \
    -lMLIRTargetLLVMIRImport \
    -lMLIRTensorDialect \
    -lMLIRTransformUtils \
    -lMLIRTransforms \
    -lMLIRTranslateLib \
    -lMLIRUBDialect \
    -lMLIRValueBoundsOpInterface \
    -lMLIRVectorDialect \
    -lMLIRVectorInterfaces \
    -lMLIRViewLikeInterface

# ----------------------------------------------------------------------------
# Linker & Target Platform Selection
#
# Default host linker is plain `ld`. Override for faster links:
#   make LD=lld build-llvm        # ~10-20x faster than GNU ld for LLVM
#   make LD=mold build-llvm       # often another 2-3x faster than lld
# ----------------------------------------------------------------------------
LD ?= ld

_USE_ICF     := $(or $(findstring lld,$(LD)),$(findstring mold,$(LD)),$(findstring gold,$(LD)))
_LD_ICF_FLAG := -Wl,--icf=safe

ifeq ($(TARGET_OS),windows)
    EXECUTABLE_POSTFIX := .exe
    LD_GROUP_START     := -Wl,--start-group
    LD_GROUP_END       := -Wl,--end-group
    LD_GC_SECTIONS     := -Wl,--gc-sections $(if $(or $(filter 1,$(IS_CROSS)),$(_USE_ICF)),$(_LD_ICF_FLAG))
    ifeq ($(IS_CROSS),1)
        LLVM_CXX_STDLIB := -Wl,-Bstatic -lc++ -lunwind -lpthread -Wl,-Bdynamic
        APP_LDFLAGS     += -fuse-ld=lld \
                           -lpsapi -lshell32 -lole32 -luuid -ladvapi32 -lws2_32 -lntdll -lbcrypt
    else
        LLVM_CXX_STDLIB := -lstdc++
        ifneq ($(LD),ld)
            APP_LDFLAGS += -fuse-ld=$(patsubst ld.%,%,$(LD))
        endif
        APP_LDFLAGS     += -lole32 -luuid -lpsapi -lshell32 -ladvapi32 -lws2_32 -lntdll
        CMAKE_CXX_FLAGS += -pthread -femulated-tls
        CMAKE_CXX_STANDARD_LIBRARIES += -lpthread
        CLANG_TARGET    := x86_64-pc-windows-gnu
        CC              ?= clang
        CXX             ?= clang++
    endif
else ifeq ($(TARGET_OS),darwin)
    EXECUTABLE_POSTFIX :=
    LD_GROUP_START     :=
    LD_GROUP_END       :=
    LD_GC_SECTIONS     := -Wl,-dead_strip $(if $(or $(filter 1,$(IS_CROSS)),$(_USE_ICF)),$(_LD_ICF_FLAG))
    LLVM_CXX_STDLIB    := -lc++
    ifeq ($(IS_CROSS),1)
        CGO_CFLAGS  += -mmacosx-version-min=$(MACOS_MIN_VERSION)
        APP_LDFLAGS += -mmacosx-version-min=$(MACOS_MIN_VERSION) -ldl -lpthread -lm
    else
        ifneq ($(LD),ld)
            APP_LDFLAGS += -fuse-ld=$(patsubst ld.%,%,$(LD))
        endif
        APP_LDFLAGS += -ldl -lpthread -lm
    endif
else
    EXECUTABLE_POSTFIX :=
    LD_GROUP_START     := -Wl,--start-group
    LD_GROUP_END       := -Wl,--end-group
    LD_GC_SECTIONS     := -Wl,--gc-sections $(if $(_USE_ICF),$(_LD_ICF_FLAG))
    LLVM_CXX_STDLIB    := -lstdc++
    ifneq ($(LD),ld)
        APP_LDFLAGS += -fuse-ld=$(patsubst ld.%,%,$(LD))
    endif
    APP_LDFLAGS += -lrt -ldl -lpthread -lm
endif

ifeq ($(IS_CROSS),1)
    GO_CGO_ENV  := CGO_ENABLED=1 GOOS=$(TARGET_OS) GOARCH=$(TARGET_ARCH) CC="$(TARGET_CC)" CXX="$(TARGET_CXX)"
    GO_PURE_ENV := CGO_ENABLED=0 GOOS=$(TARGET_OS) GOARCH=$(TARGET_ARCH)
else
    GO_CGO_ENV  :=
    GO_PURE_ENV :=
endif

# ----------------------------------------------------------------------------
# Targets to build into LLVM: LLVM_BUILD_COMPONENTS become
# LLVM_TARGETS_TO_BUILD and LLVM_EXPERIMENTAL_COMPONENTS become
# LLVM_EXPERIMENTAL_TARGETS_TO_BUILD (LLVM refuses an experimental target in
# the first list). Changing either needs `make reconfigure-llvm`.
# ----------------------------------------------------------------------------
LLVM_BUILD_COMPONENTS        ?= ARM RISCV
LLVM_EXPERIMENTAL_COMPONENTS ?= Xtensa

empty :=
space := $(empty) $(empty)
CMAKE_LLVM_COMPONENTS              := $(subst $(space),;,$(strip $(LLVM_BUILD_COMPONENTS)))
CMAKE_LLVM_EXPERIMENTAL_COMPONENTS := $(subst $(space),;,$(strip $(LLVM_EXPERIMENTAL_COMPONENTS)))

# ----------------------------------------------------------------------------
# Pull in toolchain plumbing
#
# *-build.mk files are always included (they only define targets).
# llvm.mk + mlir.mk derive flags and are only included once LLVM is installed.
# ----------------------------------------------------------------------------
include $(ROOT_DIR)/llvm-build.mk
include $(ROOT_DIR)/goir-build.mk
include $(ROOT_DIR)/toolchain-build.mk

ifeq ($(IS_CROSS),1)
    _LLVM_READY_SENTINEL := $(and $(wildcard $(HOST_LLVM_CONFIG)),$(wildcard $(LLVM_INSTALL_DIR)/lib/cmake/mlir/MLIRConfig.cmake))
else
    _LLVM_READY_SENTINEL := $(wildcard $(LLVM_CONFIG)$(EXECUTABLE_POSTFIX))
endif

ifneq ($(_LLVM_READY_SENTINEL),)
    include $(ROOT_DIR)/llvm.mk
    include $(ROOT_DIR)/mlir.mk
    HAVE_LLVM := 1
endif

# Convenience: configure or reconfigure the whole stack
.PHONY: configure reconfigure
configure: configure-llvm configure-goir
reconfigure: reconfigure-llvm reconfigure-goir

# ----------------------------------------------------------------------------
# Compose final CGo flags
# ----------------------------------------------------------------------------
_GOIR_LDFLAGS := -L$(GOIR_INSTALL_DIR)/lib \
                 $(LD_GROUP_START) \
                 -lCGoIR -lGoIR \
                 $(LD_GROUP_END)

CGO_CFLAGS    += -I$(GOIR_INSTALL_DIR)/include

ifdef HAVE_LLVM
    CGO_CFLAGS += $(if $(filter windows,$(TARGET_OS)),,-fPIC) -ffunction-sections -fdata-sections \
                  $(LLVM_CFLAGS) $(MLIR_CFLAGS)

    # GoIR + MLIR + LLVM, in dep order. GoIR depends on MLIR which depends
    # on LLVM, so listing them in that order keeps each --start/--end-group
    # resolution localized.
    CGO_LDFLAGS += $(LD_GC_SECTIONS) \
                   $(_GOIR_LDFLAGS) \
                   $(MLIR_LDFLAGS) \
                   $(LLVM_LDFLAGS) \
                   $(if $(wildcard $(LLVM_LIBDIR)/libLLVMPlugins.a),-lLLVMPlugins) \
                   $(APP_LDFLAGS)

    CGO_CXXFLAGS := -std=c++17 -fno-rtti -fno-exceptions $(CGO_CFLAGS)
endif

# ----------------------------------------------------------------------------
# Sources
# ----------------------------------------------------------------------------
GO_BUILDER_SRCS      		:= $(wildcard $(ROOT_DIR)/builder/*.go)
GO_PROGRAMMER_SRCS   		:= $(wildcard $(ROOT_DIR)/programmer/*.go) \
							   $(wildcard $(ROOT_DIR)/programmer/*/*.go)
GO_DEBUGGER_SRCS     		:= $(wildcard $(ROOT_DIR)/debugger/*.go) \
							   $(wildcard $(ROOT_DIR)/debugger/*/*.go)
GO_INTERNAL_SRCS     		:= $(wildcard $(ROOT_DIR)/internal/goroot/*.go) \
							   $(wildcard $(ROOT_DIR)/internal/tui/*.go) \
							   $(wildcard $(ROOT_DIR)/internal/version/*.go) \
							   $(wildcard $(ROOT_DIR)/internal/go/*/*.go) \
							   $(wildcard $(ROOT_DIR)/internal/go/internal/*/*.go) \
							   $(wildcard $(ROOT_DIR)/internal/go/internal/*/*/*.go)
GO_GOIR_BINDING_SRCS 		:= $(wildcard $(ROOT_DIR)/goir/binding/goir/*.go)
GO_COMPILER_SSA_SRCS 		:= $(wildcard $(ROOT_DIR)/compiler/ssa/*.go) \
							   $(wildcard $(ROOT_DIR)/compiler/ssa/langtest/*.go) \
							   $(wildcard $(ROOT_DIR)/compiler/pipeline/*.go) \
							   $(wildcard $(ROOT_DIR)/compiler/check/*.go) \
							   $(wildcard $(ROOT_DIR)/compiler/cimport/*.go) \
							   $(wildcard $(ROOT_DIR)/compiler/diag/*.go) \
							   $(GO_INTERNAL_SRCS) \
							   $(GO_GOIR_BINDING_SRCS)
GO_CMD_SIGOC_SRCS    		:= $(wildcard $(ROOT_DIR)/cmd/sigoc/*.go)
GO_SRCS 					:= $(GO_BUILDER_SRCS) $(GO_PROGRAMMER_SRCS) $(GO_DEBUGGER_SRCS) $(GO_COMPILER_SSA_SRCS) $(GO_CMD_SIGOC_SRCS)

GO_CMD_TBDEF_GEN_SRCS       := $(wildcard $(ROOT_DIR)/cmd/tbdef-gen/*.go) \
							   $(wildcard $(ROOT_DIR)/cmd/tbdef-gen/*/*.go) \
							   $(wildcard $(ROOT_DIR)/internal/tdfmt/*.go)
GO_CMD_TABLEGEN_FMT_SRCS    := $(wildcard $(ROOT_DIR)/cmd/tablegen-fmt/*.go) \
							   $(wildcard $(ROOT_DIR)/internal/tdfmt/*.go)
GO_CMD_TABLEGEN_CSP_SRCS    := $(wildcard $(ROOT_DIR)/cmd/tablegen-csp/*.go)
GO_LLVM_TABLEGEN_SRCS       := $(wildcard $(ROOT_DIR)/llvm/tablegen/*.go) \
							   $(wildcard $(ROOT_DIR)/llvm/tablegen/*.cxx) \
							   $(wildcard $(ROOT_DIR)/llvm/tablegen/*.h)

TABLEGEN_CSP_LDFLAGS        := $(LD_GC_SECTIONS) \
							   -L$(LLVM_PREFIX)/lib \
							   $(LD_GROUP_START) \
							   -lLLVMTableGen -lLLVMSupport -lLLVMDemangle \
							   $(LD_GROUP_END) \
							   $(LLVM_CXX_STDLIB) \
							   $(LLVM_SYSTEM_LIBS) \
							   $(APP_LDFLAGS)

TARGETS_DEVICE_SRCS += $(wildcard $(ROOT_DIR)/targets/device/*.go)
TARGETS_DEVICE_SRCS += $(wildcard $(ROOT_DIR)/targets/device/importer/*.go)
TARGETS_DEVICE_SRCS += $(wildcard $(ROOT_DIR)/targets/device/importer/atdf/*.go)
TARGETS_DEVICE_SRCS += $(wildcard $(ROOT_DIR)/targets/device/importer/svd/*.go)
TARGETS_DEVICE_SRCS += $(wildcard $(ROOT_DIR)/targets/device/svd/*.go)

# ----------------------------------------------------------------------------
# Executables
# ----------------------------------------------------------------------------
SIGO_EXE     := $(BINDIR)/sigoc$(EXECUTABLE_POSTFIX)
ABS_SIGO_EXE := $(ABS_BINDIR)/sigoc$(EXECUTABLE_POSTFIX)

CSP_GEN_EXE      := $(BINDIR)/csp-gen$(EXECUTABLE_POSTFIX)
DEF_GEN_EXE      := $(BINDIR)/def-gen$(EXECUTABLE_POSTFIX)
TBDEF_GEN_EXE    := $(BINDIR)/tbdef-gen$(EXECUTABLE_POSTFIX)
TABLEGEN_FMT_EXE := $(BINDIR)/tablegen-fmt$(EXECUTABLE_POSTFIX)
TABLEGEN_CSP_EXE := $(BINDIR)/tablegen-csp$(EXECUTABLE_POSTFIX)
BIN2STR_EXE      := $(BINDIR)/bin2str$(EXECUTABLE_POSTFIX)

SSA_TEST_EXE     := $(BINDIR)/ssa_test$(EXECUTABLE_POSTFIX)
ABS_SSA_TEST_EXE := $(ABS_BINDIR)/ssa_test$(EXECUTABLE_POSTFIX)

DEBUG ?= 0

# ----------------------------------------------------------------------------
# Test helpers
# ----------------------------------------------------------------------------
define build-test
	@rm -f $(1)$(EXECUTABLE_POSTFIX)
	CGO_CFLAGS="$(CGO_CFLAGS)" CGO_LDFLAGS="$(CGO_LDFLAGS)" \
		go test -gcflags "all=-N -l" \
		-ldflags="-linkmode external -extldflags=-Wl,--allow-multiple-definition" \
		-c -o $(1) $(2)
endef

define run-test
	PATH="$(GOIR_INSTALL_DIR)/bin:$(LLVM_PREFIX)/bin:$(PATH)" \
	CGO_CFLAGS="$(CGO_CFLAGS)" CGO_LDFLAGS="$(CGO_LDFLAGS)" \
		go test -v -gcflags "all=-N -l" \
		-ldflags="-linkmode external -extldflags=-Wl,--allow-multiple-definition" \
		$(1) -args $(args)
endef

# ----------------------------------------------------------------------------
# Top-level targets
# ----------------------------------------------------------------------------
.PHONY: all sigo debug release release-bin stage-release dist env \
        release-windows-amd64 release-windows-arm64 release-windows \
        release-darwin-arm64 release-darwin-amd64 release-darwin release-macos \
        release-all \
        clean clean-sigo clean-release \
        ssa_test build-tests run-tests test clean-tests \
        test-lang test-lang-typecheck test-lang-ssa test-lang-lower test-lang-run \
        test-lang-update test-lang-run-update test-lang-run-rv32 test-lang-run-rv32-update \
        test-lang-run-xtensa test-lang-run-xtensa-update \
        test-lang-run-esp32sim test-lang-run-esp32sim-update \
        test-lang-run-esp32 test-lang-run-esp32-update \
        test-lang-run-esp32s2 test-lang-run-esp32s2-update \
        test-lang-run-esp32s3 test-lang-run-esp32s3-update build-examples \
        qemu-esp qemu-esp-version clean-qemu-esp

all: sigo

env:
	@$(GO_CGO_ENV) CGO_CFLAGS="$(CGO_CFLAGS)" CGO_LDFLAGS="$(CGO_LDFLAGS)" CGO_CXXFLAGS="$(CGO_CXXFLAGS)" go env

clean: clean-sigo clean-release clean-cross clean-tests clean-sysroots clean-goir clean-llvm

# ----------------------------------------------------------------------------
# sigoc
# ----------------------------------------------------------------------------
SIGO_VERSION    ?= $(shell git -C "$(ROOT_DIR)" describe --tags --dirty 2>/dev/null || echo dev)
SIGO_COMMIT     ?= $(shell git -C "$(ROOT_DIR)" rev-parse --short=12 HEAD 2>/dev/null || true)
SIGO_BUILD_DATE ?= $(shell date -u +"%Y-%m-%dT%H:%M:%SZ" 2>/dev/null || true)
SIGO_VERSION_LDFLAGS := -X pkg.si-go.dev/sigo/internal/version.Version=$(SIGO_VERSION) \
	-X pkg.si-go.dev/sigo/internal/version.Commit=$(SIGO_COMMIT) \
	-X pkg.si-go.dev/sigo/internal/version.BuildDate=$(SIGO_BUILD_DATE) \
	-X pkg.si-go.dev/sigo/internal/version.BuildMode=$(SIGO_BUILD_MODE)

_MODE_STAMP_DIR := $(if $(filter 1,$(IS_CROSS)),$(CROSS_ROOT),$(ROOT_DIR)/build)
_MODE_STAMP     := $(_MODE_STAMP_DIR)/.sigo-mode-$(CMAKE_BUILD_TYPE)

$(_MODE_STAMP):
	@mkdir -p $(dir $@)
	@rm -f $(_MODE_STAMP_DIR)/.sigo-mode-*
	@touch $@

$(SIGO_EXE): install-goir sysroots $(_MODE_STAMP) $(GO_SRCS)
	@mkdir -p $(BINDIR)
	rm -f $(SIGO_EXE)
ifneq ($(SIGO_BUILD_DEBUG),1)
	$(GO_CGO_ENV) CGO_CFLAGS="$(CGO_CFLAGS)" CGO_LDFLAGS="$(CGO_LDFLAGS)" CGO_CXXFLAGS="$(CGO_CXXFLAGS)" \
		go build -trimpath -o $(SIGO_EXE) -ldflags="$(SIGO_STRIP_LDFLAGS) -linkmode external $(SIGO_VERSION_LDFLAGS)" $(ROOT_DIR)/cmd/sigoc
else
	$(GO_CGO_ENV) CGO_CFLAGS="$(CGO_CFLAGS)" CGO_LDFLAGS="$(CGO_LDFLAGS)" CGO_CXXFLAGS="$(CGO_CXXFLAGS)" \
		go build -o $(SIGO_EXE) -gcflags "all=-N -l" -ldflags="-linkmode external $(SIGO_VERSION_LDFLAGS)" $(ROOT_DIR)/cmd/sigoc
endif

# SIGO_PREBUILT=1 uses prebuilt bin/sigoc and bin/ssa_test (e.g. downloaded
# from a CI build artifact) without rebuilding GoIR or the Go binaries.
SIGO_PREBUILT ?= 0

ifeq ($(SIGO_PREBUILT),1)
sigo:
	@test -x "$(SIGO_EXE)" || { echo "SIGO_PREBUILT=1 but $(SIGO_EXE) is missing" >&2; exit 1; }
else
sigo: $(SIGO_EXE)
endif

# sigoc with its GoIR libraries built with ThreadSanitizer, to find data races
# in the multithreaded GoIR pipeline and SSA builder (see goir/tsan.sh). Go's
# race detector cannot be used: it brings its own TSan runtime. Build with
# CC/CXX set to a clang with the TSan runtime (CC=clang CXX=clang++). LLVM
# and MLIR are not instrumented, so their synchronization is invisible to TSan
# and some reports are false; goir/tsan.supp holds the known ones.
SIGO_TSAN_EXE := $(ROOT_DIR)/build/tsan/sigoc

.PHONY: sigo-tsan
sigo-tsan: build-goir-tsan sysroots
	CC="$(GOIR_CC)" CXX="$(GOIR_CXX)" \
	CGO_CFLAGS="-fsanitize=thread -g -I$(GOIR_ROOT)/include -I$(GOIR_TSAN_BUILD_DIR)/include $(CGO_CFLAGS)" \
	CGO_CXXFLAGS="-fsanitize=thread -g -I$(GOIR_ROOT)/include -I$(GOIR_TSAN_BUILD_DIR)/include $(CGO_CXXFLAGS)" \
	CGO_LDFLAGS="-fsanitize=thread $(subst -L$(GOIR_INSTALL_DIR)/lib,-L$(GOIR_TSAN_BUILD_DIR)/lib,$(CGO_LDFLAGS))" \
		go build -trimpath -o $(SIGO_TSAN_EXE) -ldflags="-linkmode external $(SIGO_VERSION_LDFLAGS)" $(ROOT_DIR)/cmd/sigoc

# Runs sigoc under Delve, rebuilding it in debug mode first.
debug:
	+$(MAKE) TARGET="$(TARGET)" SIGO_BUILD_DEBUG=1 sigo
	dlv --listen=:2346 --headless=true --api-version=2 --accept-multiclient exec $(SIGO_EXE) -- $(args)

clean-sigo:
	rm -f $(SIGO_EXE) $(TBDEF_GEN_EXE) $(TABLEGEN_FMT_EXE) $(TABLEGEN_CSP_EXE) $(BOARDGEN_EXE) $(_MODE_STAMP_DIR)/.sigo-mode-*

# ----------------------------------------------------------------------------
# Release build & distribution packaging
#
#   make release-bin                          # build optimized, stripped bin/{sigoc,tbdef-gen,tablegen-fmt,tablegen-csp}
#   make toolchain                            # build the bundled clang, ld.lld, llvm-objcopy (toolchain-build.mk)
#   make install-toolchain                    # ... and symlink them into bin/ for development builds
#   make release                              # build release-bin + toolchain + package dist/ archive + .sha256
#   make release-windows                      # cross-build windows-amd64 + windows-arm64 (.zip)
#   make release-darwin                       # cross-build darwin-arm64 + darwin-amd64 (.tar.gz)
#   make release-all                          # build host + Windows + macOS release archives
#   make release SIGO_VERSION=v0.1.0          # override version tag
#   make release RELEASE_ARCHIVE_FMT=zip      # package as .zip (tar.gz, tar.xz, tar.zst, zip)
#   make release RELEASE_KEEP_STAGE=1         # retain unpacked staging tree in dist/
# ----------------------------------------------------------------------------
DIST_DIR           ?= $(ROOT_DIR)/dist
RELEASE_OS         ?= $(TARGET_OS)
RELEASE_ARCH       ?= $(TARGET_ARCH)
ifeq ($(SIGO_VERSION),dev)
    RELEASE_VERSION ?= $(if $(SIGO_COMMIT),dev-$(SIGO_COMMIT),dev)
else
    RELEASE_VERSION ?= $(SIGO_VERSION)
endif
ifeq ($(TARGET_OS),windows)
    RELEASE_ARCHIVE_FMT ?= zip
else
    RELEASE_ARCHIVE_FMT ?= tar.gz
endif
RELEASE_NAME       ?= sigo-$(RELEASE_VERSION)-$(RELEASE_OS)-$(RELEASE_ARCH)
RELEASE_STAGE_DIR  := $(DIST_DIR)/$(RELEASE_NAME)
RELEASE_ARCHIVE    := $(DIST_DIR)/$(RELEASE_NAME).$(RELEASE_ARCHIVE_FMT)
RELEASE_KEEP_STAGE ?= 0

ifeq ($(SIGO_BUILD_DEBUG)_$(HAVE_LLVM),0_1)
release-bin: sigo tbdef-gen tablegen-fmt tablegen-csp
else
release-bin: install-llvm
	+$(MAKE) TARGET="$(TARGET)" SIGO_BUILD_DEBUG=0 sigo tbdef-gen tablegen-fmt tablegen-csp
endif

stage-release: release-bin toolchain
	@echo "---- Staging release $(RELEASE_NAME) ----"
	@rm -rf "$(RELEASE_STAGE_DIR)"
	@mkdir -p "$(RELEASE_STAGE_DIR)/bin"
	@install -m 0755 "$(SIGO_EXE)" "$(RELEASE_STAGE_DIR)/bin/sigoc$(EXECUTABLE_POSTFIX)"
	@install -m 0755 "$(TBDEF_GEN_EXE)" "$(RELEASE_STAGE_DIR)/bin/tbdef-gen$(EXECUTABLE_POSTFIX)"
	@install -m 0755 "$(TABLEGEN_FMT_EXE)" "$(RELEASE_STAGE_DIR)/bin/tablegen-fmt$(EXECUTABLE_POSTFIX)"
	@install -m 0755 "$(TABLEGEN_CSP_EXE)" "$(RELEASE_STAGE_DIR)/bin/tablegen-csp$(EXECUTABLE_POSTFIX)"
	@# go.work files name modules by paths on the build machine; on
	@# another machine they break every build that picks them up.
	@tar -C "$(ROOT_DIR)" --exclude='.git*' --exclude='go.work' --exclude='go.work.sum' -cf - \
		src docs examples README.md LICENSE gdb.py rtos.js \
		| tar -C "$(RELEASE_STAGE_DIR)" -xf -
	@rm -rf "$(RELEASE_STAGE_DIR)"/src/runtime/arm/cortexm/*/chip
	@mkdir -p "$(RELEASE_STAGE_DIR)/sysroots"
	@tar -C "$(SYSROOT_OUT)" -h --exclude='clang-resource-dir' -cf - . \
		| tar -C "$(RELEASE_STAGE_DIR)/sysroots" -xf -
	$(call stage-toolchain,$(RELEASE_STAGE_DIR))
ifeq ($(TARGET_OS)_$(IS_CROSS),windows_1)
	$(call check-windows-static,$(RELEASE_STAGE_DIR)/bin)
endif
ifeq ($(TARGET_OS)_$(IS_CROSS),darwin_1)
	$(call sign-darwin-release,$(RELEASE_STAGE_DIR)/bin)
	$(call check-darwin-macho,$(RELEASE_STAGE_DIR)/bin)
endif

RCODESIGN ?= $(shell command -v rcodesign 2>/dev/null)
_DARWIN_OBJDUMP := $(or $(wildcard $(HOST_LLVM_INSTALL_DIR)/bin/llvm-objdump),$(shell command -v llvm-objdump-20 2>/dev/null),$(shell command -v llvm-objdump 2>/dev/null))

# sign-darwin-release DIR ad-hoc signs every real Mach-O binary in DIR with
# rcodesign after all stripping steps finish (required for Apple Silicon).
define sign-darwin-release
	@if [ -z "$(RCODESIGN)" ]; then \
		echo "ERROR: rcodesign is required to sign cross-built macOS binaries (install apple-codesign or set RCODESIGN=...)" >&2; exit 1; \
	fi
	@for f in "$(1)"/*; do \
		[ -f "$$f" ] && [ ! -L "$$f" ] || continue; \
		echo "  rcodesign sign $$(basename "$$f")"; \
		"$(RCODESIGN)" sign "$$f" || exit 1; \
	done
endef

# check-darwin-macho DIR fails if any Mach-O binary in DIR is missing
# LC_CODE_SIGNATURE or links a non-system dylib. Bundled LLVM toolchain
# binaries (clang, ld.lld, llvm-objcopy) may only reference libSystem and
# libc++; Go/cgo binaries may also reference Apple's built-in libresolv and
# IOKit/CoreFoundation/Security frameworks.
define check-darwin-macho
	@if [ -z "$(_DARWIN_OBJDUMP)" ]; then \
		echo "ERROR: llvm-objdump not found to verify macOS Mach-O binaries" >&2; exit 1; \
	fi
	@bad=0; for f in "$(1)"/*; do \
		[ -f "$$f" ] && [ ! -L "$$f" ] || continue; \
		base=$$(basename "$$f"); \
		if ! "$(_DARWIN_OBJDUMP)" --macho --private-headers "$$f" | grep -q 'LC_CODE_SIGNATURE'; then \
			echo "$$base is missing LC_CODE_SIGNATURE" >&2; bad=1; \
		fi; \
		dylibs=$$("$(_DARWIN_OBJDUMP)" --macho --dylibs-used "$$f" | awk 'NR > 1 && NF { print $$1 }'); \
		for d in $$dylibs; do \
			case "$$base" in \
				clang|ld.lld|llvm-objcopy) \
					case "$$d" in \
						/usr/lib/libSystem.B.dylib|/usr/lib/libc++.1.dylib) ;; \
						*) echo "$$base links disallowed dylib: $$d" >&2; bad=1 ;; \
					esac ;; \
				*) \
					case "$$d" in \
						/usr/lib/libSystem.B.dylib|/usr/lib/libc++.1.dylib|/usr/lib/libresolv.9.dylib|\
						/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation|\
						/System/Library/Frameworks/IOKit.framework/Versions/A/IOKit|\
						/System/Library/Frameworks/Security.framework/Versions/A/Security) ;; \
						*) echo "$$base links disallowed dylib: $$d" >&2; bad=1 ;; \
					esac ;; \
			esac; \
		done; \
	done; \
	if [ $$bad -ne 0 ]; then echo "macOS Mach-O verification failed" >&2; exit 1; fi
endef

# check-windows-static DIR fails if an executable in DIR imports a C++ or
# threading runtime DLL that Windows does not ship (libc++, libunwind,
# winpthreads, libgcc, libstdc++): a release must run from a bare zip.
define check-windows-static
	@bad=0; for f in "$(1)"/*.exe; do \
		dlls=$$("$(WINDOWS_TOOLCHAIN_DIR)/bin/llvm-readobj" --coff-imports "$$f" \
			| sed -n 's/^ *Name: //p' \
			| grep -iE '^(libc\+\+|libunwind|libwinpthread|libgcc|libstdc\+\+)[^ ]*\.dll$$' | sort -u | tr '\n' ' '); \
		if [ -n "$$dlls" ]; then echo "$$(basename "$$f") imports $$dlls" >&2; bad=1; fi; \
	done; \
	if [ $$bad -ne 0 ]; then echo "Windows release executables must link their runtimes statically" >&2; exit 1; fi
endef

release: stage-release
	@echo "---- Packaging $(RELEASE_ARCHIVE) ----"
	@rm -f "$(RELEASE_ARCHIVE)" "$(RELEASE_ARCHIVE).sha256"
ifeq ($(RELEASE_ARCHIVE_FMT),tar.gz)
	@tar -C "$(DIST_DIR)" -czf "$(RELEASE_ARCHIVE)" "$(RELEASE_NAME)"
else ifeq ($(RELEASE_ARCHIVE_FMT),tar.xz)
	@tar -C "$(DIST_DIR)" -cJf "$(RELEASE_ARCHIVE)" "$(RELEASE_NAME)"
else ifeq ($(RELEASE_ARCHIVE_FMT),tar.zst)
	@tar -C "$(DIST_DIR)" --zstd -cf "$(RELEASE_ARCHIVE)" "$(RELEASE_NAME)"
else ifeq ($(RELEASE_ARCHIVE_FMT),zip)
	@# The zip holds the release's contents at its root, without a
	@# $(RELEASE_NAME)/ folder: Windows' "Extract All" already extracts
	@# into a folder named after the zip.
	@if command -v zip >/dev/null 2>&1; then \
		(cd "$(RELEASE_STAGE_DIR)" && zip -qr "$(abspath $(RELEASE_ARCHIVE))" .); \
	else \
		(cd "$(RELEASE_STAGE_DIR)" && python3 -m zipfile -c "$(abspath $(RELEASE_ARCHIVE))" $$(ls -A)); \
	fi
else
	$(error Unsupported RELEASE_ARCHIVE_FMT '$(RELEASE_ARCHIVE_FMT)' (expected tar.gz, tar.xz, tar.zst, or zip))
endif
	@cd "$(DIST_DIR)" && ( \
		if command -v sha256sum >/dev/null 2>&1; then \
			sha256sum "$(notdir $(RELEASE_ARCHIVE))" > "$(notdir $(RELEASE_ARCHIVE)).sha256"; \
		elif command -v shasum >/dev/null 2>&1; then \
			shasum -a 256 "$(notdir $(RELEASE_ARCHIVE))" > "$(notdir $(RELEASE_ARCHIVE)).sha256"; \
		fi \
	)
ifeq ($(RELEASE_KEEP_STAGE),0)
	@rm -rf "$(RELEASE_STAGE_DIR)"
endif
	@echo "---- Release ready ----"
	@ls -lh "$(RELEASE_ARCHIVE)"
	@if [ -f "$(RELEASE_ARCHIVE).sha256" ]; then cat "$(RELEASE_ARCHIVE).sha256"; fi

dist: release

release-windows-amd64: sysroots $(HOST_LLVM_CONFIG) toolchain-windows
	+$(MAKE) TARGET=windows-amd64 release

release-windows-arm64: sysroots $(HOST_LLVM_CONFIG) toolchain-windows
	+$(MAKE) TARGET=windows-arm64 release

release-windows: release-windows-amd64 release-windows-arm64

release-darwin-arm64: sysroots $(HOST_LLVM_CONFIG) toolchain-macos
	+$(MAKE) TARGET=darwin-arm64 release

release-darwin-amd64: sysroots $(HOST_LLVM_CONFIG) toolchain-macos
	+$(MAKE) TARGET=darwin-amd64 release

release-darwin: release-darwin-arm64 release-darwin-amd64

release-macos: release-darwin

release-all: release release-windows release-darwin

clean-release:
	rm -rf "$(DIST_DIR)" "$(ROOT_DIR)/build/Release"

# ----------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------
$(SSA_TEST_EXE): install-goir $(GO_COMPILER_SSA_SRCS)
	$(call build-test, $@, ./compiler/ssa)

ssa_test: $(SSA_TEST_EXE)

ifeq ($(SIGO_PREBUILT),1)
build-tests:
	@test -x "$(SSA_TEST_EXE)" || { echo "SIGO_PREBUILT=1 but $(SSA_TEST_EXE) is missing" >&2; exit 1; }
else
build-tests: ssa_test
endif

run-tests:
	$(call run-test,./compiler/ssa)

test: build-tests
ifeq ($(DEBUG),1)
	dlv --listen=:2346 --headless=true --api-version=2 --accept-multiclient \
		exec --wd=$(ROOT_DIR)/compiler/ssa $(ABS_SSA_TEST_EXE) -- -tests=$(TESTS)
else
	cd ./compiler/ssa && PATH="$(GOIR_INSTALL_DIR)/bin:$(LLVM_PREFIX)/bin:$(PATH)" $(ABS_SSA_TEST_EXE) -tests=$(TESTS)
endif
	go test -timeout 30m ./compiler/ssa/langtest ./compiler/diag ./debugger/...

# ----------------------------------------------------------------------------
# Go language parity suite ($GOROOT/test)
#
#   make test-lang                    # STAGE (default: lower), all suites
#   make test-lang-typecheck          # parse + type check + errorcheck only
#   make test-lang-ssa                # ... + SSA/GoIR generation + MLIR verify
#   make test-lang-lower              # ... + GoIR lowering + LLVM IR verify
#   make test-lang-run                # ... + build with sigoc and run in QEMU
#   make test-lang-update             # refresh langtest/baseline-lower.tsv + PARITY-lower.md
#   make test-lang-run-update         # refresh langtest/baseline-run.tsv + PARITY-run.md
#
# Options: SUITE=ken,chan  FILTER=closure  LIST=tests.txt  SHARD=1/3  JOBS=8  LANG_ARGS="-lang-v ..."
# Tests are read from $(go env GOROOT)/test (override: GO_TEST_DIR=...).
# The run stage needs bin/sigoc, qemu-system-arm (or QEMU_SYSTEM_ARM=...) and
# the chip checkout at ../chip (or SIGO_CHIP_DIR=...).
# ----------------------------------------------------------------------------
STAGE       ?= lower
SUITE       ?=
FILTER      ?=
SHARD       ?=
JOBS        ?= 0
GO_TEST_DIR ?=
LIST        ?=
FAIL_LOG    ?=
LANG_ARGS   ?=

define run-lang
	cd ./compiler/ssa && $(ABS_SSA_TEST_EXE) -test.run='^TestGoLanguageSuite$$' -test.timeout=0 -lang \
		-lang-stage=$(1) -lang-suite=$(SUITE) -lang-filter=$(FILTER) -lang-jobs=$(JOBS) \
		$(if $(SHARD),-lang-shard=$(SHARD)) \
		$(if $(LIST),-lang-list=$(abspath $(LIST))) \
		$(if $(FAIL_LOG),-lang-fail-log=$(abspath $(FAIL_LOG))) \
		$(if $(GO_TEST_DIR),-lang-dir=$(GO_TEST_DIR)) $(2) $(LANG_ARGS)
endef

test-lang: build-tests
	$(call run-lang,$(STAGE))

test-lang-typecheck: build-tests
	$(call run-lang,typecheck)

test-lang-ssa: build-tests
	$(call run-lang,ssa)

test-lang-lower: build-tests
	$(call run-lang,lower)

test-lang-run: build-tests sigo
	$(call run-lang,run)

test-lang-update: build-tests
	$(call run-lang,lower,-lang-update)

test-lang-run-update: build-tests sigo
	$(call run-lang,run,-lang-update)

# The run stage on 32-bit RISC-V (QEMU virt), against its own baseline.
test-lang-run-rv32: build-tests sigo
	export SIGO_LANGTEST_TARGET=rv32virt; $(call run-lang,run,-lang-baseline-dir=langtest/rv32virt)

test-lang-run-rv32-update: build-tests sigo
	export SIGO_LANGTEST_TARGET=rv32virt; $(call run-lang,run,-lang-baseline-dir=langtest/rv32virt -lang-update)

# The run stage on the ESP32's Xtensa LX6 core (Espressif's QEMU, sim machine).
test-lang-run-esp32sim: build-tests sigo qemu-esp
	export SIGO_LANGTEST_TARGET=esp32sim QEMU_SYSTEM_XTENSA=$(QEMU_ESP_XTENSA); $(call run-lang,run,-lang-baseline-dir=langtest/esp32sim)

test-lang-run-esp32sim-update: build-tests sigo qemu-esp
	export SIGO_LANGTEST_TARGET=esp32sim QEMU_SYSTEM_XTENSA=$(QEMU_ESP_XTENSA); $(call run-lang,run,-lang-baseline-dir=langtest/esp32sim -lang-update)

# The run stage on Espressif's whole-chip ESP32 machine: the ESP32QEMU
# platform booted from a flash image, both cores with the cross-core
# interrupt, the heap in 4 MB PSRAM.
test-lang-run-esp32: build-tests sigo qemu-esp
	export SIGO_LANGTEST_TARGET=esp32 QEMU_SYSTEM_XTENSA=$(QEMU_ESP_XTENSA); $(call run-lang,run,-lang-baseline-dir=langtest/esp32)

test-lang-run-esp32-update: build-tests sigo qemu-esp
	export SIGO_LANGTEST_TARGET=esp32 QEMU_SYSTEM_XTENSA=$(QEMU_ESP_XTENSA); $(call run-lang,run,-lang-baseline-dir=langtest/esp32 -lang-update)

# The run stage on the ESP32-S3's Xtensa core (Espressif's QEMU, sim
# machine), against its own baseline. Needs the bundled toolchain (make
# toolchain) and Espressif's QEMU (make qemu-esp).
test-lang-run-xtensa: build-tests sigo qemu-esp
	export SIGO_LANGTEST_TARGET=esp32s3sim QEMU_SYSTEM_XTENSA=$(QEMU_ESP_XTENSA); $(call run-lang,run,-lang-baseline-dir=langtest/esp32s3sim)

test-lang-run-xtensa-update: build-tests sigo qemu-esp
	export SIGO_LANGTEST_TARGET=esp32s3sim QEMU_SYSTEM_XTENSA=$(QEMU_ESP_XTENSA); $(call run-lang,run,-lang-baseline-dir=langtest/esp32s3sim -lang-update)

# The run stage for the ESP32-S2's core: code built for it (soft-float,
# no S32C1I, one core) on the sim machine's ESP32-S3 core, against its own
# baseline. Espressif's QEMU models no ESP32-S2.
test-lang-run-esp32s2: build-tests sigo qemu-esp
	export SIGO_LANGTEST_TARGET=esp32s2sim QEMU_SYSTEM_XTENSA=$(QEMU_ESP_XTENSA); $(call run-lang,run,-lang-baseline-dir=langtest/esp32s2sim)

test-lang-run-esp32s2-update: build-tests sigo qemu-esp
	export SIGO_LANGTEST_TARGET=esp32s2sim QEMU_SYSTEM_XTENSA=$(QEMU_ESP_XTENSA); $(call run-lang,run,-lang-baseline-dir=langtest/esp32s2sim -lang-update)

# The run stage on Espressif's whole-chip ESP32-S3 machine: the ESP32S3QEMU
# platform booted from a flash image, both cores with the cross-core
# interrupt, the heap in PSRAM. Against its own baseline.
test-lang-run-esp32s3: build-tests sigo qemu-esp
	export SIGO_LANGTEST_TARGET=esp32s3 QEMU_SYSTEM_XTENSA=$(QEMU_ESP_XTENSA); $(call run-lang,run,-lang-baseline-dir=langtest/esp32s3)

test-lang-run-esp32s3-update: build-tests sigo qemu-esp
	export SIGO_LANGTEST_TARGET=esp32s3 QEMU_SYSTEM_XTENSA=$(QEMU_ESP_XTENSA); $(call run-lang,run,-lang-baseline-dir=langtest/esp32s3 -lang-update)

# Build every example that has a target.yaml, as a user of a release would:
# EXAMPLES_GOWORK defaults to off so a local examples/go.work cannot stand in
# for the module versions pinned in examples/go.mod. Every failure is
# reported before the target fails.
EXAMPLES_GOWORK ?= off

# CC and LD name the host compiler and linker for building LLVM and sigoc
# (LD=lld means -fuse-ld=lld), while sigoc reads them as the cross clang and
# ld.lld for firmware, so they are not passed on: the examples use sigoc's own
# toolchain lookup, as a user's build does.
build-examples: sigo
	@failed=""; total=0; \
	log=$$(mktemp); \
	for cfg in $$(find $(ROOT_DIR)/examples -name target.yaml -not -path '*/build/*' | LC_ALL=C sort); do \
		dir=$$(dirname $$cfg); name=$${dir#$(ROOT_DIR)/examples/}; total=$$((total + 1)); \
		if (cd $$dir && env -u CC -u LD GOWORK=$(EXAMPLES_GOWORK) $(ABS_SIGO_EXE) build --no-tui) > $$log 2>&1; then \
			echo "ok    $$name"; \
		else \
			echo "FAIL  $$name"; \
			if [ $$(wc -l < $$log) -le 70 ]; then sed 's/^/      /' $$log; \
			else head -n 40 $$log | sed 's/^/      /'; echo "      ..."; tail -n 30 $$log | sed 's/^/      /'; fi; \
			failed="$$failed $$name"; \
		fi; \
	done; \
	rm -f $$log; \
	if [ -n "$$failed" ]; then \
		echo "$$(echo $$failed | wc -w) of $$total examples failed to build:$$failed"; exit 1; \
	fi; \
	echo "All $$total examples built."

clean-tests:
	rm -f $(SSA_TEST_EXE)

# ----------------------------------------------------------------------------
# QEMU, Espressif's fork (github.com/espressif/qemu)
#
#   make qemu-esp          # download and stage the host's prebuilt binary
#   make clean-qemu-esp
#
# Stages qemu-system-xtensa (machines esp32 and esp32s3, plus mainline's)
# under build/qemu-esp/<version>/, verified against the release's checksum
# file. It is not put on PATH, so it doesn't replace a system QEMU: use
# $(QEMU_ESP_XTENSA), e.g. as QEMU_SYSTEM_XTENSA for the parity suite. The
# Linux build needs SDL2, slirp, pixman and libgcrypt installed. Only the
# Xtensa build is staged: RISC-V runs on the system QEMU.
# ----------------------------------------------------------------------------
QEMU_ESP_VERSION ?= 9.2.2_20261109
QEMU_ESP_ROOT    ?= $(ROOT_DIR)/build/qemu-esp
QEMU_ESP_DIR     := $(QEMU_ESP_ROOT)/$(QEMU_ESP_VERSION)
QEMU_ESP_URL     := https://github.com/espressif/qemu/releases/download/esp-develop-$(subst _,-,$(QEMU_ESP_VERSION))

_QEMU_ESP_HOST_linux-amd64   := x86_64-linux-gnu
_QEMU_ESP_HOST_linux-arm64   := aarch64-linux-gnu
_QEMU_ESP_HOST_darwin-amd64  := x86_64-apple-darwin
_QEMU_ESP_HOST_darwin-arm64  := aarch64-apple-darwin
_QEMU_ESP_HOST_windows-amd64 := x86_64-w64-mingw32
QEMU_ESP_HOST := $(_QEMU_ESP_HOST_$(HOST_TARGET))
_QEMU_ESP_EXE := $(if $(filter windows,$(HOST_GOOS)),.exe)

QEMU_ESP_XTENSA := $(QEMU_ESP_DIR)/bin/qemu-system-xtensa$(_QEMU_ESP_EXE)

qemu-esp: $(QEMU_ESP_XTENSA)

# For cache keys: the version staged.
qemu-esp-version:
	@echo $(QEMU_ESP_VERSION)

# The archive unpacks a qemu/ tree, staged as QEMU_ESP_DIR. A download is checked, unpacked and run (to catch
# missing shared libraries) in a scratch directory first, so a failed or
# interrupted run never leaves a binary in place.
$(QEMU_ESP_DIR)/bin/qemu-system-%$(_QEMU_ESP_EXE):
	@if [ -z "$(QEMU_ESP_HOST)" ]; then \
		echo "Espressif publishes no QEMU build for $(HOST_TARGET)" >&2; exit 1; \
	fi
	@set -e; \
	file=qemu-$*-softmmu-esp_develop_$(QEMU_ESP_VERSION)-$(QEMU_ESP_HOST).tar.xz; \
	sums=qemu-esp_develop_$(QEMU_ESP_VERSION)-checksum.sha256; \
	tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	echo "Downloading $$file"; \
	curl -fsSL --retry 3 -o "$$tmp/$$file" "$(QEMU_ESP_URL)/$$file"; \
	curl -fsSL --retry 3 -o "$$tmp/$$sums" "$(QEMU_ESP_URL)/$$sums"; \
	want=$$(awk -v f="*$$file" '$$2 == f { print $$1 }' "$$tmp/$$sums"); \
	if command -v sha256sum >/dev/null 2>&1; then \
		got=$$(sha256sum "$$tmp/$$file" | cut -d' ' -f1); \
	else \
		got=$$(shasum -a 256 "$$tmp/$$file" | cut -d' ' -f1); \
	fi; \
	if [ -z "$$want" ] || [ "$$got" != "$$want" ]; then \
		echo "$$file: checksum $$got does not match the release's ($${want:-none listed})" >&2; exit 1; \
	fi; \
	mkdir "$$tmp/x"; \
	tar xJf "$$tmp/$$file" -C "$$tmp/x" --strip-components=1; \
	"$$tmp/x/bin/$(notdir $@)" --version > "$$tmp/version"; \
	head -n 1 "$$tmp/version"; \
	mkdir -p "$(QEMU_ESP_DIR)"; \
	cp -R "$$tmp/x/." "$(QEMU_ESP_DIR)/"

clean-qemu-esp:
	rm -rf "$(QEMU_ESP_ROOT)"

# ----------------------------------------------------------------------------
# Codegen tools
# ----------------------------------------------------------------------------
.PHONY: tbdef-gen tablegen-fmt tablegen-csp

$(TBDEF_GEN_EXE): $(_MODE_STAMP) $(GO_CMD_TBDEF_GEN_SRCS) $(TARGETS_DEVICE_SRCS)
	@mkdir -p $(BINDIR)
	rm -f $(TBDEF_GEN_EXE)
ifneq ($(SIGO_BUILD_DEBUG),1)
	$(GO_PURE_ENV) go build -trimpath -ldflags="-s -w" -o $(TBDEF_GEN_EXE) $(ROOT_DIR)/cmd/tbdef-gen
else
	$(GO_PURE_ENV) go build -o $(TBDEF_GEN_EXE) -gcflags "all=-N -l" $(ROOT_DIR)/cmd/tbdef-gen
endif

tbdef-gen: $(TBDEF_GEN_EXE)
ifeq ($(DEBUG),1)
	dlv --listen=:2346 --headless=true --api-version=2 --accept-multiclient exec $(TBDEF_GEN_EXE) -- $(args)
endif

$(TABLEGEN_FMT_EXE): $(_MODE_STAMP) $(GO_CMD_TABLEGEN_FMT_SRCS)
	@mkdir -p $(BINDIR)
	rm -f $(TABLEGEN_FMT_EXE)
ifneq ($(SIGO_BUILD_DEBUG),1)
	$(GO_PURE_ENV) go build -trimpath -ldflags="-s -w" -o $(TABLEGEN_FMT_EXE) $(ROOT_DIR)/cmd/tablegen-fmt
else
	$(GO_PURE_ENV) go build -o $(TABLEGEN_FMT_EXE) -gcflags "all=-N -l" $(ROOT_DIR)/cmd/tablegen-fmt
endif

tablegen-fmt: $(TABLEGEN_FMT_EXE)

$(TABLEGEN_CSP_EXE): install-llvm $(_MODE_STAMP) $(GO_CMD_TABLEGEN_CSP_SRCS) $(GO_LLVM_TABLEGEN_SRCS)
	@mkdir -p $(BINDIR)
	rm -f $(TABLEGEN_CSP_EXE)
ifneq ($(SIGO_BUILD_DEBUG),1)
	$(GO_CGO_ENV) CGO_CFLAGS="$(CGO_CFLAGS)" CGO_LDFLAGS="$(TABLEGEN_CSP_LDFLAGS)" CGO_CXXFLAGS="$(CGO_CXXFLAGS)" \
		go build -trimpath -o $(TABLEGEN_CSP_EXE) -ldflags="-s -w -linkmode external" $(ROOT_DIR)/cmd/tablegen-csp
else
	$(GO_CGO_ENV) CGO_CFLAGS="$(CGO_CFLAGS)" CGO_LDFLAGS="-g $(TABLEGEN_CSP_LDFLAGS)" CGO_CXXFLAGS="$(CGO_CXXFLAGS)" \
		go build -o $(TABLEGEN_CSP_EXE) -gcflags "all=-N -l" -ldflags="-linkmode external" $(ROOT_DIR)/cmd/tablegen-csp
endif

tablegen-csp: $(TABLEGEN_CSP_EXE)
ifeq ($(DEBUG),1)
	dlv --listen=:2346 --headless=true --api-version=2 --accept-multiclient exec $(TABLEGEN_CSP_EXE) -- $(args)
endif

# ----------------------------------------------------------------------------
# Sysroots
# ----------------------------------------------------------------------------
include sysroot.mk