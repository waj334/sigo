# Builds the program and the board's CMSIS flash loader, which `sigoc flash`
# uses (flash.loaders in target.yaml) to write the part of the image in QSPI
# flash. Both land in the module's build directory, like target.yaml's output.
SIGOC ?= sigoc
BUILD := $(dir $(shell go env GOMOD))build
LOADER_DIR := $(shell go list -e -tags stm32h750vb -f '{{.Dir}}' pkg.si-go.dev/board/fanke/fk750m1/qspiloader)

all: program $(BUILD)/qspiloader.flm

program:
	$(SIGOC) build --no-tui

# A loader is a package without main: a .flm output builds it freestanding,
# for the CPU in target.yaml. Its tags and regions do not apply to it. It
# depends on the board package too, for the pins and flash geometry.
$(BUILD)/qspiloader.flm: $(wildcard $(LOADER_DIR)/*.go $(LOADER_DIR)/../*.go)
	$(SIGOC) build --no-tui --tags= --opt z -o $@ $(LOADER_DIR)

flash: all
	$(SIGOC) flash

.PHONY: all program flash
