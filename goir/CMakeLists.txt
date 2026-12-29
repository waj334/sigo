cmake_minimum_required(VERSION 3.13.4)

# Let tablegen record the .td files each output includes (Ninja depfiles), so
# editing an included file such as Operations/BinOps.td regenerates the .inc
# files. Under the old policy LLVM's tablegen() only depends on *.td files at
# the top of each include directory.
if(POLICY CMP0116)
  cmake_policy(SET CMP0116 NEW)
endif()
project(go-dialect LANGUAGES CXX C)

set(CMAKE_BUILD_WITH_INSTALL_NAME_DIR ON)
set(CMAKE_CXX_STANDARD 17)

option(GOIR_BUILD_TOOLS "Build GoIR CLI tools (go-opt)" ON)
option(GOIR_BUILD_TESTS "Build GoIR test targets" ON)

# Find MLIR package
find_package(MLIR REQUIRED CONFIG)

# When cross-compiling, MLIRConfig.cmake sets MLIR_TABLEGEN_EXE (uncached) to
# the target-architecture binary inside ${LLVM_PREFIX}/bin, which cannot run on
# the build host. Always override it after find_package(MLIR) with the native
# host tablegen executable.
if(HOST_MLIR_TABLEGEN)
    set(MLIR_TABLEGEN_EXE "${HOST_MLIR_TABLEGEN}")
elseif(GOIR_MLIR_TABLEGEN_EXE)
    set(MLIR_TABLEGEN_EXE "${GOIR_MLIR_TABLEGEN_EXE}")
elseif(CMAKE_CROSSCOMPILING AND MLIR_TABLEGEN)
    set(MLIR_TABLEGEN_EXE "${MLIR_TABLEGEN}")
endif()
if(HOST_LLVM_TABLEGEN)
    set(LLVM_TABLEGEN_EXE "${HOST_LLVM_TABLEGEN}")
elseif(GOIR_LLVM_TABLEGEN_EXE)
    set(LLVM_TABLEGEN_EXE "${GOIR_LLVM_TABLEGEN_EXE}")
elseif(CMAKE_CROSSCOMPILING AND LLVM_TABLEGEN)
    set(LLVM_TABLEGEN_EXE "${LLVM_TABLEGEN}")
endif()

set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

include_directories(${PROJECT_SOURCE_DIR}/include)
include_directories(${PROJECT_BINARY_DIR}/include)
include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
link_directories(${LLVM_BUILD_LIBRARY_DIR})
# LLVM_DEFINITIONS is one space-separated string; split it so each flag is its
# own definition instead of a single quoted -D.
separate_arguments(GOIR_LLVM_DEFINITIONS NATIVE_COMMAND "${LLVM_DEFINITIONS}")
add_definitions(${GOIR_LLVM_DEFINITIONS})

add_subdirectory(include)
add_subdirectory(lib)
if(GOIR_BUILD_TOOLS)
    add_subdirectory(go-opt)
endif()
if(GOIR_BUILD_TESTS)
    add_subdirectory(test)
endif()

# Install source headers (Go/ and Go-c/ trees).
install(DIRECTORY ${PROJECT_SOURCE_DIR}/include/
        DESTINATION include
        FILES_MATCHING PATTERN "*.h")

# Install generated headers (*.h.inc from tablegen).
install(DIRECTORY ${PROJECT_BINARY_DIR}/include/
        DESTINATION include
        FILES_MATCHING PATTERN "*.h.inc"
        PATTERN "CMakeFiles" EXCLUDE)