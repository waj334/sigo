cmake_minimum_required(VERSION 3.10)
project(sigo-mbedtls-sysroot C)

set(MBEDTLS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../mbedtls")
set(SIGO_WRAPPERS_DIR "${CMAKE_CURRENT_BINARY_DIR}/sigo_wrappers")

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/gen_wrappers.cmake"
    "${MBEDTLS_DIR}/library/psa_crypto_driver_wrappers.h"
    "${MBEDTLS_DIR}/library/psa_crypto.c"
)

# Generate instrumented psa_crypto_driver_wrappers.h and psa_crypto.c into the
# build directory so thirdparty/mbedtls stays completely clean.
execute_process(
    COMMAND "${CMAKE_COMMAND}"
        "-DMBEDTLS_LIBRARY_DIR=${MBEDTLS_DIR}/library"
        "-DSIGO_WRAPPERS_DIR=${SIGO_WRAPPERS_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/gen_wrappers.cmake"
    RESULT_VARIABLE _gen_res
)
if(NOT _gen_res EQUAL 0)
    message(FATAL_ERROR "gen_wrappers.cmake failed with exit code ${_gen_res}")
endif()

# Configure Mbed TLS 3.6 as a static bare-metal subproject.
set(ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(ENABLE_PROGRAMS OFF CACHE BOOL "" FORCE)
set(GEN_FILES OFF CACHE BOOL "" FORCE)
set(USE_STATIC_MBEDTLS_LIBRARY ON CACHE BOOL "" FORCE)
set(USE_SHARED_MBEDTLS_LIBRARY OFF CACHE BOOL "" FORCE)
set(DISABLE_PACKAGE_CONFIG_AND_INSTALL ON CACHE BOOL "" FORCE)
set(INSTALL_MBEDTLS_HEADERS OFF CACHE BOOL "" FORCE)
set(MBEDTLS_FATAL_WARNINGS OFF CACHE BOOL "" FORCE)
set(MBEDTLS_CONFIG_FILE "${CMAKE_CURRENT_SOURCE_DIR}/sigo_mbedtls_config.h" CACHE FILEPATH "" FORCE)

add_subdirectory("${MBEDTLS_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/mbedtls")

# Replace psa_crypto.c and psa_crypto_driver_wrappers_no_static.c in mbedcrypto
# with our generated/SiGo versions, and compile sigo_psa_driver.c directly into
# mbedcrypto so libmbedcrypto.a has zero circular dependencies on libsigo_tls.a.
get_target_property(_crypto_srcs mbedcrypto SOURCES)
set(_new_crypto_srcs "")
set(_replaced_psa_crypto FALSE)
set(_replaced_wrappers_no_static FALSE)
foreach(_s IN LISTS _crypto_srcs)
    if(_s STREQUAL "psa_crypto.c" OR _s MATCHES "/psa_crypto\\.c$")
        list(APPEND _new_crypto_srcs "${SIGO_WRAPPERS_DIR}/psa_crypto.c")
        set(_replaced_psa_crypto TRUE)
    elseif(_s STREQUAL "psa_crypto_driver_wrappers_no_static.c" OR _s MATCHES "/psa_crypto_driver_wrappers_no_static\\.c$")
        list(APPEND _new_crypto_srcs "${CMAKE_CURRENT_SOURCE_DIR}/sigo_psa_driver_wrappers_no_static.c")
        set(_replaced_wrappers_no_static TRUE)
    else()
        list(APPEND _new_crypto_srcs "${_s}")
    endif()
endforeach()
if(NOT _replaced_psa_crypto OR NOT _replaced_wrappers_no_static)
    message(FATAL_ERROR "Failed to replace psa_crypto.c (${_replaced_psa_crypto}) or psa_crypto_driver_wrappers_no_static.c (${_replaced_wrappers_no_static}) in mbedcrypto SOURCES")
endif()
list(APPEND _new_crypto_srcs "${CMAKE_CURRENT_SOURCE_DIR}/sigo_psa_driver.c")
set_target_properties(mbedcrypto PROPERTIES SOURCES "${_new_crypto_srcs}")

# Ensure mbedcrypto/mbedx509/mbedtls can find sigo_mbedtls_config.h,
# sigo_psa_driver.h, private library headers, and picolibc sysroot headers.
# On bare-metal ARM targets, disable unaligned word accesses: external
# non-cacheable SDRAM controllers (e.g. STM32H747 FMC, errata ES0445 §2.7.3)
# silently corrupt unaligned 32-bit reads, and -mno-unaligned-access also
# undefines __ARM_FEATURE_UNALIGNED so Mbed TLS disables its inline-asm
# unaligned LDR path in mbedtls_ct_memcmp() without patching upstream sources.
foreach(_t mbedcrypto mbedx509 mbedtls)
    target_include_directories(${_t}
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}"
            "${MBEDTLS_DIR}/library"
            "${CMAKE_SYSROOT}/include"
    )
    if(CMAKE_C_COMPILER_TARGET MATCHES "^arm" OR CMAKE_SYSTEM_PROCESSOR MATCHES "^arm")
        target_compile_options(${_t} PRIVATE -mno-unaligned-access)
    endif()
endforeach()

# Build the opaque C shim library for SiGo crypto/tls.
add_library(sigo_tls STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/sigo_tls.c"
)
target_compile_options(sigo_tls PRIVATE
    -Wall -Wextra -Wmissing-prototypes -Wmissing-declarations -Wshadow
)
if(CMAKE_C_COMPILER_TARGET MATCHES "^arm" OR CMAKE_SYSTEM_PROCESSOR MATCHES "^arm")
    target_compile_options(sigo_tls PRIVATE -mno-unaligned-access)
endif()
target_include_directories(sigo_tls
    PUBLIC  "${CMAKE_CURRENT_SOURCE_DIR}"
    PRIVATE "${CMAKE_SYSROOT}/include"
)
target_link_libraries(sigo_tls PUBLIC mbedtls mbedx509 mbedcrypto)

# Install archives and public shim header into the target sysroot.
install(TARGETS sigo_tls mbedtls mbedx509 mbedcrypto
    ARCHIVE DESTINATION lib
)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/sigo_tls.h"
    DESTINATION include
)
