# gen_wrappers.cmake -- Generate SiGo-instrumented copies of Mbed TLS's
# psa_crypto_driver_wrappers.h and psa_crypto.c into the build directory
# without modifying the upstream thirdparty/mbedtls submodule.
#
# Expected -D variables:
#   MBEDTLS_LIBRARY_DIR  path to thirdparty/mbedtls/library
#   SIGO_WRAPPERS_DIR    output directory inside the CMake binary dir

if(NOT MBEDTLS_LIBRARY_DIR OR NOT SIGO_WRAPPERS_DIR)
    message(FATAL_ERROR "MBEDTLS_LIBRARY_DIR and SIGO_WRAPPERS_DIR must be set")
endif()

file(MAKE_DIRECTORY "${SIGO_WRAPPERS_DIR}")

function(sigo_replace_unique content_var label anchor replacement)
    set(txt "${${content_var}}")
    string(FIND "${txt}" "${anchor}" first_pos)
    if(first_pos EQUAL -1)
        message(FATAL_ERROR "gen_wrappers.cmake: anchor not found for '${label}'")
    endif()
    string(FIND "${txt}" "${anchor}" last_pos REVERSE)
    if(NOT first_pos EQUAL last_pos)
        message(FATAL_ERROR "gen_wrappers.cmake: anchor is not unique for '${label}'")
    endif()
    string(REPLACE "${anchor}" "${replacement}" txt "${txt}")
    set(${content_var} "${txt}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# 1. Generate psa_crypto_driver_wrappers.h
# ---------------------------------------------------------------------------
file(READ "${MBEDTLS_LIBRARY_DIR}/psa_crypto_driver_wrappers.h" hdr)

# 1a. Include sigo_psa_driver.h
sigo_replace_unique(hdr "driver headers"
"/* END-driver headers */"
"#if defined(SIGO_PSA_DRIVER_ENABLED)
#include \"sigo_psa_driver.h\"
#endif
/* END-driver headers */")

# 1b. Opaque sign_hash
sigo_replace_unique(hdr "opaque sign_hash"
"        case PSA_CRYPTO_TEST_DRIVER_LOCATION:
            return( mbedtls_test_opaque_signature_sign_hash( attributes,
                                                             key_buffer,
                                                             key_buffer_size,
                                                             alg,
                                                             hash,
                                                             hash_length,
                                                             signature,
                                                             signature_size,
                                                             signature_length ) );
#endif /* PSA_CRYPTO_DRIVER_TEST */"
"        case PSA_CRYPTO_TEST_DRIVER_LOCATION:
            return( mbedtls_test_opaque_signature_sign_hash( attributes,
                                                             key_buffer,
                                                             key_buffer_size,
                                                             alg,
                                                             hash,
                                                             hash_length,
                                                             signature,
                                                             signature_size,
                                                             signature_length ) );
#endif /* PSA_CRYPTO_DRIVER_TEST */
#if defined(SIGO_PSA_DRIVER_ENABLED)
        case SIGO_PSA_LOCATION_EXTERNAL:
            return( sigo_opaque_sign_hash( attributes,
                                           key_buffer,
                                           key_buffer_size,
                                           alg,
                                           hash,
                                           hash_length,
                                           signature,
                                           signature_size,
                                           signature_length ) );
#endif /* SIGO_PSA_DRIVER_ENABLED */")

# 1c. Transparent verify_hash
sigo_replace_unique(hdr "transparent verify_hash"
"            return( psa_verify_hash_builtin( attributes,"
"#if defined(PSA_CRYPTO_ACCELERATOR_DRIVER_PRESENT) && defined(SIGO_PSA_DRIVER_ENABLED)
            status = sigo_transparent_verify_hash( attributes,
                                                   key_buffer,
                                                   key_buffer_size,
                                                   alg,
                                                   hash,
                                                   hash_length,
                                                   signature,
                                                   signature_length );
            if( status != PSA_ERROR_NOT_SUPPORTED )
                return( status );
#endif /* SIGO_PSA_DRIVER_ENABLED */
            return( psa_verify_hash_builtin( attributes,")

# 1d. Opaque get_key_buffer_size_from_key_data
sigo_replace_unique(hdr "opaque get_key_buffer_size_from_key_data"
"        case PSA_CRYPTO_TEST_DRIVER_LOCATION:
            *key_buffer_size = mbedtls_test_opaque_size_function( key_type,
                                     PSA_BYTES_TO_BITS( data_length ) );
            return( ( *key_buffer_size != 0 ) ?
                    PSA_SUCCESS : PSA_ERROR_NOT_SUPPORTED );
#endif /* PSA_CRYPTO_DRIVER_TEST */"
"        case PSA_CRYPTO_TEST_DRIVER_LOCATION:
            *key_buffer_size = mbedtls_test_opaque_size_function( key_type,
                                     PSA_BYTES_TO_BITS( data_length ) );
            return( ( *key_buffer_size != 0 ) ?
                    PSA_SUCCESS : PSA_ERROR_NOT_SUPPORTED );
#endif /* PSA_CRYPTO_DRIVER_TEST */
#if defined(SIGO_PSA_DRIVER_ENABLED)
        case SIGO_PSA_LOCATION_EXTERNAL:
            (void) data;
            (void) data_length;
            return( sigo_opaque_get_key_buffer_size( attributes,
                                                     key_buffer_size ) );
#endif /* SIGO_PSA_DRIVER_ENABLED */")

# 1e. Transparent generate_key
sigo_replace_unique(hdr "transparent generate_key"
"            /* Software fallback */
            status = psa_generate_key_internal("
"#if defined(PSA_CRYPTO_ACCELERATOR_DRIVER_PRESENT) && defined(SIGO_PSA_DRIVER_ENABLED)
            if( PSA_KEY_TYPE_IS_ASYMMETRIC( psa_get_key_type(attributes) ) &&
                is_default_production )
            {
                status = sigo_transparent_generate_key( attributes,
                                                        key_buffer,
                                                        key_buffer_size,
                                                        key_buffer_length );
                if( status != PSA_ERROR_NOT_SUPPORTED )
                    break;
            }
#endif /* SIGO_PSA_DRIVER_ENABLED */
            /* Software fallback */
            status = psa_generate_key_internal(")

# 1f. Opaque import_key
sigo_replace_unique(hdr "opaque import_key"
"        case 0x7fffff:
            return( mbedtls_test_opaque_import_key
            (attributes,
                            data,
                            data_length,
                            key_buffer,
                            key_buffer_size,
                            key_buffer_length,
                            bits
        ));
#endif"
"        case 0x7fffff:
            return( mbedtls_test_opaque_import_key
            (attributes,
                            data,
                            data_length,
                            key_buffer,
                            key_buffer_size,
                            key_buffer_length,
                            bits
        ));
#endif
#if defined(SIGO_PSA_DRIVER_ENABLED)
        case SIGO_PSA_LOCATION_EXTERNAL:
            return( sigo_opaque_import_key( attributes,
                                            data,
                                            data_length,
                                            key_buffer,
                                            key_buffer_size,
                                            key_buffer_length,
                                            bits ) );
#endif /* SIGO_PSA_DRIVER_ENABLED */")

# 1g. Transparent hash_compute
sigo_replace_unique(hdr "transparent hash_compute"
"    /* If software fallback is compiled in, try fallback */
#if defined(MBEDTLS_PSA_BUILTIN_HASH)
    status = mbedtls_psa_hash_compute( alg, input, input_length,"
"#if defined(PSA_CRYPTO_ACCELERATOR_DRIVER_PRESENT) && defined(SIGO_PSA_DRIVER_ENABLED)
    status = sigo_transparent_hash_compute(
                alg, input, input_length, hash, hash_size, hash_length );
    if( status != PSA_ERROR_NOT_SUPPORTED )
        return( status );
#endif /* SIGO_PSA_DRIVER_ENABLED */

    /* If software fallback is compiled in, try fallback */
#if defined(MBEDTLS_PSA_BUILTIN_HASH)
    status = mbedtls_psa_hash_compute( alg, input, input_length,")

# 1h. Transparent key_agreement
sigo_replace_unique(hdr "transparent key_agreement"
"            /* Software Fallback */
            status = psa_key_agreement_raw_builtin( attributes,"
"#if defined(PSA_CRYPTO_ACCELERATOR_DRIVER_PRESENT) && defined(SIGO_PSA_DRIVER_ENABLED)
            status = sigo_transparent_key_agreement( attributes,
                                                     key_buffer,
                                                     key_buffer_size,
                                                     alg,
                                                     peer_key,
                                                     peer_key_length,
                                                     shared_secret,
                                                     shared_secret_size,
                                                     shared_secret_length );
            if( status != PSA_ERROR_NOT_SUPPORTED )
                return( status );
#endif /* SIGO_PSA_DRIVER_ENABLED */

            /* Software Fallback */
            status = psa_key_agreement_raw_builtin( attributes,")

file(WRITE "${SIGO_WRAPPERS_DIR}/psa_crypto_driver_wrappers.h" "${hdr}")

# ---------------------------------------------------------------------------
# 2. Generate psa_crypto.c (local copy so #include "psa_crypto_driver_wrappers.h"
#    resolves here first, plus key-destroy cleanup hook for ephemeral ECDH)
# ---------------------------------------------------------------------------
file(READ "${MBEDTLS_LIBRARY_DIR}/psa_crypto.c" src)

sigo_replace_unique(src "psa_crypto.c key destroy hook"
"    if (slot->key.data != NULL) {
        mbedtls_zeroize_and_free(slot->key.data, slot->key.bytes);
    }"
"    if (slot->key.data != NULL) {
#if defined(SIGO_PSA_DRIVER_ENABLED)
        sigo_psa_on_key_destroy(slot->key.data, slot->key.bytes);
#endif
        mbedtls_zeroize_and_free(slot->key.data, slot->key.bytes);
    }")

file(WRITE "${SIGO_WRAPPERS_DIR}/psa_crypto.c" "${src}")
