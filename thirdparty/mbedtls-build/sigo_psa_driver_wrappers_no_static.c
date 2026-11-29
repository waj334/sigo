/*
 * SiGo replacement for Mbed TLS psa_crypto_driver_wrappers_no_static.c.
 *
 * Adds dispatch for SIGO_PSA_LOCATION_EXTERNAL opaque keys and SiGo
 * transparent ephemeral ECDH public-key export while keeping upstream
 * thirdparty/mbedtls completely unmodified.
 */

#include "common.h"
#include "psa_crypto_aead.h"
#include "psa_crypto_cipher.h"
#include "psa_crypto_core.h"
#include "psa_crypto_driver_wrappers_no_static.h"
#include "psa_crypto_hash.h"
#include "psa_crypto_mac.h"
#include "psa_crypto_pake.h"
#include "psa_crypto_rsa.h"

#include "mbedtls/platform.h"

#if defined(MBEDTLS_PSA_CRYPTO_C)

#if defined(SIGO_PSA_DRIVER_ENABLED)
#include "sigo_psa_driver.h"
#endif

psa_status_t psa_driver_wrapper_get_key_buffer_size(
    const psa_key_attributes_t *attributes,
    size_t *key_buffer_size)
{
    psa_key_location_t location =
        PSA_KEY_LIFETIME_GET_LOCATION(psa_get_key_lifetime(attributes));
    psa_key_type_t key_type = psa_get_key_type(attributes);
    size_t key_bits = psa_get_key_bits(attributes);

    *key_buffer_size = 0;
    switch (location) {
#if defined(SIGO_PSA_DRIVER_ENABLED)
        case SIGO_PSA_LOCATION_EXTERNAL:
            return sigo_opaque_get_key_buffer_size(attributes, key_buffer_size);
#endif
        default:
            (void) key_type;
            (void) key_bits;
            return PSA_ERROR_INVALID_ARGUMENT;
    }
}

psa_status_t psa_driver_wrapper_export_public_key(
    const psa_key_attributes_t *attributes,
    const uint8_t *key_buffer, size_t key_buffer_size,
    uint8_t *data, size_t data_size, size_t *data_length)
{
    psa_status_t status = PSA_ERROR_INVALID_ARGUMENT;
    psa_key_location_t location =
        PSA_KEY_LIFETIME_GET_LOCATION(psa_get_key_lifetime(attributes));

    switch (location) {
        case PSA_KEY_LOCATION_LOCAL_STORAGE:
#if defined(PSA_CRYPTO_ACCELERATOR_DRIVER_PRESENT) && defined(SIGO_PSA_DRIVER_ENABLED)
            status = sigo_transparent_export_public_key(
                attributes,
                key_buffer, key_buffer_size,
                data, data_size, data_length);
            if (status != PSA_ERROR_NOT_SUPPORTED) {
                return status;
            }
#endif
            return psa_export_public_key_internal(
                attributes,
                key_buffer, key_buffer_size,
                data, data_size, data_length);

#if defined(PSA_CRYPTO_ACCELERATOR_DRIVER_PRESENT) && defined(SIGO_PSA_DRIVER_ENABLED)
        case SIGO_PSA_LOCATION_EXTERNAL:
            return sigo_opaque_export_public_key(
                attributes,
                key_buffer, key_buffer_size,
                data, data_size, data_length);
#endif

        default:
            return status;
    }
}

psa_status_t psa_driver_wrapper_get_builtin_key(
    psa_drv_slot_number_t slot_number,
    psa_key_attributes_t *attributes,
    uint8_t *key_buffer, size_t key_buffer_size, size_t *key_buffer_length)
{
    (void) slot_number;
    (void) attributes;
    (void) key_buffer;
    (void) key_buffer_size;
    (void) key_buffer_length;
    return PSA_ERROR_DOES_NOT_EXIST;
}

#endif /* MBEDTLS_PSA_CRYPTO_C */
