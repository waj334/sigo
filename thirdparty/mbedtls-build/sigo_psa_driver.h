/*
 * SiGo PSA Crypto opaque & transparent driver entry points and bare-metal
 * platform callbacks (entropy + monotonic millisecond clock).
 *
 * Compiled directly into libmbedcrypto.a so libmbedcrypto.a has no circular
 * dependency on libsigo_tls.a.
 */
#ifndef SIGO_PSA_DRIVER_H
#define SIGO_PSA_DRIVER_H

#include <stddef.h>
#include <stdint.h>

#include "psa/crypto.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Custom PSA vendor key location for hardware-resident opaque private keys
 * (e.g. ATECC608A locked ECC P-256 slots bound via mbedtls_pk_setup_opaque).
 */
#define SIGO_PSA_LOCATION_EXTERNAL ((psa_key_location_t) 0x000001)

/* Status codes shared with sigo_tls.h for driver callbacks. */
#define SIGO_PSA_CB_OK          ((int32_t) 0)
#define SIGO_PSA_CB_VERIFY_FAIL ((int32_t) -4)
#define SIGO_PSA_CB_UNSUPPORTED ((int32_t) -7)

/* Platform callback types */
typedef int32_t (*sigo_psa_entropy_fn)(uint8_t *out, uint32_t len, uint32_t *olen);
typedef int64_t (*sigo_psa_time_fn)(void);
typedef int64_t (*sigo_psa_ms_time_fn)(void);

/* Opaque hardware signer callback types */
typedef int32_t (*sigo_psa_opaque_sign_fn)(
    uint32_t handle,
    const uint8_t *hash, uint32_t hash_len,
    uint8_t *sig, uint32_t sig_size, uint32_t *sig_len);

typedef int32_t (*sigo_psa_opaque_pubkey_fn)(
    uint32_t handle,
    uint8_t *pub, uint32_t pub_size, uint32_t *pub_len);

/* Transparent hardware offload callback types */
typedef int32_t (*sigo_psa_verify_p256_fn)(
    const uint8_t *pub, uint32_t pub_len,
    const uint8_t *hash, uint32_t hash_len,
    const uint8_t *sig, uint32_t sig_len);

typedef int32_t (*sigo_psa_ecdh_gen_fn)(
    uint32_t *handle_out,
    uint8_t *pub_out, uint32_t pub_size, uint32_t *pub_len);

typedef int32_t (*sigo_psa_ecdh_agree_fn)(
    uint32_t handle,
    const uint8_t *peer_pub, uint32_t peer_pub_len,
    uint8_t *shared_out, uint32_t shared_size, uint32_t *shared_len);

typedef void (*sigo_psa_ecdh_free_fn)(uint32_t handle);

typedef int32_t (*sigo_psa_sha256_fn)(
    const uint8_t *input, uint32_t input_len,
    uint8_t *hash_out, uint32_t hash_size, uint32_t *hash_len);

/* Registration helpers invoked by sigo_tls.c */
void sigo_psa_set_platform_hooks(
    sigo_psa_entropy_fn entropy_fn,
    sigo_psa_time_fn time_fn,
    sigo_psa_ms_time_fn ms_time_fn);

void sigo_psa_set_crypto_hooks(
    sigo_psa_opaque_sign_fn opaque_sign_fn,
    sigo_psa_opaque_pubkey_fn opaque_pubkey_fn,
    sigo_psa_verify_p256_fn verify_p256_fn,
    sigo_psa_ecdh_gen_fn ecdh_gen_fn,
    sigo_psa_ecdh_agree_fn ecdh_agree_fn,
    sigo_psa_ecdh_free_fn ecdh_free_fn,
    sigo_psa_sha256_fn sha256_fn);

/* Opaque driver entry points (SIGO_PSA_LOCATION_EXTERNAL) */
psa_status_t sigo_opaque_get_key_buffer_size(
    const psa_key_attributes_t *attributes,
    size_t *key_buffer_size);

psa_status_t sigo_opaque_import_key(
    const psa_key_attributes_t *attributes,
    const uint8_t *data, size_t data_length,
    uint8_t *key_buffer, size_t key_buffer_size,
    size_t *key_buffer_length, size_t *bits);

psa_status_t sigo_opaque_export_public_key(
    const psa_key_attributes_t *attributes,
    const uint8_t *key_buffer, size_t key_buffer_size,
    uint8_t *data, size_t data_size, size_t *data_length);

psa_status_t sigo_opaque_sign_hash(
    const psa_key_attributes_t *attributes,
    const uint8_t *key_buffer, size_t key_buffer_size,
    psa_algorithm_t alg,
    const uint8_t *hash, size_t hash_length,
    uint8_t *signature, size_t signature_size, size_t *signature_length);

/* Transparent driver entry points (automatic software fallback) */
psa_status_t sigo_transparent_verify_hash(
    const psa_key_attributes_t *attributes,
    const uint8_t *key_buffer, size_t key_buffer_size,
    psa_algorithm_t alg,
    const uint8_t *hash, size_t hash_length,
    const uint8_t *signature, size_t signature_length);

psa_status_t sigo_transparent_generate_key(
    const psa_key_attributes_t *attributes,
    uint8_t *key_buffer, size_t key_buffer_size,
    size_t *key_buffer_length);

psa_status_t sigo_transparent_export_public_key(
    const psa_key_attributes_t *attributes,
    const uint8_t *key_buffer, size_t key_buffer_size,
    uint8_t *data, size_t data_size, size_t *data_length);

psa_status_t sigo_transparent_key_agreement(
    const psa_key_attributes_t *attributes,
    const uint8_t *key_buffer, size_t key_buffer_size,
    psa_algorithm_t alg,
    const uint8_t *peer_key, size_t peer_key_length,
    uint8_t *shared_secret, size_t shared_secret_size,
    size_t *shared_secret_length);

psa_status_t sigo_transparent_hash_compute(
    psa_algorithm_t alg,
    const uint8_t *input, size_t input_length,
    uint8_t *hash, size_t hash_size, size_t *hash_length);

/* Cleanup hook invoked from psa_remove_key_data_from_memory() */
void sigo_psa_on_key_destroy(const uint8_t *key_data, size_t key_bytes);

#ifdef __cplusplus
}
#endif

#endif /* SIGO_PSA_DRIVER_H */
