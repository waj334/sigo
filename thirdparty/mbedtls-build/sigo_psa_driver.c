/*
 * SiGo PSA Crypto opaque & transparent driver implementation, plus bare-metal
 * mbedtls_hardware_poll() and mbedtls_ms_time() platform hooks.
 */

#include "common.h"

#include <string.h>

#include "mbedtls/entropy.h"
#include "mbedtls/platform_time.h"
#include "mbedtls/platform_util.h"
#include "entropy_poll.h"

#include "sigo_psa_driver.h"

/* -------------------------------------------------------------------------
 * Global runtime hook table (populated by sigo_tls_init / set_crypto_hooks)
 * ------------------------------------------------------------------------- */

static sigo_psa_entropy_fn       g_entropy_fn       = NULL;
static sigo_psa_time_fn          g_time_fn          = NULL;
static sigo_psa_ms_time_fn       g_ms_time_fn       = NULL;

static sigo_psa_opaque_sign_fn   g_opaque_sign_fn   = NULL;
static sigo_psa_opaque_pubkey_fn g_opaque_pubkey_fn = NULL;
static sigo_psa_verify_p256_fn   g_verify_p256_fn   = NULL;
static sigo_psa_ecdh_gen_fn      g_ecdh_gen_fn      = NULL;
static sigo_psa_ecdh_agree_fn    g_ecdh_agree_fn    = NULL;
static sigo_psa_ecdh_free_fn     g_ecdh_free_fn     = NULL;
static sigo_psa_sha256_fn        g_sha256_fn        = NULL;

/* -------------------------------------------------------------------------
 * Ephemeral hardware ECDH slot table
 *
 * When sigo_transparent_generate_key() offloads a 256-bit P-256 ECDH keypair
 * to an external crypto element, PSA gives us a 32-byte key_buffer. We store
 * a magic-tagged token in those 32 bytes referencing a slot in this table
 * (which caches the 65-byte uncompressed public key and the driver handle).
 *
 * Layout of the 32-byte token in key_buffer:
 *   [0..15]  16-byte magic sentinel
 *   [16..19] uint32_t slot index (LE)
 *   [20..23] uint32_t generation (LE)
 *   [24..27] uint32_t hardware handle (LE)
 *   [28..31] uint32_t checksum (LE)
 * ------------------------------------------------------------------------- */

#define SIGO_ECDH_MAX_SLOTS  8u
#define SIGO_ECDH_TOKEN_SIZE 32u
#define SIGO_P256_PUB_SIZE   65u

static const uint8_t k_ecdh_magic[16] = {
    'S', 'I', 'G', 'O', '_', 'H', 'W', '_',
    'E', 'C', 'D', 'H', '_', 'V', '1', 0xA5
};

typedef struct {
    uint8_t  in_use;
    uint32_t generation;
    uint32_t hw_handle;
    uint8_t  pubkey[SIGO_P256_PUB_SIZE];
    size_t   pubkey_len;
} sigo_ecdh_slot_t;

static sigo_ecdh_slot_t g_ecdh_slots[SIGO_ECDH_MAX_SLOTS];
static uint32_t         g_ecdh_next_gen = 1u;

static uint32_t read_le32(const uint8_t *p)
{
    return ((uint32_t) p[0]) |
           ((uint32_t) p[1] << 8) |
           ((uint32_t) p[2] << 16) |
           ((uint32_t) p[3] << 24);
}

static void write_le32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t) (v & 0xFFu);
    p[1] = (uint8_t) ((v >> 8) & 0xFFu);
    p[2] = (uint8_t) ((v >> 16) & 0xFFu);
    p[3] = (uint8_t) ((v >> 24) & 0xFFu);
}

static uint32_t ecdh_token_checksum(uint32_t idx, uint32_t gen, uint32_t handle)
{
    return (idx ^ (gen * 0x9E3779B1u) ^ (handle * 0x85EBCA77u) ^ 0x51C0ECDFu);
}

static int ecdh_decode_token(const uint8_t *buf, size_t len, uint32_t *idx_out)
{
    uint32_t idx, gen, handle, csum;

    if (buf == NULL || len != SIGO_ECDH_TOKEN_SIZE) {
        return 0;
    }
    if (memcmp(buf, k_ecdh_magic, sizeof(k_ecdh_magic)) != 0) {
        return 0;
    }

    idx    = read_le32(buf + 16);
    gen    = read_le32(buf + 20);
    handle = read_le32(buf + 24);
    csum   = read_le32(buf + 28);

    if (idx >= SIGO_ECDH_MAX_SLOTS) {
        return 0;
    }
    if (csum != ecdh_token_checksum(idx, gen, handle)) {
        return 0;
    }
    if (!g_ecdh_slots[idx].in_use ||
        g_ecdh_slots[idx].generation != gen ||
        g_ecdh_slots[idx].hw_handle != handle) {
        return 0;
    }

    *idx_out = idx;
    return 1;
}

static int is_p256_ecc_type(psa_key_type_t type, size_t bits)
{
    return PSA_KEY_TYPE_IS_ECC(type) &&
           PSA_KEY_TYPE_ECC_GET_FAMILY(type) == PSA_ECC_FAMILY_SECP_R1 &&
           bits == 256u;
}

/* -------------------------------------------------------------------------
 * Hook registration
 * ------------------------------------------------------------------------- */

void sigo_psa_set_platform_hooks(
    sigo_psa_entropy_fn entropy_fn,
    sigo_psa_time_fn time_fn,
    sigo_psa_ms_time_fn ms_time_fn)
{
    g_entropy_fn = entropy_fn;
    g_time_fn    = time_fn;
    g_ms_time_fn = ms_time_fn;
}

void sigo_psa_set_crypto_hooks(
    sigo_psa_opaque_sign_fn opaque_sign_fn,
    sigo_psa_opaque_pubkey_fn opaque_pubkey_fn,
    sigo_psa_verify_p256_fn verify_p256_fn,
    sigo_psa_ecdh_gen_fn ecdh_gen_fn,
    sigo_psa_ecdh_agree_fn ecdh_agree_fn,
    sigo_psa_ecdh_free_fn ecdh_free_fn,
    sigo_psa_sha256_fn sha256_fn)
{
    g_opaque_sign_fn   = opaque_sign_fn;
    g_opaque_pubkey_fn = opaque_pubkey_fn;
    g_verify_p256_fn   = verify_p256_fn;
    g_ecdh_gen_fn      = ecdh_gen_fn;
    g_ecdh_agree_fn    = ecdh_agree_fn;
    g_ecdh_free_fn     = ecdh_free_fn;
    g_sha256_fn        = sha256_fn;
}

/* -------------------------------------------------------------------------
 * Bare-metal Mbed TLS platform callbacks
 * ------------------------------------------------------------------------- */

int mbedtls_hardware_poll(void *data,
                          unsigned char *output,
                          size_t len,
                          size_t *olen)
{
    uint32_t produced = 0u;
    uint32_t req_len;
    int32_t rc;

    (void) data;

    if (output == NULL || olen == NULL) {
        return MBEDTLS_ERR_ENTROPY_SOURCE_FAILED;
    }

    *olen = 0;

    if (g_entropy_fn == NULL) {
        return MBEDTLS_ERR_ENTROPY_SOURCE_FAILED;
    }

    req_len = (len > (size_t) UINT32_MAX) ? UINT32_MAX : (uint32_t) len;
    rc = g_entropy_fn(output, req_len, &produced);
    if (rc != SIGO_PSA_CB_OK || produced == 0u || (size_t) produced > len) {
        return MBEDTLS_ERR_ENTROPY_SOURCE_FAILED;
    }

    *olen = (size_t) produced;
    return 0;
}

mbedtls_ms_time_t mbedtls_ms_time(void)
{
    if (g_ms_time_fn != NULL) {
        return (mbedtls_ms_time_t) g_ms_time_fn();
    }
    if (g_time_fn != NULL) {
        return (mbedtls_ms_time_t) g_time_fn() * 1000;
    }
    return 0;
}

/* -------------------------------------------------------------------------
 * Opaque PSA driver (SIGO_PSA_LOCATION_EXTERNAL)
 * ------------------------------------------------------------------------- */

psa_status_t sigo_opaque_get_key_buffer_size(
    const psa_key_attributes_t *attributes,
    size_t *key_buffer_size)
{
    psa_key_type_t type = psa_get_key_type(attributes);
    size_t bits = psa_get_key_bits(attributes);

    if (key_buffer_size == NULL) {
        return PSA_ERROR_INVALID_ARGUMENT;
    }

    if (type != PSA_KEY_TYPE_ECC_KEY_PAIR(PSA_ECC_FAMILY_SECP_R1)) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    if (bits != 0u && bits != 256u) {
        return PSA_ERROR_NOT_SUPPORTED;
    }

    *key_buffer_size = sizeof(uint32_t);
    return PSA_SUCCESS;
}

psa_status_t sigo_opaque_import_key(
    const psa_key_attributes_t *attributes,
    const uint8_t *data, size_t data_length,
    uint8_t *key_buffer, size_t key_buffer_size,
    size_t *key_buffer_length, size_t *bits)
{
    psa_key_type_t type = psa_get_key_type(attributes);

    if (type != PSA_KEY_TYPE_ECC_KEY_PAIR(PSA_ECC_FAMILY_SECP_R1)) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    if (data == NULL || data_length != sizeof(uint32_t) ||
        key_buffer == NULL || key_buffer_size < sizeof(uint32_t) ||
        key_buffer_length == NULL || bits == NULL) {
        return PSA_ERROR_INVALID_ARGUMENT;
    }

    memcpy(key_buffer, data, sizeof(uint32_t));
    *key_buffer_length = sizeof(uint32_t);
    *bits = 256u;
    return PSA_SUCCESS;
}

psa_status_t sigo_opaque_export_public_key(
    const psa_key_attributes_t *attributes,
    const uint8_t *key_buffer, size_t key_buffer_size,
    uint8_t *data, size_t data_size, size_t *data_length)
{
    uint32_t handle;
    uint32_t pub_len = 0u;
    int32_t rc;

    (void) attributes;

    if (g_opaque_pubkey_fn == NULL) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    if (key_buffer == NULL || key_buffer_size < sizeof(uint32_t) ||
        data == NULL || data_length == NULL) {
        return PSA_ERROR_INVALID_ARGUMENT;
    }
    if (data_size < SIGO_P256_PUB_SIZE) {
        return PSA_ERROR_BUFFER_TOO_SMALL;
    }

    handle = read_le32(key_buffer);
    rc = g_opaque_pubkey_fn(handle, data, (uint32_t) data_size, &pub_len);
    if (rc == SIGO_PSA_CB_UNSUPPORTED) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    if (rc != SIGO_PSA_CB_OK || pub_len != SIGO_P256_PUB_SIZE || data[0] != 0x04u) {
        return PSA_ERROR_HARDWARE_FAILURE;
    }

    *data_length = (size_t) pub_len;
    return PSA_SUCCESS;
}

psa_status_t sigo_opaque_sign_hash(
    const psa_key_attributes_t *attributes,
    const uint8_t *key_buffer, size_t key_buffer_size,
    psa_algorithm_t alg,
    const uint8_t *hash, size_t hash_length,
    uint8_t *signature, size_t signature_size, size_t *signature_length)
{
    uint32_t handle;
    uint32_t sig_len = 0u;
    int32_t rc;

    if (!is_p256_ecc_type(psa_get_key_type(attributes), psa_get_key_bits(attributes))) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    if (!PSA_ALG_IS_ECDSA(alg)) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    /* Reject deterministic ECDSA so pk_wrap falls back to randomized ECDSA. */
    if (PSA_ALG_IS_DETERMINISTIC_ECDSA(alg)) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    if (g_opaque_sign_fn == NULL) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    if (key_buffer == NULL || key_buffer_size < sizeof(uint32_t) ||
        hash == NULL || hash_length != 32u ||
        signature == NULL || signature_length == NULL) {
        return PSA_ERROR_INVALID_ARGUMENT;
    }
    if (signature_size < 64u) {
        return PSA_ERROR_BUFFER_TOO_SMALL;
    }

    handle = read_le32(key_buffer);
    rc = g_opaque_sign_fn(handle, hash, (uint32_t) hash_length,
                          signature, (uint32_t) signature_size, &sig_len);
    if (rc == SIGO_PSA_CB_UNSUPPORTED) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    if (rc != SIGO_PSA_CB_OK || sig_len != 64u) {
        return PSA_ERROR_HARDWARE_FAILURE;
    }

    *signature_length = (size_t) sig_len;
    return PSA_SUCCESS;
}

/* -------------------------------------------------------------------------
 * Transparent PSA driver (optional hardware offload + software fallback)
 * ------------------------------------------------------------------------- */

psa_status_t sigo_transparent_verify_hash(
    const psa_key_attributes_t *attributes,
    const uint8_t *key_buffer, size_t key_buffer_size,
    psa_algorithm_t alg,
    const uint8_t *hash, size_t hash_length,
    const uint8_t *signature, size_t signature_length)
{
    psa_key_type_t type = psa_get_key_type(attributes);
    size_t bits = psa_get_key_bits(attributes);
    int32_t rc;

    if (g_verify_p256_fn == NULL) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    if (!PSA_KEY_TYPE_IS_PUBLIC_KEY(type) || !is_p256_ecc_type(type, bits)) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    if (!PSA_ALG_IS_ECDSA(alg)) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    if (key_buffer == NULL || key_buffer_size != SIGO_P256_PUB_SIZE ||
        key_buffer[0] != 0x04u ||
        hash == NULL || hash_length != 32u ||
        signature == NULL || signature_length != 64u) {
        return PSA_ERROR_NOT_SUPPORTED;
    }

    rc = g_verify_p256_fn(key_buffer, (uint32_t) key_buffer_size,
                          hash, (uint32_t) hash_length,
                          signature, (uint32_t) signature_length);
    if (rc == SIGO_PSA_CB_OK) {
        return PSA_SUCCESS;
    }
    if (rc == SIGO_PSA_CB_VERIFY_FAIL) {
        return PSA_ERROR_INVALID_SIGNATURE;
    }
    if (rc == SIGO_PSA_CB_UNSUPPORTED) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    /* On transient hardware error, let software verify handle it cleanly. */
    return PSA_ERROR_NOT_SUPPORTED;
}

psa_status_t sigo_transparent_generate_key(
    const psa_key_attributes_t *attributes,
    uint8_t *key_buffer, size_t key_buffer_size,
    size_t *key_buffer_length)
{
    psa_key_type_t type = psa_get_key_type(attributes);
    size_t bits = psa_get_key_bits(attributes);
    psa_key_usage_t usage = psa_get_key_usage_flags(attributes);
    psa_algorithm_t alg = psa_get_key_algorithm(attributes);
    uint32_t idx;
    uint32_t handle = 0u;
    uint32_t pub_len = 0u;
    uint8_t pub_tmp[SIGO_P256_PUB_SIZE];
    int32_t rc;

    if (g_ecdh_gen_fn == NULL || g_ecdh_agree_fn == NULL) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    if (type != PSA_KEY_TYPE_ECC_KEY_PAIR(PSA_ECC_FAMILY_SECP_R1) || bits != 256u) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    /* Only offload ephemeral ECDH keys (avoid interfering with signing keys). */
    if ((usage & PSA_KEY_USAGE_DERIVE) == 0u || !PSA_ALG_IS_ECDH(alg)) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    if (key_buffer == NULL || key_buffer_size < SIGO_ECDH_TOKEN_SIZE ||
        key_buffer_length == NULL) {
        return PSA_ERROR_NOT_SUPPORTED;
    }

    for (idx = 0; idx < SIGO_ECDH_MAX_SLOTS; idx++) {
        if (!g_ecdh_slots[idx].in_use) {
            break;
        }
    }
    if (idx >= SIGO_ECDH_MAX_SLOTS) {
        return PSA_ERROR_NOT_SUPPORTED;
    }

    rc = g_ecdh_gen_fn(&handle, pub_tmp, (uint32_t) sizeof(pub_tmp), &pub_len);
    if (rc != SIGO_PSA_CB_OK || pub_len != SIGO_P256_PUB_SIZE || pub_tmp[0] != 0x04u) {
        if (rc == SIGO_PSA_CB_OK && g_ecdh_free_fn != NULL) {
            g_ecdh_free_fn(handle);
        }
        return PSA_ERROR_NOT_SUPPORTED;
    }

    uint32_t gen = g_ecdh_next_gen++;
    if (gen == 0u) {
        gen = g_ecdh_next_gen++;
    }

    g_ecdh_slots[idx].in_use     = 1u;
    g_ecdh_slots[idx].generation = gen;
    g_ecdh_slots[idx].hw_handle  = handle;
    g_ecdh_slots[idx].pubkey_len = (size_t) pub_len;
    memcpy(g_ecdh_slots[idx].pubkey, pub_tmp, (size_t) pub_len);

    memcpy(key_buffer, k_ecdh_magic, sizeof(k_ecdh_magic));
    write_le32(key_buffer + 16, idx);
    write_le32(key_buffer + 20, gen);
    write_le32(key_buffer + 24, handle);
    write_le32(key_buffer + 28, ecdh_token_checksum(idx, gen, handle));
    *key_buffer_length = SIGO_ECDH_TOKEN_SIZE;

    return PSA_SUCCESS;
}

psa_status_t sigo_transparent_export_public_key(
    const psa_key_attributes_t *attributes,
    const uint8_t *key_buffer, size_t key_buffer_size,
    uint8_t *data, size_t data_size, size_t *data_length)
{
    uint32_t idx = 0;

    (void) attributes;

    if (!ecdh_decode_token(key_buffer, key_buffer_size, &idx)) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    if (data == NULL || data_length == NULL) {
        return PSA_ERROR_INVALID_ARGUMENT;
    }
    if (data_size < g_ecdh_slots[idx].pubkey_len) {
        return PSA_ERROR_BUFFER_TOO_SMALL;
    }

    memcpy(data, g_ecdh_slots[idx].pubkey, g_ecdh_slots[idx].pubkey_len);
    *data_length = g_ecdh_slots[idx].pubkey_len;
    return PSA_SUCCESS;
}

psa_status_t sigo_transparent_key_agreement(
    const psa_key_attributes_t *attributes,
    const uint8_t *key_buffer, size_t key_buffer_size,
    psa_algorithm_t alg,
    const uint8_t *peer_key, size_t peer_key_length,
    uint8_t *shared_secret, size_t shared_secret_size,
    size_t *shared_secret_length)
{
    uint32_t idx = 0u;
    uint32_t out_len = 0u;
    int32_t rc;

    (void) attributes;

    if (!ecdh_decode_token(key_buffer, key_buffer_size, &idx)) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    if (!PSA_ALG_IS_ECDH(alg)) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    if (g_ecdh_agree_fn == NULL) {
        return PSA_ERROR_HARDWARE_FAILURE;
    }
    if (peer_key == NULL || peer_key_length != SIGO_P256_PUB_SIZE ||
        peer_key[0] != 0x04u ||
        shared_secret == NULL || shared_secret_length == NULL) {
        return PSA_ERROR_INVALID_ARGUMENT;
    }
    if (shared_secret_size < 32u) {
        return PSA_ERROR_BUFFER_TOO_SMALL;
    }

    rc = g_ecdh_agree_fn(g_ecdh_slots[idx].hw_handle,
                         peer_key, (uint32_t) peer_key_length,
                         shared_secret, (uint32_t) shared_secret_size, &out_len);
    if (rc != SIGO_PSA_CB_OK || out_len != 32u) {
        return PSA_ERROR_HARDWARE_FAILURE;
    }

    *shared_secret_length = (size_t) out_len;
    return PSA_SUCCESS;
}

psa_status_t sigo_transparent_hash_compute(
    psa_algorithm_t alg,
    const uint8_t *input, size_t input_length,
    uint8_t *hash, size_t hash_size, size_t *hash_length)
{
    uint32_t out_len = 0u;
    int32_t rc;

    if (alg != PSA_ALG_SHA_256 || g_sha256_fn == NULL) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    if (input_length > (size_t) UINT32_MAX) {
        return PSA_ERROR_NOT_SUPPORTED;
    }
    if (hash == NULL || hash_length == NULL) {
        return PSA_ERROR_INVALID_ARGUMENT;
    }
    if (hash_size < 32u) {
        return PSA_ERROR_BUFFER_TOO_SMALL;
    }

    rc = g_sha256_fn(input, (uint32_t) input_length,
                     hash, (uint32_t) hash_size, &out_len);
    if (rc == SIGO_PSA_CB_OK && out_len == 32u) {
        *hash_length = (size_t) out_len;
        return PSA_SUCCESS;
    }
    return PSA_ERROR_NOT_SUPPORTED;
}

void sigo_psa_on_key_destroy(const uint8_t *key_data, size_t key_bytes)
{
    uint32_t idx = 0;
    uint32_t hw_handle;

    if (!ecdh_decode_token(key_data, key_bytes, &idx)) {
        return;
    }

    hw_handle = g_ecdh_slots[idx].hw_handle;
    mbedtls_platform_zeroize(&g_ecdh_slots[idx], sizeof(g_ecdh_slots[idx]));

    if (g_ecdh_free_fn != NULL) {
        g_ecdh_free_fn(hw_handle);
    }
}
