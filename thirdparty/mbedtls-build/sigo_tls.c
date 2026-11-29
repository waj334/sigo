/*
 * Flat opaque C shim implementation wrapping Mbed TLS 3.6 LTS for SiGo.
 */

#include "sigo_tls.h"
#include "sigo_psa_driver.h"

#include <stdint.h>
#include <string.h>

#include "mbedtls/ctr_drbg.h"
#include "mbedtls/entropy.h"
#include "mbedtls/pk.h"
#include "mbedtls/platform.h"
#include "mbedtls/platform_time.h"
#include "mbedtls/platform_util.h"
#include "mbedtls/ssl.h"
#include "mbedtls/x509_crt.h"
#include "psa/crypto.h"

/* -------------------------------------------------------------------------
 * Internal callback typedefs
 * ------------------------------------------------------------------------- */

typedef void *(*sigo_calloc_fn)(size_t nmemb, size_t size);
typedef void  (*sigo_free_fn)(void *ptr);
typedef void  (*sigo_lock_fn)(void);

typedef int32_t (*sigo_bio_send_fn)(void *bio_ctx, const uint8_t *buf, uint32_t len);
typedef int32_t (*sigo_bio_recv_fn)(void *bio_ctx, uint8_t *buf, uint32_t len);
typedef int32_t (*sigo_peer_verify_fn)(
    void *conn_bio_ctx,
    const uint8_t *der, uint32_t der_len,
    int32_t depth,
    uint32_t *flags);

/* -------------------------------------------------------------------------
 * Global platform & RNG state
 * ------------------------------------------------------------------------- */

static sigo_psa_time_fn        g_time_fn       = NULL;
static sigo_lock_fn            g_rng_lock_fn   = NULL;
static sigo_lock_fn            g_rng_unlock_fn = NULL;

static int                     g_platform_inited = 0;
static int                     g_crypto_seeded   = 0;
static mbedtls_entropy_context g_entropy;
static mbedtls_ctr_drbg_context g_ctr_drbg;

/* -------------------------------------------------------------------------
 * Opaque config & connection structs
 * ------------------------------------------------------------------------- */

typedef struct {
    mbedtls_ssl_config conf;
    mbedtls_x509_crt   ca_chain;
    int                has_ca;
    mbedtls_x509_crt   client_cert;
    int                has_client_cert;
    mbedtls_pk_context client_key;
    int                has_client_key;
    mbedtls_svc_key_id_t opaque_key_id;
    int                has_opaque_key;
    int32_t            skip_time_verify;
    sigo_peer_verify_fn peer_verify_cb;
    char             **alpn_list;
    size_t             alpn_count;
} sigo_tls_config_t;

typedef struct {
    mbedtls_ssl_context ssl;
    sigo_tls_config_t  *cfg;
    void               *bio_ctx;
    sigo_bio_send_fn    send_cb;
    sigo_bio_recv_fn    recv_cb;
    int32_t             last_err;
    int                 bio_failed;
    int                 bio_want_rw;
    int                 has_new_ticket;
    mbedtls_ssl_session saved_ticket;
    int                 has_saved_ticket;
} sigo_tls_conn_t;

/* -------------------------------------------------------------------------
 * Platform helpers
 * ------------------------------------------------------------------------- */

static void rng_lock(void)
{
    if (g_rng_lock_fn != NULL) {
        g_rng_lock_fn();
    }
}

static void rng_unlock(void)
{
    if (g_rng_unlock_fn != NULL) {
        g_rng_unlock_fn();
    }
}

static mbedtls_time_t sigo_mbedtls_time(mbedtls_time_t *timer)
{
    mbedtls_time_t now = 0;
    if (g_time_fn != NULL) {
        now = (mbedtls_time_t) g_time_fn();
    }
    if (timer != NULL) {
        *timer = now;
    }
    return now;
}

static int sigo_ctr_drbg_random(void *p_rng, unsigned char *output, size_t output_len)
{
    int ret;
    rng_lock();
    ret = mbedtls_ctr_drbg_random(p_rng, output, output_len);
    rng_unlock();
    return ret;
}

static int32_t sigo_map_mbedtls_err(int ret)
{
    if (ret == 0) {
        return SIGO_TLS_OK;
    }
    switch (ret) {
        case MBEDTLS_ERR_SSL_WANT_READ:
            return SIGO_TLS_ERR_WANT_READ;
        case MBEDTLS_ERR_SSL_WANT_WRITE:
            return SIGO_TLS_ERR_WANT_WRITE;
        case MBEDTLS_ERR_SSL_TIMEOUT:
            return SIGO_TLS_ERR_TIMEOUT;
        case MBEDTLS_ERR_SSL_PEER_CLOSE_NOTIFY:
        case MBEDTLS_ERR_SSL_CONN_EOF:
            return SIGO_TLS_EOF;
        case MBEDTLS_ERR_X509_CERT_VERIFY_FAILED:
        case MBEDTLS_ERR_SSL_BAD_CERTIFICATE:
            return SIGO_TLS_ERR_VERIFY;
        case MBEDTLS_ERR_SSL_ALLOC_FAILED:
        case MBEDTLS_ERR_X509_ALLOC_FAILED:
        case MBEDTLS_ERR_PK_ALLOC_FAILED:
            return SIGO_TLS_ERR_ALLOC;
        case MBEDTLS_ERR_SSL_BUFFER_TOO_SMALL:
            return SIGO_TLS_ERR_BUF_TOO_SMALL;
        case MBEDTLS_ERR_ENTROPY_SOURCE_FAILED:
        case MBEDTLS_ERR_CTR_DRBG_ENTROPY_SOURCE_FAILED:
            return SIGO_TLS_ERR_ENTROPY;
        case MBEDTLS_ERR_SSL_BAD_INPUT_DATA:
        case MBEDTLS_ERR_X509_INVALID_FORMAT:
            return SIGO_TLS_ERR_INVALID;
        default:
            return SIGO_TLS_ERR_INTERNAL;
    }
}

/*
 * Detect PEM payloads and ensure NUL termination for Mbed TLS PEM parsers.
 * Raw DER payloads are passed untouched without a trailing NUL.
 */
static int is_pem_payload(const uint8_t *data, size_t len)
{
    static const char prefix[] = "-----BEGIN ";
    const size_t plen = sizeof(prefix) - 1u;
    size_t i;

    if (data == NULL || len < plen) {
        return 0;
    }
    /* Scan for "-----BEGIN " anywhere in the buffer (handles leading whitespace/comments). */
    for (i = 0; i + plen <= len; i++) {
        if (data[i] == '-' && memcmp(data + i, prefix, plen) == 0) {
            return 1;
        }
    }
    return 0;
}

static int parse_x509_crt_auto(mbedtls_x509_crt *chain,
                               const uint8_t *cert,
                               size_t cert_len)
{
    if (cert == NULL || cert_len == 0u) {
        return MBEDTLS_ERR_SSL_BAD_INPUT_DATA;
    }

    if (is_pem_payload(cert, cert_len) && cert[cert_len - 1u] != '\0') {
        uint8_t *tmp = (uint8_t *) mbedtls_calloc(1u, cert_len + 1u);
        int ret;
        if (tmp == NULL) {
            return MBEDTLS_ERR_X509_ALLOC_FAILED;
        }
        memcpy(tmp, cert, cert_len);
        tmp[cert_len] = '\0';
        ret = mbedtls_x509_crt_parse(chain, tmp, cert_len + 1u);
        mbedtls_free(tmp);
        return ret;
    }

    return mbedtls_x509_crt_parse(chain, cert, cert_len);
}

static int parse_pk_key_auto(mbedtls_pk_context *pk,
                             const uint8_t *key,
                             size_t key_len)
{
    if (key == NULL || key_len == 0u) {
        return MBEDTLS_ERR_SSL_BAD_INPUT_DATA;
    }

    if (is_pem_payload(key, key_len) && key[key_len - 1u] != '\0') {
        uint8_t *tmp = (uint8_t *) mbedtls_calloc(1u, key_len + 1u);
        int ret;
        if (tmp == NULL) {
            return MBEDTLS_ERR_PK_ALLOC_FAILED;
        }
        memcpy(tmp, key, key_len);
        tmp[key_len] = '\0';
        ret = mbedtls_pk_parse_key(pk, tmp, key_len + 1u, NULL, 0u,
                                   sigo_ctr_drbg_random, &g_ctr_drbg);
        mbedtls_platform_zeroize(tmp, key_len + 1u);
        mbedtls_free(tmp);
        return ret;
    }

    return mbedtls_pk_parse_key(pk, key, key_len, NULL, 0u,
                                sigo_ctr_drbg_random, &g_ctr_drbg);
}

static void free_alpn_list(sigo_tls_config_t *cfg)
{
    size_t i;
    if (cfg->alpn_list != NULL) {
        for (i = 0; i < cfg->alpn_count; i++) {
            mbedtls_free(cfg->alpn_list[i]);
        }
        mbedtls_free(cfg->alpn_list);
        cfg->alpn_list = NULL;
        cfg->alpn_count = 0u;
    }
}

/* -------------------------------------------------------------------------
 * BIO and X.509 verify callbacks
 * ------------------------------------------------------------------------- */

static int sigo_bio_send(void *ctx, const unsigned char *buf, size_t len)
{
    sigo_tls_conn_t *conn = (sigo_tls_conn_t *) ctx;
    uint32_t req_len;
    int32_t rc;

    if (conn == NULL || conn->send_cb == NULL) {
        return MBEDTLS_ERR_SSL_INTERNAL_ERROR;
    }

    req_len = (len > (size_t) UINT32_MAX) ? UINT32_MAX : (uint32_t) len;
    rc = conn->send_cb(conn->bio_ctx, buf, req_len);
    if (rc > 0) {
        return (int) rc;
    }
    if (rc == SIGO_TLS_ERR_TIMEOUT) {
        return MBEDTLS_ERR_SSL_TIMEOUT;
    }
    if (rc == SIGO_TLS_ERR_WANT_WRITE) {
        conn->bio_want_rw = 1;
        return MBEDTLS_ERR_SSL_WANT_WRITE;
    }
    conn->bio_failed = 1;
    return MBEDTLS_ERR_SSL_INTERNAL_ERROR;
}

static int sigo_bio_recv(void *ctx, unsigned char *buf, size_t len)
{
    sigo_tls_conn_t *conn = (sigo_tls_conn_t *) ctx;
    uint32_t req_len;
    int32_t rc;

    if (conn == NULL || conn->recv_cb == NULL) {
        return MBEDTLS_ERR_SSL_INTERNAL_ERROR;
    }

    req_len = (len > (size_t) UINT32_MAX) ? UINT32_MAX : (uint32_t) len;
    rc = conn->recv_cb(conn->bio_ctx, buf, req_len);
    if (rc >= 0) {
        return (int) rc;
    }
    if (rc == SIGO_TLS_ERR_TIMEOUT) {
        return MBEDTLS_ERR_SSL_TIMEOUT;
    }
    if (rc == SIGO_TLS_ERR_WANT_READ) {
        conn->bio_want_rw = 1;
        return MBEDTLS_ERR_SSL_WANT_READ;
    }
    conn->bio_failed = 1;
    return MBEDTLS_ERR_SSL_INTERNAL_ERROR;
}

static int sigo_x509_verify_cb(void *p_vrfy,
                               mbedtls_x509_crt *crt,
                               int depth,
                               uint32_t *flags)
{
    sigo_tls_conn_t *conn = (sigo_tls_conn_t *) p_vrfy;

    if (conn == NULL || conn->cfg == NULL || flags == NULL) {
        return MBEDTLS_ERR_X509_FATAL_ERROR;
    }

    if (conn->cfg->skip_time_verify) {
        *flags &= ~(uint32_t) (MBEDTLS_X509_BADCERT_EXPIRED |
                               MBEDTLS_X509_BADCERT_FUTURE);
    }

    if (conn->cfg->peer_verify_cb != NULL && crt != NULL) {
        int32_t rc = conn->cfg->peer_verify_cb(
            conn->bio_ctx,
            crt->raw.p, (uint32_t) crt->raw.len,
            (int32_t) depth,
            flags);
        if (rc != SIGO_TLS_OK) {
            return MBEDTLS_ERR_X509_FATAL_ERROR;
        }
    }

    return 0;
}

/* -------------------------------------------------------------------------
 * Global init & hook registration
 * ------------------------------------------------------------------------- */

int32_t sigo_tls_init(
    void *calloc_fn,
    void *free_fn,
    void *entropy_fn,
    void *time_fn,
    void *ms_time_fn)
{
    if (calloc_fn != NULL && free_fn != NULL) {
        mbedtls_platform_set_calloc_free(
            (sigo_calloc_fn) (uintptr_t) calloc_fn,
            (sigo_free_fn) (uintptr_t) free_fn);
    }

    g_time_fn = (sigo_psa_time_fn) (uintptr_t) time_fn;
    mbedtls_platform_set_time(sigo_mbedtls_time);

    sigo_psa_set_platform_hooks(
        (sigo_psa_entropy_fn) (uintptr_t) entropy_fn,
        g_time_fn,
        (sigo_psa_ms_time_fn) (uintptr_t) ms_time_fn);

    g_platform_inited = 1;
    return SIGO_TLS_OK;
}

void sigo_tls_set_rng_lock(void *lock_fn, void *unlock_fn)
{
    g_rng_lock_fn   = (sigo_lock_fn) (uintptr_t) lock_fn;
    g_rng_unlock_fn = (sigo_lock_fn) (uintptr_t) unlock_fn;
}

void sigo_tls_set_crypto_hooks(
    void *opaque_sign_fn,
    void *opaque_pubkey_fn,
    void *verify_p256_fn,
    void *ecdh_gen_fn,
    void *ecdh_agree_fn,
    void *ecdh_free_fn,
    void *sha256_fn)
{
    sigo_psa_set_crypto_hooks(
        (sigo_psa_opaque_sign_fn) (uintptr_t) opaque_sign_fn,
        (sigo_psa_opaque_pubkey_fn) (uintptr_t) opaque_pubkey_fn,
        (sigo_psa_verify_p256_fn) (uintptr_t) verify_p256_fn,
        (sigo_psa_ecdh_gen_fn) (uintptr_t) ecdh_gen_fn,
        (sigo_psa_ecdh_agree_fn) (uintptr_t) ecdh_agree_fn,
        (sigo_psa_ecdh_free_fn) (uintptr_t) ecdh_free_fn,
        (sigo_psa_sha256_fn) (uintptr_t) sha256_fn);
}

int32_t sigo_tls_ensure_seeded(void)
{
    static const unsigned char pers[] = "sigo-tls-3.6";
    psa_status_t pst;
    int ret;

    if (!g_platform_inited) {
        return SIGO_TLS_ERR_INVALID;
    }

    rng_lock();
    if (g_crypto_seeded) {
        rng_unlock();
        return SIGO_TLS_OK;
    }

    mbedtls_entropy_init(&g_entropy);
    mbedtls_ctr_drbg_init(&g_ctr_drbg);

    ret = mbedtls_ctr_drbg_seed(&g_ctr_drbg,
                                mbedtls_entropy_func, &g_entropy,
                                pers, sizeof(pers) - 1u);
    if (ret != 0) {
        mbedtls_ctr_drbg_free(&g_ctr_drbg);
        mbedtls_entropy_free(&g_entropy);
        rng_unlock();
        return sigo_map_mbedtls_err(ret);
    }

    pst = psa_crypto_init();
    if (pst != PSA_SUCCESS) {
        mbedtls_ctr_drbg_free(&g_ctr_drbg);
        mbedtls_entropy_free(&g_entropy);
        rng_unlock();
        if (pst == PSA_ERROR_INSUFFICIENT_ENTROPY) {
            return SIGO_TLS_ERR_ENTROPY;
        }
        return SIGO_TLS_ERR_INTERNAL;
    }

    g_crypto_seeded = 1;
    rng_unlock();
    return SIGO_TLS_OK;
}

/* -------------------------------------------------------------------------
 * Config lifecycle
 * ------------------------------------------------------------------------- */

void *sigo_tls_config_new(void)
{
    sigo_tls_config_t *cfg;
    int ret;

    cfg = (sigo_tls_config_t *) mbedtls_calloc(1u, sizeof(sigo_tls_config_t));
    if (cfg == NULL) {
        return NULL;
    }

    mbedtls_ssl_config_init(&cfg->conf);
    mbedtls_x509_crt_init(&cfg->ca_chain);
    mbedtls_x509_crt_init(&cfg->client_cert);
    mbedtls_pk_init(&cfg->client_key);
    cfg->opaque_key_id = MBEDTLS_SVC_KEY_ID_INIT;

    ret = mbedtls_ssl_config_defaults(&cfg->conf,
                                      MBEDTLS_SSL_IS_CLIENT,
                                      MBEDTLS_SSL_TRANSPORT_STREAM,
                                      MBEDTLS_SSL_PRESET_DEFAULT);
    if (ret != 0) {
        sigo_tls_config_free(cfg);
        return NULL;
    }

    mbedtls_ssl_conf_rng(&cfg->conf, sigo_ctr_drbg_random, &g_ctr_drbg);
    mbedtls_ssl_conf_authmode(&cfg->conf, MBEDTLS_SSL_VERIFY_REQUIRED);
    mbedtls_ssl_conf_min_tls_version(&cfg->conf, MBEDTLS_SSL_VERSION_TLS1_2);
    mbedtls_ssl_conf_max_tls_version(&cfg->conf, MBEDTLS_SSL_VERSION_TLS1_3);
    mbedtls_ssl_conf_tls13_key_exchange_modes(
        &cfg->conf,
        MBEDTLS_SSL_TLS1_3_KEY_EXCHANGE_MODE_EPHEMERAL |
        MBEDTLS_SSL_TLS1_3_KEY_EXCHANGE_MODE_PSK_EPHEMERAL);
    mbedtls_ssl_conf_session_tickets(&cfg->conf, MBEDTLS_SSL_SESSION_TICKETS_ENABLED);
    mbedtls_ssl_conf_tls13_enable_signal_new_session_tickets(
        &cfg->conf,
        MBEDTLS_SSL_TLS1_3_SIGNAL_NEW_SESSION_TICKETS_ENABLED);

    return cfg;
}

void sigo_tls_config_free(void *cfg_ptr)
{
    sigo_tls_config_t *cfg = (sigo_tls_config_t *) cfg_ptr;
    if (cfg == NULL) {
        return;
    }

    mbedtls_ssl_config_free(&cfg->conf);
    mbedtls_x509_crt_free(&cfg->ca_chain);
    mbedtls_x509_crt_free(&cfg->client_cert);
    mbedtls_pk_free(&cfg->client_key);
    if (cfg->has_opaque_key) {
        (void) psa_destroy_key(cfg->opaque_key_id);
        cfg->has_opaque_key = 0;
    }
    free_alpn_list(cfg);
    mbedtls_free(cfg);
}

int32_t sigo_tls_config_add_ca(void *cfg_ptr, const uint8_t *cert, uint32_t cert_len)
{
    sigo_tls_config_t *cfg = (sigo_tls_config_t *) cfg_ptr;
    int ret;

    if (cfg == NULL) {
        return SIGO_TLS_ERR_INVALID;
    }

    ret = parse_x509_crt_auto(&cfg->ca_chain, cert, (size_t) cert_len);
    if (ret < 0) {
        return sigo_map_mbedtls_err(ret);
    }

    cfg->has_ca = 1;
    mbedtls_ssl_conf_ca_chain(&cfg->conf, &cfg->ca_chain, NULL);
    return SIGO_TLS_OK;
}

int32_t sigo_tls_config_add_client_cert(void *cfg_ptr, const uint8_t *cert, uint32_t cert_len)
{
    sigo_tls_config_t *cfg = (sigo_tls_config_t *) cfg_ptr;
    int ret;

    if (cfg == NULL) {
        return SIGO_TLS_ERR_INVALID;
    }

    ret = parse_x509_crt_auto(&cfg->client_cert, cert, (size_t) cert_len);
    if (ret < 0) {
        return sigo_map_mbedtls_err(ret);
    }

    cfg->has_client_cert = 1;
    return SIGO_TLS_OK;
}

int32_t sigo_tls_config_set_client_key(void *cfg_ptr, const uint8_t *key, uint32_t key_len)
{
    sigo_tls_config_t *cfg = (sigo_tls_config_t *) cfg_ptr;
    int32_t seed_rc;
    int ret;

    if (cfg == NULL || !cfg->has_client_cert) {
        return SIGO_TLS_ERR_INVALID;
    }

    seed_rc = sigo_tls_ensure_seeded();
    if (seed_rc != SIGO_TLS_OK) {
        return seed_rc;
    }

    if (cfg->has_client_key) {
        mbedtls_pk_free(&cfg->client_key);
        mbedtls_pk_init(&cfg->client_key);
        cfg->has_client_key = 0;
    }
    if (cfg->has_opaque_key) {
        (void) psa_destroy_key(cfg->opaque_key_id);
        cfg->opaque_key_id = MBEDTLS_SVC_KEY_ID_INIT;
        cfg->has_opaque_key = 0;
    }

    ret = parse_pk_key_auto(&cfg->client_key, key, (size_t) key_len);
    if (ret != 0) {
        return sigo_map_mbedtls_err(ret);
    }

    ret = mbedtls_ssl_conf_own_cert(&cfg->conf, &cfg->client_cert, &cfg->client_key);
    if (ret != 0) {
        mbedtls_pk_free(&cfg->client_key);
        mbedtls_pk_init(&cfg->client_key);
        return sigo_map_mbedtls_err(ret);
    }

    cfg->has_client_key = 1;
    return SIGO_TLS_OK;
}

int32_t sigo_tls_config_set_client_opaque_key(void *cfg_ptr, uint32_t signer_handle)
{
    sigo_tls_config_t *cfg = (sigo_tls_config_t *) cfg_ptr;
    psa_key_attributes_t attr = PSA_KEY_ATTRIBUTES_INIT;
    psa_key_lifetime_t lifetime;
    uint8_t handle_buf[4];
    psa_status_t pst;
    int32_t seed_rc;
    int ret;

    if (cfg == NULL || !cfg->has_client_cert) {
        return SIGO_TLS_ERR_INVALID;
    }

    seed_rc = sigo_tls_ensure_seeded();
    if (seed_rc != SIGO_TLS_OK) {
        return seed_rc;
    }

    if (cfg->has_client_key) {
        mbedtls_pk_free(&cfg->client_key);
        mbedtls_pk_init(&cfg->client_key);
        cfg->has_client_key = 0;
    }
    if (cfg->has_opaque_key) {
        (void) psa_destroy_key(cfg->opaque_key_id);
        cfg->opaque_key_id = MBEDTLS_SVC_KEY_ID_INIT;
        cfg->has_opaque_key = 0;
    }

    lifetime = PSA_KEY_LIFETIME_FROM_PERSISTENCE_AND_LOCATION(
        PSA_KEY_PERSISTENCE_VOLATILE,
        SIGO_PSA_LOCATION_EXTERNAL);
    psa_set_key_lifetime(&attr, lifetime);
    psa_set_key_type(&attr, PSA_KEY_TYPE_ECC_KEY_PAIR(PSA_ECC_FAMILY_SECP_R1));
    psa_set_key_bits(&attr, 256u);
    psa_set_key_usage_flags(&attr, PSA_KEY_USAGE_SIGN_HASH);
    psa_set_key_algorithm(&attr, PSA_ALG_ECDSA(PSA_ALG_ANY_HASH));

    handle_buf[0] = (uint8_t) (signer_handle & 0xFFu);
    handle_buf[1] = (uint8_t) ((signer_handle >> 8) & 0xFFu);
    handle_buf[2] = (uint8_t) ((signer_handle >> 16) & 0xFFu);
    handle_buf[3] = (uint8_t) ((signer_handle >> 24) & 0xFFu);

    pst = psa_import_key(&attr, handle_buf, sizeof(handle_buf), &cfg->opaque_key_id);
    psa_reset_key_attributes(&attr);
    if (pst != PSA_SUCCESS) {
        return SIGO_TLS_ERR_INTERNAL;
    }

    ret = mbedtls_pk_setup_opaque(&cfg->client_key, cfg->opaque_key_id);
    if (ret != 0) {
        (void) psa_destroy_key(cfg->opaque_key_id);
        cfg->opaque_key_id = MBEDTLS_SVC_KEY_ID_INIT;
        return sigo_map_mbedtls_err(ret);
    }

    ret = mbedtls_ssl_conf_own_cert(&cfg->conf, &cfg->client_cert, &cfg->client_key);
    if (ret != 0) {
        mbedtls_pk_free(&cfg->client_key);
        mbedtls_pk_init(&cfg->client_key);
        (void) psa_destroy_key(cfg->opaque_key_id);
        cfg->opaque_key_id = MBEDTLS_SVC_KEY_ID_INIT;
        return sigo_map_mbedtls_err(ret);
    }

    cfg->has_opaque_key = 1;
    cfg->has_client_key = 1;
    return SIGO_TLS_OK;
}

int32_t sigo_tls_config_set_authmode(void *cfg_ptr, int32_t authmode)
{
    sigo_tls_config_t *cfg = (sigo_tls_config_t *) cfg_ptr;
    int mode;

    if (cfg == NULL) {
        return SIGO_TLS_ERR_INVALID;
    }

    switch (authmode) {
        case SIGO_TLS_VERIFY_NONE:
            mode = MBEDTLS_SSL_VERIFY_NONE;
            break;
        case SIGO_TLS_VERIFY_OPTIONAL:
            mode = MBEDTLS_SSL_VERIFY_OPTIONAL;
            break;
        case SIGO_TLS_VERIFY_REQUIRED:
            mode = MBEDTLS_SSL_VERIFY_REQUIRED;
            break;
        default:
            return SIGO_TLS_ERR_INVALID;
    }

    mbedtls_ssl_conf_authmode(&cfg->conf, mode);
    return SIGO_TLS_OK;
}

void sigo_tls_config_set_skip_time_verify(void *cfg_ptr, int32_t skip)
{
    sigo_tls_config_t *cfg = (sigo_tls_config_t *) cfg_ptr;
    if (cfg != NULL) {
        cfg->skip_time_verify = (skip != 0) ? 1 : 0;
    }
}

void sigo_tls_config_set_peer_verify_cb(void *cfg_ptr, void *verify_cb)
{
    sigo_tls_config_t *cfg = (sigo_tls_config_t *) cfg_ptr;
    if (cfg != NULL) {
        cfg->peer_verify_cb = (sigo_peer_verify_fn) (uintptr_t) verify_cb;
    }
}

int32_t sigo_tls_config_set_versions(void *cfg_ptr, uint16_t min_ver, uint16_t max_ver)
{
    sigo_tls_config_t *cfg = (sigo_tls_config_t *) cfg_ptr;
    mbedtls_ssl_protocol_version mn = MBEDTLS_SSL_VERSION_TLS1_2;
    mbedtls_ssl_protocol_version mx = MBEDTLS_SSL_VERSION_TLS1_3;

    if (cfg == NULL) {
        return SIGO_TLS_ERR_INVALID;
    }

    if (min_ver != 0u) {
        if (min_ver == SIGO_TLS_VERSION_1_2) {
            mn = MBEDTLS_SSL_VERSION_TLS1_2;
        } else if (min_ver == SIGO_TLS_VERSION_1_3) {
            mn = MBEDTLS_SSL_VERSION_TLS1_3;
        } else {
            return SIGO_TLS_ERR_UNSUPPORTED;
        }
    }

    if (max_ver != 0u) {
        if (max_ver == SIGO_TLS_VERSION_1_2) {
            mx = MBEDTLS_SSL_VERSION_TLS1_2;
        } else if (max_ver == SIGO_TLS_VERSION_1_3) {
            mx = MBEDTLS_SSL_VERSION_TLS1_3;
        } else {
            return SIGO_TLS_ERR_UNSUPPORTED;
        }
    }

    if (mn > mx) {
        return SIGO_TLS_ERR_INVALID;
    }

    mbedtls_ssl_conf_min_tls_version(&cfg->conf, mn);
    mbedtls_ssl_conf_max_tls_version(&cfg->conf, mx);
    return SIGO_TLS_OK;
}

int32_t sigo_tls_config_set_alpn(void *cfg_ptr, const uint8_t *wire_protos, uint32_t wire_len)
{
    sigo_tls_config_t *cfg = (sigo_tls_config_t *) cfg_ptr;
    size_t pos = 0u;
    size_t count = 0u;
    size_t idx = 0u;
    char **list = NULL;
    int ret;

    if (cfg == NULL) {
        return SIGO_TLS_ERR_INVALID;
    }

    free_alpn_list(cfg);

    if (wire_protos == NULL || wire_len == 0u) {
        return SIGO_TLS_OK;
    }

    /* Pass 1: validate length-prefixed wire format and count protocols. */
    while (pos < wire_len) {
        size_t plen = (size_t) wire_protos[pos];
        pos += 1u;
        if (plen == 0u || pos + plen > wire_len) {
            return SIGO_TLS_ERR_INVALID;
        }
        pos += plen;
        count++;
    }

    list = (char **) mbedtls_calloc(count + 1u, sizeof(char *));
    if (list == NULL) {
        return SIGO_TLS_ERR_ALLOC;
    }

    /* Pass 2: copy NUL-terminated protocol strings. */
    pos = 0u;
    while (pos < wire_len) {
        size_t plen = (size_t) wire_protos[pos];
        pos += 1u;
        list[idx] = (char *) mbedtls_calloc(1u, plen + 1u);
        if (list[idx] == NULL) {
            size_t j;
            for (j = 0; j < idx; j++) {
                mbedtls_free(list[j]);
            }
            mbedtls_free(list);
            return SIGO_TLS_ERR_ALLOC;
        }
        memcpy(list[idx], wire_protos + pos, plen);
        list[idx][plen] = '\0';
        pos += plen;
        idx++;
    }
    list[count] = NULL;

    ret = mbedtls_ssl_conf_alpn_protocols(&cfg->conf, (const char **) list);
    if (ret != 0) {
        size_t j;
        for (j = 0; j < count; j++) {
            mbedtls_free(list[j]);
        }
        mbedtls_free(list);
        return sigo_map_mbedtls_err(ret);
    }

    cfg->alpn_list  = list;
    cfg->alpn_count = count;
    return SIGO_TLS_OK;
}

/* -------------------------------------------------------------------------
 * Per-connection lifecycle
 * ------------------------------------------------------------------------- */

void *sigo_tls_conn_new(
    void *cfg_ptr,
    const char *server_name,
    void *bio_ctx,
    void *send_cb,
    void *recv_cb)
{
    sigo_tls_config_t *cfg = (sigo_tls_config_t *) cfg_ptr;
    sigo_tls_conn_t *conn;
    int ret;

    if (cfg == NULL || send_cb == NULL || recv_cb == NULL) {
        return NULL;
    }

    if (sigo_tls_ensure_seeded() != SIGO_TLS_OK) {
        return NULL;
    }

    conn = (sigo_tls_conn_t *) mbedtls_calloc(1u, sizeof(sigo_tls_conn_t));
    if (conn == NULL) {
        return NULL;
    }

    mbedtls_ssl_init(&conn->ssl);
    mbedtls_ssl_session_init(&conn->saved_ticket);
    conn->cfg     = cfg;
    conn->bio_ctx = bio_ctx;
    conn->send_cb = (sigo_bio_send_fn) (uintptr_t) send_cb;
    conn->recv_cb = (sigo_bio_recv_fn) (uintptr_t) recv_cb;

    ret = mbedtls_ssl_setup(&conn->ssl, &cfg->conf);
    if (ret != 0) {
        sigo_tls_conn_free(conn);
        return NULL;
    }

    if (server_name != NULL && server_name[0] != '\0') {
        ret = mbedtls_ssl_set_hostname(&conn->ssl, server_name);
        if (ret != 0) {
            sigo_tls_conn_free(conn);
            return NULL;
        }
    }

    mbedtls_ssl_set_bio(&conn->ssl, conn, sigo_bio_send, sigo_bio_recv, NULL);

    if (cfg->skip_time_verify || cfg->peer_verify_cb != NULL) {
        mbedtls_ssl_set_verify(&conn->ssl, sigo_x509_verify_cb, conn);
    }

    return conn;
}

void sigo_tls_conn_free(void *conn_ptr)
{
    sigo_tls_conn_t *conn = (sigo_tls_conn_t *) conn_ptr;
    if (conn == NULL) {
        return;
    }

    mbedtls_ssl_session_free(&conn->saved_ticket);
    mbedtls_ssl_free(&conn->ssl);
    mbedtls_free(conn);
}

static void capture_new_session_ticket(sigo_tls_conn_t *conn)
{
    mbedtls_ssl_session_free(&conn->saved_ticket);
    mbedtls_ssl_session_init(&conn->saved_ticket);
    conn->has_saved_ticket = 0;

    if (mbedtls_ssl_get_session(&conn->ssl, &conn->saved_ticket) == 0) {
        conn->has_saved_ticket = 1;
        conn->has_new_ticket   = 1;
    }
}

int32_t sigo_tls_handshake(void *conn_ptr)
{
    sigo_tls_conn_t *conn = (sigo_tls_conn_t *) conn_ptr;
    int ret;

    if (conn == NULL) {
        return SIGO_TLS_ERR_INVALID;
    }

    for (;;) {
        conn->bio_failed  = 0;
        conn->bio_want_rw = 0;
        conn->last_err    = 0;

        ret = mbedtls_ssl_handshake(&conn->ssl);
        if (ret == MBEDTLS_ERR_SSL_RECEIVED_NEW_SESSION_TICKET) {
            capture_new_session_ticket(conn);
            continue;
        }
        if ((ret == MBEDTLS_ERR_SSL_WANT_READ || ret == MBEDTLS_ERR_SSL_WANT_WRITE) &&
            !conn->bio_want_rw) {
            continue;
        }

        conn->last_err = (int32_t) ret;

        if (ret == 0) {
            return SIGO_TLS_OK;
        }
        if (ret == MBEDTLS_ERR_SSL_TIMEOUT) {
            return SIGO_TLS_ERR_TIMEOUT;
        }
        if (conn->bio_failed) {
            return SIGO_TLS_ERR_IO;
        }
        return sigo_map_mbedtls_err(ret);
    }
}

int32_t sigo_tls_read(void *conn_ptr, uint8_t *buf, uint32_t len, uint32_t *nread)
{
    sigo_tls_conn_t *conn = (sigo_tls_conn_t *) conn_ptr;
    int ret;

    if (nread != NULL) {
        *nread = 0u;
    }
    if (conn == NULL || (buf == NULL && len > 0u) || nread == NULL) {
        return SIGO_TLS_ERR_INVALID;
    }
    if (len == 0u) {
        return SIGO_TLS_OK;
    }

    for (;;) {
        conn->bio_failed  = 0;
        conn->bio_want_rw = 0;
        conn->last_err    = 0;

        ret = mbedtls_ssl_read(&conn->ssl, buf, (size_t) len);
        if (ret > 0) {
            *nread = (uint32_t) ret;
            return SIGO_TLS_OK;
        }
        if (ret == MBEDTLS_ERR_SSL_RECEIVED_NEW_SESSION_TICKET) {
            capture_new_session_ticket(conn);
            continue;
        }
        if ((ret == MBEDTLS_ERR_SSL_WANT_READ || ret == MBEDTLS_ERR_SSL_WANT_WRITE) &&
            !conn->bio_want_rw) {
            continue;
        }

        conn->last_err = (int32_t) ret;

        if (ret == 0 || ret == MBEDTLS_ERR_SSL_PEER_CLOSE_NOTIFY) {
            return SIGO_TLS_EOF;
        }
        if (ret == MBEDTLS_ERR_SSL_TIMEOUT) {
            return SIGO_TLS_ERR_TIMEOUT;
        }
        if (conn->bio_failed) {
            return SIGO_TLS_ERR_IO;
        }
        return sigo_map_mbedtls_err(ret);
    }
}

int32_t sigo_tls_write(void *conn_ptr, const uint8_t *buf, uint32_t len, uint32_t *nwritten)
{
    sigo_tls_conn_t *conn = (sigo_tls_conn_t *) conn_ptr;
    int ret;

    if (nwritten != NULL) {
        *nwritten = 0u;
    }
    if (conn == NULL || (buf == NULL && len > 0u) || nwritten == NULL) {
        return SIGO_TLS_ERR_INVALID;
    }
    if (len == 0u) {
        return SIGO_TLS_OK;
    }

    conn->bio_failed = 0;
    conn->last_err   = 0;

    ret = mbedtls_ssl_write(&conn->ssl, buf, (size_t) len);
    if (ret >= 0) {
        *nwritten = (uint32_t) ret;
        return SIGO_TLS_OK;
    }

    conn->last_err = (int32_t) ret;

    if (ret == MBEDTLS_ERR_SSL_TIMEOUT) {
        return SIGO_TLS_ERR_TIMEOUT;
    }
    if (conn->bio_failed) {
        return SIGO_TLS_ERR_IO;
    }
    return sigo_map_mbedtls_err(ret);
}

int32_t sigo_tls_close_notify(void *conn_ptr)
{
    sigo_tls_conn_t *conn = (sigo_tls_conn_t *) conn_ptr;
    int ret;

    if (conn == NULL) {
        return SIGO_TLS_ERR_INVALID;
    }

    conn->bio_failed = 0;
    conn->last_err   = 0;

    ret = mbedtls_ssl_close_notify(&conn->ssl);
    conn->last_err = (int32_t) ret;

    if (ret == 0) {
        return SIGO_TLS_OK;
    }
    if (ret == MBEDTLS_ERR_SSL_TIMEOUT) {
        return SIGO_TLS_ERR_TIMEOUT;
    }
    if (conn->bio_failed) {
        return SIGO_TLS_ERR_IO;
    }
    return sigo_map_mbedtls_err(ret);
}

int32_t sigo_tls_last_error(void *conn_ptr)
{
    sigo_tls_conn_t *conn = (sigo_tls_conn_t *) conn_ptr;
    return (conn != NULL) ? conn->last_err : 0;
}

uint32_t sigo_tls_verify_result(void *conn_ptr)
{
    sigo_tls_conn_t *conn = (sigo_tls_conn_t *) conn_ptr;
    if (conn == NULL) {
        return 0u;
    }
    return mbedtls_ssl_get_verify_result(&conn->ssl);
}

uint16_t sigo_tls_version(void *conn_ptr)
{
    sigo_tls_conn_t *conn = (sigo_tls_conn_t *) conn_ptr;
    mbedtls_ssl_protocol_version ver;

    if (conn == NULL) {
        return 0u;
    }

    ver = mbedtls_ssl_get_version_number(&conn->ssl);
    if (ver == MBEDTLS_SSL_VERSION_TLS1_2) {
        return SIGO_TLS_VERSION_1_2;
    }
    if (ver == MBEDTLS_SSL_VERSION_TLS1_3) {
        return SIGO_TLS_VERSION_1_3;
    }
    return 0u;
}

uint16_t sigo_tls_ciphersuite_id(void *conn_ptr)
{
    sigo_tls_conn_t *conn = (sigo_tls_conn_t *) conn_ptr;
    int id;

    if (conn == NULL) {
        return 0u;
    }

    id = mbedtls_ssl_get_ciphersuite_id_from_ssl(&conn->ssl);
    return (id > 0) ? (uint16_t) id : 0u;
}

int32_t sigo_tls_alpn(void *conn_ptr, uint8_t *buf, uint32_t buf_len, uint32_t *out_len)
{
    sigo_tls_conn_t *conn = (sigo_tls_conn_t *) conn_ptr;
    const char *proto;
    size_t plen;

    if (out_len != NULL) {
        *out_len = 0u;
    }
    if (conn == NULL || out_len == NULL) {
        return SIGO_TLS_ERR_INVALID;
    }

    proto = mbedtls_ssl_get_alpn_protocol(&conn->ssl);
    if (proto == NULL) {
        return SIGO_TLS_OK;
    }

    plen = strlen(proto);
    *out_len = (uint32_t) plen;
    if (buf == NULL || (size_t) buf_len < plen) {
        return SIGO_TLS_ERR_BUF_TOO_SMALL;
    }

    memcpy(buf, proto, plen);
    return SIGO_TLS_OK;
}

int32_t sigo_tls_take_new_session_ticket(void *conn_ptr)
{
    sigo_tls_conn_t *conn = (sigo_tls_conn_t *) conn_ptr;
    int32_t v;
    if (conn == NULL) {
        return 0;
    }
    v = conn->has_new_ticket ? 1 : 0;
    conn->has_new_ticket = 0;
    return v;
}

int32_t sigo_tls_session_save(void *conn_ptr, uint8_t *buf, uint32_t buf_len, uint32_t *out_len)
{
    sigo_tls_conn_t *conn = (sigo_tls_conn_t *) conn_ptr;
    size_t olen = 0u;
    int ret;

    if (out_len != NULL) {
        *out_len = 0u;
    }
    if (conn == NULL || out_len == NULL) {
        return SIGO_TLS_ERR_INVALID;
    }

    if (!conn->has_saved_ticket) {
        mbedtls_ssl_session_free(&conn->saved_ticket);
        mbedtls_ssl_session_init(&conn->saved_ticket);
        ret = mbedtls_ssl_get_session(&conn->ssl, &conn->saved_ticket);
        if (ret != 0) {
            conn->last_err = (int32_t) ret;
            mbedtls_ssl_session_free(&conn->saved_ticket);
            mbedtls_ssl_session_init(&conn->saved_ticket);
            return sigo_map_mbedtls_err(ret);
        }
        conn->has_saved_ticket = 1;
    }

    ret = mbedtls_ssl_session_save(&conn->saved_ticket, buf, (size_t) buf_len, &olen);
    *out_len = (uint32_t) olen;
    conn->last_err = (int32_t) ret;
    if (ret == 0) {
        mbedtls_ssl_session_free(&conn->saved_ticket);
        mbedtls_ssl_session_init(&conn->saved_ticket);
        conn->has_saved_ticket = 0;
    }
    return sigo_map_mbedtls_err(ret);
}

int32_t sigo_tls_session_load(void *conn_ptr, const uint8_t *buf, uint32_t buf_len)
{
    sigo_tls_conn_t *conn = (sigo_tls_conn_t *) conn_ptr;
    mbedtls_ssl_session session;
    int ret;

    if (conn == NULL || buf == NULL || buf_len == 0u) {
        return SIGO_TLS_ERR_INVALID;
    }

    mbedtls_ssl_session_init(&session);
    ret = mbedtls_ssl_session_load(&session, buf, (size_t) buf_len);
    if (ret != 0) {
        conn->last_err = (int32_t) ret;
        mbedtls_ssl_session_free(&session);
        return sigo_map_mbedtls_err(ret);
    }

    ret = mbedtls_ssl_set_session(&conn->ssl, &session);
    conn->last_err = (int32_t) ret;
    mbedtls_ssl_session_free(&session);
    return sigo_map_mbedtls_err(ret);
}
