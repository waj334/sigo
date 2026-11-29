/*
 * Flat opaque C shim for SiGo crypto/tls over Mbed TLS 3.6 LTS.
 *
 * All handles are opaque void* pointers and all callback parameters are void*
 * (compatible with SiGo's nonstandard.PointerOf on //go:export functions).
 * No C struct layouts or preprocessor macros are required by Go callers.
 */
#ifndef SIGO_TLS_H
#define SIGO_TLS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Normalized return codes */
#define SIGO_TLS_OK                ((int32_t)  0)
#define SIGO_TLS_EOF               ((int32_t)  1)
#define SIGO_TLS_ERR_WANT_READ     ((int32_t) -1)
#define SIGO_TLS_ERR_WANT_WRITE    ((int32_t) -2)
#define SIGO_TLS_ERR_TIMEOUT       ((int32_t) -3)
#define SIGO_TLS_ERR_VERIFY        ((int32_t) -4)
#define SIGO_TLS_ERR_IO            ((int32_t) -5)
#define SIGO_TLS_ERR_ALLOC         ((int32_t) -6)
#define SIGO_TLS_ERR_UNSUPPORTED   ((int32_t) -7)
#define SIGO_TLS_ERR_INVALID       ((int32_t) -8)
#define SIGO_TLS_ERR_INTERNAL      ((int32_t) -9)
#define SIGO_TLS_ERR_BUF_TOO_SMALL ((int32_t) -10)
#define SIGO_TLS_ERR_ENTROPY       ((int32_t) -11)

/* Certificate verification modes */
#define SIGO_TLS_VERIFY_NONE     ((int32_t) 0)
#define SIGO_TLS_VERIFY_OPTIONAL ((int32_t) 1)
#define SIGO_TLS_VERIFY_REQUIRED ((int32_t) 2)

/* Protocol versions (matching Go crypto/tls constants) */
#define SIGO_TLS_VERSION_1_2 ((uint16_t) 0x0303u)
#define SIGO_TLS_VERSION_1_3 ((uint16_t) 0x0304u)

/*
 * Global platform initialization.
 *
 * Must be called once before any TLS config/connection allocation. Does NOT
 * sample entropy yet so it may safely run in Go init() before the application
 * configures tls.SetEntropySource().
 *
 * Expected callback signatures:
 *   calloc_fn:  void *(*)(size_t nmemb, size_t size)
 *   free_fn:    void (*)(void *ptr)
 *   entropy_fn: int32_t (*)(uint8_t *out, uint32_t len, uint32_t *olen)
 *   time_fn:    int64_t (*)(void)   (Unix epoch seconds, or 0 if unknown)
 *   ms_time_fn: int64_t (*)(void)   (monotonic milliseconds, optional)
 */
int32_t sigo_tls_init(
    void *calloc_fn,
    void *free_fn,
    void *entropy_fn,
    void *time_fn,
    void *ms_time_fn);

/*
 * Register optional mutex lock/unlock callbacks guarding the shared CTR-DRBG
 * and lazy crypto initialization across concurrent goroutines.
 *
 * Expected signatures: void (*)(void)
 */
void sigo_tls_set_rng_lock(void *lock_fn, void *unlock_fn);

/*
 * Register optional external crypto element hooks (PSA opaque & transparent
 * drivers). Any NULL pointer falls back to Mbed TLS software crypto.
 *
 * Expected signatures:
 *   opaque_sign_fn:   int32_t (*)(uint32_t handle, const uint8_t *hash, uint32_t hash_len,
 *                                 uint8_t *sig, uint32_t sig_size, uint32_t *sig_len)
 *   opaque_pubkey_fn: int32_t (*)(uint32_t handle, uint8_t *pub, uint32_t pub_size, uint32_t *pub_len)
 *   verify_p256_fn:   int32_t (*)(const uint8_t *pub, uint32_t pub_len,
 *                                 const uint8_t *hash, uint32_t hash_len,
 *                                 const uint8_t *sig, uint32_t sig_len)
 *   ecdh_gen_fn:      int32_t (*)(uint32_t *handle_out, uint8_t *pub_out, uint32_t pub_size, uint32_t *pub_len)
 *   ecdh_agree_fn:    int32_t (*)(uint32_t handle, const uint8_t *peer_pub, uint32_t peer_pub_len,
 *                                 uint8_t *shared_out, uint32_t shared_size, uint32_t *shared_len)
 *   ecdh_free_fn:     void (*)(uint32_t handle)
 *   sha256_fn:        int32_t (*)(const uint8_t *input, uint32_t input_len,
 *                                 uint8_t *hash_out, uint32_t hash_size, uint32_t *hash_len)
 */
void sigo_tls_set_crypto_hooks(
    void *opaque_sign_fn,
    void *opaque_pubkey_fn,
    void *verify_p256_fn,
    void *ecdh_gen_fn,
    void *ecdh_agree_fn,
    void *ecdh_free_fn,
    void *sha256_fn);

/*
 * Ensure PSA Crypto and the shared CTR-DRBG are initialized and seeded from
 * the registered entropy source. Called automatically on demand, or may be
 * called explicitly to test entropy availability.
 */
int32_t sigo_tls_ensure_seeded(void);

/* -------------------------------------------------------------------------
 * Reusable TLS client configuration lifecycle
 * ------------------------------------------------------------------------- */

void *sigo_tls_config_new(void);
void sigo_tls_config_free(void *cfg);

/* Add one or more PEM or DER CA certificates to the trust store. */
int32_t sigo_tls_config_add_ca(void *cfg, const uint8_t *cert, uint32_t cert_len);

/* Append a PEM or DER client certificate (leaf first, then intermediates). */
int32_t sigo_tls_config_add_client_cert(void *cfg, const uint8_t *cert, uint32_t cert_len);

/* Set a software PEM or DER client private key and bind it to the client cert chain. */
int32_t sigo_tls_config_set_client_key(void *cfg, const uint8_t *key, uint32_t key_len);

/* Bind an opaque hardware-backed ECDSA P-256 signer handle to the client cert chain. */
int32_t sigo_tls_config_set_client_opaque_key(void *cfg, uint32_t signer_handle);

/* Set verification mode: SIGO_TLS_VERIFY_{NONE,OPTIONAL,REQUIRED}. */
int32_t sigo_tls_config_set_authmode(void *cfg, int32_t authmode);

/* When skip != 0, strips BADCERT_EXPIRED and BADCERT_FUTURE during verification. */
void sigo_tls_config_set_skip_time_verify(void *cfg, int32_t skip);

/*
 * Register a peer certificate verification callback invoked for each cert in
 * the server chain (depth N down to leaf depth 0).
 *
 * Expected signature:
 *   int32_t (*verify_cb)(void *conn_bio_ctx, const uint8_t *der, uint32_t der_len,
 *                        int32_t depth, uint32_t *flags)
 * Returning non-zero aborts the handshake with a verification failure.
 */
void sigo_tls_config_set_peer_verify_cb(void *cfg, void *verify_cb);

/* Set minimum/maximum TLS protocol version (0 leaves default). */
int32_t sigo_tls_config_set_versions(void *cfg, uint16_t min_ver, uint16_t max_ver);

/*
 * Set ALPN protocols using RFC 7301 length-prefixed wire format:
 *   [len1][proto1 bytes][len2][proto2 bytes]...
 * Passing wire_len == 0 clears ALPN.
 */
int32_t sigo_tls_config_set_alpn(void *cfg, const uint8_t *wire_protos, uint32_t wire_len);

/* -------------------------------------------------------------------------
 * Per-connection TLS lifecycle
 * ------------------------------------------------------------------------- */

/*
 * Create a new client TLS connection bound to cfg.
 *
 * server_name: NUL-terminated SNI & certificate hostname (may be NULL or "").
 * bio_ctx:     opaque Go context pointer passed back to send_cb, recv_cb, and peer verify_cb.
 * send_cb:     int32_t (*)(void *bio_ctx, const uint8_t *buf, uint32_t len)
 * recv_cb:     int32_t (*)(void *bio_ctx, uint8_t *buf, uint32_t len)
 *
 * Callback return conventions:
 *   > 0                     bytes transferred
 *   0                       EOF (recv_cb)
 *   SIGO_TLS_ERR_TIMEOUT    deadline exceeded (mapped to MBEDTLS_ERR_SSL_TIMEOUT)
 *   SIGO_TLS_ERR_WANT_READ  / SIGO_TLS_ERR_WANT_WRITE
 *   SIGO_TLS_ERR_IO         other transport error
 */
void *sigo_tls_conn_new(
    void *cfg,
    const char *server_name,
    void *bio_ctx,
    void *send_cb,
    void *recv_cb);

void sigo_tls_conn_free(void *conn);

int32_t sigo_tls_handshake(void *conn);

int32_t sigo_tls_read(void *conn, uint8_t *buf, uint32_t len, uint32_t *nread);

int32_t sigo_tls_write(void *conn, const uint8_t *buf, uint32_t len, uint32_t *nwritten);

int32_t sigo_tls_close_notify(void *conn);

/* Raw Mbed TLS error code from the last failing operation on conn. */
int32_t sigo_tls_last_error(void *conn);

/* Raw Mbed TLS X.509 verification flags from the handshake. */
uint32_t sigo_tls_verify_result(void *conn);

/* Negotiated TLS version (SIGO_TLS_VERSION_1_2 / SIGO_TLS_VERSION_1_3 / 0). */
uint16_t sigo_tls_version(void *conn);

/* Negotiated IANA cipher suite ID (0 if handshake incomplete). */
uint16_t sigo_tls_ciphersuite_id(void *conn);

/* Copy negotiated ALPN protocol into buf; sets *out_len (0 if none). */
int32_t sigo_tls_alpn(void *conn, uint8_t *buf, uint32_t buf_len, uint32_t *out_len);

/*
 * Returns 1 if a TLS 1.3 NewSessionTicket was received during sigo_tls_read()
 * since the last call, and clears the flag.
 */
int32_t sigo_tls_take_new_session_ticket(void *conn);

/* Serialize active session for resumption; call with buf=NULL, buf_len=0 to query size. */
int32_t sigo_tls_session_save(void *conn, uint8_t *buf, uint32_t buf_len, uint32_t *out_len);

/* Load a previously serialized session before calling sigo_tls_handshake(). */
int32_t sigo_tls_session_load(void *conn, const uint8_t *buf, uint32_t buf_len);

#ifdef __cplusplus
}
#endif

#endif /* SIGO_TLS_H */
