/*
 * Mbed TLS 3.6 LTS configuration for SiGo bare-metal ARM targets.
 *
 * Client-only TLS 1.2 & TLS 1.3 with PSA Crypto and pluggable external
 * crypto element drivers (opaque key signing + transparent P-256/SHA-256
 * offload with automatic software fallback).
 */
#ifndef SIGO_MBEDTLS_CONFIG_H
#define SIGO_MBEDTLS_CONFIG_H

/* -------------------------------------------------------------------------
 * System / Platform support (bare-metal picolibc + SiGo runtime hooks)
 * ------------------------------------------------------------------------- */
#define MBEDTLS_HAVE_ASM
#define MBEDTLS_HAVE_TIME
#define MBEDTLS_HAVE_TIME_DATE

#define MBEDTLS_PLATFORM_C
#define MBEDTLS_PLATFORM_NO_STD_FUNCTIONS
#define MBEDTLS_PLATFORM_MEMORY
#define MBEDTLS_PLATFORM_SNPRINTF_ALT
#define MBEDTLS_PLATFORM_TIME_ALT
#define MBEDTLS_PLATFORM_MS_TIME_ALT

/* Bare-metal entropy: always supplied via mbedtls_hardware_poll() hook */
#define MBEDTLS_NO_PLATFORM_ENTROPY
#define MBEDTLS_ENTROPY_C
#define MBEDTLS_ENTROPY_HARDWARE_ALT
#define MBEDTLS_ENTROPY_MIN_HARDWARE 32
#define MBEDTLS_CTR_DRBG_C

/* -------------------------------------------------------------------------
 * PSA Crypto & SiGo external crypto element drivers
 * ------------------------------------------------------------------------- */
#define MBEDTLS_PSA_CRYPTO_C
#define MBEDTLS_USE_PSA_CRYPTO
#define MBEDTLS_PSA_CRYPTO_DRIVERS
#define PSA_CRYPTO_ACCELERATOR_DRIVER_PRESENT
#define SIGO_PSA_DRIVER_ENABLED

/* -------------------------------------------------------------------------
 * Modern symmetric / AEAD ciphers
 * ------------------------------------------------------------------------- */
#define MBEDTLS_CIPHER_C
#define MBEDTLS_AES_C
#define MBEDTLS_AES_ROM_TABLES
#define MBEDTLS_GCM_C
#define MBEDTLS_CHACHA20_C
#define MBEDTLS_POLY1305_C
#define MBEDTLS_CHACHAPOLY_C

/* -------------------------------------------------------------------------
 * Hashes & KDF
 * ------------------------------------------------------------------------- */
#define MBEDTLS_MD_C
#define MBEDTLS_SHA256_C
#define MBEDTLS_SHA384_C
#define MBEDTLS_SHA512_C
#define MBEDTLS_HKDF_C

/* -------------------------------------------------------------------------
 * Public-key crypto (ECDHE / ECDSA / RSA)
 * ------------------------------------------------------------------------- */
#define MBEDTLS_BIGNUM_C
#define MBEDTLS_ECP_C
#define MBEDTLS_ECP_DP_SECP256R1_ENABLED
#define MBEDTLS_ECP_DP_SECP384R1_ENABLED
#define MBEDTLS_ECP_DP_CURVE25519_ENABLED
#define MBEDTLS_ECP_NIST_OPTIM

#define MBEDTLS_ECDH_C
#define MBEDTLS_ECDSA_C

#define MBEDTLS_RSA_C
#define MBEDTLS_PKCS1_V15
#define MBEDTLS_PKCS1_V21

/* -------------------------------------------------------------------------
 * ASN.1 / PEM / PK / X.509 parsing
 * ------------------------------------------------------------------------- */
#define MBEDTLS_OID_C
#define MBEDTLS_ASN1_PARSE_C
#define MBEDTLS_ASN1_WRITE_C
#define MBEDTLS_BASE64_C
#define MBEDTLS_PEM_PARSE_C
#define MBEDTLS_PK_C
#define MBEDTLS_PK_PARSE_C
#define MBEDTLS_X509_USE_C
#define MBEDTLS_X509_CRT_PARSE_C

/* -------------------------------------------------------------------------
 * TLS 1.2 & TLS 1.3 client protocol
 * ------------------------------------------------------------------------- */
#define MBEDTLS_SSL_TLS_C
#define MBEDTLS_SSL_CLI_C
#define MBEDTLS_SSL_PROTO_TLS1_2
#define MBEDTLS_SSL_PROTO_TLS1_3
#define MBEDTLS_SSL_TLS1_3_COMPATIBILITY_MODE
#define MBEDTLS_SSL_TLS1_3_KEY_EXCHANGE_MODE_EPHEMERAL_ENABLED
#define MBEDTLS_SSL_TLS1_3_KEY_EXCHANGE_MODE_PSK_EPHEMERAL_ENABLED

#define MBEDTLS_KEY_EXCHANGE_ECDHE_ECDSA_ENABLED
#define MBEDTLS_KEY_EXCHANGE_ECDHE_RSA_ENABLED

#define MBEDTLS_SSL_SERVER_NAME_INDICATION
#define MBEDTLS_SSL_ALPN
#define MBEDTLS_SSL_SESSION_TICKETS

/*
 * Record buffer sizing:
 *   - 16 KiB RX for full RFC compliance with public internet servers.
 *   - 4 KiB TX saves 12 KiB of SRAM per active TLS connection.
 */
#define MBEDTLS_SSL_IN_CONTENT_LEN  16384
#define MBEDTLS_SSL_OUT_CONTENT_LEN 4096

/* Required by MBEDTLS_SSL_PROTO_TLS1_3 in Mbed TLS 3.6. */
#define MBEDTLS_SSL_KEEP_PEER_CERTIFICATE

#endif /* SIGO_MBEDTLS_CONFIG_H */
