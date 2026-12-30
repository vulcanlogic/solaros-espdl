/* Provider-specific SDK hooks layered over the shared private C++ runtime. */
#include <native_module/port.c>

void *solar_os_memory_dl_alloc(size_t bytes) { return allocate(bytes, 16, false); }
size_t solar_os_memory_dl_free_bytes(bool external) { return memory->free_bytes(external); }

/* FbsLoader only receives validated, unencrypted memory buffers. Its unused
 * partition and crypto operations cannot succeed in this provider. */
UNAVAILABLE(esp_aes_init) UNAVAILABLE(esp_aes_free) UNAVAILABLE(esp_aes_setkey)
UNAVAILABLE(esp_aes_crypt_ctr) UNAVAILABLE(esp_fill_random)
#if MBEDTLS_MAJOR_VERSION >= 4
UNAVAILABLE(psa_crypto_init)
UNAVAILABLE(psa_import_key) UNAVAILABLE(psa_destroy_key)
UNAVAILABLE(psa_reset_key_attributes)
UNAVAILABLE(psa_cipher_encrypt_setup) UNAVAILABLE(psa_cipher_set_iv)
UNAVAILABLE(psa_cipher_update) UNAVAILABLE(psa_cipher_finish)
UNAVAILABLE(psa_hash_setup) UNAVAILABLE(psa_hash_update)
UNAVAILABLE(psa_hash_finish) UNAVAILABLE(psa_hash_abort)
#else
UNAVAILABLE(mbedtls_sha256_init) UNAVAILABLE(mbedtls_sha256_free)
UNAVAILABLE(mbedtls_sha256_starts) UNAVAILABLE(mbedtls_sha256_update)
UNAVAILABLE(mbedtls_sha256_finish)
#endif
UNAVAILABLE(esp_partition_find_first)
UNAVAILABLE(esp_partition_mmap) UNAVAILABLE(esp_partition_munmap)
UNAVAILABLE(spi_flash_mmap_get_free_pages)
